import csv
import html
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path("output/text_crops_all_electrical_normalized")
CANDIDATES_CSV = ROOT / "all_electrical_candidates.csv"
GROUND_TRUTH_JSON = ROOT / "experiment_ground_truth_v2.json"

OUT_JSON = ROOT / "visual_readability_experiment_scores.json"
OUT_CSV = ROOT / "visual_readability_experiment_scores.csv"
OUT_HTML = ROOT / "visual_readability_experiment_review.html"
OUT_DEBUG_DIR = ROOT / "visual_readability_experiment_debug"


def clamp(v, lo=0.0, hi=100.0):
    return max(lo, min(hi, float(v)))


def load_rows():
    with CANDIDATES_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    gt = json.loads(GROUND_TRUTH_JSON.read_text(encoding="utf-8"))
    gt = {int(k): v for k, v in gt.items()}

    by_index = {int(r["index"]): r for r in rows}

    missing = [idx for idx in gt if idx not in by_index]
    if missing:
        raise SystemExit(f"Missing indices in candidate CSV: {missing}")

    return [by_index[idx] for idx in gt], gt


def n(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def build_masks(img):
    arr = np.asarray(img.convert("RGB")).astype(np.int16)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    red_debug = (r > 160) & (g < 90) & (b < 90)

    dark = (r < 95) & (g < 95) & (b < 95) & (~red_debug)

    color_spread = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])
    not_white = ~((r > 238) & (g > 238) & (b > 238))

    colored = (color_spread > 45) & not_white & (~red_debug)

    # Strong blue/red/purple/green drawing lines.
    saturated = (color_spread > 65) & not_white & (~red_debug)

    content = (dark | colored) & (~red_debug)

    return {
        "arr": arr,
        "dark": dark,
        "colored": colored,
        "saturated": saturated,
        "content": content,
        "red_debug": red_debug,
    }


def bbox_from_red_debug(img):
    """
    The original crop already contains a red bbox around the extracted text.
    We use that red bbox to recover text area inside the crop image.
    """
    masks = build_masks(img)
    arr = masks["arr"]
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    red = (r > 160) & (g < 90) & (b < 90)

    ys, xs = np.where(red)
    if len(xs) == 0:
        return None

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    # Move slightly inward because the red rectangle itself surrounds the text.
    pad = 4
    return [x0 + pad, y0 + pad, max(x0 + pad + 1, x1 - pad), max(y0 + pad + 1, y1 - pad)]


def connected_components(mask, min_size=4):
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []

    for y in range(h):
        xs = np.where(mask[y] & (~seen[y]))[0]
        for x0 in xs:
            if seen[y, x0] or not mask[y, x0]:
                continue

            q = deque([(x0, y)])
            seen[y, x0] = True
            pts = []

            while q:
                x, yy = q.popleft()
                pts.append((x, yy))

                for nx in (x - 1, x, x + 1):
                    for ny in (yy - 1, yy, yy + 1):
                        if nx < 0 or ny < 0 or nx >= w or ny >= h:
                            continue
                        if seen[ny, nx] or not mask[ny, nx]:
                            continue
                        seen[ny, nx] = True
                        q.append((nx, ny))

            if len(pts) >= min_size:
                px = [p[0] for p in pts]
                py = [p[1] for p in pts]
                comps.append({
                    "size": len(pts),
                    "bbox": [min(px), min(py), max(px) + 1, max(py) + 1],
                    "width": max(px) - min(px) + 1,
                    "height": max(py) - min(py) + 1,
                })

    return comps


def line_run_score(mask, orientation):
    """
    Detect long visual strokes in the text core.
    For horizontal text, vertical lines crossing text are important,
    but horizontal lines can also damage text.
    For vertical text, horizontal and vertical strokes both matter.
    """
    if mask.size == 0:
        return {
            "max_row_density": 0.0,
            "max_col_density": 0.0,
            "row_band_count": 0,
            "col_band_count": 0,
            "line_score": 0.0,
        }

    row_density = mask.mean(axis=1)
    col_density = mask.mean(axis=0)

    max_row = float(row_density.max()) if row_density.size else 0.0
    max_col = float(col_density.max()) if col_density.size else 0.0

    row_band_count = int((row_density > 0.28).sum())
    col_band_count = int((col_density > 0.28).sum())

    # Important correction:
    # For horizontal text, vertical strokes produce high column density.
    # Earlier OI missed this.
    if orientation == "horizontal":
        line_score = (
            max_col * 130
            + min(col_band_count, 8) * 7
            + max_row * 70
            + min(row_band_count, 4) * 4
        )
    else:
        line_score = (
            max_row * 120
            + min(row_band_count, 8) * 7
            + max_col * 90
            + min(col_band_count, 6) * 5
        )

    return {
        "max_row_density": round(max_row, 5),
        "max_col_density": round(max_col, 5),
        "row_band_count": row_band_count,
        "col_band_count": col_band_count,
        "line_score": clamp(line_score),
    }


def score_one(row):
    crop_path = ROOT / row["crop_file"]
    img = Image.open(crop_path).convert("RGB")

    bbox = bbox_from_red_debug(img)
    if bbox is None:
        raise RuntimeError(f"Could not find red text bbox in crop for #{row['index']}")

    x0, y0, x1, y1 = bbox
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)

    orientation = row.get("orientation") or ("vertical" if h > w * 1.4 else "horizontal")

    masks = build_masks(img)
    content = masks["content"]
    saturated = masks["saturated"]
    dark = masks["dark"]
    colored = masks["colored"]

    # Text core zone: central body of the text.
    if orientation == "horizontal":
        cx0, cx1 = x0, x1
        cy0 = y0 + int(h * 0.18)
        cy1 = y1 - int(h * 0.18)
    else:
        cx0 = x0 + int(w * 0.18)
        cx1 = x1 - int(w * 0.18)
        cy0, cy1 = y0, y1

    cx0, cy0 = max(0, cx0), max(0, cy0)
    cx1, cy1 = min(content.shape[1], cx1), min(content.shape[0], cy1)

    core_content = content[cy0:cy1, cx0:cx1]
    core_saturated = saturated[cy0:cy1, cx0:cx1]
    core_dark = dark[cy0:cy1, cx0:cx1]
    core_colored = colored[cy0:cy1, cx0:cx1]

    text_area = max(1, (cx1 - cx0) * (cy1 - cy0))

    # 1. Core crossing score from ORIGINAL content, not after text subtraction.
    line_stats_all = line_run_score(core_content, orientation)
    line_stats_col = line_run_score(core_saturated, orientation)

    core_crossing_score = clamp(
        line_stats_all["line_score"] * 0.55
        + line_stats_col["line_score"] * 0.65
    )

    # 2. Symbol/body cover score: large components in the text core.
    comps = connected_components(core_content, min_size=8)
    max_area_ratio = 0.0
    max_thickness_ratio = 0.0
    large_component_count = 0

    for comp in comps:
        area_ratio = comp["size"] / text_area

        if orientation == "horizontal":
            thickness_ratio = comp["height"] / max(1, cy1 - cy0)
        else:
            thickness_ratio = comp["width"] / max(1, cx1 - cx0)

        if area_ratio >= 0.035 or thickness_ratio >= 0.45:
            large_component_count += 1

        max_area_ratio = max(max_area_ratio, area_ratio)
        max_thickness_ratio = max(max_thickness_ratio, thickness_ratio)

    symbol_cover_score = clamp(
        max_area_ratio * 260
        + max_thickness_ratio * 75
        + min(large_component_count, 5) * 8
    )

    # 3. Text mix score:
    # Approx first version: black/dark density + component fragmentation near text core.
    # High when dark/text-like pieces are dense/fragmented in core.
    dark_density = float(core_dark.mean()) if core_dark.size else 0.0
    colored_density = float(core_colored.mean()) if core_colored.size else 0.0
    content_density = float(core_content.mean()) if core_content.size else 0.0

    dark_comps = connected_components(core_dark, min_size=3)
    dark_component_density = min(len(dark_comps), 20) / 20.0

    text_mix_score = clamp(
        dark_density * 180
        + dark_component_density * 45
        + (content_density * 80 if orientation == "vertical" else content_density * 35)
    )

    # 4. Nearby geometry score:
    # Expand around text; this is lower importance. It should not create High alone.
    pad_x = max(8, int(w * 0.45))
    pad_y = max(8, int(h * 0.9))
    ex0 = max(0, x0 - pad_x)
    ey0 = max(0, y0 - pad_y)
    ex1 = min(content.shape[1], x1 + pad_x)
    ey1 = min(content.shape[0], y1 + pad_y)

    expanded = content[ey0:ey1, ex0:ex1]
    expanded_density = float(expanded.mean()) if expanded.size else 0.0

    nearby_geometry_score = clamp(expanded_density * 120)

    # 5. Overall readability damage:
    # HIGH should need core damage, not nearby geometry alone.
    readability_damage_score = clamp(
        core_crossing_score * 0.34
        + symbol_cover_score * 0.34
        + text_mix_score * 0.20
        + nearby_geometry_score * 0.05
        + n(row.get("rd_colored_overlap_score")) * 0.07
    )

    long_conduit = row["subtype"] == "long_conduit_label"

    # Experimental level rules.
    reason_parts = []

    if long_conduit:
        if symbol_cover_score >= 92 and readability_damage_score >= 78:
            predicted = "medium"
            reason_parts.append("long_conduit_guarded_symbol_like_overlap")
        elif core_crossing_score >= 65 or symbol_cover_score >= 70:
            predicted = "medium"
            reason_parts.append("long_conduit_possible_crossing")
        elif readability_damage_score >= 45:
            predicted = "low"
            reason_parts.append("long_conduit_readable_but_busy")
        else:
            predicted = "low"
            reason_parts.append("long_conduit_readable_low")
    else:
        if (
            symbol_cover_score >= 88
            and readability_damage_score >= 72
            and (core_crossing_score >= 45 or text_mix_score >= 45 or colored_density >= 0.08)
        ):
            predicted = "high"
            reason_parts.append("symbol_cover_or_severe_core_damage")
        elif (
            core_crossing_score >= 82
            and readability_damage_score >= 70
            and (line_stats_all["col_band_count"] + line_stats_all["row_band_count"]) >= 3
        ):
            predicted = "high"
            reason_parts.append("multiple_core_crossing_strokes")
        elif (
            orientation == "vertical"
            and readability_damage_score >= 68
            and (text_mix_score >= 55 or symbol_cover_score >= 80)
        ):
            predicted = "high"
            reason_parts.append("vertical_text_mix_or_cover")
        elif (
            core_crossing_score >= 45
            or symbol_cover_score >= 50
            or readability_damage_score >= 45
        ):
            predicted = "medium"
            reason_parts.append("reviewable_crossing_or_partial_cover")
        elif nearby_geometry_score >= 35:
            predicted = "low"
            reason_parts.append("nearby_geometry_only")
        else:
            predicted = "ignored"
            reason_parts.append("no_meaningful_visual_damage")

    debug_rel = save_debug_image(
        img,
        row,
        bbox=[x0, y0, x1, y1],
        core=[cx0, cy0, cx1, cy1],
        expanded=[ex0, ey0, ex1, ey1],
        predicted=predicted,
        scores={
            "core_crossing_score": core_crossing_score,
            "symbol_cover_score": symbol_cover_score,
            "text_mix_score": text_mix_score,
            "nearby_geometry_score": nearby_geometry_score,
            "readability_damage_score": readability_damage_score,
        },
    )

    return {
        "index": int(row["index"]),
        "text": row["text"],
        "expected": None,
        "current_level": row["confidence_level"],
        "new_level": predicted,
        "subtype": row["subtype"],
        "orientation": orientation,
        "reason": ";".join(reason_parts),

        "core_crossing_score": round(core_crossing_score, 2),
        "symbol_cover_score": round(symbol_cover_score, 2),
        "text_mix_score": round(text_mix_score, 2),
        "nearby_geometry_score": round(nearby_geometry_score, 2),
        "readability_damage_score": round(readability_damage_score, 2),

        "core_content_density": round(content_density, 5),
        "core_colored_density": round(colored_density, 5),
        "core_dark_density": round(dark_density, 5),
        "max_component_area_ratio": round(max_area_ratio, 5),
        "max_component_thickness_ratio": round(max_thickness_ratio, 5),
        "large_component_count": large_component_count,
        "max_row_density": line_stats_all["max_row_density"],
        "max_col_density": line_stats_all["max_col_density"],
        "row_band_count": line_stats_all["row_band_count"],
        "col_band_count": line_stats_all["col_band_count"],

        "oi_final": row.get("oi_final_score"),
        "rd_final": row.get("rd_final_score"),
        "oi_cross": row.get("oi_crossing_stroke_score"),
        "rd_cross": row.get("rd_crossing_stroke_score"),
        "oi_occ": row.get("oi_occlusion_blob_score"),
        "rd_occ": row.get("rd_occlusion_blob_score"),

        "crop_file": row.get("crop_file"),
        "old_oi_debug": row.get("debug_image_obstruction"),
        "old_rd_debug": row.get("debug_image_render_diff"),
        "new_debug_image": debug_rel,
    }


def save_debug_image(img, row, bbox, core, expanded, predicted, scores):
    OUT_DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    debug = img.convert("RGBA")
    draw = ImageDraw.Draw(debug, "RGBA")

    x0, y0, x1, y1 = bbox
    cx0, cy0, cx1, cy1 = core
    ex0, ey0, ex1, ey1 = expanded

    # Expanded zone = orange
    draw.rectangle([ex0, ey0, ex1, ey1], outline=(255, 165, 0, 255), width=4)

    # Core zone = blue translucent
    draw.rectangle([cx0, cy0, cx1, cy1], fill=(0, 80, 255, 35), outline=(0, 80, 255, 255), width=4)

    # Text bbox = red
    draw.rectangle([x0, y0, x1, y1], outline=(255, 0, 0, 255), width=5)

    label = (
        f"NEW={predicted.upper()} "
        f"cross={scores['core_crossing_score']:.1f} "
        f"cover={scores['symbol_cover_score']:.1f} "
        f"mix={scores['text_mix_score']:.1f} "
        f"damage={scores['readability_damage_score']:.1f}"
    )
    draw.rectangle([8, 8, min(debug.width - 8, 980), 46], fill=(255, 255, 255, 220))
    draw.text((14, 16), label, fill=(255, 0, 0, 255))

    safe_text = row["text"].replace("/", "_").replace('"', "").replace(" ", "_")[:40]
    out_name = f"{int(row['index']):04d}_{predicted}_{safe_text}.png"
    out_path = OUT_DEBUG_DIR / out_name

    debug.convert("RGB").save(out_path)

    return f"visual_readability_experiment_debug/{out_name}"


def build_html(rows):
    cards = []

    color_map = {
        "high": "#ffe0e0",
        "medium": "#fff4cc",
        "low": "#e8f1ff",
        "ignored": "#eeeeee",
    }

    correct = 0
    for r in rows:
        if r["expected"] == r["new_level"]:
            correct += 1

        bg = color_map.get(r["expected"], "#ffffff")

        cards.append(f"""
        <div class="card">
          <div class="meta" style="background:{bg}">
            <h2>#{r['index']} — {html.escape(r['text'])}</h2>
            <div><b>Expected:</b> {html.escape(r['expected'].upper())}</div>
            <div><b>Current level:</b> {html.escape(str(r['current_level']).upper())}</div>
            <div><b>New experimental level:</b> {html.escape(str(r['new_level']).upper())}</div>
            <div><b>New reason:</b> {html.escape(r['reason'])}</div>
            <hr/>
            <div><b>Subtype:</b> {html.escape(r['subtype'])} &nbsp; <b>Orientation:</b> {html.escape(r['orientation'])}</div>
            <div>
              <b>New scores:</b>
              cross={r['core_crossing_score']},
              cover={r['symbol_cover_score']},
              mix={r['text_mix_score']},
              nearby={r['nearby_geometry_score']},
              damage={r['readability_damage_score']}
            </div>
            <div>
              <b>Old scores:</b>
              OI final={html.escape(str(r['oi_final']))},
              RD final={html.escape(str(r['rd_final']))},
              OI cross={html.escape(str(r['oi_cross']))},
              RD cross={html.escape(str(r['rd_cross']))}
            </div>
          </div>

          <div class="grid4">
            <div>
              <div class="label">Original crop</div>
              <img src="{html.escape(str(r['crop_file']))}" />
            </div>
            <div>
              <div class="label">Old OI</div>
              <img src="{html.escape(str(r['old_oi_debug']))}" />
            </div>
            <div>
              <div class="label">Old RD</div>
              <img src="{html.escape(str(r['old_rd_debug']))}" />
            </div>
            <div>
              <div class="label">New visual experiment</div>
              <img src="{html.escape(str(r['new_debug_image']))}" />
            </div>
          </div>
        </div>
        """)

    html_text = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>Visual Readability Experiment</title>
<style>
body {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  margin: 24px;
  background: #f7f7f7;
}}
.summary, .card {{
  background: white;
  border: 1px solid #ddd;
  border-radius: 12px;
  padding: 14px;
  margin-bottom: 24px;
}}
.meta {{
  padding: 12px;
  border-radius: 8px;
  margin-bottom: 14px;
  line-height: 1.55;
}}
.grid4 {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 12px;
}}
.label {{
  font-weight: 700;
  font-size: 13px;
  margin-bottom: 6px;
}}
img {{
  width: 100%;
  border: 1px solid #aaa;
  background: white;
}}
</style>
</head>
<body>
<h1>Visual Readability Experiment</h1>
<div class="summary">
  <b>Total examples:</b> {len(rows)}<br/>
  <b>Exact expected/new match:</b> {correct} / {len(rows)}<br/>
  <br/>
  Blue box = text core zone. Red box = text bbox. Orange box = nearby expanded zone.
</div>
{''.join(cards)}
</body>
</html>
"""

    OUT_HTML.write_text(html_text, encoding="utf-8")


def main():
    rows, gt = load_rows()

    out_rows = []
    for row in rows:
        result = score_one(row)
        idx = int(row["index"])
        result["expected"] = gt[idx]["expected"]
        result["expected_reason"] = gt[idx]["reason"]
        out_rows.append(result)

    OUT_JSON.write_text(json.dumps(out_rows, indent=2), encoding="utf-8")

    fieldnames = list(out_rows[0].keys())
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    build_html(out_rows)

    print(f"Experiment examples scored: {len(out_rows)}")
    print(f"JSON: {OUT_JSON}")
    print(f"CSV: {OUT_CSV}")
    print(f"HTML: {OUT_HTML}")

    print("\nExpected vs New:")
    for r in out_rows:
        flag = "OK" if r["expected"] == r["new_level"] else "MISS"
        print(
            f"{flag} #{r['index']} | expected={r['expected']:<7} "
            f"new={r['new_level']:<7} current={str(r['current_level']):<7} "
            f"cross={r['core_crossing_score']:<6} "
            f"cover={r['symbol_cover_score']:<6} "
            f"mix={r['text_mix_score']:<6} "
            f"damage={r['readability_damage_score']:<6} "
            f"text={r['text']}"
        )


if __name__ == "__main__":
    main()
