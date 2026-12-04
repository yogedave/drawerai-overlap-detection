import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path("output/text_crops")
MANIFEST_PATH = ROOT / "text_crops_manifest.json"
GROUND_TRUTH_PATH = ROOT / "ground_truth_examples.json"

OUT_CSV = ROOT / "readability_risk_scores.csv"
OUT_JSON = ROOT / "readability_risk_scores.json"
OUT_DEBUG_DIR = ROOT / "readability_risk_debug"
OUT_HTML = ROOT / "readability_risk_review.html"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def clamp(v, lo=0.0, hi=100.0):
    return max(lo, min(hi, float(v)))


def crop_text_rect_pixels(item, img_width, img_height):
    text_bbox = item["bbox"]
    crop_bbox = item["crop_bbox"]

    crop_w_pt = crop_bbox[2] - crop_bbox[0]
    crop_h_pt = crop_bbox[3] - crop_bbox[1]

    sx = img_width / crop_w_pt
    sy = img_height / crop_h_pt

    x0 = int(round((text_bbox[0] - crop_bbox[0]) * sx))
    y0 = int(round((text_bbox[1] - crop_bbox[1]) * sy))
    x1 = int(round((text_bbox[2] - crop_bbox[0]) * sx))
    y1 = int(round((text_bbox[3] - crop_bbox[1]) * sy))

    x0 = max(0, min(img_width - 1, x0))
    y0 = max(0, min(img_height - 1, y0))
    x1 = max(0, min(img_width, x1))
    y1 = max(0, min(img_height, y1))

    return x0, y0, x1, y1


def connected_components(mask):
    """
    Small simple connected-component finder.
    Returns component sizes and bboxes.
    """
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []

    for y in range(h):
        xs = np.where(mask[y] & (~seen[y]))[0]
        for x_start in xs:
            if seen[y, x_start] or not mask[y, x_start]:
                continue

            stack = [(x_start, y)]
            seen[y, x_start] = True
            pixels = []

            while stack:
                x, yy = stack.pop()
                pixels.append((x, yy))

                for nx in (x - 1, x, x + 1):
                    for ny in (yy - 1, yy, yy + 1):
                        if nx < 0 or ny < 0 or nx >= w or ny >= h:
                            continue
                        if seen[ny, nx] or not mask[ny, nx]:
                            continue
                        seen[ny, nx] = True
                        stack.append((nx, ny))

            if pixels:
                px = [p[0] for p in pixels]
                py = [p[1] for p in pixels]
                comps.append({
                    "size": len(pixels),
                    "bbox": [min(px), min(py), max(px) + 1, max(py) + 1],
                    "width": max(px) - min(px) + 1,
                    "height": max(py) - min(py) + 1,
                })

    return comps


def longest_run_1d(values):
    best = 0
    cur = 0
    for v in values:
        if v:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def compute_scores(item):
    crop_path = ROOT / item["crop_file"]
    img = Image.open(crop_path).convert("RGB")
    arr = np.asarray(img).astype(np.int16)

    h, w = arr.shape[:2]
    tx0, ty0, tx1, ty1 = crop_text_rect_pixels(item, w, h)

    text_w = max(1, tx1 - tx0)
    text_h = max(1, ty1 - ty0)
    is_vertical = text_h > text_w * 1.4

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Exclude our own red debug bbox from masks.
    red_debug_mask = (r > 160) & (g < 90) & (b < 90)

    # Dark geometry/text/symbol pixels.
    dark_mask = (r < 90) & (g < 90) & (b < 90) & (~red_debug_mask)

    # Colored non-white pixels: clouds, colored conduits, colored symbols, colored markup.
    color_spread = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])
    not_white = ~((r > 235) & (g > 235) & (b > 235))
    colored_mask = (color_spread > 45) & not_white & (~red_debug_mask)

    # Strong visible content mask.
    content_mask = (dark_mask | colored_mask) & (~red_debug_mask)

    # Regions
    pad_x = max(4, int(text_w * 0.18))
    pad_y = max(4, int(text_h * 0.35))

    ex0 = max(0, tx0 - pad_x)
    ey0 = max(0, ty0 - pad_y)
    ex1 = min(w, tx1 + pad_x)
    ey1 = min(h, ty1 + pad_y)

    text_content = content_mask[ty0:ty1, tx0:tx1]
    text_dark = dark_mask[ty0:ty1, tx0:tx1]
    text_colored = colored_mask[ty0:ty1, tx0:tx1]

    expanded_content = content_mask[ey0:ey1, ex0:ex1]
    expanded_colored = colored_mask[ey0:ey1, ex0:ex1]

    # Danger band: logical character-body middle zone.
    if is_vertical:
        bx0 = tx0 + int(text_w * 0.20)
        bx1 = tx0 + int(text_w * 0.80)
        by0 = ty0
        by1 = ty1
    else:
        bx0 = tx0
        bx1 = tx1
        by0 = ty0 + int(text_h * 0.20)
        by1 = ty0 + int(text_h * 0.80)

    danger_content = content_mask[by0:by1, bx0:bx1]
    danger_colored = colored_mask[by0:by1, bx0:bx1]
    danger_dark = dark_mask[by0:by1, bx0:bx1]

    # -----------------------------
    # 1. crossing_stroke_score
    # -----------------------------
    # We look for continuous strokes crossing a large portion of text bbox.
    if text_content.size:
        row_density = text_content.mean(axis=1)
        col_density = text_content.mean(axis=0)

        row_hit = row_density > 0.42
        col_hit = col_density > 0.42

        longest_row_band = longest_run_1d(row_hit)
        longest_col_band = longest_run_1d(col_hit)

        max_row_density = float(row_density.max()) if row_density.size else 0.0
        max_col_density = float(col_density.max()) if col_density.size else 0.0
    else:
        longest_row_band = 0
        longest_col_band = 0
        max_row_density = 0.0
        max_col_density = 0.0

    if is_vertical:
        crossing_strength = max_col_density * 60 + longest_col_band * 6
    else:
        crossing_strength = max_row_density * 60 + longest_row_band * 6

    crossing_stroke_score = clamp(crossing_strength)

    # -----------------------------
    # 2. colored_overlap_score
    # -----------------------------
    text_colored_density = float(text_colored.mean()) if text_colored.size else 0.0
    danger_colored_density = float(danger_colored.mean()) if danger_colored.size else 0.0
    expanded_colored_density = float(expanded_colored.mean()) if expanded_colored.size else 0.0

    colored_overlap_score = clamp(
        danger_colored_density * 180
        + text_colored_density * 130
        + expanded_colored_density * 70
    )

    # -----------------------------
    # 3. occlusion_blob_score
    # -----------------------------
    # Symbol/blob coverage tends to create connected components larger/thicker than normal letter pieces.
    # We analyze content inside the expanded text area, but score only components touching the exact text rect.
    exp_mask = content_mask[ey0:ey1, ex0:ex1]
    comps = connected_components(exp_mask)

    max_touching_component_area_ratio = 0.0
    max_touching_component_thickness_ratio = 0.0

    local_tx0 = tx0 - ex0
    local_ty0 = ty0 - ey0
    local_tx1 = tx1 - ex0
    local_ty1 = ty1 - ey0

    text_area = max(1, text_w * text_h)

    for comp in comps:
        cx0, cy0, cx1, cy1 = comp["bbox"]

        touches_text = not (
            cx1 < local_tx0 or cx0 > local_tx1 or
            cy1 < local_ty0 or cy0 > local_ty1
        )

        if not touches_text:
            continue

        area_ratio = comp["size"] / text_area

        if is_vertical:
            thickness_ratio = comp["width"] / max(1, text_w)
        else:
            thickness_ratio = comp["height"] / max(1, text_h)

        max_touching_component_area_ratio = max(max_touching_component_area_ratio, area_ratio)
        max_touching_component_thickness_ratio = max(max_touching_component_thickness_ratio, thickness_ratio)

    occlusion_blob_score = clamp(
        max_touching_component_area_ratio * 90
        + max_touching_component_thickness_ratio * 45
    )

    # -----------------------------
    # 4. crowding_score
    # -----------------------------
    # Crowding means too much visual content around a small text bbox.
    expanded_content_density = float(expanded_content.mean()) if expanded_content.size else 0.0
    text_content_density = float(text_content.mean()) if text_content.size else 0.0
    danger_content_density = float(danger_content.mean()) if danger_content.size else 0.0

    # For vertical labels, crowding is especially relevant.
    crowding_multiplier = 1.25 if is_vertical else 0.85

    crowding_score = clamp(
        (
            expanded_content_density * 130
            + danger_content_density * 80
            + max(0.0, expanded_content_density - text_content_density * 0.45) * 100
        ) * crowding_multiplier
    )

    # Final risk: max of independent signals, with a small combined-risk lift.
    base_max = max(
        crossing_stroke_score,
        occlusion_blob_score,
        colored_overlap_score,
        crowding_score,
    )

    combined_lift = 0.10 * sorted([
        crossing_stroke_score,
        occlusion_blob_score,
        colored_overlap_score,
        crowding_score,
    ], reverse=True)[1]

    final_score = clamp(base_max + combined_lift)

    return {
        "image_size": [w, h],
        "local_text_rect": [tx0, ty0, tx1, ty1],
        "expanded_rect": [ex0, ey0, ex1, ey1],
        "danger_band_rect": [bx0, by0, bx1, by1],
        "orientation": "vertical" if is_vertical else "horizontal",

        "crossing_stroke_score": round(crossing_stroke_score, 2),
        "occlusion_blob_score": round(occlusion_blob_score, 2),
        "colored_overlap_score": round(colored_overlap_score, 2),
        "crowding_score": round(crowding_score, 2),
        "final_score": round(final_score, 2),

        "text_colored_density": round(text_colored_density, 5),
        "danger_colored_density": round(danger_colored_density, 5),
        "expanded_colored_density": round(expanded_colored_density, 5),
        "expanded_content_density": round(expanded_content_density, 5),
        "danger_content_density": round(danger_content_density, 5),
        "text_content_density": round(text_content_density, 5),
        "max_row_density": round(max_row_density, 5),
        "max_col_density": round(max_col_density, 5),
        "longest_row_band": longest_row_band,
        "longest_col_band": longest_col_band,
        "max_touching_component_area_ratio": round(max_touching_component_area_ratio, 5),
        "max_touching_component_thickness_ratio": round(max_touching_component_thickness_ratio, 5),
    }


def save_debug_image(item, scores, expected, subtype):
    crop_path = ROOT / item["crop_file"]
    img = Image.open(crop_path).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")

    tx0, ty0, tx1, ty1 = scores["local_text_rect"]
    ex0, ey0, ex1, ey1 = scores["expanded_rect"]
    bx0, by0, bx1, by1 = scores["danger_band_rect"]

    # Expanded zone - orange
    draw.rectangle([ex0, ey0, ex1, ey1], outline=(255, 165, 0, 255), width=3)

    # Exact text zone - red
    draw.rectangle([tx0, ty0, tx1, ty1], outline=(255, 0, 0, 255), width=4)

    # Danger band - blue transparent
    draw.rectangle([bx0, by0, bx1, by1], fill=(0, 0, 255, 45), outline=(0, 0, 255, 255), width=3)

    OUT_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    out_name = f"{item['index']:04d}_{expected}_{subtype}_final_{scores['final_score']}.png"
    out_path = OUT_DEBUG_DIR / out_name
    img.save(out_path)

    return f"readability_risk_debug/{out_name}"


def build_html(rows):
    cards = []

    for r in rows:
        bg = "#ffe0e0" if r["expected"] == "overlapped" else "#e7ffe7"

        cards.append(f"""
        <div class="card">
          <div class="meta" style="background:{bg}">
            <b>#{r['index']}</b>
            Expected: <b>{r['expected']}</b>
            &nbsp; Subtype: <b>{r['subtype']}</b><br/>
            Final: <b>{r['final_score']}</b><br/>
            crossing={r['crossing_stroke_score']},
            occlusion={r['occlusion_blob_score']},
            colored={r['colored_overlap_score']},
            crowding={r['crowding_score']}<br/>
            Orientation: <b>{r['orientation']}</b><br/>
            Text: <code>{r['text']}</code>
          </div>
          <img src="{r['debug_image']}" />
        </div>
        """)

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>Readability Risk Review</title>
<style>
body {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  margin: 24px;
  background: #f7f7f7;
}}
.card {{
  background: white;
  border: 1px solid #ddd;
  border-radius: 12px;
  margin-bottom: 22px;
  padding: 12px;
}}
.meta {{
  padding: 10px;
  border-radius: 8px;
  margin-bottom: 12px;
  line-height: 1.55;
}}
img {{
  max-width: 820px;
  width: 100%;
  border: 1px solid #aaa;
}}
code {{
  background: #f1f1f1;
  padding: 1px 4px;
  border-radius: 4px;
}}
</style>
</head>
<body>
<h1>Readability Risk Review</h1>
<p>Total examples: {len(rows)}</p>
{''.join(cards)}
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")


def main():
    manifest = load_json(MANIFEST_PATH)
    gt = load_json(GROUND_TRUTH_PATH)

    by_index = {item["index"]: item for item in manifest}

    negative = set(gt["negative_clean_crop_indices"])
    positive = set(gt["positive_overlapped_crop_indices"])
    strong_covering = set(gt.get("positive_symbol_or_geometry_covering_text_indices", []))
    weak_covering = set(gt.get("positive_symbol_or_geometry_covering_text_low_confidence_indices", []))

    selected = sorted(negative | positive)

    rows = []

    for index in selected:
        item = by_index.get(index)
        if not item:
            print(f"Missing manifest item for #{index}")
            continue

        expected = "overlapped" if index in positive else "clean"

        if index in strong_covering:
            subtype = "symbol_covering_strong"
        elif index in weak_covering:
            subtype = "symbol_covering_low_conf"
        elif index in positive:
            subtype = "positive_other"
        else:
            subtype = "clean"

        scores = compute_scores(item)
        debug_image = save_debug_image(item, scores, expected, subtype)

        rows.append({
            "index": index,
            "text": item["text"],
            "expected": expected,
            "subtype": subtype,
            "crop_file": item["crop_file"],
            "debug_image": debug_image,
            **scores,
        })

    rows_sorted = sorted(rows, key=lambda r: r["final_score"], reverse=True)

    OUT_JSON.write_text(json.dumps(rows_sorted, indent=2), encoding="utf-8")

    fieldnames = [
        "index", "text", "expected", "subtype", "final_score",
        "crossing_stroke_score", "occlusion_blob_score",
        "colored_overlap_score", "crowding_score",
        "orientation",
        "text_colored_density", "danger_colored_density",
        "expanded_colored_density", "expanded_content_density",
        "danger_content_density", "text_content_density",
        "max_row_density", "max_col_density",
        "longest_row_band", "longest_col_band",
        "max_touching_component_area_ratio",
        "max_touching_component_thickness_ratio",
        "crop_file", "debug_image",
    ]

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{k: r.get(k) for k in fieldnames} for r in rows_sorted])

    build_html(rows_sorted)

    print(f"Examples scored: {len(rows_sorted)}")
    print(f"CSV: {OUT_CSV}")
    print(f"JSON: {OUT_JSON}")
    print(f"HTML: {OUT_HTML}")

    print("\nTop 30 by final_score:")
    for r in rows_sorted[:30]:
        print(
            f"#{r['index']:>3} | {r['expected']:<10} | {r['subtype']:<24} | "
            f"final={r['final_score']:>6} | "
            f"cross={r['crossing_stroke_score']:>6} | "
            f"occ={r['occlusion_blob_score']:>6} | "
            f"color={r['colored_overlap_score']:>6} | "
            f"crowd={r['crowding_score']:>6} | "
            f"text={r['text']}"
        )

    print("\nBottom 20 by final_score:")
    for r in rows_sorted[-20:]:
        print(
            f"#{r['index']:>3} | {r['expected']:<10} | {r['subtype']:<24} | "
            f"final={r['final_score']:>6} | "
            f"cross={r['crossing_stroke_score']:>6} | "
            f"occ={r['occlusion_blob_score']:>6} | "
            f"color={r['colored_overlap_score']:>6} | "
            f"crowd={r['crowding_score']:>6} | "
            f"text={r['text']}"
        )


if __name__ == "__main__":
    main()
