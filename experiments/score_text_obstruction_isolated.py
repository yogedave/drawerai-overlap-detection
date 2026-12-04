import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path("output/text_crops")
MANIFEST_PATH = ROOT / "text_crops_manifest.json"
GROUND_TRUTH_PATH = ROOT / "ground_truth_examples.json"

OUT_CSV = ROOT / "obstruction_isolated_scores.csv"
OUT_JSON = ROOT / "obstruction_isolated_scores.json"
OUT_DEBUG_DIR = ROOT / "obstruction_isolated_debug"
OUT_HTML = ROOT / "obstruction_isolated_review.html"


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
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []

    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue

            stack = [x + y * 10000]
            seen[y, x] = True
            
            min_x = x
            max_x = x
            min_y = y
            max_y = y
            size = 0

            while stack:
                val = stack.pop()
                cx = val % 10000
                cy = val // 10000
                size += 1

                if cx < min_x: min_x = cx
                if cx > max_x: max_x = cx
                if cy < min_y: min_y = cy
                if cy > max_y: max_y = cy

                for ny in (cy - 1, cy, cy + 1):
                    if ny < 0 or ny >= h:
                        continue
                    for nx in (cx - 1, cx, cx + 1):
                        if nx < 0 or nx >= w:
                            continue
                        if mask[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append(nx + ny * 10000)

            comps.append({
                "size": size,
                "bbox": [min_x, min_y, max_x + 1, max_y + 1],
                "width": max_x - min_x + 1,
                "height": max_y - min_y + 1,
            })

    return comps


def dilate_mask(mask, radius=2):
    if radius <= 0:
        return mask.copy()
    from PIL import ImageFilter
    img = Image.fromarray(mask.astype(np.uint8) * 255)
    dilated_img = img.filter(ImageFilter.MaxFilter(size=2*radius + 1))
    return np.asarray(dilated_img) > 0


def estimate_own_text_mask(content_mask, tx0, ty0, tx1, ty1, is_vertical):
    """
    Heuristic:
    - Own text mostly sits inside exact text bbox.
    - We create a loose text mask by taking content inside the bbox,
      then dilating slightly.
    - Foreign pixels are content pixels outside this expected text mask,
      especially those crossing into the bbox/expanded zone.
    """
    own = np.zeros_like(content_mask, dtype=bool)

    text_region = content_mask[ty0:ty1, tx0:tx1]
    own[ty0:ty1, tx0:tx1] = text_region

    # Dilate slightly to avoid counting anti-aliased text edges as obstruction.
    radius = 2 if not is_vertical else 2
    own = dilate_mask(own, radius=radius)

    return own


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

    # Exclude our red crop-export/debug bbox.
    red_debug_mask = (r > 160) & (g < 90) & (b < 90)

    # Main content masks.
    dark_mask = (r < 90) & (g < 90) & (b < 90) & (~red_debug_mask)

    color_spread = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])
    not_white = ~((r > 235) & (g > 235) & (b > 235))
    colored_mask = (color_spread > 45) & not_white & (~red_debug_mask)

    content_mask = (dark_mask | colored_mask) & (~red_debug_mask)

    # Regions.
    pad_x = max(5, int(text_w * 0.22))
    pad_y = max(5, int(text_h * 0.45))

    ex0 = max(0, tx0 - pad_x)
    ey0 = max(0, ty0 - pad_y)
    ex1 = min(w, tx1 + pad_x)
    ey1 = min(h, ty1 + pad_y)

    # Danger band.
    if is_vertical:
        bx0 = tx0 + int(text_w * 0.15)
        bx1 = tx0 + int(text_w * 0.85)
        by0 = ty0
        by1 = ty1
    else:
        bx0 = tx0
        bx1 = tx1
        by0 = ty0 + int(text_h * 0.15)
        by1 = ty0 + int(text_h * 0.85)

    # Estimate own text and isolate foreign content.
    own_text_mask = estimate_own_text_mask(content_mask, tx0, ty0, tx1, ty1, is_vertical)
    foreign_mask = content_mask & (~own_text_mask)

    # Stronger foreign colored content.
    foreign_colored_mask = colored_mask & (~own_text_mask)
    foreign_dark_mask = dark_mask & (~own_text_mask)

    # Region slices.
    text_foreign = foreign_mask[ty0:ty1, tx0:tx1]
    expanded_foreign = foreign_mask[ey0:ey1, ex0:ex1]
    danger_foreign = foreign_mask[by0:by1, bx0:bx1]

    text_foreign_colored = foreign_colored_mask[ty0:ty1, tx0:tx1]
    expanded_foreign_colored = foreign_colored_mask[ey0:ey1, ex0:ex1]
    danger_foreign_colored = foreign_colored_mask[by0:by1, bx0:bx1]

    text_foreign_density = float(text_foreign.mean()) if text_foreign.size else 0.0
    expanded_foreign_density = float(expanded_foreign.mean()) if expanded_foreign.size else 0.0
    danger_foreign_density = float(danger_foreign.mean()) if danger_foreign.size else 0.0

    text_foreign_colored_density = float(text_foreign_colored.mean()) if text_foreign_colored.size else 0.0
    expanded_foreign_colored_density = float(expanded_foreign_colored.mean()) if expanded_foreign_colored.size else 0.0
    danger_foreign_colored_density = float(danger_foreign_colored.mean()) if danger_foreign_colored.size else 0.0

    # 1. crossing_stroke_score from foreign pixels only.
    if danger_foreign.size:
        row_density = danger_foreign.mean(axis=1)
        col_density = danger_foreign.mean(axis=0)

        max_row_density = float(row_density.max()) if row_density.size else 0.0
        max_col_density = float(col_density.max()) if col_density.size else 0.0

        row_hit = row_density > 0.30
        col_hit = col_density > 0.30

        longest_row_band = longest_run_1d(row_hit)
        longest_col_band = longest_run_1d(col_hit)
    else:
        max_row_density = 0.0
        max_col_density = 0.0
        longest_row_band = 0
        longest_col_band = 0

    if is_vertical:
        crossing_stroke_score = clamp(max_col_density * 95 + longest_col_band * 8)
    else:
        crossing_stroke_score = clamp(max_row_density * 95 + longest_row_band * 8)

    # 2. colored_overlap_score from foreign colored pixels only.
    colored_overlap_score = clamp(
        danger_foreign_colored_density * 320
        + text_foreign_colored_density * 240
        + expanded_foreign_colored_density * 120
    )

    # 3. occlusion_blob_score from connected foreign components touching text.
    exp_foreign = foreign_mask[ey0:ey1, ex0:ex1]
    comps = connected_components(exp_foreign)

    local_tx0 = tx0 - ex0
    local_ty0 = ty0 - ey0
    local_tx1 = tx1 - ex0
    local_ty1 = ty1 - ey0

    text_area = max(1, text_w * text_h)

    max_component_area_ratio = 0.0
    max_component_thickness_ratio = 0.0
    touching_component_count = 0

    for comp in comps:
        cx0, cy0, cx1, cy1 = comp["bbox"]

        touches_text = not (
            cx1 < local_tx0 or cx0 > local_tx1 or
            cy1 < local_ty0 or cy0 > local_ty1
        )

        if not touches_text:
            continue

        touching_component_count += 1

        area_ratio = comp["size"] / text_area

        if is_vertical:
            thickness_ratio = comp["width"] / max(1, text_w)
        else:
            thickness_ratio = comp["height"] / max(1, text_h)

        max_component_area_ratio = max(max_component_area_ratio, area_ratio)
        max_component_thickness_ratio = max(max_component_thickness_ratio, thickness_ratio)

    occlusion_blob_score = clamp(
        max_component_area_ratio * 180
        + max_component_thickness_ratio * 70
        + min(touching_component_count, 5) * 4
    )

    # 4. crowding_score from foreign pixels around text.
    # This should be lower for clean examples once own text is removed.
    crowding_multiplier = 1.3 if is_vertical else 0.9
    crowding_score = clamp(
        (
            expanded_foreign_density * 190
            + danger_foreign_density * 120
            + min(touching_component_count, 6) * 4
        ) * crowding_multiplier
    )

    # Final score.
    scores = [
        crossing_stroke_score,
        occlusion_blob_score,
        colored_overlap_score,
        crowding_score,
    ]

    base_max = max(scores)
    second = sorted(scores, reverse=True)[1]
    final_score = clamp(base_max + second * 0.12)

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

        "text_foreign_density": round(text_foreign_density, 5),
        "expanded_foreign_density": round(expanded_foreign_density, 5),
        "danger_foreign_density": round(danger_foreign_density, 5),
        "text_foreign_colored_density": round(text_foreign_colored_density, 5),
        "expanded_foreign_colored_density": round(expanded_foreign_colored_density, 5),
        "danger_foreign_colored_density": round(danger_foreign_colored_density, 5),

        "max_row_density": round(max_row_density, 5),
        "max_col_density": round(max_col_density, 5),
        "longest_row_band": longest_row_band,
        "longest_col_band": longest_col_band,
        "max_component_area_ratio": round(max_component_area_ratio, 5),
        "max_component_thickness_ratio": round(max_component_thickness_ratio, 5),
        "touching_component_count": touching_component_count,
    }


def save_debug_image(item, scores, expected, subtype):
    crop_path = ROOT / item["crop_file"]
    img = Image.open(crop_path).convert("RGB")
    arr = np.asarray(img).astype(np.int16)

    h, w = arr.shape[:2]
    tx0, ty0, tx1, ty1 = scores["local_text_rect"]
    ex0, ey0, ex1, ey1 = scores["expanded_rect"]
    bx0, by0, bx1, by1 = scores["danger_band_rect"]

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    red_debug_mask = (r > 160) & (g < 90) & (b < 90)
    dark_mask = (r < 90) & (g < 90) & (b < 90) & (~red_debug_mask)
    color_spread = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])
    not_white = ~((r > 235) & (g > 235) & (b > 235))
    colored_mask = (color_spread > 45) & not_white & (~red_debug_mask)
    content_mask = (dark_mask | colored_mask) & (~red_debug_mask)

    text_w = max(1, tx1 - tx0)
    text_h = max(1, ty1 - ty0)
    is_vertical = text_h > text_w * 1.4

    own_text_mask = estimate_own_text_mask(content_mask, tx0, ty0, tx1, ty1, is_vertical)
    foreign_mask = content_mask & (~own_text_mask)

    debug = img.copy()
    overlay = Image.new("RGBA", debug.size, (0, 0, 0, 0))
    overlay_arr = np.asarray(overlay).copy()

    # Foreign pixels highlighted magenta.
    overlay_arr[foreign_mask] = [255, 0, 255, 150]

    overlay = Image.fromarray(overlay_arr, "RGBA")
    debug = Image.alpha_composite(debug.convert("RGBA"), overlay)

    draw = ImageDraw.Draw(debug, "RGBA")

    # Expanded zone - orange
    draw.rectangle([ex0, ey0, ex1, ey1], outline=(255, 165, 0, 255), width=3)

    # Exact text zone - red
    draw.rectangle([tx0, ty0, tx1, ty1], outline=(255, 0, 0, 255), width=4)

    # Danger band - blue transparent
    draw.rectangle([bx0, by0, bx1, by1], fill=(0, 0, 255, 35), outline=(0, 0, 255, 255), width=3)

    OUT_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    out_name = f"{item['index']:04d}_{expected}_{subtype}_final_{scores['final_score']}.png"
    out_path = OUT_DEBUG_DIR / out_name
    debug.convert("RGB").save(out_path)

    return f"obstruction_isolated_debug/{out_name}"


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
            Text: <code>{r['text']}</code><br/>
            foreign_density={r['expanded_foreign_density']},
            foreign_colored={r['expanded_foreign_colored_density']},
            touching_components={r['touching_component_count']}
          </div>
          <img src="{r['debug_image']}" />
        </div>
        """)

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>Obstruction Isolated Review</title>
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
  max-width: 850px;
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
<h1>Obstruction Isolated Review</h1>
<p>Magenta overlay = estimated foreign obstruction pixels after own-text removal.</p>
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
        "text_foreign_density",
        "expanded_foreign_density",
        "danger_foreign_density",
        "text_foreign_colored_density",
        "expanded_foreign_colored_density",
        "danger_foreign_colored_density",
        "max_row_density", "max_col_density",
        "longest_row_band", "longest_col_band",
        "max_component_area_ratio",
        "max_component_thickness_ratio",
        "touching_component_count",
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
