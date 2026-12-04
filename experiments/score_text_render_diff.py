import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("output/text_crops")
MANIFEST_PATH = ROOT / "text_crops_manifest.json"
GROUND_TRUTH_PATH = ROOT / "ground_truth_examples.json"

OUT_CSV = ROOT / "render_diff_scores.csv"
OUT_JSON = ROOT / "render_diff_scores.json"
OUT_DEBUG_DIR = ROOT / "render_diff_debug"
OUT_HTML = ROOT / "render_diff_review.html"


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


def dilate_mask(mask, radius=1):
    if radius <= 0:
        return mask.copy()
    from PIL import ImageFilter
    img = Image.fromarray(mask.astype(np.uint8) * 255)
    dilated_img = img.filter(ImageFilter.MaxFilter(size=2*radius + 1))
    return np.asarray(dilated_img) > 0


def get_font(size_px):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]

    for path in candidates:
        p = Path(path)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size_px)
            except Exception:
                pass

    return ImageFont.load_default()


def synthetic_text_mask(text, box_w, box_h, is_vertical):
    """
    Create an approximate expected text mask on a blank canvas.

    Important:
    This is approximate, not final typography-perfect rendering.
    Its job is to estimate where own-text pixels should exist, so we can
    identify extra foreign pixels.
    """
    canvas = Image.new("L", (max(1, box_w), max(1, box_h)), 0)
    draw = ImageDraw.Draw(canvas)

    if is_vertical:
        # Many vertical PDF labels are rotated text. Render horizontally first,
        # then rotate to fit the tall/narrow bbox.
        font_size = max(6, min(28, int(box_w * 1.4)))
        font = get_font(font_size)

        temp_w = max(20, box_h * 3)
        temp_h = max(20, box_w * 3)
        temp = Image.new("L", (temp_w, temp_h), 0)
        td = ImageDraw.Draw(temp)

        bbox = td.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        td.text((2, max(0, (temp_h - th) // 2)), text, fill=255, font=font)

        rotated = temp.rotate(90, expand=True)
        rb = rotated.getbbox()
        if rb:
            rotated = rotated.crop(rb)
            rotated.thumbnail((box_w, box_h), Image.Resampling.LANCZOS)
            px = max(0, (box_w - rotated.width) // 2)
            py = max(0, (box_h - rotated.height) // 2)
            canvas.paste(rotated, (px, py))
    else:
        font_size = max(6, int(box_h * 0.95))
        font = get_font(font_size)

        # Decrease font until it fits.
        for fs in range(font_size, 5, -1):
            font = get_font(fs)
            tb = draw.textbbox((0, 0), text, font=font)
            tw = tb[2] - tb[0]
            th = tb[3] - tb[1]
            if tw <= box_w * 1.05 and th <= box_h * 1.4:
                break

        tb = draw.textbbox((0, 0), text, font=font)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]

        x = max(0, (box_w - tw) // 2)
        y = max(0, (box_h - th) // 2)
        draw.text((x, y), text, fill=255, font=font)

    arr = np.asarray(canvas) > 20
    arr = dilate_mask(arr, radius=2)
    return arr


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

    red_debug_mask = (r > 160) & (g < 90) & (b < 90)

    dark_mask = (r < 95) & (g < 95) & (b < 95) & (~red_debug_mask)

    color_spread = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])
    not_white = ~((r > 235) & (g > 235) & (b > 235))
    colored_mask = (color_spread > 45) & not_white & (~red_debug_mask)

    content_mask = (dark_mask | colored_mask) & (~red_debug_mask)

    text_region_content = content_mask[ty0:ty1, tx0:tx1]
    text_region_colored = colored_mask[ty0:ty1, tx0:tx1]

    expected_mask_local = synthetic_text_mask(item["text"], text_w, text_h, is_vertical)

    # Foreign inside text bbox = visible content not explained by expected text mask.
    foreign_local = text_region_content & (~expected_mask_local)
    foreign_colored_local = text_region_colored & (~expected_mask_local)

    # Danger core inside text bbox.
    if is_vertical:
        bx0_l = int(text_w * 0.15)
        bx1_l = int(text_w * 0.85)
        by0_l = 0
        by1_l = text_h
    else:
        bx0_l = 0
        bx1_l = text_w
        by0_l = int(text_h * 0.15)
        by1_l = int(text_h * 0.85)

    danger_foreign = foreign_local[by0_l:by1_l, bx0_l:bx1_l]
    danger_foreign_colored = foreign_colored_local[by0_l:by1_l, bx0_l:bx1_l]

    text_foreign_density = float(foreign_local.mean()) if foreign_local.size else 0.0
    text_foreign_colored_density = float(foreign_colored_local.mean()) if foreign_colored_local.size else 0.0
    danger_foreign_density = float(danger_foreign.mean()) if danger_foreign.size else 0.0
    danger_foreign_colored_density = float(danger_foreign_colored.mean()) if danger_foreign_colored.size else 0.0

    # Crossing score from render-diff foreign pixels.
    if danger_foreign.size:
        row_density = danger_foreign.mean(axis=1)
        col_density = danger_foreign.mean(axis=0)
        max_row_density = float(row_density.max()) if row_density.size else 0.0
        max_col_density = float(col_density.max()) if col_density.size else 0.0
        longest_row_band = longest_run_1d(row_density > 0.24)
        longest_col_band = longest_run_1d(col_density > 0.24)
    else:
        max_row_density = 0.0
        max_col_density = 0.0
        longest_row_band = 0
        longest_col_band = 0

    if is_vertical:
        crossing_score = clamp(max_col_density * 120 + longest_col_band * 9)
    else:
        crossing_score = clamp(max_row_density * 120 + longest_row_band * 9)

    colored_score = clamp(
        danger_foreign_colored_density * 380
        + text_foreign_colored_density * 240
    )

    # Occlusion/blob score inside exact text bbox after expected text subtraction.
    comps = connected_components(foreign_local)
    text_area = max(1, text_w * text_h)

    max_comp_area_ratio = 0.0
    max_comp_thickness_ratio = 0.0
    comp_count = 0

    for comp in comps:
        if comp["size"] < 3:
            continue

        comp_count += 1
        area_ratio = comp["size"] / text_area

        if is_vertical:
            thickness_ratio = comp["width"] / max(1, text_w)
        else:
            thickness_ratio = comp["height"] / max(1, text_h)

        max_comp_area_ratio = max(max_comp_area_ratio, area_ratio)
        max_comp_thickness_ratio = max(max_comp_thickness_ratio, thickness_ratio)

    occlusion_score = clamp(
        max_comp_area_ratio * 260
        + max_comp_thickness_ratio * 90
        + min(comp_count, 5) * 5
    )

    crowding_score = clamp(
        text_foreign_density * (170 if is_vertical else 120)
        + danger_foreign_density * (160 if is_vertical else 130)
        + min(comp_count, 8) * 3
    )

    scores = [crossing_score, colored_score, occlusion_score, crowding_score]
    base = max(scores)
    second = sorted(scores, reverse=True)[1]
    final_score = clamp(base + second * 0.10)

    return {
        "image_size": [w, h],
        "local_text_rect": [tx0, ty0, tx1, ty1],
        "orientation": "vertical" if is_vertical else "horizontal",

        "crossing_stroke_score": round(crossing_score, 2),
        "occlusion_blob_score": round(occlusion_score, 2),
        "colored_overlap_score": round(colored_score, 2),
        "crowding_score": round(crowding_score, 2),
        "final_score": round(final_score, 2),

        "text_foreign_density": round(text_foreign_density, 5),
        "text_foreign_colored_density": round(text_foreign_colored_density, 5),
        "danger_foreign_density": round(danger_foreign_density, 5),
        "danger_foreign_colored_density": round(danger_foreign_colored_density, 5),
        "max_row_density": round(max_row_density, 5),
        "max_col_density": round(max_col_density, 5),
        "longest_row_band": longest_row_band,
        "longest_col_band": longest_col_band,
        "max_comp_area_ratio": round(max_comp_area_ratio, 5),
        "max_comp_thickness_ratio": round(max_comp_thickness_ratio, 5),
        "component_count": comp_count,
        "_foreign_local": foreign_local,
        "_expected_mask_local": expected_mask_local,
    }


def save_debug_image(item, scores, expected, subtype):
    crop_path = ROOT / item["crop_file"]
    img = Image.open(crop_path).convert("RGB")
    debug = img.convert("RGBA")

    tx0, ty0, tx1, ty1 = scores["local_text_rect"]
    foreign_local = scores["_foreign_local"]
    expected_mask_local = scores["_expected_mask_local"]

    overlay = Image.new("RGBA", debug.size, (0, 0, 0, 0))
    overlay_arr = np.asarray(overlay).copy()

    # Expected text mask = green overlay inside text bbox.
    ys, xs = np.where(expected_mask_local)
    overlay_arr[ty0 + ys, tx0 + xs] = [0, 255, 0, 95]

    # Foreign obstruction = magenta overlay inside text bbox.
    ys, xs = np.where(foreign_local)
    overlay_arr[ty0 + ys, tx0 + xs] = [255, 0, 255, 170]

    overlay = Image.fromarray(overlay_arr, "RGBA")
    debug = Image.alpha_composite(debug, overlay)

    draw = ImageDraw.Draw(debug, "RGBA")

    # Exact text zone.
    draw.rectangle([tx0, ty0, tx1, ty1], outline=(255, 0, 0, 255), width=4)

    OUT_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    out_name = f"{item['index']:04d}_{expected}_{subtype}_final_{scores['final_score']}.png"
    out_path = OUT_DEBUG_DIR / out_name
    debug.convert("RGB").save(out_path)

    return f"render_diff_debug/{out_name}"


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
            <span>Green = expected text mask, Magenta = foreign obstruction after render-diff</span>
          </div>
          <img src="{r['debug_image']}" />
        </div>
        """)

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>Render Difference Review</title>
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
<h1>Render Difference Review</h1>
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

        row = {
            "index": index,
            "text": item["text"],
            "expected": expected,
            "subtype": subtype,
            "crop_file": item["crop_file"],
            "debug_image": debug_image,
        }

        for k, v in scores.items():
            if not k.startswith("_"):
                row[k] = v

        rows.append(row)

    rows_sorted = sorted(rows, key=lambda r: r["final_score"], reverse=True)

    OUT_JSON.write_text(json.dumps(rows_sorted, indent=2), encoding="utf-8")

    fieldnames = [
        "index", "text", "expected", "subtype", "orientation",
        "final_score",
        "crossing_stroke_score",
        "occlusion_blob_score",
        "colored_overlap_score",
        "crowding_score",
        "text_foreign_density",
        "text_foreign_colored_density",
        "danger_foreign_density",
        "danger_foreign_colored_density",
        "max_row_density",
        "max_col_density",
        "longest_row_band",
        "longest_col_band",
        "max_comp_area_ratio",
        "max_comp_thickness_ratio",
        "component_count",
        "crop_file",
        "debug_image",
    ]

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{k: r.get(k) for k in fieldnames} for r in rows_sorted])

    build_html(rows_sorted)

    print(f"Rows scored: {len(rows_sorted)}")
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

    clean = [r for r in rows_sorted if r["expected"] == "clean"]
    pos = [r for r in rows_sorted if r["expected"] == "overlapped"]

    print("\nQuick separation check:")
    print(f"Clean >= 70: {sum(r['final_score'] >= 70 for r in clean)} / {len(clean)}")
    print(f"Positive >= 70: {sum(r['final_score'] >= 70 for r in pos)} / {len(pos)}")
    print(f"Clean >= 50: {sum(r['final_score'] >= 50 for r in clean)} / {len(clean)}")
    print(f"Positive >= 50: {sum(r['final_score'] >= 50 for r in pos)} / {len(pos)}")


if __name__ == "__main__":
    main()
