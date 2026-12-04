import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path("output/text_crops")
MANIFEST_PATH = ROOT / "text_crops_manifest.json"
GROUND_TRUTH_PATH = ROOT / "ground_truth_examples.json"

OUT_CSV = ROOT / "bbox_aware_scoring.csv"
OUT_JSON = ROOT / "bbox_aware_scoring.json"
OUT_DEBUG_DIR = ROOT / "bbox_aware_debug"
OUT_HTML = ROOT / "bbox_aware_scoring_review.html"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def crop_text_rect_pixels(item, img_width, img_height):
    """
    Convert original PDF bbox into local crop image pixel coordinates.

    The manifest contains:
    - bbox: exact text bbox in PDF points
    - crop_bbox: crop rectangle in PDF points
    """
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


def compute_bbox_aware_features(item):
    crop_path = ROOT / item["crop_file"]
    img = Image.open(crop_path).convert("RGB")
    arr = np.asarray(img).astype(np.int16)

    h, w = arr.shape[:2]
    tx0, ty0, tx1, ty1 = crop_text_rect_pixels(item, w, h)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Remove our red rectangle from analysis.
    red_box_mask = (r > 160) & (g < 90) & (b < 90)

    dark_mask = (r < 90) & (g < 90) & (b < 90) & (~red_box_mask)

    color_spread = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])
    colored_mask = (color_spread > 50) & (~dark_mask) & (~red_box_mask)

    # Exact text region.
    text_dark = dark_mask[ty0:ty1, tx0:tx1]
    text_colored = colored_mask[ty0:ty1, tx0:tx1]

    # Slightly expanded region around text to catch touching geometry.
    pad_x = max(3, int((tx1 - tx0) * 0.12))
    pad_y = max(3, int((ty1 - ty0) * 0.25))

    ex0 = max(0, tx0 - pad_x)
    ey0 = max(0, ty0 - pad_y)
    ex1 = min(w, tx1 + pad_x)
    ey1 = min(h, ty1 + pad_y)

    expanded_dark = dark_mask[ey0:ey1, ex0:ex1]
    expanded_colored = colored_mask[ey0:ey1, ex0:ex1]

    text_area = max(1, text_dark.size)
    expanded_area = max(1, expanded_dark.size)

    text_dark_density = float(text_dark.mean()) if text_dark.size else 0.0
    text_colored_density = float(text_colored.mean()) if text_colored.size else 0.0

    expanded_dark_density = float(expanded_dark.mean()) if expanded_dark.size else 0.0
    expanded_colored_density = float(expanded_colored.mean()) if expanded_colored.size else 0.0

    # Danger band depends on orientation.
    text_w = max(1, tx1 - tx0)
    text_h = max(1, ty1 - ty0)

    is_vertical = text_h > text_w * 1.4

    if is_vertical:
        # For vertical text, the central vertical band is most important.
        bx0 = tx0 + int(text_w * 0.25)
        bx1 = tx0 + int(text_w * 0.75)
        by0 = ty0
        by1 = ty1
    else:
        # For horizontal text, the central horizontal band is most important.
        bx0 = tx0
        bx1 = tx1
        by0 = ty0 + int(text_h * 0.25)
        by1 = ty0 + int(text_h * 0.75)

    danger_dark = dark_mask[by0:by1, bx0:bx1]
    danger_colored = colored_mask[by0:by1, bx0:bx1]

    danger_dark_density = float(danger_dark.mean()) if danger_dark.size else 0.0
    danger_colored_density = float(danger_colored.mean()) if danger_colored.size else 0.0

    # Detect long strokes crossing the text area.
    # This is better than total dark pixels because normal letters are broken,
    # while obstruction lines often create dense rows/columns.
    if text_dark.size:
        row_density = text_dark.mean(axis=1)
        col_density = text_dark.mean(axis=0)
        max_row_density = float(row_density.max()) if row_density.size else 0.0
        max_col_density = float(col_density.max()) if col_density.size else 0.0
        strong_rows = int((row_density > 0.35).sum())
        strong_cols = int((col_density > 0.35).sum())
    else:
        max_row_density = 0.0
        max_col_density = 0.0
        strong_rows = 0
        strong_cols = 0

    # First bbox-aware diagnostic score.
    # Still rule-based, but now uses exact text zone.
    score = (
        danger_colored_density * 260
        + text_colored_density * 220
        + expanded_colored_density * 140
        + max_row_density * 28
        + max_col_density * 28
        + min(strong_rows, 6) * 3
        + min(strong_cols, 6) * 3
    )

    # Dark density alone is dangerous because text itself is dark.
    # So we only add small contribution for dark signals.
    score += danger_dark_density * 35

    score = round(min(score, 100), 2)

    return {
        "image_size": [w, h],
        "local_text_rect": [tx0, ty0, tx1, ty1],
        "expanded_rect": [ex0, ey0, ex1, ey1],
        "danger_band_rect": [bx0, by0, bx1, by1],
        "orientation": "vertical" if is_vertical else "horizontal",
        "text_dark_density": round(text_dark_density, 5),
        "text_colored_density": round(text_colored_density, 5),
        "expanded_dark_density": round(expanded_dark_density, 5),
        "expanded_colored_density": round(expanded_colored_density, 5),
        "danger_dark_density": round(danger_dark_density, 5),
        "danger_colored_density": round(danger_colored_density, 5),
        "max_row_density": round(max_row_density, 5),
        "max_col_density": round(max_col_density, 5),
        "strong_rows": strong_rows,
        "strong_cols": strong_cols,
        "score": score,
    }


def save_debug_image(item, features, expected):
    crop_path = ROOT / item["crop_file"]
    img = Image.open(crop_path).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")

    tx0, ty0, tx1, ty1 = features["local_text_rect"]
    ex0, ey0, ex1, ey1 = features["expanded_rect"]
    bx0, by0, bx1, by1 = features["danger_band_rect"]

    # Expanded area - orange
    draw.rectangle([ex0, ey0, ex1, ey1], outline=(255, 165, 0, 255), width=3)

    # Exact text box - red
    draw.rectangle([tx0, ty0, tx1, ty1], outline=(255, 0, 0, 255), width=4)

    # Danger band - blue transparent
    draw.rectangle([bx0, by0, bx1, by1], fill=(0, 0, 255, 45), outline=(0, 0, 255, 255), width=3)

    OUT_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    out_name = f"{item['index']:04d}_{expected}_{features['score']}.png"
    out_path = OUT_DEBUG_DIR / out_name
    img.save(out_path)

    return f"bbox_aware_debug/{out_name}"


def build_html(rows):
    cards = []

    for r in rows:
        bg = "#ffe0e0" if r["expected"] == "overlapped" else "#e7ffe7"

        cards.append(f"""
        <div class="card">
          <div class="meta" style="background:{bg}">
            <b>#{r['index']}</b>
            Expected: <b>{r['expected']}</b><br/>
            Score: <b>{r['score']}</b><br/>
            Orientation: <b>{r['orientation']}</b><br/>
            Text: <code>{r['text']}</code><br/>
            text_colored={r['text_colored_density']},
            danger_colored={r['danger_colored_density']},
            max_row={r['max_row_density']},
            max_col={r['max_col_density']}
          </div>
          <img src="{r['debug_image']}" />
        </div>
        """)

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>BBox Aware Scoring Review</title>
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
  line-height: 1.45;
}}
img {{
  max-width: 760px;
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
<h1>BBox Aware Scoring Review</h1>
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
    selected = sorted(negative | positive)

    rows = []

    for index in selected:
        item = by_index.get(index)
        if not item:
            print(f"Missing manifest item for #{index}")
            continue

        expected = "overlapped" if index in positive else "clean"
        features = compute_bbox_aware_features(item)
        debug_image = save_debug_image(item, features, expected)

        rows.append({
            "index": index,
            "text": item["text"],
            "expected": expected,
            "crop_file": item["crop_file"],
            "debug_image": debug_image,
            **features,
        })

    rows_sorted = sorted(rows, key=lambda r: r["score"], reverse=True)

    OUT_JSON.write_text(json.dumps(rows_sorted, indent=2), encoding="utf-8")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "index", "text", "expected", "score", "orientation",
            "text_dark_density", "text_colored_density",
            "expanded_dark_density", "expanded_colored_density",
            "danger_dark_density", "danger_colored_density",
            "max_row_density", "max_col_density",
            "strong_rows", "strong_cols",
            "crop_file", "debug_image",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{k: r.get(k) for k in fieldnames} for r in rows_sorted])

    build_html(rows_sorted)

    print(f"Examples scored: {len(rows_sorted)}")
    print(f"CSV: {OUT_CSV}")
    print(f"JSON: {OUT_JSON}")
    print(f"HTML: {OUT_HTML}")

    print("\nTop 25 by bbox-aware score:")
    for r in rows_sorted[:25]:
        print(
            f"#{r['index']:>3} | {r['expected']:<10} | "
            f"score={r['score']:>6} | "
            f"orient={r['orientation']:<10} | "
            f"text_col={r['text_colored_density']:<8} | "
            f"danger_col={r['danger_colored_density']:<8} | "
            f"max_row={r['max_row_density']:<8} | "
            f"max_col={r['max_col_density']:<8} | "
            f"text={r['text']}"
        )

    print("\nBottom 15 by bbox-aware score:")
    for r in rows_sorted[-15:]:
        print(
            f"#{r['index']:>3} | {r['expected']:<10} | "
            f"score={r['score']:>6} | "
            f"orient={r['orientation']:<10} | "
            f"text_col={r['text_colored_density']:<8} | "
            f"danger_col={r['danger_colored_density']:<8} | "
            f"max_row={r['max_row_density']:<8} | "
            f"max_col={r['max_col_density']:<8} | "
            f"text={r['text']}"
        )


if __name__ == "__main__":
    main()
