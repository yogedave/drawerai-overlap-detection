import json
import html
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path("output/text_crops")
MANIFEST_PATH = ROOT / "text_crops_manifest.json"
GROUND_TRUTH_PATH = ROOT / "ground_truth_examples.json"

OUT_DIR = ROOT / "feature_debug"
OUT_HTML = ROOT / "feature_debug_review.html"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_masks(crop_path: Path):
    img = Image.open(crop_path).convert("RGB")
    arr = np.asarray(img).astype(np.int16)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    red_box_mask = (r > 160) & (g < 90) & (b < 90)

    dark_mask = (r < 90) & (g < 90) & (b < 90) & (~red_box_mask)

    color_spread = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])
    colored_mask = (color_spread > 50) & (~dark_mask) & (~red_box_mask)

    h, w = dark_mask.shape

    y0 = int(h * 0.30)
    y1 = int(h * 0.70)
    x0 = int(w * 0.10)
    x1 = int(w * 0.90)

    return img, dark_mask, colored_mask, (x0, y0, x1, y1)


def mask_to_image(mask, color):
    h, w = mask.shape
    out = np.full((h, w, 3), 255, dtype=np.uint8)

    if color == "black":
        out[mask] = [0, 0, 0]
    elif color == "yellow":
        out[mask] = [255, 200, 0]
    else:
        out[mask] = [0, 0, 0]

    return Image.fromarray(out, "RGB")


def add_center_band(img: Image.Image, band):
    out = img.copy()
    draw = ImageDraw.Draw(out, "RGBA")
    x0, y0, x1, y1 = band
    draw.rectangle([x0, y0, x1, y1], outline=(0, 0, 255, 255), width=3)
    draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 255, 30))
    return out


def save_feature_images(item, expected):
    index = item["index"]
    crop_path = ROOT / item["crop_file"]

    img, dark_mask, colored_mask, band = make_masks(crop_path)

    base_name = f"{index:04d}"

    original_out = OUT_DIR / f"{base_name}_original.png"
    dark_out = OUT_DIR / f"{base_name}_dark_mask.png"
    color_out = OUT_DIR / f"{base_name}_colored_mask.png"
    band_out = OUT_DIR / f"{base_name}_center_band.png"

    img.save(original_out)
    mask_to_image(dark_mask, "black").save(dark_out)
    mask_to_image(colored_mask, "yellow").save(color_out)
    add_center_band(img, band).save(band_out)

    return {
        "index": index,
        "text": item["text"],
        "expected": expected,
        "bbox": item["bbox"],
        "original": f"feature_debug/{original_out.name}",
        "dark_mask": f"feature_debug/{dark_out.name}",
        "colored_mask": f"feature_debug/{color_out.name}",
        "center_band": f"feature_debug/{band_out.name}",
    }


def build_html(rows):
    cards = []

    for row in rows:
        badge_color = "#ffe0e0" if row["expected"] == "overlapped" else "#e7ffe7"

        cards.append(f"""
        <div class="card">
          <div class="meta" style="background:{badge_color}">
            <b>#{row['index']}</b>
            Expected: <b>{html.escape(row['expected'])}</b><br/>
            Text: <code>{html.escape(row['text'])}</code><br/>
            BBox: <code>{html.escape(str(row['bbox']))}</code>
          </div>

          <div class="imgs">
            <div>
              <div class="label">Original crop</div>
              <img src="{html.escape(row['original'])}" />
            </div>
            <div>
              <div class="label">Dark mask</div>
              <img src="{html.escape(row['dark_mask'])}" />
            </div>
            <div>
              <div class="label">Colored mask</div>
              <img src="{html.escape(row['colored_mask'])}" />
            </div>
            <div>
              <div class="label">Center danger band</div>
              <img src="{html.escape(row['center_band'])}" />
            </div>
          </div>
        </div>
        """)

    html_text = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>Feature Debug Review</title>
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
  box-shadow: 0 1px 4px rgba(0,0,0,0.08);
}}
.meta {{
  padding: 10px;
  border-radius: 8px;
  margin-bottom: 12px;
  line-height: 1.45;
}}
.imgs {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 12px;
}}
img {{
  width: 100%;
  border: 1px solid #bbb;
}}
.label {{
  font-size: 13px;
  font-weight: 600;
  margin-bottom: 4px;
}}
code {{
  background: #f1f1f1;
  padding: 1px 4px;
  border-radius: 4px;
}}
</style>
</head>
<body>
<h1>Feature Debug Review</h1>
<p>Total reviewed examples: {len(rows)}</p>
{''.join(cards)}
</body>
</html>
"""

    OUT_HTML.write_text(html_text, encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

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
        rows.append(save_feature_images(item, expected))

    build_html(rows)

    print(f"Feature debug images written to: {OUT_DIR}")
    print(f"Feature debug HTML written to: {OUT_HTML}")
    print(f"Reviewed examples: {len(rows)}")


if __name__ == "__main__":
    main()
