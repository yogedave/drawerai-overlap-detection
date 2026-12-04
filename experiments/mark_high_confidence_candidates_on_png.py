import csv
import json
from pathlib import Path

import fitz
from PIL import Image, ImageDraw, ImageFont


PDF_PATH = Path("input/sample.pdf")
ROOT = Path("output/text_crops")
MANIFEST_PATH = ROOT / "text_crops_manifest.json"
CANDIDATES_CSV = ROOT / "high_confidence_overlap_candidates.csv"

OUT_PNG = Path("output/high_confidence_overlap_marked_VISIBLE_150dpi.png")
OUT_CROPS_DIR = Path("output/high_confidence_marked_visible_crops_150dpi")


def load_manifest():
    items = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {str(item["index"]): item for item in items}


def load_selected_candidates():
    with CANDIDATES_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r.get("selected_high_confidence") == "True"]


def render_page(pdf_path, dpi):
    doc = fitz.open(pdf_path)
    page = doc[0]
    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    return img, zoom


def draw_marks_on_png(img, selected, manifest, zoom):
    draw = ImageDraw.Draw(img, "RGBA")

    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 36)
    except Exception:
        font = ImageFont.load_default()

    for r in selected:
        idx = str(r["index"])
        item = manifest.get(idx)
        if not item:
            continue

        x0, y0, x1, y1 = item["bbox"]

        rx0 = int((x0 - 14) * zoom)
        ry0 = int((y0 - 14) * zoom)
        rx1 = int((x1 + 14) * zoom)
        ry1 = int((y1 + 14) * zoom)

        # Very visible yellow fill + red outline.
        draw.rectangle([rx0, ry0, rx1, ry1], fill=(255, 255, 0, 90), outline=(255, 0, 0, 255), width=8)

        label = f"HC-{idx}"
        label_x = rx0
        label_y = max(0, ry0 - 46)

        text_bbox = draw.textbbox((label_x, label_y), label, font=font)
        draw.rectangle(
            [text_bbox[0] - 6, text_bbox[1] - 4, text_bbox[2] + 6, text_bbox[3] + 4],
            fill=(255, 255, 0, 220),
            outline=(255, 0, 0, 255),
            width=3,
        )
        draw.text((label_x, label_y), label, fill=(255, 0, 0, 255), font=font)

    return img


def make_zoomed_crops(marked_img, selected, manifest, zoom):
    OUT_CROPS_DIR.mkdir(parents=True, exist_ok=True)

    for r in selected:
        idx = str(r["index"])
        item = manifest.get(idx)
        if not item:
            continue

        x0, y0, x1, y1 = item["bbox"]

        pad_pt = 120
        cx0 = int(max(0, (x0 - pad_pt) * zoom))
        cy0 = int(max(0, (y0 - pad_pt) * zoom))
        cx1 = int(min(marked_img.width, (x1 + pad_pt) * zoom))
        cy1 = int(min(marked_img.height, (y1 + pad_pt) * zoom))

        crop = marked_img.crop((cx0, cy0, cx1, cy1))

        safe_text = (r.get("text") or "").replace("/", "_").replace(" ", "_").replace('"', "")
        crop.save(OUT_CROPS_DIR / f"HC_{idx}_{safe_text[:40]}.png")


def main():
    manifest = load_manifest()
    selected = load_selected_candidates()

    print(f"Selected high-confidence candidates: {len(selected)}")

    # 150 DPI keeps the image manageable for PDF export while marks remain visible.
    img, zoom = render_page(PDF_PATH, dpi=150)
    marked = draw_marks_on_png(img, selected, manifest, zoom)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    marked.save(OUT_PNG)

    make_zoomed_crops(marked, selected, manifest, zoom)

    print(f"Marked PNG written to: {OUT_PNG}")
    print(f"Marked verification crops: {OUT_CROPS_DIR}")


if __name__ == "__main__":
    main()
