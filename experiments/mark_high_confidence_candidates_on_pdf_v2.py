import csv
import json
from pathlib import Path

import fitz
from PIL import Image, ImageDraw


PDF_PATH = Path("input/sample.pdf")
ROOT = Path("output/text_crops")
MANIFEST_PATH = ROOT / "text_crops_manifest.json"
CANDIDATES_CSV = ROOT / "high_confidence_overlap_candidates.csv"

OUT_PDF = Path("output/high_confidence_overlap_marked_v2.pdf")
OUT_PNG = Path("output/high_confidence_overlap_marked_v2.png")
OUT_CROPS_DIR = Path("output/high_confidence_marked_crops")


def load_manifest():
    items = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {str(item["index"]): item for item in items}


def load_selected_candidates():
    with CANDIDATES_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r.get("selected_high_confidence") == "True"]


def mark_pdf(pdf_path, selected_rows, manifest, out_pdf):
    doc = fitz.open(pdf_path)

    for r in selected_rows:
        idx = str(r["index"])
        item = manifest.get(idx)

        if not item:
            print(f"WARNING: manifest missing for index #{idx}")
            continue

        page = doc[int(item["page"]) - 1]
        x0, y0, x1, y1 = item["bbox"]

        # Bigger padding for visibility on large electrical sheets.
        pad = 12
        mark_rect = fitz.Rect(x0 - pad, y0 - pad, x1 + pad, y1 + pad)

        # Yellow fill + red border.
        page.draw_rect(
            mark_rect,
            color=(1, 0, 0),
            fill=(1, 1, 0),
            fill_opacity=0.25,
            width=6,
            overlay=True,
        )

        label_rect = fitz.Rect(
            mark_rect.x0,
            max(0, mark_rect.y0 - 22),
            mark_rect.x0 + 90,
            max(0, mark_rect.y0 - 4),
        )

        page.draw_rect(
            label_rect,
            color=(1, 0, 0),
            fill=(1, 1, 0),
            fill_opacity=0.85,
            width=1,
            overlay=True,
        )

        page.insert_textbox(
            label_rect,
            f"HC-{idx}",
            fontsize=10,
            color=(1, 0, 0),
            align=fitz.TEXT_ALIGN_CENTER,
            overlay=True,
        )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_pdf, garbage=4, deflate=True, clean=True)
    doc.close()


def render_full_page_png(pdf_path, out_png, dpi=220):
    doc = fitz.open(pdf_path)
    page = doc[0]
    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    img.save(out_png)
    doc.close()


def render_zoomed_candidate_crops(pdf_path, selected_rows, manifest):
    OUT_CROPS_DIR.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)

    for r in selected_rows:
        idx = str(r["index"])
        item = manifest.get(idx)
        if not item:
            continue

        page = doc[int(item["page"]) - 1]
        x0, y0, x1, y1 = item["bbox"]

        crop_pad = 80
        crop_rect = fitz.Rect(x0 - crop_pad, y0 - crop_pad, x1 + crop_pad, y1 + crop_pad) & page.rect

        zoom = 5
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=crop_rect, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        draw = ImageDraw.Draw(img)

        local = [
            (x0 - crop_rect.x0) * zoom,
            (y0 - crop_rect.y0) * zoom,
            (x1 - crop_rect.x0) * zoom,
            (y1 - crop_rect.y0) * zoom,
        ]

        draw.rectangle(
            [local[0] - 20, local[1] - 20, local[2] + 20, local[3] + 20],
            outline="red",
            width=10,
        )

        draw.text((20, 20), f"HC-{idx} | {r.get('text')}", fill="red")

        img.save(OUT_CROPS_DIR / f"HC_{idx}_{r.get('text','').replace('/', '_').replace(' ', '_')[:40]}.png")

    doc.close()


def main():
    manifest = load_manifest()
    selected = load_selected_candidates()

    print(f"Selected high-confidence candidates: {len(selected)}")

    mark_pdf(PDF_PATH, selected, manifest, OUT_PDF)
    render_full_page_png(OUT_PDF, OUT_PNG, dpi=220)
    render_zoomed_candidate_crops(OUT_PDF, selected, manifest)

    print(f"Marked PDF: {OUT_PDF}")
    print(f"Marked full-page PNG: {OUT_PNG}")
    print(f"Zoomed candidate crops: {OUT_CROPS_DIR}")


if __name__ == "__main__":
    main()
