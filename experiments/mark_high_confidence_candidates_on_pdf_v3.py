import csv
import json
from pathlib import Path

import fitz
from PIL import Image, ImageDraw


PDF_PATH = Path("input/sample.pdf")
ROOT = Path("output/text_crops")
MANIFEST_PATH = ROOT / "text_crops_manifest.json"
CANDIDATES_CSV = ROOT / "high_confidence_overlap_candidates.csv"

OUT_PDF = Path("output/high_confidence_overlap_marked_v3.pdf")
OUT_PNG = Path("output/high_confidence_overlap_marked_v3.png")
OUT_CROPS_DIR = Path("output/high_confidence_marked_crops_v3")


def load_manifest():
    items = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {str(item["index"]): item for item in items}


def load_selected_candidates():
    with CANDIDATES_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r.get("selected_high_confidence") == "True"]


def add_pdf_annotations(pdf_path, selected_rows, manifest, out_pdf):
    doc = fitz.open(pdf_path)

    for r in selected_rows:
        idx = str(r["index"])
        item = manifest.get(idx)

        if not item:
            print(f"WARNING: manifest missing for #{idx}")
            continue

        page = doc[int(item["page"]) - 1]
        x0, y0, x1, y1 = item["bbox"]

        pad = 18
        rect = fitz.Rect(x0 - pad, y0 - pad, x1 + pad, y1 + pad) & page.rect

        # Real PDF annotation: visible in PDF viewers and rendered PNG.
        annot = page.add_rect_annot(rect)
        annot.set_colors(stroke=(1, 0, 0), fill=(1, 1, 0))
        annot.set_border(width=4)
        annot.set_opacity(0.45)
        annot.set_info(
            title="DrawerAI",
            content=f"High confidence text overlap candidate HC-{idx}: {r.get('text')}"
        )
        annot.update()

        # Separate label annotation.
        label_rect = fitz.Rect(
            rect.x0,
            max(0, rect.y0 - 28),
            rect.x0 + 95,
            max(20, rect.y0 - 6),
        ) & page.rect

        label = page.add_freetext_annot(
            label_rect,
            f"HC-{idx}",
            fontsize=10,
            fontname="helv",
            text_color=(1, 0, 0),
            fill_color=(1, 1, 0),
            border_color=(1, 0, 0),
            align=fitz.TEXT_ALIGN_CENTER,
        )
        label.set_opacity(0.95)
        label.update()

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_pdf, garbage=4, deflate=True)
    doc.close()


def render_full_page_png(pdf_path, out_png, dpi=220):
    doc = fitz.open(pdf_path)
    page = doc[0]
    pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False, annots=True)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    img.save(out_png)
    doc.close()


def render_annotation_verification_crops(pdf_path, selected_rows, manifest):
    OUT_CROPS_DIR.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)

    for r in selected_rows:
        idx = str(r["index"])
        item = manifest.get(idx)
        if not item:
            continue

        page = doc[int(item["page"]) - 1]
        x0, y0, x1, y1 = item["bbox"]

        crop_pad = 100
        crop_rect = fitz.Rect(x0 - crop_pad, y0 - crop_pad, x1 + crop_pad, y1 + crop_pad) & page.rect

        # Important: this renders the PDF annotations.
        # We are NOT drawing extra red boxes here.
        zoom = 5
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=crop_rect, alpha=False, annots=True)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        safe_text = (r.get("text") or "").replace("/", "_").replace(" ", "_").replace('"', "")
        img.save(OUT_CROPS_DIR / f"HC_{idx}_{safe_text[:40]}.png")

    doc.close()


def verify_annotations(pdf_path):
    doc = fitz.open(pdf_path)
    total_annots = 0

    for page in doc:
        annot = page.first_annot
        while annot:
            total_annots += 1
            annot = annot.next

    text = "\n".join(page.get_text() for page in doc)
    hc_text_count = text.count("HC-")

    doc.close()

    print(f"PDF annotation count: {total_annots}")
    print(f"HC label text count from PDF text extraction: {hc_text_count}")


def main():
    manifest = load_manifest()
    selected = load_selected_candidates()

    print(f"Selected high-confidence candidates: {len(selected)}")

    add_pdf_annotations(PDF_PATH, selected, manifest, OUT_PDF)
    verify_annotations(OUT_PDF)

    render_full_page_png(OUT_PDF, OUT_PNG, dpi=220)
    render_annotation_verification_crops(OUT_PDF, selected, manifest)

    print(f"Marked PDF: {OUT_PDF}")
    print(f"Marked PNG: {OUT_PNG}")
    print(f"Annotation verification crops: {OUT_CROPS_DIR}")


if __name__ == "__main__":
    main()
