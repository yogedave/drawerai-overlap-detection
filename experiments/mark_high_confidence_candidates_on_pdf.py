import csv
import json
from pathlib import Path

import fitz
from PIL import Image, ImageDraw


PDF_PATH = Path("input/sample.pdf")
ROOT = Path("output/text_crops")
MANIFEST_PATH = ROOT / "text_crops_manifest.json"
CANDIDATES_CSV = ROOT / "high_confidence_overlap_candidates.csv"

OUT_PDF = Path("output/high_confidence_overlap_marked.pdf")
OUT_PNG = Path("output/high_confidence_overlap_marked.png")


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

        page_no = int(item["page"])
        page = doc[page_no - 1]

        x0, y0, x1, y1 = item["bbox"]
        rect = fitz.Rect(x0, y0, x1, y1)

        # Slight padding so the mark is visible but still localized.
        pad = 5
        mark_rect = fitz.Rect(
            rect.x0 - pad,
            rect.y0 - pad,
            rect.x1 + pad,
            rect.y1 + pad,
        )

        # Red rectangle around the text issue.
        page.draw_rect(
            mark_rect,
            color=(1, 0, 0),
            width=2.0,
            overlay=True,
        )

        # Small label above the bbox.
        label = f"HC-{idx}"
        label_point = fitz.Point(mark_rect.x0, max(0, mark_rect.y0 - 4))

        page.insert_text(
            label_point,
            label,
            fontsize=8,
            color=(1, 0, 0),
            overlay=True,
        )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    doc.save(
        out_pdf,
        garbage=4,
        deflate=True,
        clean=True,
    )
    doc.close()


def render_pdf_first_page_to_png(pdf_path, out_png, dpi=150):
    doc = fitz.open(pdf_path)
    page = doc[0]

    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)

    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    img.save(out_png)

    doc.close()


def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    manifest = load_manifest()
    selected = load_selected_candidates()

    print(f"Selected high-confidence candidates: {len(selected)}")

    print("Candidates to mark:")
    for r in selected:
        idx = str(r["index"])
        item = manifest.get(idx, {})
        print(
            f"#{idx} | text={r.get('text')} | "
            f"subtype={r.get('subtype')} | "
            f"bbox={item.get('bbox')}"
        )

    mark_pdf(PDF_PATH, selected, manifest, OUT_PDF)
    render_pdf_first_page_to_png(OUT_PDF, OUT_PNG, dpi=150)

    print(f"\nMarked PDF written to: {OUT_PDF}")
    print(f"Marked PNG written to: {OUT_PNG}")


if __name__ == "__main__":
    main()
