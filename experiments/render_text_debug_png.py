import argparse
import json
from pathlib import Path

import fitz
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--spans-json", default="output/extracted_text_spans.json")
    parser.add_argument("--out", default="output/text_debug_overlay.png")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--max-labels", type=int, default=0)
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    spans_path = Path(args.spans_json)
    out_path = Path(args.out)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if not spans_path.exists():
        raise FileNotFoundError(f"Spans JSON not found: {spans_path}")

    spans = json.loads(spans_path.read_text(encoding="utf-8"))

    doc = fitz.open(pdf_path)
    page = doc[0]

    zoom = args.dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    pix = page.get_pixmap(matrix=mat, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    draw = ImageDraw.Draw(img)

    page_spans = [s for s in spans if s["page"] == 1]

    if args.max_labels and args.max_labels > 0:
        page_spans = page_spans[: args.max_labels]

    for span in page_spans:
        x0, y0, x1, y1 = span["bbox"]

        rx0 = x0 * zoom
        ry0 = y0 * zoom
        rx1 = x1 * zoom
        ry1 = y1 * zoom

        pad = 2

        draw.rectangle(
            [rx0 - pad, ry0 - pad, rx1 + pad, ry1 + pad],
            outline="red",
            width=4,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)

    print(f"Rendered page size: {img.width} x {img.height}")
    print(f"Text spans drawn: {len(page_spans)}")
    print(f"PNG written to: {out_path}")

    doc.close()


if __name__ == "__main__":
    main()
