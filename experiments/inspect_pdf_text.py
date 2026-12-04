import argparse
import json
from pathlib import Path

import fitz  # PyMuPDF


def extract_text_spans(pdf_path: Path):
    doc = fitz.open(pdf_path)
    all_spans = []

    for page_index, page in enumerate(doc):
        text_dict = page.get_text("dict")

        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue

            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    if not text:
                        continue

                    bbox = span.get("bbox")
                    if not bbox:
                        continue

                    all_spans.append(
                        {
                            "page": page_index + 1,
                            "text": text,
                            "bbox": [round(v, 3) for v in bbox],
                            "font": span.get("font"),
                            "size": round(span.get("size", 0), 3),
                            "color": span.get("color"),
                        }
                    )

    doc.close()
    return all_spans


def create_text_debug_overlay(pdf_path: Path, spans, output_pdf_path: Path):
    doc = fitz.open(pdf_path)

    for span in spans:
        page = doc[span["page"] - 1]
        x0, y0, x1, y1 = span["bbox"]
        rect = fitz.Rect(x0, y0, x1, y1)

        page.draw_rect(
            rect,
            color=(1, 0, 0),
            width=0.4,
            overlay=True,
        )

    doc.save(
        output_pdf_path,
        garbage=4,
        deflate=True,
        clean=True,
    )
    doc.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Input PDF path")
    parser.add_argument("--out-dir", default="output", help="Output directory")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    spans = extract_text_spans(pdf_path)

    json_path = out_dir / "extracted_text_spans.json"
    overlay_pdf_path = out_dir / "text_debug_overlay.pdf"

    json_path.write_text(json.dumps(spans, indent=2), encoding="utf-8")
    create_text_debug_overlay(pdf_path, spans, overlay_pdf_path)

    print(f"Extracted text spans: {len(spans)}")
    print(f"JSON written to: {json_path}")
    print(f"Debug overlay PDF written to: {overlay_pdf_path}")

    sample_labels = [
        s for s in spans
        if any(token in s["text"] for token in ["CL3B", "NL3", "QL2", "3/4", "L6-20R"])
    ]

    print("\nSample electrical labels:")
    for item in sample_labels[:30]:
        print(item)


if __name__ == "__main__":
    main()