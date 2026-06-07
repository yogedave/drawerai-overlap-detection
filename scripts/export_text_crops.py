import argparse
import html
import json
import re
from pathlib import Path

import fitz
from PIL import Image, ImageDraw


ELECTRICAL_TEXT_RE = re.compile(
    r"""(
        \b(?:CL|NL|QL|LL|NH|CH|LH|LINV|NTX|CTX|CLD)\w*\s*-\s*[\d,]+
        |
        \b(?:L\d+-\d+R|5-\d+R|L\d+-\d+R)\b
        |
        \b\d+/\d+"\s*C\b
    )""",
    re.IGNORECASE | re.VERBOSE,
)


def safe_name(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip())
    cleaned = cleaned.strip("_")
    return cleaned[:80] or "text"


def rect_area(rect: fitz.Rect) -> float:
    return max(0, rect.x1 - rect.x0) * max(0, rect.y1 - rect.y0)


def extract_text_spans(page, page_number):
    spans = []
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

                rect = fitz.Rect(bbox)
                # Keep only visible on-page text spans
                visible_rect = rect & page.rect
                if visible_rect.is_empty or visible_rect.width <= 1 or visible_rect.height <= 1:
                    continue

                # Old static regex filter backup:
                # if not ELECTRICAL_TEXT_RE.search(text):
                #     continue

                spans.append({
                    "page": page_number,
                    "text": text,
                    "bbox": [round(v, 3) for v in rect],
                    "font": span.get("font"),
                    "size": round(span.get("size", 0), 3),
                })

    return spans


# C++ Display List Cache to avoid re-parsing PDF displays for every crop
page_display_lists = {}

def get_page_display_list(page):
    page_no = page.number
    if page_no not in page_display_lists:
        page_display_lists[page_no] = page.get_displaylist()
    return page_display_lists[page_no]

def render_crop(page, bbox, dpi, padding_pt):
    rect = fitz.Rect(bbox)
    crop_rect = fitz.Rect(
        rect.x0 - padding_pt,
        rect.y0 - padding_pt,
        rect.x1 + padding_pt,
        rect.y1 + padding_pt,
    )

    # Keep crop inside page.
    crop_rect = crop_rect & page.rect

    zoom = dpi / 72.0
    
    # Render ONLY the cropped region directly from the display list
    dl = get_page_display_list(page)
    pix = dl.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=crop_rect, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    # Draw the original text bbox inside the crop.
    draw = ImageDraw.Draw(img)
    local = [
        (rect.x0 - crop_rect.x0) * zoom,
        (rect.y0 - crop_rect.y0) * zoom,
        (rect.x1 - crop_rect.x0) * zoom,
        (rect.y1 - crop_rect.y0) * zoom,
    ]
    draw.rectangle(local, outline="red", width=3)

    return img, crop_rect


def build_html(manifest, html_path):
    rows = []
    for item in manifest:
        rows.append(f"""
        <div class="card">
          <div class="meta">
            <b>#{item['index']}</b>
            Text: <code>{html.escape(item['text'])}</code><br/>
            Page: {item['page']}<br/>
            BBox: <code>{item['bbox']}</code><br/>
            Crop: <code>{html.escape(item['crop_file'])}</code>
          </div>
          <img src="{html.escape(item['crop_file'])}" />
        </div>
        """)

    html_text = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>Text Crop Review</title>
<style>
body {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  margin: 24px;
  background: #f7f7f7;
}}
h1 {{
  margin-bottom: 8px;
}}
.summary {{
  margin-bottom: 20px;
  color: #333;
}}
.grid {{
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
  gap: 16px;
}}
.card {{
  background: white;
  border: 1px solid #ddd;
  border-radius: 10px;
  padding: 12px;
  box-shadow: 0 1px 4px rgba(0,0,0,0.08);
}}
.meta {{
  font-size: 13px;
  line-height: 1.45;
  margin-bottom: 8px;
}}
img {{
  width: 100%;
  border: 1px solid #ccc;
  image-rendering: auto;
}}
code {{
  background: #f1f1f1;
  padding: 1px 4px;
  border-radius: 4px;
}}
</style>
</head>
<body>
<h1>Text Crop Review</h1>
<div class="summary">Total crops: {len(manifest)}</div>
<div class="grid">
{''.join(rows)}
</div>
</body>
</html>
"""
    html_path.write_text(html_text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--out-dir", default="output/text_crops")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--padding-pt", type=float, default=18)
    parser.add_argument("--limit", type=int, default=300)
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    out_dir = Path(args.out_dir)
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)

    all_spans = []
    for page_index, page in enumerate(doc):
        all_spans.extend(extract_text_spans(page, page_index + 1))

    # Sort top-to-bottom, left-to-right for easier review.
    all_spans.sort(key=lambda s: (s["page"], s["bbox"][1], s["bbox"][0]))

    if args.limit > 0:
        all_spans = all_spans[:args.limit]

    manifest = []

    for idx, span in enumerate(all_spans, start=1):
        page = doc[span["page"] - 1]
        img, crop_rect = render_crop(
            page=page,
            bbox=span["bbox"],
            dpi=args.dpi,
            padding_pt=args.padding_pt,
        )

        filename = f"{idx:04d}_{safe_name(span['text'])}.png"
        crop_path = crops_dir / filename
        img.save(crop_path, compress_level=1)

        manifest.append({
            "index": idx,
            "page": span["page"],
            "text": span["text"],
            "bbox": span["bbox"],
            "crop_bbox": [round(v, 3) for v in crop_rect],
            "crop_file": f"crops/{filename}",
            "font": span["font"],
            "size": span["size"],
        })

    doc.close()

    manifest_path = out_dir / "text_crops_manifest.json"
    html_path = out_dir / "text_crops_index.html"

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    build_html(manifest, html_path)

    print(f"Matched electrical text spans: {len(all_spans)}")
    print(f"Manifest written to: {manifest_path}")
    print(f"HTML review written to: {html_path}")
    print(f"Crops folder: {crops_dir}")


if __name__ == "__main__":
    main()
