import argparse
import json
from pathlib import Path

import fitz
from PIL import Image, ImageDraw


def rect_area(r):
    return max(0, r.x1 - r.x0) * max(0, r.y1 - r.y0)


def intersection_area(a, b):
    inter = a & b
    if inter.is_empty:
        return 0
    return rect_area(inter)


def expand_rect(r, pad):
    return fitz.Rect(r.x0 - pad, r.y0 - pad, r.x1 + pad, r.y1 + pad)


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

                # Basic production safety filter:
                # keep real visible drawing text; avoid giant title-block/form junk.
                if rect_area(rect) <= 1:
                    continue

                spans.append({
                    "page": page_number,
                    "text": text,
                    "bbox": [round(v, 3) for v in rect],
                    "font": span.get("font"),
                    "size": round(span.get("size", 0), 3),
                    "color": span.get("color"),
                    "_rect": rect,
                })

    return spans


def extract_drawing_objects(page):
    objects = []

    # Vector paths: lines, curves, fills, symbol geometry, revision clouds if baked as paths.
    for idx, d in enumerate(page.get_drawings()):
        rect = d.get("rect")
        if not rect or rect.is_empty:
            continue

        # Ignore page-sized or near page-sized objects.
        page_area = rect_area(page.rect)
        obj_area = rect_area(rect)
        if obj_area <= 0:
            continue
        if obj_area / page_area > 0.20:
            continue

        objects.append({
            "type": "drawing",
            "index": idx,
            "bbox": [round(v, 3) for v in rect],
            "_rect": fitz.Rect(rect),
        })

    # PDF annotations / markups: treat normally as possible obstruction.
    annot = page.first_annot
    annot_index = 0
    while annot:
        rect = annot.rect
        if rect and not rect.is_empty and rect_area(rect) > 0:
            objects.append({
                "type": "annotation",
                "index": annot_index,
                "subtype": str(annot.type[1]),
                "bbox": [round(v, 3) for v in rect],
                "_rect": fitz.Rect(rect),
            })
        annot_index += 1
        annot = annot.next

    return objects


def detect_candidates(text_spans, objects, min_overlap_ratio=0.03, pad=1.5):
    candidates = []

    for span in text_spans:
        text_rect = span["_rect"]
        check_rect = expand_rect(text_rect, pad)
        text_area = rect_area(text_rect)

        if text_area <= 0:
            continue

        overlaps = []

        for obj in objects:
            obj_rect = obj["_rect"]
            inter_area = intersection_area(check_rect, obj_rect)
            if inter_area <= 0:
                continue

            ratio = inter_area / text_area

            if ratio >= min_overlap_ratio:
                overlaps.append({
                    "object_type": obj["type"],
                    "object_index": obj["index"],
                    "object_bbox": obj["bbox"],
                    "overlap_ratio_vs_text": round(ratio, 4),
                    **({"subtype": obj.get("subtype")} if obj.get("subtype") else {}),
                })

        if overlaps:
            max_ratio = max(o["overlap_ratio_vs_text"] for o in overlaps)

            if max_ratio >= 0.35:
                severity = "high"
            elif max_ratio >= 0.12:
                severity = "medium"
            else:
                severity = "low"

            candidates.append({
                "page": span["page"],
                "text": span["text"],
                "bbox": span["bbox"],
                "font": span["font"],
                "size": span["size"],
                "severity": severity,
                "max_overlap_ratio_vs_text": round(max_ratio, 4),
                "overlap_count": len(overlaps),
                "overlaps": overlaps[:20],
            })

    return candidates


def render_debug_png(pdf_path, candidates, output_png, dpi=200):
    doc = fitz.open(pdf_path)
    page = doc[0]

    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    draw = ImageDraw.Draw(img)

    for c in candidates:
        x0, y0, x1, y1 = c["bbox"]
        rx0, ry0, rx1, ry1 = [v * zoom for v in [x0, y0, x1, y1]]

        if c["severity"] == "high":
            width = 7
        elif c["severity"] == "medium":
            width = 5
        else:
            width = 3

        pad = 5
        draw.rectangle(
            [rx0 - pad, ry0 - pad, rx1 + pad, ry1 + pad],
            outline="red",
            width=width,
        )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_png)
    doc.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--out-dir", default="output")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--min-overlap-ratio", type=float, default=0.03)
    parser.add_argument("--pad", type=float, default=1.5)
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)

    all_candidates = []
    summary = []

    for page_index, page in enumerate(doc):
        page_number = page_index + 1

        text_spans = extract_text_spans(page, page_number)
        objects = extract_drawing_objects(page)

        candidates = detect_candidates(
            text_spans=text_spans,
            objects=objects,
            min_overlap_ratio=args.min_overlap_ratio,
            pad=args.pad,
        )

        all_candidates.extend(candidates)

        summary.append({
            "page": page_number,
            "text_spans": len(text_spans),
            "drawing_and_annotation_objects": len(objects),
            "overlap_candidates": len(candidates),
        })

    doc.close()

    json_path = out_dir / "overlap_candidates.json"
    png_path = out_dir / "overlap_candidates.png"

    clean_candidates = []
    for c in all_candidates:
        item = dict(c)
        clean_candidates.append(item)

    json_path.write_text(json.dumps({
        "summary": summary,
        "candidates": clean_candidates,
    }, indent=2), encoding="utf-8")

    render_debug_png(pdf_path, all_candidates, png_path, dpi=args.dpi)

    print("Summary:")
    for s in summary:
        print(s)

    print(f"\nCandidates written to: {json_path}")
    print(f"Debug PNG written to: {png_path}")

    print("\nTop 30 candidates:")
    for c in all_candidates[:30]:
        print({
            "text": c["text"],
            "bbox": c["bbox"],
            "severity": c["severity"],
            "max_overlap_ratio": c["max_overlap_ratio_vs_text"],
            "overlap_count": c["overlap_count"],
        })


if __name__ == "__main__":
    main()
