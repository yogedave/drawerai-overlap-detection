import csv
import html
import json
import math
from pathlib import Path

import fitz
from PIL import Image, ImageDraw


PDF_PATH = Path("output/normalized/sample_normalized.pdf")
ROOT = Path("output/text_crops_all_electrical_normalized")
MANIFEST_JSON = ROOT / "text_crops_manifest.json"
CANDIDATES_CSV = ROOT / "all_electrical_candidates.csv"
GROUND_TRUTH_JSON = ROOT / "experiment_ground_truth_v2.json"

OUT_JSON = ROOT / "vector_readability_experiment_v3_low_first_scores.json"
OUT_CSV = ROOT / "vector_readability_experiment_v3_low_first_scores.csv"
OUT_HTML = ROOT / "vector_readability_experiment_v3_low_first_review.html"
OUT_DEBUG_DIR = ROOT / "vector_readability_experiment_v3_low_first_debug"


def clamp(v, lo=0.0, hi=100.0):
    return max(lo, min(hi, float(v)))


def n(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def rect_area(r):
    return max(0.0, r.width) * max(0.0, r.height)


def intersection_area(a, b):
    inter = a & b
    if inter.is_empty:
        return 0.0
    return rect_area(inter)


def expand_rect(r, pad_x, pad_y):
    return fitz.Rect(r.x0 - pad_x, r.y0 - pad_y, r.x1 + pad_x, r.y1 + pad_y)


def core_rect(text_rect, orientation):
    w = text_rect.width
    h = text_rect.height

    if orientation == "vertical":
        # core column of vertical text
        return fitz.Rect(
            text_rect.x0 + w * 0.18,
            text_rect.y0,
            text_rect.x1 - w * 0.18,
            text_rect.y1,
        )

    # core band of horizontal text
    return fitz.Rect(
        text_rect.x0,
        text_rect.y0 + h * 0.18,
        text_rect.x1,
        text_rect.y1 - h * 0.18,
    )


def line_orientation(p1, p2):
    dx = abs(p2.x - p1.x)
    dy = abs(p2.y - p1.y)

    if dx < 1e-6 and dy < 1e-6:
        return "point"

    if dy > dx * 2.5:
        return "vertical"

    if dx > dy * 2.5:
        return "horizontal"

    return "diagonal"


def segment_intersects_rect(p1, p2, rect):
    # Conservative: if segment bbox intersects rect.
    seg_rect = fitz.Rect(
        min(p1.x, p2.x),
        min(p1.y, p2.y),
        max(p1.x, p2.x),
        max(p1.y, p2.y),
    )

    if not (seg_rect & rect).is_empty:
        return True

    return False


def segment_length(p1, p2):
    return math.hypot(p2.x - p1.x, p2.y - p1.y)


def color_strength(color):
    if not color:
        return 0.0

    try:
        r, g, b = color[:3]
    except Exception:
        return 0.0

    maxc = max(r, g, b)
    minc = min(r, g, b)
    return maxc - minc


def is_colored(color):
    return color_strength(color) >= 0.18


def extract_vector_objects(page):
    objects = []

    drawings = page.get_drawings()

    for d_idx, d in enumerate(drawings):
        stroke = d.get("color")
        fill = d.get("fill")
        width = float(d.get("width") or 0.5)
        d_rect = fitz.Rect(d.get("rect")) if d.get("rect") else None

        is_filled = fill is not None
        is_stroked = stroke is not None
        colored = is_colored(stroke) or is_colored(fill)

        items = d.get("items") or []

        # Filled / path object bbox.
        if d_rect and not d_rect.is_empty:
            objects.append({
                "kind": "path_bbox",
                "drawing_index": d_idx,
                "rect": d_rect,
                "width": width,
                "stroke": stroke,
                "fill": fill,
                "is_filled": is_filled,
                "is_stroked": is_stroked,
                "is_colored": colored,
                "orientation": "shape",
                "length": max(d_rect.width, d_rect.height),
            })

        # Segment-level objects for crossing detection.
        for item in items:
            op = item[0]

            # Line: ('l', p1, p2)
            if op == "l" and len(item) >= 3:
                p1, p2 = item[1], item[2]
                p1 = fitz.Point(p1)
                p2 = fitz.Point(p2)

                seg_rect = fitz.Rect(
                    min(p1.x, p2.x),
                    min(p1.y, p2.y),
                    max(p1.x, p2.x),
                    max(p1.y, p2.y),
                )

                objects.append({
                    "kind": "line",
                    "drawing_index": d_idx,
                    "rect": seg_rect,
                    "p1": p1,
                    "p2": p2,
                    "width": width,
                    "stroke": stroke,
                    "fill": fill,
                    "is_filled": False,
                    "is_stroked": is_stroked,
                    "is_colored": colored,
                    "orientation": line_orientation(p1, p2),
                    "length": segment_length(p1, p2),
                })

            # Rect: ('re', rect, ...)
            elif op == "re" and len(item) >= 2:
                rr = fitz.Rect(item[1])
                objects.append({
                    "kind": "rect",
                    "drawing_index": d_idx,
                    "rect": rr,
                    "width": width,
                    "stroke": stroke,
                    "fill": fill,
                    "is_filled": is_filled,
                    "is_stroked": is_stroked,
                    "is_colored": colored,
                    "orientation": "shape",
                    "length": max(rr.width, rr.height),
                })

            # Curves and others: use drawing bbox already captured.
            else:
                pass

    return objects


def other_text_mix_score(page_text_spans, current_index, current_rect, core, orientation):
    nearby = expand_rect(current_rect, current_rect.width * 0.8 + 8, current_rect.height * 1.5 + 8)

    overlap_count = 0
    close_count = 0
    core_overlap_area = 0.0

    for sp in page_text_spans:
        if sp["index"] == current_index:
            continue

        r = sp["rect"]

        if (r & nearby).is_empty:
            continue

        close_count += 1
        area = intersection_area(r, core)
        if area > 0:
            overlap_count += 1
            core_overlap_area += area

    core_area = max(1.0, rect_area(core))
    overlap_ratio = core_overlap_area / core_area

    score = clamp(overlap_count * 35 + min(close_count, 8) * 5 + overlap_ratio * 180)

    return {
        "other_text_close_count": close_count,
        "other_text_core_overlap_count": overlap_count,
        "other_text_core_overlap_ratio": round(overlap_ratio, 5),
        "text_mix_score": round(score, 2),
    }


def score_vectors_for_text(objects, text_rect, core, orientation):
    """
    V2 vector scoring.

    Important production correction:
    - Large path_bbox objects are NOT treated as symbol cover.
    - Actual line segments drive crossing score.
    - Only compact filled/rect objects can drive symbol-cover score.
    - Large path_bbox objects are only weak nearby context.
    """
    near = expand_rect(text_rect, text_rect.width * 0.7 + 10, text_rect.height * 1.4 + 10)
    core_area = max(1.0, rect_area(core))

    crossing_count = 0
    thick_crossing_count = 0
    colored_crossing_count = 0
    shape_cover_count = 0
    compact_shape_cover_count = 0

    line_core_overlap_area_total = 0.0
    shape_core_overlap_area_total = 0.0

    max_line_core_overlap_ratio = 0.0
    max_shape_core_overlap_ratio = 0.0
    max_thickness_ratio = 0.0

    nearby_count = 0
    weak_large_path_nearby_count = 0

    crossing_details = []

    for obj in objects:
        obj_rect = obj["rect"]

        if obj_rect.is_empty:
            continue

        if (obj_rect & near).is_empty:
            continue

        nearby_count += 1

        width = max(0.5, float(obj.get("width") or 0.5))

        if orientation == "horizontal":
            thickness_ratio = width / max(1.0, core.height)
            crossing_orientation_good = obj["orientation"] in ["vertical", "diagonal"]
        else:
            thickness_ratio = width / max(1.0, core.width)
            crossing_orientation_good = obj["orientation"] in ["horizontal", "diagonal", "vertical"]

        # ------------------------------------------------------------------
        # 1. Actual vector line segments crossing text core
        # ------------------------------------------------------------------
        if obj["kind"] == "line":
            core_overlap = intersection_area(obj_rect, core)
            core_overlap_ratio = core_overlap / core_area if core_overlap > 0 else 0.0

            if segment_intersects_rect(obj["p1"], obj["p2"], core):
                if obj["length"] >= min(core.width, core.height) * 0.45 or crossing_orientation_good:
                    crossing_count += 1
                    line_core_overlap_area_total += core_overlap
                    max_line_core_overlap_ratio = max(max_line_core_overlap_ratio, core_overlap_ratio)
                    max_thickness_ratio = max(max_thickness_ratio, thickness_ratio)

                    if width >= 1.2:
                        thick_crossing_count += 1

                    if obj["is_colored"]:
                        colored_crossing_count += 1

                    crossing_details.append({
                        "orientation": obj["orientation"],
                        "width": round(width, 3),
                        "colored": obj["is_colored"],
                        "length": round(obj["length"], 2),
                        "core_overlap_ratio": round(core_overlap_ratio, 5),
                    })

            continue

        # ------------------------------------------------------------------
        # 2. Rect / compact filled shape cover
        # ------------------------------------------------------------------
        if obj["kind"] == "rect":
            core_overlap = intersection_area(obj_rect, core)
            if core_overlap <= 0:
                continue

            core_overlap_ratio = core_overlap / core_area
            shape_core_overlap_area_total += core_overlap
            max_shape_core_overlap_ratio = max(max_shape_core_overlap_ratio, core_overlap_ratio)

            # Compactness: object should be reasonably local to the text,
            # not a giant route/path bbox.
            compact_width_limit = max(text_rect.width * 1.4, 28)
            compact_height_limit = max(text_rect.height * 2.8, 28)
            is_compact = obj_rect.width <= compact_width_limit and obj_rect.height <= compact_height_limit

            if is_compact and (
                obj["is_filled"]
                or core_overlap_ratio >= 0.04
                or (obj_rect.width <= text_rect.width * 1.2 and obj_rect.height <= text_rect.height * 2.2)
            ):
                shape_cover_count += 1
                compact_shape_cover_count += 1

            continue

        # ------------------------------------------------------------------
        # 3. path_bbox is NOT symbol-cover evidence in V2.
        # It is only weak nearby context unless it is very small and filled.
        # ------------------------------------------------------------------
        if obj["kind"] == "path_bbox":
            core_overlap = intersection_area(obj_rect, core)

            if core_overlap > 0:
                weak_large_path_nearby_count += 1

            # Only a tiny filled path can be considered compact cover.
            if obj["is_filled"]:
                compact_width_limit = max(text_rect.width * 1.15, 18)
                compact_height_limit = max(text_rect.height * 1.8, 18)
                is_tiny_compact = obj_rect.width <= compact_width_limit and obj_rect.height <= compact_height_limit

                if is_tiny_compact and core_overlap > 0:
                    core_overlap_ratio = core_overlap / core_area
                    if core_overlap_ratio >= 0.035:
                        shape_cover_count += 1
                        compact_shape_cover_count += 1
                        shape_core_overlap_area_total += core_overlap
                        max_shape_core_overlap_ratio = max(max_shape_core_overlap_ratio, core_overlap_ratio)

            continue

    total_line_core_overlap_ratio = min(1.0, line_core_overlap_area_total / core_area)
    total_shape_core_overlap_ratio = min(1.0, shape_core_overlap_area_total / core_area)

    vector_crossing_score = clamp(
        crossing_count * 18
        + thick_crossing_count * 16
        + colored_crossing_count * 14
        + min(total_line_core_overlap_ratio, 0.22) * 120
        + max_thickness_ratio * 80
    )

    vector_symbol_cover_score = clamp(
        compact_shape_cover_count * 42
        + max_shape_core_overlap_ratio * 220
        + total_shape_core_overlap_ratio * 110
    )

    # Nearby is weak by design.
    vector_nearby_score = clamp(
        min(nearby_count, 35) * 1.4
        + min(weak_large_path_nearby_count, 12) * 1.2
    )

    return {
        "vector_crossing_count": crossing_count,
        "vector_thick_crossing_count": thick_crossing_count,
        "vector_colored_crossing_count": colored_crossing_count,
        "vector_shape_cover_count": shape_cover_count,
        "vector_compact_shape_cover_count": compact_shape_cover_count,
        "vector_large_path_nearby_count": weak_large_path_nearby_count,
        "vector_nearby_count": nearby_count,
        "vector_core_overlap_ratio": round(total_line_core_overlap_ratio + total_shape_core_overlap_ratio, 5),
        "vector_line_core_overlap_ratio": round(total_line_core_overlap_ratio, 5),
        "vector_shape_core_overlap_ratio": round(total_shape_core_overlap_ratio, 5),
        "vector_max_core_overlap_ratio": round(max(max_line_core_overlap_ratio, max_shape_core_overlap_ratio), 5),
        "vector_max_thickness_ratio": round(max_thickness_ratio, 5),
        "vector_crossing_score": round(vector_crossing_score, 2),
        "vector_symbol_cover_score": round(vector_symbol_cover_score, 2),
        "vector_nearby_score": round(vector_nearby_score, 2),
        "crossing_details": crossing_details,
    }


def experimental_level(row, vector_scores, text_scores):
    """
    V3 Low-first classifier.

    Priority:
    1. Protect readable / Low examples from being promoted.
    2. Nearby geometry alone cannot create Medium.
    3. Long conduit labels are Low by default.
    4. Medium requires real crossing/compact cover/text-mix evidence.
    """
    subtype = row["subtype"]
    orientation = row["orientation"]

    long_conduit = subtype == "long_conduit_label"

    cross = vector_scores["vector_crossing_score"]
    cover = vector_scores["vector_symbol_cover_score"]
    nearby = vector_scores["vector_nearby_score"]
    mix = text_scores["text_mix_score"]

    crossing_count = vector_scores["vector_crossing_count"]
    thick_count = vector_scores["vector_thick_crossing_count"]
    colored_count = vector_scores["vector_colored_crossing_count"]
    shape_count = vector_scores["vector_shape_cover_count"]
    compact_shape_count = vector_scores.get("vector_compact_shape_cover_count", shape_count)
    overlap_ratio = vector_scores["vector_core_overlap_ratio"]
    line_overlap_ratio = vector_scores.get("vector_line_core_overlap_ratio", 0)
    shape_overlap_ratio = vector_scores.get("vector_shape_core_overlap_ratio", 0)

    # Damage must be driven by real core crossing / compact cover / text mix.
    # Nearby geometry and RD color are intentionally weak in Low-first V3.
    damage = clamp(
        cross * 0.40
        + cover * 0.34
        + mix * 0.18
        + nearby * 0.01
        + n(row.get("rd_colored_overlap_score")) * 0.02
    )

    # ------------------------------------------------------------------
    # HARD LOW GUARD: long conduit labels
    # ------------------------------------------------------------------
    # These were repeatedly readable false positives.
    # They stay Low unless actual strong core crossing or compact cover exists.
    if long_conduit:
        real_crossing = crossing_count >= 1 and (
            cross >= 55
            or colored_count >= 1
            or thick_count >= 1
            or line_overlap_ratio >= 0.025
        )

        real_compact_cover = compact_shape_count >= 1 and cover >= 70 and shape_overlap_ratio >= 0.025

        if real_compact_cover:
            return "medium", round(damage, 2), "long_conduit_compact_cover_medium"

        if real_crossing:
            return "medium", round(damage, 2), "long_conduit_real_core_crossing_medium"

        # Important: nearby/busy long conduit labels are Low, not Medium.
        return "low", round(damage, 2), "long_conduit_readable_or_nearby_geometry_low"

    # ------------------------------------------------------------------
    # HIGH rules: keep for now, but require real compact/line evidence.
    # ------------------------------------------------------------------
    if compact_shape_count >= 1 and cover >= 80 and damage >= 65:
        return "high", round(damage, 2), "high_compact_symbol_cover"

    if crossing_count >= 3 and damage >= 68 and (colored_count >= 1 or thick_count >= 1) and line_overlap_ratio >= 0.025:
        return "high", round(damage, 2), "high_multiple_real_crossings"

    if orientation == "vertical" and mix >= 65 and damage >= 62:
        return "high", round(damage, 2), "high_vertical_text_mix"

    if orientation == "vertical" and crossing_count >= 2 and damage >= 65 and (cover >= 55 or line_overlap_ratio >= 0.04):
        return "high", round(damage, 2), "high_vertical_crossing_damage"

    # ------------------------------------------------------------------
    # MEDIUM rules: review-worthy but not severe.
    # Nearby geometry alone is not enough.
    # ------------------------------------------------------------------
    if crossing_count >= 1 and (
        cross >= 45
        or colored_count >= 1
        or thick_count >= 1
        or line_overlap_ratio >= 0.02
    ):
        return "medium", round(damage, 2), "medium_real_core_line_crossing"

    if compact_shape_count >= 1 and cover >= 45 and shape_overlap_ratio >= 0.015:
        return "medium", round(damage, 2), "medium_compact_shape_touching_text"

    if mix >= 55 and orientation == "vertical":
        return "medium", round(damage, 2), "medium_vertical_text_mix"

    # ------------------------------------------------------------------
    # LOW rules: weak signal / nearby geometry / readable text
    # ------------------------------------------------------------------
    if nearby >= 25 or damage >= 18 or cross >= 15 or cover >= 20 or mix >= 25:
        return "low", round(damage, 2), "low_weak_or_nearby_signal"

    return "ignored", round(damage, 2), "ignored_no_meaningful_vector_signal"


def load_page_text_spans(manifest):
    spans_by_page = {}

    for item in manifest:
        page = int(item["page"])
        idx = int(item["index"])
        rect = fitz.Rect(item["bbox"])

        spans_by_page.setdefault(page, []).append({
            "index": idx,
            "text": item["text"],
            "rect": rect,
        })

    return spans_by_page


def render_debug_crop(pdf, page_no, text_rect, core, near, vector_objects, row, scores):
    OUT_DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    page = pdf[page_no - 1]

    crop_rect = expand_rect(text_rect, text_rect.width * 1.2 + 40, text_rect.height * 2.0 + 40) & page.rect
    zoom = 4.0

    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=crop_rect, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")

    def to_img_rect(r):
        return [
            (r.x0 - crop_rect.x0) * zoom,
            (r.y0 - crop_rect.y0) * zoom,
            (r.x1 - crop_rect.x0) * zoom,
            (r.y1 - crop_rect.y0) * zoom,
        ]

    # Nearby area: orange
    draw.rectangle(to_img_rect(near), outline=(255, 165, 0, 255), width=4)

    # Core: blue
    draw.rectangle(to_img_rect(core), fill=(0, 80, 255, 35), outline=(0, 80, 255, 255), width=5)

    # Text bbox: red
    draw.rectangle(to_img_rect(text_rect), outline=(255, 0, 0, 255), width=6)

    # Draw intersecting vector objects in cyan/magenta.
    for obj in vector_objects:
        if (obj["rect"] & near).is_empty:
            continue

        if obj["kind"] == "line":
            p1 = obj.get("p1")
            p2 = obj.get("p2")
            if p1 and p2:
                x1 = (p1.x - crop_rect.x0) * zoom
                y1 = (p1.y - crop_rect.y0) * zoom
                x2 = (p2.x - crop_rect.x0) * zoom
                y2 = (p2.y - crop_rect.y0) * zoom
                color = (255, 0, 255, 220) if not (obj["rect"] & core).is_empty else (0, 255, 255, 240)
                draw.line([x1, y1, x2, y2], fill=color, width=max(2, int(obj["width"] * zoom)))
        else:
            # In V2, avoid drawing huge path_bbox rectangles as if they are real symbol cover.
            if obj["kind"] in ["rect"] and not (obj["rect"] & core).is_empty:
                draw.rectangle(to_img_rect(obj["rect"]), outline=(0, 255, 255, 220), width=3)

    label = (
        f"NEW={scores['new_level'].upper()} "
        f"cross={scores['vector_crossing_score']} "
        f"cover={scores['vector_symbol_cover_score']} "
        f"mix={scores['text_mix_score']} "
        f"damage={scores['damage_score']}"
    )
    draw.rectangle([8, 8, min(img.width - 8, 1150), 48], fill=(255, 255, 255, 230))
    draw.text((14, 17), label, fill=(255, 0, 0, 255))

    safe_text = row["text"].replace("/", "_").replace('"', "").replace(" ", "_")[:40]
    out_name = f"{int(row['index']):04d}_{scores['new_level']}_{safe_text}.png"
    out_path = OUT_DEBUG_DIR / out_name

    img.convert("RGB").save(out_path)
    return f"vector_readability_experiment_v3_low_first_debug/{out_name}"


def build_html(rows):
    cards = []
    exact = sum(1 for r in rows if r["expected"] == r["new_level"])

    color_map = {
        "high": "#ffe0e0",
        "medium": "#fff4cc",
        "low": "#e8f1ff",
        "ignored": "#eeeeee",
    }

    for r in rows:
        bg = color_map.get(r["expected"], "#ffffff")
        ok = "OK" if r["expected"] == r["new_level"] else "MISS"

        cards.append(f"""
        <div class="card">
          <div class="meta" style="background:{bg}">
            <h2>{ok} — #{r['index']} — {html.escape(r['text'])}</h2>
            <div><b>Expected:</b> {html.escape(r['expected'].upper())}</div>
            <div><b>Current level:</b> {html.escape(str(r['current_level']).upper())}</div>
            <div><b>New vector level:</b> {html.escape(str(r['new_level']).upper())}</div>
            <div><b>New reason:</b> {html.escape(str(r['new_reason']))}</div>
            <hr/>
            <div><b>Subtype:</b> {html.escape(r['subtype'])} &nbsp; <b>Orientation:</b> {html.escape(r['orientation'])}</div>
            <div>
              <b>Vector scores:</b>
              cross={r['vector_crossing_score']},
              cover={r['vector_symbol_cover_score']},
              mix={r['text_mix_score']},
              nearby={r['vector_nearby_score']},
              damage={r['damage_score']}
            </div>
            <div>
              <b>Vector counts:</b>
              crossings={r['vector_crossing_count']},
              thick={r['vector_thick_crossing_count']},
              colored={r['vector_colored_crossing_count']},
              shape_cover={r['vector_shape_cover_count']},
              nearby={r['vector_nearby_count']}
            </div>
            <div>
              <b>Old:</b>
              OI final={html.escape(str(r['oi_final_score']))},
              RD final={html.escape(str(r['rd_final_score']))},
              OI cross={html.escape(str(r['oi_crossing_stroke_score']))},
              RD cross={html.escape(str(r['rd_crossing_stroke_score']))}
            </div>
          </div>

          <div class="grid4">
            <div>
              <div class="label">Original crop</div>
              <img src="{html.escape(str(r['crop_file']))}" />
            </div>
            <div>
              <div class="label">Old OI</div>
              <img src="{html.escape(str(r['debug_image_obstruction']))}" />
            </div>
            <div>
              <div class="label">Old RD</div>
              <img src="{html.escape(str(r['debug_image_render_diff']))}" />
            </div>
            <div>
              <div class="label">New vector experiment</div>
              <img src="{html.escape(str(r['new_debug_image']))}" />
            </div>
          </div>
        </div>
        """)

    html_text = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>Vector Readability Experiment V3 — Low First</title>
<style>
body {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  margin: 24px;
  background: #f7f7f7;
}}
.summary, .card {{
  background: white;
  border: 1px solid #ddd;
  border-radius: 12px;
  padding: 14px;
  margin-bottom: 24px;
}}
.meta {{
  padding: 12px;
  border-radius: 8px;
  margin-bottom: 14px;
  line-height: 1.55;
}}
.grid4 {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 12px;
}}
.label {{
  font-weight: 700;
  font-size: 13px;
  margin-bottom: 6px;
}}
img {{
  width: 100%;
  border: 1px solid #aaa;
  background: white;
}}
</style>
</head>
<body>
<h1>Vector Readability Experiment V3 — Low First</h1>
<div class="summary">
  <b>Total examples:</b> {len(rows)}<br/>
  <b>Exact expected/new match:</b> {exact} / {len(rows)}<br/>
  <br/>
  Red = text bbox. Blue = text core. Orange = nearby zone. Cyan/Magenta = vector geometry from PDF.
</div>
{''.join(cards)}
</body>
</html>
"""

    OUT_HTML.write_text(html_text, encoding="utf-8")


def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    manifest_by_idx = {int(m["index"]): m for m in manifest}

    gt = json.loads(GROUND_TRUTH_JSON.read_text(encoding="utf-8"))
    gt = {int(k): v for k, v in gt.items()}

    with CANDIDATES_CSV.open("r", encoding="utf-8") as f:
        candidate_rows = {int(r["index"]): r for r in csv.DictReader(f)}

    page_text_spans = load_page_text_spans(manifest)

    pdf = fitz.open(PDF_PATH)

    vector_cache = {}
    out_rows = []

    for idx, gt_item in gt.items():
        if idx not in manifest_by_idx:
            raise RuntimeError(f"Index #{idx} not in manifest")
        if idx not in candidate_rows:
            raise RuntimeError(f"Index #{idx} not in candidates CSV")

        item = manifest_by_idx[idx]
        row = candidate_rows[idx]

        page_no = int(item["page"])
        page = pdf[page_no - 1]

        if page_no not in vector_cache:
            vector_cache[page_no] = extract_vector_objects(page)

        objects = vector_cache[page_no]

        text_rect = fitz.Rect(item["bbox"])
        orientation = row.get("orientation") or ("vertical" if text_rect.height > text_rect.width * 1.4 else "horizontal")
        core = core_rect(text_rect, orientation)
        near = expand_rect(text_rect, text_rect.width * 0.7 + 10, text_rect.height * 1.4 + 10)

        vector_scores = score_vectors_for_text(objects, text_rect, core, orientation)
        text_scores = other_text_mix_score(page_text_spans.get(page_no, []), idx, text_rect, core, orientation)

        new_level, damage, reason = experimental_level(row, vector_scores, text_scores)

        combined_scores = {
            **vector_scores,
            **text_scores,
            "new_level": new_level,
            "damage_score": damage,
        }

        debug_rel = render_debug_crop(
            pdf=pdf,
            page_no=page_no,
            text_rect=text_rect,
            core=core,
            near=near,
            vector_objects=objects,
            row=row,
            scores=combined_scores,
        )

        out = {
            "index": idx,
            "text": row["text"],
            "expected": gt_item["expected"],
            "expected_reason": gt_item["reason"],
            "current_level": row["confidence_level"],
            "new_level": new_level,
            "new_reason": reason,
            "subtype": row["subtype"],
            "orientation": orientation,
            "damage_score": damage,
            **{k: v for k, v in vector_scores.items() if k != "crossing_details"},
            **text_scores,
            "oi_final_score": row.get("oi_final_score"),
            "rd_final_score": row.get("rd_final_score"),
            "oi_crossing_stroke_score": row.get("oi_crossing_stroke_score"),
            "rd_crossing_stroke_score": row.get("rd_crossing_stroke_score"),
            "crop_file": row.get("crop_file"),
            "debug_image_obstruction": row.get("debug_image_obstruction"),
            "debug_image_render_diff": row.get("debug_image_render_diff"),
            "new_debug_image": debug_rel,
        }

        out_rows.append(out)

    pdf.close()

    OUT_JSON.write_text(json.dumps(out_rows, indent=2), encoding="utf-8")

    fieldnames = list(out_rows[0].keys())
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    build_html(out_rows)

    print(f"Vector experiment examples scored: {len(out_rows)}")
    print(f"JSON: {OUT_JSON}")
    print(f"CSV: {OUT_CSV}")
    print(f"HTML: {OUT_HTML}")

    print("\nExpected vs New:")
    for r in out_rows:
        flag = "OK" if r["expected"] == r["new_level"] else "MISS"
        print(
            f"{flag} #{r['index']} | expected={r['expected']:<7} "
            f"new={r['new_level']:<7} current={str(r['current_level']):<7} "
            f"cross={r['vector_crossing_score']:<6} "
            f"cover={r['vector_symbol_cover_score']:<6} "
            f"mix={r['text_mix_score']:<6} "
            f"damage={r['damage_score']:<6} "
            f"text={r['text']}"
        )


if __name__ == "__main__":
    main()
