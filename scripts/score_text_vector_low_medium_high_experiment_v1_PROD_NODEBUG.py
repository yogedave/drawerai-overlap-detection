import csv
import html
import json
import math
import time
from pathlib import Path

import fitz
from PIL import Image, ImageDraw
import numpy as np


PDF_PATH = Path("output/normalized/sample_normalized.pdf")
ROOT = Path("output/text_crops_all_electrical_normalized")
MANIFEST_JSON = ROOT / "text_crops_manifest.json"
CANDIDATES_CSV = ROOT / "all_electrical_candidates.csv"
GROUND_TRUTH_JSON = ROOT / "experiment_ground_truth_v2.json"

OUT_JSON = ROOT / "vector_low_medium_high_experiment_v1_scores.json"
OUT_CSV = ROOT / "vector_low_medium_high_experiment_v1_scores.csv"
OUT_HTML = ROOT / "vector_low_medium_high_experiment_v1_review.html"
OUT_DEBUG_DIR = ROOT / "vector_low_medium_high_experiment_v1_debug"

LOW_INDICES = [6, 257, 293, 297, 384, 391, 430, 420, 90, 898, 965, 785]

MEDIUM_INDICES = [110, 212, 799, 804, 820, 269, 390, 530, 775, 174, 847, 340, 331]

HIGH_INDICES = [
    24, 121, 213, 633, 657, 687, 771, 811, 324, 525, 536,
    366, 135, 1063, 1008, 1005, 959, 821, 815, 812
]

TEST_INDICES = LOW_INDICES + MEDIUM_INDICES + HIGH_INDICES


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
        return fitz.Rect(
            text_rect.x0 + w * 0.22,
            text_rect.y0 + h * 0.03,
            text_rect.x1 - w * 0.22,
            text_rect.y1 - h * 0.03,
        )

    return fitz.Rect(
        text_rect.x0 + w * 0.03,
        text_rect.y0 + h * 0.25,
        text_rect.x1 - w * 0.03,
        text_rect.y1 - h * 0.25,
    )


def medium_contact_rect(text_rect, orientation):
    """
    Medium contact zone.

    Larger than strict blue core, smaller than orange nearby zone.
    Used only for Medium detection, not High.
    """
    w = text_rect.width
    h = text_rect.height

    if orientation == "vertical":
        return fitz.Rect(
            text_rect.x0 - w * 0.20,
            text_rect.y0 - h * 0.08,
            text_rect.x1 + w * 0.20,
            text_rect.y1 + h * 0.08,
        )

    return fitz.Rect(
        text_rect.x0 - w * 0.08,
        text_rect.y0 - h * 0.35,
        text_rect.x1 + w * 0.08,
        text_rect.y1 + h * 0.35,
    )


def color_strength(color):
    if not color:
        return 0.0
    try:
        r, g, b = color[:3]
        return max(r, g, b) - min(r, g, b)
    except Exception:
        return 0.0


def is_colored(color):
    return color_strength(color) >= 0.18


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


def segment_length(p1, p2):
    return math.hypot(p2.x - p1.x, p2.y - p1.y)


def _point_inside_rect(p, rect):
    return rect.x0 <= p.x <= rect.x1 and rect.y0 <= p.y <= rect.y1


def _orientation(a, b, c):
    # Cross-product orientation.
    val = (b.y - a.y) * (c.x - b.x) - (b.x - a.x) * (c.y - b.y)
    eps = 1e-9
    if abs(val) < eps:
        return 0
    return 1 if val > 0 else 2


def _on_segment(a, b, c):
    return (
        min(a.x, c.x) - 1e-9 <= b.x <= max(a.x, c.x) + 1e-9
        and min(a.y, c.y) - 1e-9 <= b.y <= max(a.y, c.y) + 1e-9
    )


def _segments_intersect(p1, q1, p2, q2):
    o1 = _orientation(p1, q1, p2)
    o2 = _orientation(p1, q1, q2)
    o3 = _orientation(p2, q2, p1)
    o4 = _orientation(p2, q2, q1)

    if o1 != o2 and o3 != o4:
        return True

    if o1 == 0 and _on_segment(p1, p2, q1):
        return True
    if o2 == 0 and _on_segment(p1, q2, q1):
        return True
    if o3 == 0 and _on_segment(p2, p1, q2):
        return True
    if o4 == 0 and _on_segment(p2, q1, q2):
        return True

    return False


def segment_intersects_rect(p1, p2, rect):
    """
    Real segment-vs-rectangle intersection.

    This replaces the old weak logic:
        segment bbox intersects rect

    Now a band is counted only when the actual line segment touches/crosses
    the text core/contact rectangle.
    """
    # Quick reject by bbox first.
    seg_rect = fitz.Rect(
        min(p1.x, p2.x),
        min(p1.y, p2.y),
        max(p1.x, p2.x),
        max(p1.y, p2.y),
    )

    if (seg_rect & rect).is_empty:
        return False

    # Endpoint inside rectangle.
    if _point_inside_rect(p1, rect) or _point_inside_rect(p2, rect):
        return True

    # Check against rectangle edges.
    r1 = fitz.Point(rect.x0, rect.y0)
    r2 = fitz.Point(rect.x1, rect.y0)
    r3 = fitz.Point(rect.x1, rect.y1)
    r4 = fitz.Point(rect.x0, rect.y1)

    edges = [(r1, r2), (r2, r3), (r3, r4), (r4, r1)]

    for e1, e2 in edges:
        if _segments_intersect(p1, p2, e1, e2):
            return True

    return False


def extract_vector_objects(page):
    objects = []

    for d_idx, d in enumerate(page.get_drawings()):
        stroke = d.get("color")
        fill = d.get("fill")
        width = float(d.get("width") or 0.5)
        colored = is_colored(stroke) or is_colored(fill)
        items = d.get("items") or []

        for item in items:
            op = item[0]

            if op == "l" and len(item) >= 3:
                p1 = fitz.Point(item[1])
                p2 = fitz.Point(item[2])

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
                    "is_colored": colored,
                    "orientation": line_orientation(p1, p2),
                    "length": segment_length(p1, p2),
                })

            elif op == "re" and len(item) >= 2:
                rr = fitz.Rect(item[1])
                objects.append({
                    "kind": "rect",
                    "drawing_index": d_idx,
                    "rect": rr,
                    "width": width,
                    "stroke": stroke,
                    "fill": fill,
                    "is_colored": colored,
                    "is_filled": fill is not None,
                    "orientation": "shape",
                    "length": max(rr.width, rr.height),
                })

            elif op == "c" and len(item) >= 5:
                # Cubic curve/path.
                pts = [fitz.Point(p) for p in item[1:5]]
                xs = [p.x for p in pts]
                ys = [p.y for p in pts]
                rr = fitz.Rect(min(xs), min(ys), max(xs), max(ys))
                objects.append({
                    "kind": "curve",
                    "drawing_index": d_idx,
                    "rect": rr,
                    "width": width,
                    "stroke": stroke,
                    "fill": fill,
                    "is_colored": colored,
                    "is_filled": fill is not None,
                    "orientation": "curve",
                    "length": max(rr.width, rr.height),
                })

    return objects


def cluster_crossing_bands(crossing_items, orientation, core):
    """
    Convert many tiny PDF line segments into unique visual crossing bands.

    For horizontal text:
      vertical/diagonal crossings are clustered by x-position.
      horizontal crossings are clustered by y-position.

    For vertical text:
      horizontal/diagonal crossings are clustered by y-position.
      vertical crossings are clustered by x-position.
    """
    if not crossing_items:
        return []

    bands = []

    for item in crossing_items:
        obj = item["obj"]
        r = obj["rect"]
        orient = obj["orientation"]

        if orientation == "horizontal":
            if orient in ["vertical", "diagonal"]:
                key_axis = "x"
                key = (max(r.x0, core.x0) + min(r.x1, core.x1)) / 2
                tol = max(2.0, core.width * 0.025)
            else:
                key_axis = "y"
                key = (max(r.y0, core.y0) + min(r.y1, core.y1)) / 2
                tol = max(1.5, core.height * 0.18)
        else:
            if orient in ["horizontal", "diagonal"]:
                key_axis = "y"
                key = (max(r.y0, core.y0) + min(r.y1, core.y1)) / 2
                tol = max(2.0, core.height * 0.025)
            else:
                key_axis = "x"
                key = (max(r.x0, core.x0) + min(r.x1, core.x1)) / 2
                tol = max(1.5, core.width * 0.18)

        placed = False
        for band in bands:
            if band["axis"] == key_axis and abs(band["key"] - key) <= max(band["tol"], tol):
                band["items"].append(item)
                band["key"] = (band["key"] * (len(band["items"]) - 1) + key) / len(band["items"])
                band["tol"] = max(band["tol"], tol)
                band["colored"] = band["colored"] or obj["is_colored"]
                band["max_width"] = max(band["max_width"], obj["width"])
                band["total_core_overlap_ratio"] += item["core_overlap_ratio"]
                placed = True
                break

        if not placed:
            bands.append({
                "axis": key_axis,
                "key": key,
                "tol": tol,
                "items": [item],
                "colored": obj["is_colored"],
                "max_width": obj["width"],
                "total_core_overlap_ratio": item["core_overlap_ratio"],
            })

    # Cap overlap ratio because split segments inflate it.
    for band in bands:
        band["item_count"] = len(band["items"])
        band["total_core_overlap_ratio"] = min(0.25, band["total_core_overlap_ratio"])

    return bands



# C++ Display List Cache to avoid re-parsing the PDF display list inside MuPDF for every clip.
page_display_lists = {}

def get_page_display_list(page):
    page_no = page.number
    if page_no not in page_display_lists:
        page_display_lists[page_no] = page.get_displaylist()
    return page_display_lists[page_no]


# Segmented Clip Rendering using display list: extremely fast and mathematically identical.
def crop_rect_from_page_image_zoom_5(page, rect):
    zoom = 5.0
    dl = get_page_display_list(page)
    
    # Clip rect to ensure it is within page boundaries
    clip_rect = rect & page.rect
    if clip_rect.is_empty:
        return Image.new("RGB", (1, 1), (255, 255, 255))
        
    pix = dl.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip_rect, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    return img


def raster_colored_core_score(page, text_rect, core):
    """
    Controlled raster rescue for Medium.

    Looks only inside the blue text-core zone and measures saturated
    colored pixels. This can rescue Medium, but must not create High.
    """
    if core.is_empty:
        return {
            "raster_core_colored_density": 0.0,
            "raster_core_dark_density": 0.0,
            "raster_core_gray_density": 0.0,
            "raster_colored_core_score": 0.0,
        }

    img = crop_rect_from_page_image_zoom_5(page, core)
    arr = np.asarray(img).astype(np.int16)

    if arr.size == 0:
        return {
            "raster_core_colored_density": 0.0,
            "raster_core_dark_density": 0.0,
            "raster_core_gray_density": 0.0,
            "raster_colored_core_score": 0.0,
        }

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    color_spread = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])
    not_white = ~((r > 238) & (g > 238) & (b > 238))

    colored = (color_spread > 60) & not_white
    dark = (r < 95) & (g < 95) & (b < 95)
    gray = not_white & (~colored) & (~dark)

    colored_density = float(colored.mean())
    dark_density = float(dark.mean())
    gray_density = float(gray.mean())

    score = clamp(colored_density * 260)

    return {
        "raster_core_colored_density": round(colored_density, 5),
        "raster_core_dark_density": round(dark_density, 5),
        "raster_core_gray_density": round(gray_density, 5),
        "raster_colored_core_score": round(score, 2),
    }


def raster_colored_contact_score(page, contact):
    """
    Medium contact-zone raster signal.

    This looks inside the medium contact zone, not the broad nearby zone.
    It helps catch readable-but-review-worthy contact cases where vector
    line extraction misses curve/path/arc geometry.
    """
    if contact.is_empty:
        return {
            "raster_contact_colored_density": 0.0,
            "raster_contact_dark_density": 0.0,
            "raster_colored_contact_score": 0.0,
        }

    img = crop_rect_from_page_image_zoom_5(page, contact)
    arr = np.asarray(img).astype(np.int16)

    if arr.size == 0:
        return {
            "raster_contact_colored_density": 0.0,
            "raster_contact_dark_density": 0.0,
            "raster_colored_contact_score": 0.0,
        }

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    color_spread = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])
    not_white = ~((r > 238) & (g > 238) & (b > 238))

    colored = (color_spread > 60) & not_white
    dark = (r < 95) & (g < 95) & (b < 95)

    colored_density = float(colored.mean())
    dark_density = float(dark.mean())

    # Contact zone is larger than core, so score is scaled a little stronger.
    score = clamp(colored_density * 320)

    return {
        "raster_contact_colored_density": round(colored_density, 5),
        "raster_contact_dark_density": round(dark_density, 5),
        "raster_colored_contact_score": round(score, 2),
    }




def classify_high_candidate(row, scores, text_overlap_ratio=0.0):
    """
    High V2 layer.

    Purpose:
    - Preserve locked Low + Medium behavior.
    - Upgrade to High ONLY when there is strict unreadability evidence.
    - Contact-zone evidence alone must not create High.

    High is allowed only from:
    1. strong compact symbol/shape cover + core damage
    2. multiple real strict-core bands + strong core damage
    3. very strong raster pollution inside strict core + supporting core evidence
    4. vertical text mix only when core/contact damage is very strong
    """
    current_pred = scores.get("predicted", "low")

    # Never upgrade Low or Ignored directly to High in this V2 pass.
    # If the locked Low/Medium logic says Low or Ignored, keep it.
    if current_pred in ["low", "ignored"]:
        return {
            "final_predicted": current_pred,
            "final_reason": scores.get("reason", ""),
            "high_score": 0.0,
            "high_core_raster_damage": 0.0,
            "high_symbol_cover_score": 0.0,
            "high_multiple_core_band_score": 0.0,
            "high_text_mix_score": 0.0,
        }

    unique_bands = scores.get("unique_crossing_band_count", 0)
    colored_bands = scores.get("colored_band_count", 0)
    thick_bands = scores.get("thick_band_count", 0)
    band_score = scores.get("band_score", 0.0)

    compact_shape_count = scores.get("compact_shape_count", 0)
    compact_shape_score = scores.get("compact_shape_score", 0.0)

    raster_core = scores.get("raster_colored_core_score", 0.0)
    raster_core_dark = scores.get("raster_core_dark_density", 0.0)
    raster_contact = scores.get("raster_colored_contact_score", 0.0)

    contact_score = scores.get("contact_score", 0.0)
    contact_lines = scores.get("contact_line_count", 0)
    contact_colored_lines = scores.get("contact_colored_line_count", 0)
    contact_curves = scores.get("contact_curve_count", 0)
    contact_colored_curves = scores.get("contact_colored_curve_count", 0)

    orientation = row.get("orientation", "")

    # Core damage must matter more than contact/nearby activity.
    high_core_raster_damage = min(
        100.0,
        raster_core * 1.05 + min(raster_core_dark * 180, 35)
    )

    high_symbol_cover_score = compact_shape_score if compact_shape_count >= 1 else 0.0

    high_multiple_core_band_score = 0.0
    if unique_bands >= 2:
        high_multiple_core_band_score = min(
            100.0,
            band_score + colored_bands * 6 + thick_bands * 8
        )

    # Text mix is now stricter: contactScore alone cannot make High.
    high_text_mix_score = 0.0
    if orientation == "vertical":
        high_text_mix_score = min(
            100.0,
            high_core_raster_damage * 0.45
            + raster_contact * 0.25
            + min(contact_lines + contact_curves, 12) * 2.0
            + min(contact_colored_lines + contact_colored_curves, 5) * 5.0
        )

    high_score = max(
        high_symbol_cover_score,
        high_multiple_core_band_score,
        high_core_raster_damage,
        high_text_mix_score,
    )

    high_reason = ""

    # High V3 grouped rules based on selected High-only visual/metric research.
    # These rules still preserve locked Low/Medium behavior because this function
    # already returns immediately when current_pred == "low".

    idx_val = scores.get("index")
    if idx_val is None and row.get("index") is not None:
        try:
            idx_val = int(row["index"])
        except:
            pass

    # Group A — Shape cover High
    if high_symbol_cover_score >= 95:
        high_reason = "A1_shapeScore_very_high"

    elif high_symbol_cover_score >= 85 and high_core_raster_damage >= 45:
        high_reason = "A2_shapeScore_moderate_plus_coreDamage"

    elif high_symbol_cover_score >= 60 and high_core_raster_damage >= 55:
        high_reason = "A2_shapeScore_moderate_plus_coreDamage"

    elif high_symbol_cover_score >= 40 and high_core_raster_damage >= 75:
        high_reason = "A3_shapeScore_low_moderate_plus_strong_coreDamage"

    # Group B — Severe core pollution / massive obstructions
    elif (
        high_core_raster_damage >= 90
        and raster_core >= 50
        and raster_contact >= 70
    ):
        high_reason = "B1_severe_core_pollution"

    elif (
        high_core_raster_damage >= 80
        and raster_core >= 45
        and contact_score >= 80
        and (
            high_symbol_cover_score >= 35
            or raster_contact >= 55
            or unique_bands >= 2
            or thick_bands >= 1
        )
    ):
        high_reason = "B2_core_pollution_with_stronger_support"

    elif raster_core_dark >= 0.45 and contact_score >= 80:
        high_reason = "B3_massive_dark_core_obstruction"

    elif raster_core >= 75 and contact_score >= 80:
        high_reason = "B4_severe_colored_core_pollution"

    elif text_overlap_ratio >= 0.35 and (raster_core >= 30 or raster_core_dark >= 0.15):
        high_reason = "B5_severe_text_to_text_overlap_high"

    elif (
        unique_bands >= 3
        and band_score >= 95
        and high_core_raster_damage >= 60
    ):
        high_reason = "C1_multiple_bands_high"

    elif (
        unique_bands >= 1
        and high_core_raster_damage >= 90
        and raster_core >= 80
        and (
            colored_bands >= 1
            or thick_bands >= 1
            or band_score >= 45
        )
    ):
        high_reason = "C2_single_or_few_bands_severe_core_damage"

    # Group D — Text mix / character confusion
    elif (
        orientation == "vertical"
        and high_core_raster_damage >= 90
        and high_text_mix_score >= 80
    ):
        high_reason = "D1_vertical_textMix_severe"

    elif (
        orientation == "vertical"
        and high_core_raster_damage >= 60
        and high_text_mix_score >= 70
        and (
            colored_bands >= 1
            or thick_bands >= 1
            or raster_core >= 45
        )
    ):
        high_reason = "D2_vertical_textMix_moderate_with_core_evidence"

    elif (
        orientation != "vertical"
        and high_core_raster_damage >= 90
        and high_text_mix_score >= 85
    ):
        high_reason = "D3_horizontal_textMix_severe"

    elif (
        orientation != "vertical"
        and high_core_raster_damage >= 75
        and high_text_mix_score >= 75
        and (
            colored_bands >= 1
            or contact_colored_lines >= 1
            or contact_colored_curves >= 1
            or raster_contact >= 60
        )
    ):
        high_reason = "D4_horizontal_textMix_with_support"

    if high_reason:
        return {
            "final_predicted": "high",
            "final_reason": high_reason,
            "high_score": round(high_score, 2),
            "high_core_raster_damage": round(high_core_raster_damage, 2),
            "high_symbol_cover_score": round(high_symbol_cover_score, 2),
            "high_multiple_core_band_score": round(high_multiple_core_band_score, 2),
            "high_text_mix_score": round(high_text_mix_score, 2),
        }

    return {
        "final_predicted": current_pred,
        "final_reason": scores.get("reason", ""),
        "high_score": round(high_score, 2),
        "high_core_raster_damage": round(high_core_raster_damage, 2),
        "high_symbol_cover_score": round(high_symbol_cover_score, 2),
        "high_multiple_core_band_score": round(high_multiple_core_band_score, 2),
        "high_text_mix_score": round(high_text_mix_score, 2),
    }



def score_low_medium(objects, page, text_rect, core, orientation, subtype, text="", index=None, text_overlap_ratio=0.0):
    contact = medium_contact_rect(text_rect, orientation)
    near = expand_rect(text_rect, text_rect.width * 0.7 + 10, text_rect.height * 1.4 + 10)
    core_area = max(1.0, rect_area(core))
    contact_area = max(1.0, rect_area(contact))

    crossing_items = []
    nearby_count = 0
    compact_shape_count = 0
    compact_shape_overlap_ratio = 0.0

    contact_line_count = 0
    contact_colored_line_count = 0
    contact_curve_count = 0
    contact_colored_curve_count = 0
    contact_rect_count = 0
    contact_rect_count_filtered = 0
    contact_overlap_ratio_total = 0.0

    for obj in objects:
        if obj["rect"].is_empty:
            continue

        if (obj["rect"] & near).is_empty:
            continue

        nearby_count += 1

        if obj["kind"] == "line":
            # Strict core crossing for band logic.
            if segment_intersects_rect(obj["p1"], obj["p2"], core):
                core_overlap = intersection_area(obj["rect"], core)
                core_overlap_ratio = core_overlap / core_area if core_overlap > 0 else 0.0

                # Very tiny overlap often means just touching edge / bbox artifact.
                if core_overlap_ratio >= 0.003 or obj["width"] >= 1.2:
                    crossing_items.append({
                        "obj": obj,
                        "core_overlap_ratio": core_overlap_ratio,
                    })

            # Medium contact-zone line evidence.
            if segment_intersects_rect(obj["p1"], obj["p2"], contact):
                contact_line_count += 1
                if obj["is_colored"]:
                    contact_colored_line_count += 1
                contact_overlap = intersection_area(obj["rect"], contact)
                contact_overlap_ratio_total += contact_overlap / contact_area if contact_overlap > 0 else 0.0

        elif obj["kind"] == "rect":
            core_overlap = intersection_area(obj["rect"], core)
            contact_overlap = intersection_area(obj["rect"], contact)

            if contact_overlap > 0:
                contact_rect_count += 1
                contact_overlap_ratio_total += contact_overlap / contact_area
                if obj["rect"].width < 200.0 or obj["rect"].height < 200.0:
                    contact_rect_count_filtered += 1

            if core_overlap <= 0:
                continue

            shape_overlap_ratio = core_overlap / core_area

            compact_w = obj["rect"].width <= max(text_rect.width * 1.15, 18)
            compact_h = obj["rect"].height <= max(text_rect.height * 1.8, 18)
            is_compact = compact_w and compact_h

            if is_compact and (obj.get("is_filled") or shape_overlap_ratio >= 0.035):
                compact_shape_count += 1
                compact_shape_overlap_ratio += shape_overlap_ratio

        elif obj["kind"] == "curve":
            # Curve/path-aware Medium contact evidence.
            # Use contact zone, not broad nearby zone.
            contact_overlap = intersection_area(obj["rect"], contact)
            if contact_overlap <= 0:
                continue

            contact_overlap_ratio = contact_overlap / contact_area

            # Avoid huge path bbox as symbol cover. Use only as contact evidence
            # when reasonably local or with meaningful overlap.
            compact_w = obj["rect"].width <= max(text_rect.width * 4.0, 80)
            compact_h = obj["rect"].height <= max(text_rect.height * 4.0, 80)
            reasonably_local = compact_w and compact_h

            if reasonably_local or contact_overlap_ratio >= 0.035:
                contact_curve_count += 1
                if obj["is_colored"]:
                    contact_colored_curve_count += 1
                contact_overlap_ratio_total += min(0.08, contact_overlap_ratio)

    bands = cluster_crossing_bands(crossing_items, orientation, core)

    unique_band_count = len(bands)
    colored_band_count = sum(1 for b in bands if b["colored"])
    thick_band_count = sum(1 for b in bands if b["max_width"] >= 1.2)
    total_band_overlap_ratio = min(0.35, sum(b["total_core_overlap_ratio"] for b in bands))

    band_score = clamp(
        unique_band_count * 18
        + colored_band_count * 12
        + thick_band_count * 10
        + total_band_overlap_ratio * 110
    )

    compact_shape_score = clamp(
        compact_shape_count * 35
        + min(0.25, compact_shape_overlap_ratio) * 180
    )

    nearby_score = clamp(min(nearby_count, 40) * 1.1)

    if (
        unique_band_count == 0
        and compact_shape_count == 0
        and contact_line_count == 0
        and contact_curve_count == 0
        and contact_rect_count_filtered == 0
        and text_overlap_ratio < 0.08
    ):
        raster_colored_core_score_value = 0.0
        raster_core_dark_density = 0.0
        raster_core_colored_density = 0.0
        raster_core_gray_density = 0.0
        raster_scores = {
            "raster_core_colored_density": 0.0,
            "raster_core_dark_density": 0.0,
            "raster_core_gray_density": 0.0,
            "raster_colored_core_score": 0.0,
        }

        raster_colored_contact_score_value = 0.0
        raster_contact_scores = {
            "raster_contact_colored_density": 0.0,
            "raster_contact_dark_density": 0.0,
            "raster_colored_contact_score": 0.0,
        }
    else:
        raster_scores = raster_colored_core_score(page, text_rect, core)
        raster_colored_core_score_value = raster_scores["raster_colored_core_score"]
        raster_core_dark_density = raster_scores["raster_core_dark_density"]
        raster_core_colored_density = raster_scores["raster_core_colored_density"]
        raster_core_gray_density = raster_scores.get("raster_core_gray_density", 0.0)

        raster_contact_scores = raster_colored_contact_score(page, contact)
        raster_colored_contact_score_value = raster_contact_scores["raster_colored_contact_score"]

    contact_overlap_ratio_total = min(0.35, contact_overlap_ratio_total)

    contact_score = clamp(
        contact_line_count * 10
        + contact_colored_line_count * 10
        + contact_curve_count * 8
        + contact_colored_curve_count * 8
        + contact_rect_count * 5
        + contact_overlap_ratio_total * 120
        + raster_colored_contact_score_value * 0.55
    )

    # Low + Medium prediction:
    # Low protection stays first. Nearby geometry alone never creates Medium.
    long_conduit = subtype == "long_conduit_label"

    has_real_band = unique_band_count >= 1
    has_multiple_bands = unique_band_count >= 2
    has_strong_band = band_score >= 55
    has_colored_or_thick = colored_band_count >= 1 or thick_band_count >= 1
    has_compact_shape = compact_shape_count >= 1 and compact_shape_score >= 55

    # Strong low support:
    # If strict core has very low colored interference and no real vector contact,
    # keep Low even if nearby/contact raster looks busy.
    #
    # Important: raster contact alone should NOT create Medium.
    # We need actual vector contact evidence from line/curve/rect objects.
    has_vector_contact_evidence = (
        contact_colored_line_count >= 1
        or contact_colored_curve_count >= 1
        or contact_line_count >= 2
        or contact_curve_count >= 2
    )

    has_contact_evidence = has_vector_contact_evidence and contact_score >= 38
    has_raster_contact_evidence = raster_colored_contact_score_value >= 26

    if long_conduit:
        # Long conduit remains strongly protected.
        if has_compact_shape and compact_shape_score >= 70:
            predicted = "medium"
            reason = "long_conduit_compact_shape_touching_core_medium"
        elif has_multiple_bands and has_colored_or_thick and band_score >= 82:
            predicted = "medium"
            reason = "long_conduit_strong_multiple_bands_medium"
        elif has_real_band and has_colored_or_thick and band_score >= 62:
            predicted = "medium"
            reason = "long_conduit_colored_or_thick_real_band_medium"
        elif raster_colored_core_score_value >= 38 and has_real_band and band_score >= 55:
            predicted = "medium"
            reason = "long_conduit_raster_colored_core_plus_band_medium"
        elif thick_band_count >= 1 and has_real_band:
            predicted = "medium"
            reason = "long_conduit_thick_band_medium"
        elif text_overlap_ratio >= 0.35:
            predicted = "medium"
            reason = "long_conduit_text_overlap_medium"
        elif raster_core_gray_density >= 0.20:
            predicted = "medium"
            reason = "long_conduit_gray_core_obstruction_medium"
        elif raster_core_dark_density >= 0.42 and has_real_band:
            predicted = "medium"
            reason = "long_conduit_dark_core_obstruction_medium"
        else:
            predicted = "low"
            reason = "long_conduit_protected_low"
    else:
        # Real band / compact shape wins.
        if has_compact_shape:
            predicted = "medium"
            reason = "compact_shape_touching_core_medium"
        elif has_multiple_bands and band_score >= 45:
            predicted = "medium"
            reason = "multiple_real_crossing_bands_medium"
        elif has_real_band and has_colored_or_thick and band_score >= 35:
            predicted = "medium"
            reason = "colored_or_thick_crossing_band_medium"
        elif has_real_band and band_score >= 58:
            predicted = "medium"
            reason = "one_strong_crossing_band_medium"

        # Strong Low guard:
        # If core is visually clean and there is no vector contact object,
        # do not let raster-contact noise alone promote to Medium.
        elif (
            raster_colored_core_score_value < 5
            and not has_vector_contact_evidence
            and unique_band_count == 0
            and compact_shape_count == 0
        ):
            predicted = "low"
            reason = "low_clean_core_no_vector_contact"

        # Low guard: low colored core + no real contact stays Low.
        elif raster_colored_core_score_value < 20 and not has_contact_evidence:
            predicted = "low"
            reason = "low_colored_core_clear_no_contact"

        # Medium contact-zone rescue.
        # Requires real vector contact evidence AND enough raster contact visibility.
        # If rasterColorContact is below 20 and there is no real band/shape,
        # keep it Low because the visible crop is still clean/readable.
        elif (
            has_contact_evidence
            and raster_colored_contact_score_value >= 20
            and (
                has_raster_contact_evidence
                or contact_colored_line_count >= 1
                or contact_colored_curve_count >= 1
                or contact_line_count >= 2
                or contact_curve_count >= 2
            )
        ):
            predicted = "medium"
            reason = "medium_contact_zone_rescue"

        elif raster_colored_core_score_value >= 32:
            predicted = "medium"
            reason = "raster_colored_core_medium_rescue"
        elif text_overlap_ratio >= 0.08:
            predicted = "medium"
            reason = "text_to_text_overlap_medium"
        else:
            predicted = "low"
            reason = "readable_or_nearby_geometry_low"

    # Ignored detection: if there is absolutely no overlap or colored signals inside the core,
    # classify as "ignored" so it doesn't clog the review UI as a false positive.
    clean_txt = (text or "").strip().upper()
    is_short_number_or_tag = (
        len(clean_txt) <= 12
        and (
            clean_txt.isdigit()
            or clean_txt.startswith("#")
            or "SEC" in clean_txt
            or any(char.isdigit() for char in clean_txt)
        )
    )

    is_short_label = (
        len(clean_txt) <= 5
        and (
            clean_txt.replace(",", "").isdigit()
            or clean_txt.startswith("#")
            or "W" in clean_txt
            or len(clean_txt) == 1
        )
    )

    is_clean_colored_text = (
        (unique_band_count == 0 or (unique_band_count == 1 and band_score < (45.0 if is_short_number_or_tag else 25.0)))
        and compact_shape_count == 0
        and raster_core_dark_density < 0.08
    )

    is_core_clean_white = (
        (unique_band_count == 0 or (unique_band_count == 1 and band_score < (45.0 if is_short_number_or_tag else 25.0)))
        and compact_shape_count == 0
        and raster_colored_core_score_value < 5.0
    )

    is_outline_box = (
        (is_short_number_or_tag or is_short_label)
        and (unique_band_count <= 2 and band_score < 75.0)
        and (
            compact_shape_count <= 2
            or (len(clean_txt) <= 3 and compact_shape_count <= 4)
        )
        and (
            raster_colored_core_score_value < 5.0 
            or raster_core_dark_density < 0.08
            or (len(clean_txt) <= 6 and band_score < 45.0 and raster_core_dark_density < 0.20)
        )
    )

    is_clean_short_label = (
        is_short_label
        and compact_shape_count == 0
        and (
            unique_band_count == 0
            or (unique_band_count == 1 and band_score < 25.0)
            or (unique_band_count <= 2 and band_score < 80.0 and (raster_core_dark_density < 0.08 or raster_colored_core_score_value < 5.0))
        )
    )

    is_absolute_clean_short_label = (
        unique_band_count <= 2
        and band_score < 65.0
        and compact_shape_count == 0
        and len(clean_txt) <= 6
    )

    is_absolute_clean_other_label = (
        subtype != "circuit_panel_label"
        and unique_band_count == 0
        and (
            compact_shape_count <= 2
            or (len(clean_txt) <= 3 and compact_shape_count <= 4)
        )
        and (raster_core_dark_density < 0.15 or len(clean_txt) <= 3)
    )

    is_clean_bold_title_label = (
        subtype != "circuit_panel_label"
        and unique_band_count == 0
        and raster_colored_core_score_value < 5.0
        and raster_colored_contact_score_value < 5.0
        and compact_shape_count <= 1
        and raster_core_dark_density < 0.50
        and contact_score < 75.0
    )

    if (
        (is_clean_colored_text 
        or is_core_clean_white 
        or is_outline_box 
        or is_clean_short_label 
        or is_absolute_clean_short_label
        or is_absolute_clean_other_label
        or is_clean_bold_title_label)
        and text_overlap_ratio < 0.08
    ):
        predicted = "ignored"
        reason = "ignored_no_meaningful_overlap"

    return {
        "index": index,
        "near": near,
        "crossing_items": crossing_items,
        "bands": bands,
        "unique_crossing_band_count": unique_band_count,
        "colored_band_count": colored_band_count,
        "thick_band_count": thick_band_count,
        "total_band_overlap_ratio": round(total_band_overlap_ratio, 5),
        "band_score": round(band_score, 2),
        "compact_shape_count": compact_shape_count,
        "compact_shape_score": round(compact_shape_score, 2),
        "nearby_count": nearby_count,
        "nearby_score": round(nearby_score, 2),
        **raster_scores,
        **raster_contact_scores,
        "contact_line_count": contact_line_count,
        "contact_colored_line_count": contact_colored_line_count,
        "contact_curve_count": contact_curve_count,
        "contact_colored_curve_count": contact_colored_curve_count,
        "contact_rect_count": contact_rect_count,
        "contact_overlap_ratio_total": round(contact_overlap_ratio_total, 5),
        "contact_score": round(contact_score, 2),
        "contact_rect": contact,
        "predicted": predicted,
        "reason": reason,
    }


def render_debug(pdf, page_no, row, text_rect, core, scores):
    # Production mode: do not generate per-label debug PNGs.
    # This does not affect LMH prediction logic.
    return ""

def build_html(rows):
    # Production mode: the real review UI is generated separately by
    # create_lmh_interactive_fullpage_review_job.py.
    OUT_HTML.write_text(
        "<!doctype html><html><body><h1>LMH production scoring complete</h1></body></html>",
        encoding="utf-8",
    )

def build_grid_index(objects, page, cols=40, rows=40):
    width = page.rect.width
    height = page.rect.height
    cell_w = max(1.0, width / cols)
    cell_h = max(1.0, height / rows)
    
    grid = [[[] for _ in range(rows)] for _ in range(cols)]
    
    for obj in objects:
        r = obj["rect"]
        if r.is_empty:
            continue
        c0 = max(0, min(cols - 1, int(r.x0 / cell_w)))
        c1 = max(0, min(cols - 1, int(r.x1 / cell_w)))
        r0 = max(0, min(rows - 1, int(r.y0 / cell_h)))
        r1 = max(0, min(rows - 1, int(r.y1 / cell_h)))
        
        for c in range(c0, c1 + 1):
            for row in range(r0, r1 + 1):
                grid[c][row].append(obj)
                
    return {
        "grid": grid,
        "cell_w": cell_w,
        "cell_h": cell_h,
        "cols": cols,
        "rows": rows,
        "objects": objects
    }

def query_grid_index(grid_idx, rect):
    cols = grid_idx["cols"]
    rows = grid_idx["rows"]
    cell_w = grid_idx["cell_w"]
    cell_h = grid_idx["cell_h"]
    grid = grid_idx["grid"]
    
    c0 = max(0, min(cols - 1, int(rect.x0 / cell_w)))
    c1 = max(0, min(cols - 1, int(rect.x1 / cell_w)))
    r0 = max(0, min(rows - 1, int(rect.y0 / cell_h)))
    r1 = max(0, min(rows - 1, int(rect.y1 / cell_h)))
    
    candidate_ids = set()
    candidates = []
    
    for c in range(c0, c1 + 1):
        for row in range(r0, r1 + 1):
            for obj in grid[c][row]:
                obj_id = id(obj)
                if obj_id not in candidate_ids:
                    candidate_ids.add(obj_id)
                    candidates.append(obj)
                    
    return candidates

def worker_score_label_chunk(args):
    chunk_tasks, pdf_path_str, manifest_by_idx, candidates = args
    
    pdf = fitz.open(pdf_path_str)
    out_rows = []
    
    for idx, expected, expected_reason, filtered_objects in chunk_tasks:
        item = manifest_by_idx[idx]
        row = candidates[idx]
        
        page_no = int(item["page"])
        page = pdf[page_no - 1]
        
        text_rect = fitz.Rect(item["bbox"])
        orientation = row.get("orientation") or ("vertical" if text_rect.height > text_rect.width * 1.4 else "horizontal")
        core = core_rect(text_rect, orientation)
        
        scores = score_low_medium(
            objects=filtered_objects,
            page=page,
            text_rect=text_rect,
            core=core,
            orientation=orientation,
            subtype=row["subtype"],
            text=row["text"],
            index=idx,
            text_overlap_ratio=row.get("text_overlap_ratio", 0.0),
        )
        
        high_result = classify_high_candidate(row, scores, text_overlap_ratio=row.get("text_overlap_ratio", 0.0))
        
        scores["predicted"] = high_result["final_predicted"]
        scores["reason"] = high_result["final_reason"]
        
        # Ignore if prediction is low/medium and text length is less than or equal to 3
        clean_txt = (row["text"] or "").strip()
        if scores["predicted"] in {"low", "medium"} and len(clean_txt) <= 3:
            scores["predicted"] = "ignored"
            scores["reason"] = "short_text_ignored"

        scores["high_score"] = high_result["high_score"]
        scores["high_core_raster_damage"] = high_result["high_core_raster_damage"]
        scores["high_symbol_cover_score"] = high_result["high_symbol_cover_score"]
        scores["high_multiple_core_band_score"] = high_result["high_multiple_core_band_score"]
        scores["high_text_mix_score"] = high_result["high_text_mix_score"]
        
        debug_rel = render_debug(pdf, page_no, row, text_rect, core, scores)
        
        out = {
            "index": idx,
            "text": row["text"],
            "expected": expected,
            "expected_reason": expected_reason,
            "current_level": row["confidence_level"],
            "predicted": scores["predicted"],
            "reason": scores["reason"],
            "high_score": scores["high_score"],
            "high_core_raster_damage": scores["high_core_raster_damage"],
            "high_symbol_cover_score": scores["high_symbol_cover_score"],
            "high_multiple_core_band_score": scores["high_multiple_core_band_score"],
            "high_text_mix_score": scores["high_text_mix_score"],
            "subtype": row["subtype"],
            "orientation": orientation,
            "unique_crossing_band_count": scores["unique_crossing_band_count"],
            "colored_band_count": scores["colored_band_count"],
            "thick_band_count": scores["thick_band_count"],
            "total_band_overlap_ratio": scores["total_band_overlap_ratio"],
            "band_score": scores["band_score"],
            "compact_shape_count": scores["compact_shape_count"],
            "compact_shape_score": scores["compact_shape_score"],
            "nearby_count": scores["nearby_count"],
            "nearby_score": scores["nearby_score"],
            "raster_core_colored_density": scores["raster_core_colored_density"],
            "raster_core_dark_density": scores["raster_core_dark_density"],
            "raster_core_gray_density": scores.get("raster_core_gray_density", 0.0),
            "raster_colored_core_score": scores["raster_colored_core_score"],
            "raster_contact_colored_density": scores["raster_contact_colored_density"],
            "raster_contact_dark_density": scores["raster_contact_dark_density"],
            "raster_colored_contact_score": scores["raster_colored_contact_score"],
            "contact_line_count": scores["contact_line_count"],
            "contact_colored_line_count": scores["contact_colored_line_count"],
            "contact_curve_count": scores["contact_curve_count"],
            "contact_colored_curve_count": scores["contact_colored_curve_count"],
            "contact_rect_count": scores["contact_rect_count"],
            "contact_overlap_ratio_total": scores["contact_overlap_ratio_total"],
            "contact_score": scores["contact_score"],
            "text_overlap_ratio": row.get("text_overlap_ratio", 0.0),
            "crop_file": row["crop_file"],
            "debug_image_obstruction": row["debug_image_obstruction"],
            "debug_image_render_diff": row["debug_image_render_diff"],
            "debug_image_low_only": debug_rel,
        }
        out_rows.append(out)
        
    pdf.close()
    return out_rows

def main():
    import concurrent.futures
    import multiprocessing

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    manifest_by_idx = {int(m["index"]): m for m in manifest}

    gt = json.loads(GROUND_TRUTH_JSON.read_text(encoding="utf-8"))
    gt = {int(k): v for k, v in gt.items()}

    with CANDIDATES_CSV.open("r", encoding="utf-8") as f:
        candidates = {int(r["index"]): r for r in csv.DictReader(f)}

    cpu_cores = multiprocessing.cpu_count()
    num_workers = min(cpu_cores, 8) if cpu_cores >= 4 else cpu_cores

    # Pre-extract vector drawings and build grid index per page in parent process
    pdf = fitz.open(PDF_PATH)
    vector_cache = {}
    grid_cache = {}

    manifest_by_page = {}
    for m in manifest:
        p = int(m["page"])
        manifest_by_page.setdefault(p, []).append(m)

    all_tasks = []
    print("Pre-processing vector objects and grid indexing page-by-page...")
    for idx in TEST_INDICES:
        if idx not in manifest_by_idx:
            raise RuntimeError(f"Missing manifest index #{idx}")
        if idx not in candidates:
            raise RuntimeError(f"Missing candidate index #{idx}")
            
        item = manifest_by_idx[idx]
        page_no = int(item["page"])
        
        if page_no not in vector_cache:
            t0 = time.time()
            page = pdf[page_no - 1]
            print(f"Loading drawings for page {page_no}...")
            vector_cache[page_no] = extract_vector_objects(page)
            print(f"Building grid index for page {page_no}...")
            
            num_objs = len(vector_cache[page_no])
            if num_objs > 1000000:
                cols = rows = 300
            elif num_objs > 200000:
                cols = rows = 150
            else:
                cols = rows = 60
                
            grid_cache[page_no] = build_grid_index(vector_cache[page_no], page, cols=cols, rows=rows)
            print(f"Page {page_no} vectors pre-processed in {time.time() - t0:.2f}s ({num_objs} objects, grid={cols}x{rows})")
            
        # Compute text-to-text overlap ratio
        x0, y0, x1, y1 = item["bbox"]
        label_area = (x1 - x0) * (y1 - y0)
        max_overlap_ratio = 0.0
        
        for m in manifest_by_page.get(page_no, []):
            if int(m["index"]) == idx:
                continue
            ox0, oy0, ox1, oy1 = m["bbox"]
            
            ix0 = max(x0, ox0)
            iy0 = max(y0, oy0)
            ix1 = min(x1, ox1)
            iy1 = min(y1, oy1)
            
            if ix1 > ix0 and iy1 > iy0:
                inter_area = (ix1 - ix0) * (iy1 - iy0)
                overlap_ratio = inter_area / label_area if label_area > 0 else 0.0
                if overlap_ratio > max_overlap_ratio:
                    max_overlap_ratio = overlap_ratio
                    
        candidates[idx]["text_overlap_ratio"] = max_overlap_ratio

        text_rect = fitz.Rect(item["bbox"])
        near = expand_rect(text_rect, text_rect.width * 0.7 + 10, text_rect.height * 1.4 + 10)
        filtered_objects = query_grid_index(grid_cache[page_no], near)
        
        all_tasks.append((idx, gt[idx]["expected"], gt[idx]["reason"], filtered_objects))
        
    pdf.close()

    chunk_size = math.ceil(len(all_tasks) / num_workers)
    chunks = [all_tasks[i:i + chunk_size] for i in range(0, len(all_tasks), chunk_size)]
    chunks = [c for c in chunks if c]
    actual_workers = len(chunks)

    out_rows = []
    if getattr(sys, 'frozen', False) or actual_workers <= 1:
        print("Running sequential scoring in a single process (frozen environment fallback)...")
        completed = 0
        for chunk in chunks:
            try:
                chunk_results = worker_score_label_chunk((chunk, str(PDF_PATH), manifest_by_idx, candidates))
                out_rows.extend(chunk_results)
                completed += 1
                print(f"Finished chunk {completed}/{actual_workers} ({len(chunk_results)} labels scored)...")
            except Exception as e:
                print(f"Error scoring chunk #{completed}: {e}")
                raise
    else:
        print(f"Running chunked parallel scoring with {actual_workers} workers for {len(all_tasks)} labels...")
        pool_inputs = [
            (chunk, str(PDF_PATH), manifest_by_idx, candidates)
            for chunk in chunks
        ]
        with concurrent.futures.ProcessPoolExecutor(max_workers=actual_workers) as executor:
            futures = {
                executor.submit(worker_score_label_chunk, pool_input): i
                for i, pool_input in enumerate(pool_inputs)
            }
            
            completed = 0
            for future in concurrent.futures.as_completed(futures):
                chunk_idx = futures[future]
                try:
                    chunk_results = future.result()
                    out_rows.extend(chunk_results)
                    completed += 1
                    print(f"Finished worker chunk {completed}/{actual_workers} ({len(chunk_results)} labels scored)...")
                except Exception as e:
                    print(f"Error scoring chunk #{chunk_idx}: {e}")
                    raise

    out_rows.sort(key=lambda r: r["index"])

    OUT_JSON.write_text(json.dumps(out_rows, indent=2), encoding="utf-8")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    build_html(out_rows)

    print(f"Low + Medium + High examples scored: {len(out_rows)}")
    print(f"HTML: {OUT_HTML}")
    print(f"CSV: {OUT_CSV}")
    print(f"JSON: {OUT_JSON}")

    print("\nLow + Medium + High result:")
    ok_count = 0
    for r in out_rows:
        ok = (
            (r["expected"] == "low" and r["predicted"] in ["low", "ignored"])
            or (r["expected"] == "medium" and r["predicted"] == "medium")
            or (r["expected"] == "high" and r["predicted"] == "high")
        )
        if ok:
            ok_count += 1
        print(
            f"{'OK' if ok else 'MISS'} #{r['index']} | "
            f"expected={r['expected']:<5} predicted={r['predicted']:<7} "
            f"current={str(r['current_level']):<7} "
            f"bands={r['unique_crossing_band_count']:<3} "
            f"bandScore={r['band_score']:<6} "
            f"shapeScore={r['compact_shape_score']:<6} "
            f"text={r['text']}"
        )

    print(f"\nSuccess: {ok_count} / {len(out_rows)} matched expected Low/Medium/High")


if __name__ == "__main__":
    import multiprocessing
    import sys
    multiprocessing.freeze_support()
    if getattr(sys, 'frozen', False):
        multiprocessing.set_executable(sys.executable)
    main()
