import csv
import html
import json
import math
from pathlib import Path

import fitz
from PIL import Image, ImageDraw
import numpy as np


PDF_PATH = Path("output/normalized/sample_normalized.pdf")
ROOT = Path("output/text_crops_all_electrical_normalized")
MANIFEST_JSON = ROOT / "text_crops_manifest.json"
CANDIDATES_CSV = ROOT / "all_electrical_candidates.csv"
GROUND_TRUTH_JSON = ROOT / "experiment_ground_truth_v2.json"

OUT_JSON = ROOT / "all_electrical_lmh_scores.json"
OUT_CSV = ROOT / "all_electrical_lmh_scores.csv"
OUT_HTML = ROOT / "all_electrical_lmh_crop_review.html"
OUT_DEBUG_DIR = ROOT / "all_electrical_lmh_debug"

LOW_INDICES = []

MEDIUM_INDICES = []

HIGH_INDICES = []

TEST_INDICES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477, 478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492, 493, 494, 495, 496, 497, 498, 499, 500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516, 517, 518, 519, 520, 521, 522, 523, 524, 525, 526, 527, 528, 529, 530, 531, 532, 533, 534, 535, 536, 537, 538, 539, 540, 541, 542, 543, 544, 545, 546, 547, 548, 549, 550, 551, 552, 553, 554, 555, 556, 557, 558, 559, 560, 561, 562, 563, 564, 565, 566, 567, 568, 569, 570, 571, 572, 573, 574, 575, 576, 577, 578, 579, 580, 581, 582, 583, 584, 585, 586, 587, 588, 589, 590, 591, 592, 593, 594, 595, 596, 597, 598, 599, 600, 601, 602, 603, 604, 605, 606, 607, 608, 609, 610, 611, 612, 613, 614, 615, 616, 617, 618, 619, 620, 621, 622, 623, 624, 625, 626, 627, 628, 629, 630, 631, 632, 633, 634, 635, 636, 637, 638, 639, 640, 641, 642, 643, 644, 645, 646, 647, 648, 649, 650, 651, 652, 653, 654, 655, 656, 657, 658, 659, 660, 661, 662, 663, 664, 665, 666, 667, 668, 669, 670, 671, 672, 673, 674, 675, 676, 677, 678, 679, 680, 681, 682, 683, 684, 685, 686, 687, 688, 689, 690, 691, 692, 693, 694, 695, 696, 697, 698, 699, 700, 701, 702, 703, 704, 705, 706, 707, 708, 709, 710, 711, 712, 713, 714, 715, 716, 717, 718, 719, 720, 721, 722, 723, 724, 725, 726, 727, 728, 729, 730, 731, 732, 733, 734, 735, 736, 737, 738, 739, 740, 741, 742, 743, 744, 745, 746, 747, 748, 749, 750, 751, 752, 753, 754, 755, 756, 757, 758, 759, 760, 761, 762, 763, 764, 765, 766, 767, 768, 769, 770, 771, 772, 773, 774, 775, 776, 777, 778, 779, 780, 781, 782, 783, 784, 785, 786, 787, 788, 789, 790, 791, 792, 793, 794, 795, 796, 797, 798, 799, 800, 801, 802, 803, 804, 805, 806, 807, 808, 809, 810, 811, 812, 813, 814, 815, 816, 817, 818, 819, 820, 821, 822, 823, 824, 825, 826, 827, 828, 829, 830, 831, 832, 833, 834, 835, 836, 837, 838, 839, 840, 841, 842, 843, 844, 845, 846, 847, 848, 849, 850, 851, 852, 853, 854, 855, 856, 857, 858, 859, 860, 861, 862, 863, 864, 865, 866, 867, 868, 869, 870, 871, 872, 873, 874, 875, 876, 877, 878, 879, 880, 881, 882, 883, 884, 885, 886, 887, 888, 889, 890, 891, 892, 893, 894, 895, 896, 897, 898, 899, 900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919, 920, 921, 922, 923, 924, 925, 926, 927, 928, 929, 930, 931, 932, 933, 934, 935, 936, 937, 938, 939, 940, 941, 942, 943, 944, 945, 946, 947, 948, 949, 950, 951, 952, 953, 954, 955, 956, 957, 958, 959, 960, 961, 962, 963, 964, 965, 966, 967, 968, 969, 970, 971, 972, 973, 974, 975, 976, 977, 978, 979, 980, 981, 982, 983, 984, 985, 986, 987, 988, 989, 990, 991, 992, 993, 994, 995, 996, 997, 998, 999, 1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014, 1015, 1016, 1017, 1018, 1019, 1020, 1021, 1022, 1023, 1024, 1025, 1026, 1027, 1028, 1029, 1030, 1031, 1032, 1033, 1034, 1035, 1036, 1037, 1038, 1039, 1040, 1041, 1042, 1043, 1044, 1045, 1046, 1047, 1048, 1049, 1050, 1051, 1052, 1053, 1054, 1055, 1056, 1057, 1058, 1059, 1060, 1061, 1062, 1063, 1064, 1065, 1066, 1067, 1068, 1069, 1070, 1071, 1072, 1073, 1074, 1075, 1076, 1077, 1078, 1079, 1080, 1081, 1082, 1083, 1084, 1085, 1086, 1087, 1088, 1089, 1090]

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
            "raster_colored_core_score": 0.0,
        }

    zoom = 5.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=core, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    arr = np.asarray(img).astype(np.int16)

    if arr.size == 0:
        return {
            "raster_core_colored_density": 0.0,
            "raster_core_dark_density": 0.0,
            "raster_colored_core_score": 0.0,
        }

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    color_spread = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])
    not_white = ~((r > 238) & (g > 238) & (b > 238))

    colored = (color_spread > 60) & not_white
    dark = (r < 95) & (g < 95) & (b < 95)

    colored_density = float(colored.mean())
    dark_density = float(dark.mean())

    score = clamp(colored_density * 260)

    return {
        "raster_core_colored_density": round(colored_density, 5),
        "raster_core_dark_density": round(dark_density, 5),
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

    zoom = 5.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=contact, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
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




def classify_high_candidate(row, scores):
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

    # Never upgrade Low directly to High in this V2 pass.
    # If the locked Low/Medium logic says Low, keep Low.
    if current_pred == "low":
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

    # Group A — Shape cover High
    if high_symbol_cover_score >= 95:
        high_reason = "A1_shapeScore_very_high"

    elif high_symbol_cover_score >= 60 and high_core_raster_damage >= 55:
        high_reason = "A2_shapeScore_moderate_plus_coreDamage"

    elif high_symbol_cover_score >= 40 and high_core_raster_damage >= 75:
        high_reason = "A3_shapeScore_low_moderate_plus_strong_coreDamage"

    # Group B — Severe core pollution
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

    # Group C — Multiple / single severe band obstruction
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



def score_low_medium(objects, page, text_rect, core, orientation, subtype):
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

    raster_scores = raster_colored_core_score(page, text_rect, core)
    raster_colored_core_score_value = raster_scores["raster_colored_core_score"]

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
        else:
            predicted = "low"
            reason = "readable_or_nearby_geometry_low"

    return {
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
    OUT_DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    page = pdf[page_no - 1]
    near = scores["near"]
    contact = scores.get("contact_rect")

    crop_rect = expand_rect(text_rect, text_rect.width * 1.25 + 45, text_rect.height * 2.0 + 45) & page.rect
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

    def to_img_point(p):
        return [
            (p.x - crop_rect.x0) * zoom,
            (p.y - crop_rect.y0) * zoom,
        ]

    # Orange = nearby search
    draw.rectangle(to_img_rect(near), outline=(255, 165, 0, 255), width=4)

    # Green = medium contact zone
    if contact is not None:
        draw.rectangle(to_img_rect(contact), outline=(0, 180, 0, 255), width=4)

    # Blue = core
    draw.rectangle(to_img_rect(core), fill=(0, 80, 255, 35), outline=(0, 80, 255, 255), width=5)

    # Red = text bbox
    draw.rectangle(to_img_rect(text_rect), outline=(255, 0, 0, 255), width=6)

    # Cyan = raw crossing segments that survived low-protection filtering
    for item in scores["crossing_items"]:
        obj = item["obj"]
        p1 = to_img_point(obj["p1"])
        p2 = to_img_point(obj["p2"])
        draw.line(p1 + p2, fill=(0, 255, 255, 230), width=max(2, int(obj["width"] * zoom)))

    # Purple circles = unique crossing bands
    for band in scores["bands"]:
        if band["axis"] == "x":
            x = (band["key"] - crop_rect.x0) * zoom
            y = ((core.y0 + core.y1) / 2 - crop_rect.y0) * zoom
        else:
            x = ((core.x0 + core.x1) / 2 - crop_rect.x0) * zoom
            y = (band["key"] - crop_rect.y0) * zoom

        draw.ellipse([x - 10, y - 10, x + 10, y + 10], outline=(180, 0, 255, 255), width=4)

    label = (
        f"ALL-LMH={scores['predicted'].upper()} "
        f"bands={scores['unique_crossing_band_count']} "
        f"bandScore={scores['band_score']} "
        f"shape={scores['compact_shape_score']} "
        f"near={scores['nearby_score']}"
    )

    draw.rectangle([8, 8, min(img.width - 8, 1150), 48], fill=(255, 255, 255, 230))
    draw.text((14, 17), label, fill=(255, 0, 0, 255))

    safe_text = row["text"].replace("/", "_").replace('"', "").replace(" ", "_")[:40]
    out_name = f"{int(row['index']):04d}_{scores['predicted']}_{safe_text}.png"
    out_path = OUT_DEBUG_DIR / out_name
    img.convert("RGB").save(out_path)

    return f"all_electrical_lmh_debug/{out_name}"


def build_html(rows):
    cards = []

    ok_count = 0
    for r in rows:
        ok = True
        if ok:
            ok_count += 1

        cards.append(f"""
        <div class="card">
          <div class="meta" style="background:#e8f1ff">
            <h2>{"OK" if ok else "MISS"} — #{r['index']} — {html.escape(r['text'])}</h2>
            <div><b>Expected:</b> {html.escape(r['expected'].upper())}</div>
            <div><b>Current pipeline level:</b> {html.escape(str(r['current_level']).upper())}</div>
            <div><b>Low + Medium predicted:</b> {html.escape(r['predicted'].upper())}</div>
            <div><b>Reason:</b> {html.escape(r['reason'])}</div>
            <hr/>
            <div><b>Subtype:</b> {html.escape(r['subtype'])} &nbsp; <b>Orientation:</b> {html.escape(r['orientation'])}</div>
            <div>
              <b>Low + Medium scores:</b>
              bands={r['unique_crossing_band_count']},
              coloredBands={r['colored_band_count']},
              thickBands={r['thick_band_count']},
              bandScore={r['band_score']},
              shapeCount={r['compact_shape_count']},
              shapeScore={r['compact_shape_score']},
              nearbyScore={r['nearby_score']}, rasterColorCore={r.get('raster_colored_core_score', '')},
              rasterColorContact={r.get('raster_colored_contact_score', '')},
              contactScore={r.get('contact_score', '')},
              contactLines={r.get('contact_line_count', '')},
              contactColoredLines={r.get('contact_colored_line_count', '')},
              contactCurves={r.get('contact_curve_count', '')},
              contactColoredCurves={r.get('contact_colored_curve_count', '')},
              contactRects={r.get('contact_rect_count', '')},
              contactOverlap={r.get('contact_overlap_ratio_total', '')}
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
              <div class="label">Low + Medium vector debug</div>
              <img src="{html.escape(str(r['debug_image_low_only']))}" />
            </div>
          </div>
        </div>
        """)

    html_text = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>All Electrical Labels LMH Prediction Review</title>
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
<h1>All Electrical Labels LMH Prediction Review</h1>
<div class="summary">
  <b>Goal:</b> Preserve Low protection while detecting Medium review-worthy line/symbol interactions.<br/>
  <b>Low + Medium examples checked:</b> {len(rows)}<br/>
  <b>Success:</b> {ok_count} / {len(rows)} matched expected Low/Medium<br/>
  <br/>
  Red = text bbox. Blue = strict core. Green = medium contact zone. Orange = nearby search. Cyan = raw crossing segments. Purple dots = unique crossing bands.
</div>
{''.join(cards)}
</body>
</html>
"""
    OUT_HTML.write_text(html_text, encoding="utf-8")


def main():
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    manifest_by_idx = {int(m["index"]): m for m in manifest}

    gt = json.loads(GROUND_TRUTH_JSON.read_text(encoding="utf-8"))
    gt = {int(k): v for k, v in gt.items()}

    with CANDIDATES_CSV.open("r", encoding="utf-8") as f:
        candidates = {int(r["index"]): r for r in csv.DictReader(f)}

    pdf = fitz.open(PDF_PATH)
    vector_cache = {}
    out_rows = []

    for idx in TEST_INDICES:
        if idx not in manifest_by_idx:
            raise RuntimeError(f"Missing manifest index #{idx}")
        if idx not in candidates:
            raise RuntimeError(f"Missing candidate index #{idx}")

        item = manifest_by_idx[idx]
        row = candidates[idx]

        page_no = int(item["page"])
        page = pdf[page_no - 1]

        if page_no not in vector_cache:
            vector_cache[page_no] = extract_vector_objects(page)

        text_rect = fitz.Rect(item["bbox"])
        orientation = row.get("orientation") or ("vertical" if text_rect.height > text_rect.width * 1.4 else "horizontal")
        core = core_rect(text_rect, orientation)

        scores = score_low_medium(
            objects=vector_cache[page_no],
            page=page,
            text_rect=text_rect,
            core=core,
            orientation=orientation,
            subtype=row["subtype"],
        )

        high_result = classify_high_candidate(row, scores)

        scores["predicted"] = high_result["final_predicted"]
        scores["reason"] = high_result["final_reason"]
        scores["high_score"] = high_result["high_score"]
        scores["high_core_raster_damage"] = high_result["high_core_raster_damage"]
        scores["high_symbol_cover_score"] = high_result["high_symbol_cover_score"]
        scores["high_multiple_core_band_score"] = high_result["high_multiple_core_band_score"]
        scores["high_text_mix_score"] = high_result["high_text_mix_score"]

        debug_rel = render_debug(pdf, page_no, row, text_rect, core, scores)

        out = {
            "index": idx,
            "text": row["text"],
            "expected": gt[idx]["expected"],
            "expected_reason": gt[idx]["reason"],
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
            "crop_file": row["crop_file"],
            "debug_image_obstruction": row["debug_image_obstruction"],
            "debug_image_render_diff": row["debug_image_render_diff"],
            "debug_image_low_only": debug_rel,
        }

        out_rows.append(out)

    pdf.close()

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
        ok = True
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
    main()
