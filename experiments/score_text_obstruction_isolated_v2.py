import csv
import json
from pathlib import Path


ROOT = Path("output/text_crops")
INPUT_JSON = ROOT / "obstruction_isolated_scores.json"
OUT_CSV = ROOT / "obstruction_isolated_v2_scores.csv"
OUT_JSON = ROOT / "obstruction_isolated_v2_scores.json"


def clamp(v, lo=0.0, hi=100.0):
    return max(lo, min(hi, float(v)))


def classify_expected(row):
    expected = row["expected"]
    subtype = row["subtype"]

    if expected == "clean":
        return "clean"

    if subtype == "symbol_covering_strong":
        return "symbol_covering_strong"

    if subtype == "symbol_covering_low_conf":
        return "symbol_covering_low_conf"

    return "positive_other"


def recalc_v2(row):
    """
    V2 principle:
    - Expanded-area obstruction alone is weak evidence.
    - Exact danger/text-zone foreign pixels are stronger evidence.
    - Symbol-covering cases need occlusion/color evidence, but should not be forced blindly.
    - Crowding is mainly useful for vertical labels.
    """

    orientation = row["orientation"]

    crossing = float(row["crossing_stroke_score"])
    occlusion = float(row["occlusion_blob_score"])
    colored = float(row["colored_overlap_score"])
    crowding = float(row["crowding_score"])

    danger_foreign = float(row.get("danger_foreign_density", 0))
    text_foreign = float(row.get("text_foreign_density", 0))
    expanded_foreign = float(row.get("expanded_foreign_density", 0))

    danger_colored = float(row.get("danger_foreign_colored_density", 0))
    text_colored = float(row.get("text_foreign_colored_density", 0))
    expanded_colored = float(row.get("expanded_foreign_colored_density", 0))

    max_area = float(row.get("max_component_area_ratio", 0))
    max_thick = float(row.get("max_component_thickness_ratio", 0))
    touching_count = int(row.get("touching_component_count", 0))

    longest_row = int(row.get("longest_row_band", 0))
    longest_col = int(row.get("longest_col_band", 0))

    is_vertical = orientation == "vertical"

    # ----------------------------
    # Character-core obstruction
    # ----------------------------
    # This is the key new stricter evidence.
    core_evidence = (
        danger_foreign * 180
        + text_foreign * 140
        + danger_colored * 260
        + text_colored * 220
    )

    character_core_score = clamp(core_evidence)

    # ----------------------------
    # Crossing stroke v2
    # ----------------------------
    if is_vertical:
        has_crossing_band = longest_col >= 2
    else:
        has_crossing_band = longest_row >= 2

    if has_crossing_band and danger_foreign >= 0.025:
        crossing_v2 = crossing
    elif has_crossing_band and danger_colored >= 0.015:
        crossing_v2 = crossing * 0.85
    else:
        crossing_v2 = crossing * 0.25

    crossing_v2 = clamp(crossing_v2)

    # ----------------------------
    # Occlusion v2
    # ----------------------------
    # Do not accept a large component unless it actually has some text-core/danger evidence.
    has_occlusion_geometry = (
        max_area >= 0.10 or
        max_thick >= 0.45 or
        touching_count >= 2
    )

    has_core_touch = (
        text_foreign >= 0.012 or
        danger_foreign >= 0.025 or
        text_colored >= 0.008 or
        danger_colored >= 0.012
    )

    if has_occlusion_geometry and has_core_touch:
        occlusion_v2 = occlusion
    elif has_occlusion_geometry and expanded_foreign >= 0.08:
        occlusion_v2 = occlusion * 0.55
    else:
        occlusion_v2 = occlusion * 0.20

    occlusion_v2 = clamp(occlusion_v2)

    # ----------------------------
    # Colored overlap v2
    # ----------------------------
    # Colored pixels outside text are weak unless they enter danger/text zone.
    colored_v2 = (
        danger_colored * 360
        + text_colored * 280
        + min(expanded_colored, 0.08) * 80
    )
    colored_v2 = clamp(colored_v2)

    # ----------------------------
    # Crowding v2
    # ----------------------------
    if is_vertical:
        crowding_v2 = clamp(crowding * 0.95)
    else:
        # Horizontal labels: crowding alone caused false positives.
        if danger_foreign >= 0.025 or text_foreign >= 0.012:
            crowding_v2 = clamp(crowding * 0.55)
        else:
            crowding_v2 = clamp(crowding * 0.18)

    # ----------------------------
    # Final v2
    # ----------------------------
    signals = [
        crossing_v2,
        occlusion_v2,
        colored_v2,
        crowding_v2,
        character_core_score,
    ]

    base = max(signals)
    second = sorted(signals, reverse=True)[1]

    final_v2 = clamp(base + second * 0.10)

    # Conservative downgrade:
    # If there is almost no text-core evidence, avoid high score from expanded geometry only.
    if (
        text_foreign < 0.006
        and danger_foreign < 0.012
        and text_colored < 0.006
        and danger_colored < 0.006
        and not is_vertical
    ):
        final_v2 = min(final_v2, 42.0)

    return {
        **row,
        "character_core_score": round(character_core_score, 2),
        "crossing_stroke_score_v2": round(crossing_v2, 2),
        "occlusion_blob_score_v2": round(occlusion_v2, 2),
        "colored_overlap_score_v2": round(colored_v2, 2),
        "crowding_score_v2": round(crowding_v2, 2),
        "final_score_v1": row["final_score"],
        "final_score_v2": round(final_v2, 2),
        "expected_group": classify_expected(row),
    }


def main():
    rows = json.loads(INPUT_JSON.read_text(encoding="utf-8"))
    out_rows = [recalc_v2(r) for r in rows]
    out_rows.sort(key=lambda r: r["final_score_v2"], reverse=True)

    OUT_JSON.write_text(json.dumps(out_rows, indent=2), encoding="utf-8")

    fieldnames = [
        "index",
        "text",
        "expected",
        "subtype",
        "expected_group",
        "orientation",
        "final_score_v1",
        "final_score_v2",
        "character_core_score",
        "crossing_stroke_score_v2",
        "occlusion_blob_score_v2",
        "colored_overlap_score_v2",
        "crowding_score_v2",
        "text_foreign_density",
        "danger_foreign_density",
        "expanded_foreign_density",
        "text_foreign_colored_density",
        "danger_foreign_colored_density",
        "expanded_foreign_colored_density",
        "max_component_area_ratio",
        "max_component_thickness_ratio",
        "touching_component_count",
        "debug_image",
    ]

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{k: r.get(k) for k in fieldnames} for r in out_rows])

    print(f"V2 rows scored: {len(out_rows)}")
    print(f"CSV: {OUT_CSV}")
    print(f"JSON: {OUT_JSON}")

    print("\nTop 30 by final_score_v2:")
    for r in out_rows[:30]:
        print(
            f"#{r['index']:>3} | {r['expected']:<10} | {r['subtype']:<24} | "
            f"v1={str(r['final_score_v1']):>6} | "
            f"v2={r['final_score_v2']:>6} | "
            f"core={r['character_core_score']:>6} | "
            f"cross={r['crossing_stroke_score_v2']:>6} | "
            f"occ={r['occlusion_blob_score_v2']:>6} | "
            f"color={r['colored_overlap_score_v2']:>6} | "
            f"crowd={r['crowding_score_v2']:>6} | "
            f"text={r['text']}"
        )

    print("\nBottom 25 by final_score_v2:")
    for r in out_rows[-25:]:
        print(
            f"#{r['index']:>3} | {r['expected']:<10} | {r['subtype']:<24} | "
            f"v1={str(r['final_score_v1']):>6} | "
            f"v2={r['final_score_v2']:>6} | "
            f"core={r['character_core_score']:>6} | "
            f"cross={r['crossing_stroke_score_v2']:>6} | "
            f"occ={r['occlusion_blob_score_v2']:>6} | "
            f"color={r['colored_overlap_score_v2']:>6} | "
            f"crowd={r['crowding_score_v2']:>6} | "
            f"text={r['text']}"
        )

    clean = [r for r in out_rows if r["expected"] == "clean"]
    pos = [r for r in out_rows if r["expected"] == "overlapped"]

    print("\nQuick separation check:")
    print(f"Clean >= 70: {sum(r['final_score_v2'] >= 70 for r in clean)} / {len(clean)}")
    print(f"Positive >= 70: {sum(r['final_score_v2'] >= 70 for r in pos)} / {len(pos)}")
    print(f"Clean >= 50: {sum(r['final_score_v2'] >= 50 for r in clean)} / {len(clean)}")
    print(f"Positive >= 50: {sum(r['final_score_v2'] >= 50 for r in pos)} / {len(pos)}")


if __name__ == "__main__":
    main()
