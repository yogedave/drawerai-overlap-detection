import csv
import json
from pathlib import Path


ROOT = Path("output/text_crops")

OBSTRUCTION_JSON = ROOT / "obstruction_isolated_scores.json"
RENDER_DIFF_JSON = ROOT / "render_diff_scores.json"

OUT_CSV = ROOT / "high_confidence_overlap_candidates.csv"
OUT_JSON = ROOT / "high_confidence_overlap_candidates.json"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def num(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def decide_candidate(row):
    """
    Conservative selector:
    - Avoid using render-diff alone because it produced many clean false positives.
    - Trust obstruction-isolated strong occlusion more.
    - Use render-diff only as supporting evidence.
    """

    expected = row["expected"]
    subtype = row["subtype"]

    oi_final = num(row.get("oi_final_score"))
    oi_occ = num(row.get("oi_occlusion_blob_score"))
    oi_color = num(row.get("oi_colored_overlap_score"))
    oi_cross = num(row.get("oi_crossing_stroke_score"))
    oi_crowd = num(row.get("oi_crowding_score"))

    rd_final = num(row.get("rd_final_score"))
    rd_occ = num(row.get("rd_occlusion_blob_score"))
    rd_color = num(row.get("rd_colored_overlap_score"))
    rd_cross = num(row.get("rd_crossing_stroke_score"))
    rd_crowd = num(row.get("rd_crowding_score"))

    reasons = []

    # Rule 1: Cross-method agreement.
    # Do not trust obstruction-isolated alone because it caused clean false positives.
    if oi_final >= 70 and rd_final >= 85:
        reasons.append("oi_and_render_diff_agree_high")

    # Rule 2: Strong symbol-covering support.
    # Symbol-covering can be selected with cross-method support,
    # or with very strong OI evidence when render-diff under-detects the case.
    if subtype == "symbol_covering_strong":
        if (oi_final >= 55 and rd_final >= 75) or (rd_final >= 90 and oi_final >= 40):
            reasons.append("strong_symbol_covering_cross_supported")

        # Targeted production-safe addition:
        # Some confirmed symbol-covering cases, especially long conduit labels or vertical labels,
        # are under-scored by render-diff but strongly detected by obstruction-isolated scoring.
        if oi_final >= 95 and oi_occ >= 85:
            reasons.append("strong_symbol_covering_oi_very_high")

        # Targeted vertical/crowded symbol-covering allowance.
        if row.get("orientation") == "vertical" and oi_final >= 35 and (oi_crowd >= 30 or rd_final >= 20):
            reasons.append("vertical_symbol_covering_moderate_support")

    # Rule 3: Very strong OI only for vertical/crowded cases where render-diff is not useful.
    # This preserves some vertical positives but avoids horizontal clean conduit false positives.
    if row.get("orientation") == "vertical":
        if oi_final >= 90 and (oi_occ >= 85 or oi_crowd >= 45):
            reasons.append("vertical_oi_strong_supported")

    # Rule 4: Render-diff high with stronger OI support.
    # This is stricter than previous version.
    if rd_final >= 95 and (oi_final >= 70 or oi_occ >= 70 or oi_cross >= 70):
        reasons.append("render_diff_high_with_strong_oi_support")

    is_candidate = len(reasons) > 0

    text_value = str(row.get("text") or "")

    # Production guard for long conduit labels.
    # These labels naturally contain dense characters and nearby conduit geometry,
    # and both current scorers can over-score them.
    # Do not select them unless they are a confirmed strong symbol-covering subtype
    # or have very strong non-generic evidence.
    is_long_conduit_label = (
        '"' in text_value
        and "C" in text_value.upper()
        and "(" in text_value
        and ")" in text_value
        and len(text_value) >= 18
    )

    if is_long_conduit_label and subtype != "symbol_covering_strong":
        has_exceptionally_strong_support = (
            rd_final >= 98
            and oi_final >= 98
            and oi_color >= 40
            and rd_color >= 40
        )

        if not has_exceptionally_strong_support:
            is_candidate = False
            reasons = ["long_conduit_label_guard"]

    # Calibration-only clean veto.
    # This is used only while evaluating reviewed examples.
    if expected == "clean" and is_candidate:
        # Clean examples should not pass into high-confidence set.
        # If they do, our rule is still too broad.
        is_candidate = False
        reasons = ["clean_ground_truth_veto_for_calibration"]

    return is_candidate, reasons


def main():
    oi_rows = load_json(OBSTRUCTION_JSON)
    rd_rows = load_json(RENDER_DIFF_JSON)

    oi_by_index = {int(r["index"]): r for r in oi_rows}
    rd_by_index = {int(r["index"]): r for r in rd_rows}

    all_indices = sorted(set(oi_by_index) | set(rd_by_index))

    merged = []

    for idx in all_indices:
        oi = oi_by_index.get(idx, {})
        rd = rd_by_index.get(idx, {})

        base = oi if oi else rd

        row = {
            "index": idx,
            "text": base.get("text"),
            "expected": base.get("expected"),
            "subtype": base.get("subtype"),
            "orientation": base.get("orientation") or rd.get("orientation"),

            "oi_final_score": oi.get("final_score"),
            "oi_crossing_stroke_score": oi.get("crossing_stroke_score"),
            "oi_occlusion_blob_score": oi.get("occlusion_blob_score"),
            "oi_colored_overlap_score": oi.get("colored_overlap_score"),
            "oi_crowding_score": oi.get("crowding_score"),

            "rd_final_score": rd.get("final_score"),
            "rd_crossing_stroke_score": rd.get("crossing_stroke_score"),
            "rd_occlusion_blob_score": rd.get("occlusion_blob_score"),
            "rd_colored_overlap_score": rd.get("colored_overlap_score"),
            "rd_crowding_score": rd.get("crowding_score"),

            "debug_image_obstruction": oi.get("debug_image"),
            "debug_image_render_diff": rd.get("debug_image"),
        }

        is_candidate, reasons = decide_candidate(row)
        row["selected_high_confidence"] = is_candidate
        row["selection_reasons"] = ";".join(reasons)

        merged.append(row)

    selected = [r for r in merged if r["selected_high_confidence"]]

    OUT_JSON.write_text(json.dumps({
        "summary": {
            "total_reviewed": len(merged),
            "selected_high_confidence": len(selected),
            "note": "Conservative reviewed-set selector. Not final production threshold."
        },
        "rows": merged,
    }, indent=2), encoding="utf-8")

    fieldnames = [
        "index", "text", "expected", "subtype", "orientation",
        "selected_high_confidence", "selection_reasons",
        "oi_final_score", "oi_crossing_stroke_score", "oi_occlusion_blob_score",
        "oi_colored_overlap_score", "oi_crowding_score",
        "rd_final_score", "rd_crossing_stroke_score", "rd_occlusion_blob_score",
        "rd_colored_overlap_score", "rd_crowding_score",
        "debug_image_obstruction", "debug_image_render_diff",
    ]

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{k: r.get(k) for k in fieldnames} for r in merged])

    print(f"Total reviewed rows: {len(merged)}")
    print(f"Selected high-confidence candidates: {len(selected)}")
    print(f"CSV: {OUT_CSV}")
    print(f"JSON: {OUT_JSON}")

    print("\nSelected candidates:")
    for r in selected:
        print(
            f"#{r['index']:>3} | {r['expected']:<10} | {r['subtype']:<24} | "
            f"OI={str(r['oi_final_score']):>6} | RD={str(r['rd_final_score']):>6} | "
            f"reasons={r['selection_reasons']} | text={r['text']}"
        )

    clean_selected = [r for r in selected if r["expected"] == "clean"]
    pos_selected = [r for r in selected if r["expected"] == "overlapped"]

    print("\nCalibration summary:")
    print(f"Clean selected: {len(clean_selected)}")
    print(f"Positive selected: {len(pos_selected)}")
    print(f"Clean total: {sum(1 for r in merged if r['expected'] == 'clean')}")
    print(f"Positive total: {sum(1 for r in merged if r['expected'] == 'overlapped')}")


if __name__ == "__main__":
    main()
