import argparse
import csv
import html
import importlib.util
import json
from pathlib import Path


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_manifest(input_dir: Path):
    return json.loads((input_dir / "text_crops_manifest.json").read_text(encoding="utf-8"))


def text_subtype(text: str):
    t = text.upper().strip()

    if '"' in t and "C" in t and "(" in t and ")" in t:
        return "long_conduit_label"

    if '"' in t and "C" in t:
        return "conduit_label"

    # Circuit / panel labels must be checked BEFORE NEMA labels.
    # Examples: CLOR3 - 7, NL3OR3 - 7 contain "R" but are not NEMA receptacle labels.
    if "-" in t and any(t.startswith(p) for p in ["CL", "NL", "QL", "LL", "NH", "CH", "LH", "LINV", "NTX", "CTX", "CLD"]):
        return "circuit_panel_label"

    # True NEMA/device labels usually look like L6-20R, L5-30R, 5-20R.
    import re
    if re.fullmatch(r"(L\d+-\d+R|5-\d+R)", t):
        return "device_nema_label"

    return "other"


def is_long_conduit_label(text: str):
    t = str(text or "")
    return (
        '"' in t
        and "C" in t.upper()
        and "(" in t
        and ")" in t
        and len(t) >= 18
    )


def n(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def confidence_decision(row):
    """
    Stricter production-style confidence decision.

    HIGH should mean severe/high-confidence unreadable text candidate.
    MEDIUM should catch readable line-crossing / possible review cases.
    """
    text = row["text"]
    subtype = row["subtype"]
    orientation = row["orientation"]

    oi_final = n(row["oi_final_score"])
    oi_occ = n(row["oi_occlusion_blob_score"])
    oi_cross = n(row["oi_crossing_stroke_score"])
    oi_color = n(row["oi_colored_overlap_score"])
    oi_crowd = n(row["oi_crowding_score"])

    rd_final = n(row["rd_final_score"])
    rd_occ = n(row["rd_occlusion_blob_score"])
    rd_cross = n(row["rd_crossing_stroke_score"])
    rd_color = n(row["rd_colored_overlap_score"])
    rd_crowd = n(row["rd_crowding_score"])

    reasons = []
    level = "ignored"

    long_conduit = is_long_conduit_label(text)
    is_vertical = orientation == "vertical"

    # -----------------------------
    # HIGH rules — intentionally strict
    # -----------------------------

    # Severe cross-method agreement: both methods maxed/near-maxed,
    # plus actual occlusion/colored evidence.
    if not long_conduit:
        if (
            oi_final >= 98
            and rd_final >= 98
            and (
                (oi_occ >= 95 and rd_occ >= 90)
                or (oi_color >= 40 and rd_color >= 40)
                or (is_vertical and oi_crowd >= 55 and rd_final >= 95)
            )
        ):
            level = "high"
            reasons.append("severe_cross_method_occlusion_or_color")

    # Strong vertical dense/crowded labels. These are often real unreadability cases,
    # but require stronger OI evidence than before.
    if is_vertical:
        if oi_final >= 98 and oi_occ >= 95 and oi_crowd >= 45:
            level = "high"
            reasons.append("severe_vertical_occlusion")

    # Long conduit labels are risky and caused false positives.
    # Keep them High only with strong colored/occlusion agreement.
    if long_conduit:
        if (
            oi_final >= 98
            and rd_final >= 95
            and oi_occ >= 95
            and rd_occ >= 90
            and (oi_color >= 35 or rd_color >= 35)
        ):
            level = "high"
            reasons.append("long_conduit_severe_cross_supported")
        elif oi_final >= 85 or rd_final >= 85:
            level = "medium"
            reasons.append("long_conduit_guard_medium_only")

    # -----------------------------
    # MEDIUM rules — review-worthy but not severe enough for High
    # -----------------------------
    if level == "ignored":
        # This is the old broad High-style agreement, now correctly downgraded to Medium.
        # Meaning: both methods see a possible problem, but it did not pass severe High criteria.
        if not long_conduit and oi_final >= 70 and rd_final >= 85:
            level = "medium"
            reasons.append("medium_cross_method_agreement_not_severe")

        # Strong single-method signals are also Medium, not Low.
        elif (
            oi_final >= 80
            or rd_final >= 90
            or oi_occ >= 80
            or rd_occ >= 85
            or oi_cross >= 80
            or rd_cross >= 85
        ):
            level = "medium"
            reasons.append("medium_single_method_strong_signal")

        # Line crossing / readable-but-review-worthy signal.
        elif (
            oi_cross >= 55
            or rd_cross >= 65
            or oi_occ >= 60
            or rd_occ >= 65
            or (oi_final >= 60 and rd_final >= 60)
        ):
            level = "medium"
            reasons.append("medium_possible_line_crossing_or_occlusion")

        # Long conduit labels remain guarded: strong score but risky class = Medium only.
        elif long_conduit and (oi_final >= 65 or rd_final >= 70):
            level = "medium"
            reasons.append("medium_long_conduit_guarded_review")

        # -----------------------------
        # LOW rules — weak signal, not review-worthy by default
        # -----------------------------
        elif (
            oi_final >= 40
            or rd_final >= 45
            or oi_occ >= 40
            or rd_occ >= 45
            or oi_cross >= 35
            or rd_cross >= 40
        ):
            level = "low"
            reasons.append("low_weak_signal")

    return level, ";".join(reasons)


def score_obstruction(input_dir: Path, manifest):
    mod = load_module(Path("scripts/score_text_obstruction_isolated.py"), "obstruction_mod")

    mod.ROOT = input_dir
    mod.OUT_DEBUG_DIR = input_dir / "obstruction_isolated_debug"
    mod.OUT_DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    for item in manifest:
        subtype = text_subtype(item["text"])
        scores = mod.compute_scores(item)
        debug_image = mod.save_debug_image(item, scores, "unknown", subtype)

        row = {
            "index": item["index"],
            "text": item["text"],
            "subtype": subtype,
            "crop_file": item["crop_file"],
            "debug_image": debug_image,
        }

        for k, v in scores.items():
            if not str(k).startswith("_"):
                row[k] = v

        rows.append(row)

    rows.sort(key=lambda r: r["final_score"], reverse=True)

    (input_dir / "obstruction_isolated_scores.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    with (input_dir / "obstruction_isolated_scores.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = sorted({k for r in rows for k in r.keys()})
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return rows


def score_render_diff(input_dir: Path, manifest):
    mod = load_module(Path("scripts/score_text_render_diff.py"), "render_diff_mod")

    mod.ROOT = input_dir
    mod.OUT_DEBUG_DIR = input_dir / "render_diff_debug"
    mod.OUT_DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    for item in manifest:
        subtype = text_subtype(item["text"])
        scores = mod.compute_scores(item)
        debug_image = mod.save_debug_image(item, scores, "unknown", subtype)

        row = {
            "index": item["index"],
            "text": item["text"],
            "subtype": subtype,
            "crop_file": item["crop_file"],
            "debug_image": debug_image,
        }

        for k, v in scores.items():
            if not str(k).startswith("_"):
                row[k] = v

        rows.append(row)

    rows.sort(key=lambda r: r["final_score"], reverse=True)

    (input_dir / "render_diff_scores.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    with (input_dir / "render_diff_scores.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = sorted({k for r in rows for k in r.keys()})
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return rows


def merge_and_select(input_dir: Path, oi_rows, rd_rows):
    oi_by = {int(r["index"]): r for r in oi_rows}
    rd_by = {int(r["index"]): r for r in rd_rows}

    merged = []

    for idx in sorted(set(oi_by) | set(rd_by)):
        oi = oi_by.get(idx, {})
        rd = rd_by.get(idx, {})
        base = oi or rd

        row = {
            "index": idx,
            "text": base.get("text"),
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

            "crop_file": base.get("crop_file"),
            "debug_image_obstruction": oi.get("debug_image"),
            "debug_image_render_diff": rd.get("debug_image"),
        }

        level, reasons = confidence_decision(row)
        row["confidence_level"] = level
        row["selection_reasons"] = reasons
        row["selected_high_confidence"] = level == "high"

        merged.append(row)

    order = {"high": 0, "medium": 1, "low": 2, "ignored": 3}
    merged.sort(key=lambda r: (order.get(r["confidence_level"], 9), -n(r.get("oi_final_score")), -n(r.get("rd_final_score"))))

    (input_dir / "all_electrical_candidates.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")

    with (input_dir / "all_electrical_candidates.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(merged[0].keys()) if merged else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(merged)

    return merged


def build_review_html(input_dir: Path, rows):
    cards = []

    for r in rows:
        level = r["confidence_level"]

        if level == "high":
            bg = "#ffe0e0"
        elif level == "medium":
            bg = "#fff4cc"
        elif level == "low":
            bg = "#eef3ff"
        else:
            bg = "#f2f2f2"

        cards.append(f"""
        <div class="card">
          <div class="meta" style="background:{bg}">
            <div class="topline">
              <h2>#{r['index']} — {html.escape(str(r.get('text') or ''))}</h2>
              <div class="badge">{html.escape(level.upper())}</div>
            </div>
            <div><b>Subtype:</b> {html.escape(str(r.get('subtype') or ''))}</div>
            <div><b>Orientation:</b> {html.escape(str(r.get('orientation') or ''))}</div>
            <div><b>Reasons:</b> {html.escape(str(r.get('selection_reasons') or ''))}</div>
            <div><b>OI final:</b> {r.get('oi_final_score')} &nbsp; <b>RD final:</b> {r.get('rd_final_score')}</div>
            <div>
              <b>OI:</b>
              cross={r.get('oi_crossing_stroke_score')},
              occ={r.get('oi_occlusion_blob_score')},
              color={r.get('oi_colored_overlap_score')},
              crowd={r.get('oi_crowding_score')}
            </div>
            <div>
              <b>RD:</b>
              cross={r.get('rd_crossing_stroke_score')},
              occ={r.get('rd_occlusion_blob_score')},
              color={r.get('rd_colored_overlap_score')},
              crowd={r.get('rd_crowding_score')}
            </div>
          </div>

          <div class="grid">
            <div>
              <div class="label">Original crop</div>
              <img src="{html.escape(str(r.get('crop_file') or ''))}" />
            </div>
            <div>
              <div class="label">Obstruction isolated</div>
              <img src="{html.escape(str(r.get('debug_image_obstruction') or ''))}" />
            </div>
            <div>
              <div class="label">Render diff</div>
              <img src="{html.escape(str(r.get('debug_image_render_diff') or ''))}" />
            </div>
          </div>
        </div>
        """)

    high = sum(1 for r in rows if r["confidence_level"] == "high")
    medium = sum(1 for r in rows if r["confidence_level"] == "medium")
    low = sum(1 for r in rows if r["confidence_level"] == "low")
    ignored = sum(1 for r in rows if r["confidence_level"] == "ignored")

    html_text = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>All Electrical Labels Candidate Review</title>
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
.topline {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
}}
.badge {{
  border: 1px solid #777;
  border-radius: 999px;
  padding: 6px 12px;
  font-weight: 800;
  background: white;
}}
.grid {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 14px;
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
<h1>All Electrical Labels Candidate Review</h1>
<div class="summary">
  <b>Total labels scored:</b> {len(rows)}<br/>
  <b>High:</b> {high}<br/>
  <b>Medium:</b> {medium}<br/>
  <b>Low:</b> {low}<br/>
  <b>Ignored:</b> {ignored}<br/>
</div>
{''.join(cards)}
</body>
</html>
"""
    (input_dir / "all_electrical_review.html").write_text(html_text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)

    manifest = load_manifest(input_dir)

    print(f"Scoring labels from: {input_dir}")
    print(f"Manifest rows: {len(manifest)}")

    print("\nRunning obstruction-isolated scorer...")
    oi_rows = score_obstruction(input_dir, manifest)

    print("Running render-diff scorer...")
    rd_rows = score_render_diff(input_dir, manifest)

    print("Merging and selecting confidence levels...")
    merged = merge_and_select(input_dir, oi_rows, rd_rows)

    print("Building review HTML...")
    build_review_html(input_dir, merged)

    high = sum(1 for r in merged if r["confidence_level"] == "high")
    medium = sum(1 for r in merged if r["confidence_level"] == "medium")
    low = sum(1 for r in merged if r["confidence_level"] == "low")
    ignored = sum(1 for r in merged if r["confidence_level"] == "ignored")

    print("\nSummary:")
    print(f"Total: {len(merged)}")
    print(f"High: {high}")
    print(f"Medium: {medium}")
    print(f"Low: {low}")
    print(f"Ignored: {ignored}")
    print(f"Review HTML: {input_dir / 'all_electrical_review.html'}")
    print(f"Candidates CSV: {input_dir / 'all_electrical_candidates.csv'}")


if __name__ == "__main__":
    main()
