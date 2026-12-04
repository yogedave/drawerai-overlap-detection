import csv
import html
import json
from pathlib import Path


ROOT = Path("output/text_crops_all_electrical_normalized")
CANDIDATES_CSV = ROOT / "all_electrical_candidates.csv"
OUT_HTML = ROOT / "experiment_review_v2.html"
OUT_JSON = ROOT / "experiment_ground_truth_v2.json"


EXAMPLES = {
    24:  {"expected": "high", "reason": "Strong overlap."},
    6:   {"expected": "low", "reason": "Clearly readable; line not touching text."},
    110: {"expected": "medium", "reason": "Readable but many lines crossing."},
    121: {"expected": "high", "reason": "Vertical unreadable due to line crossing."},
    212: {"expected": "medium", "reason": "Vertical with line crossing but readable."},
    213: {"expected": "high", "reason": "Vertical text mixed with nearby text, unreadable."},
    633: {"expected": "high", "reason": "Symbol covering text; unreadable."},
    657: {"expected": "high", "reason": "Multiple lines covering text; unreadable."},
    687: {"expected": "high", "reason": "Multiple lines covering text; unreadable."},
    771: {"expected": "high", "reason": "Symbol covering text; unreadable."},

    799: {"expected": "medium", "reason": "Lines crossing but text readable."},
    804: {"expected": "medium", "reason": "Multiple lines crossing but text readable."},
    811: {"expected": "high", "reason": "Clear High; symbol overlapping text."},
    820: {"expected": "medium", "reason": "Lines crossing but text readable."},
    257: {"expected": "low", "reason": "Text fully readable."},
    269: {"expected": "medium", "reason": "Medium candidate."},
    293: {"expected": "low", "reason": "Text fully readable."},
    297: {"expected": "low", "reason": "Text fully readable."},
    324: {"expected": "high", "reason": "Clear High; symbol overlapping text."},
    384: {"expected": "low", "reason": "Text fully readable."},
    390: {"expected": "medium", "reason": "Medium candidate."},
    391: {"expected": "low", "reason": "Text fully readable."},
    430: {"expected": "low", "reason": "Text fully readable."},
    525: {"expected": "high", "reason": "Too much noise; unreadable/high."},
    530: {"expected": "medium", "reason": "Medium candidate."},
    536: {"expected": "high", "reason": "High candidate."},

    420: {"expected": "low", "reason": "Additional Low example."},
    90:  {"expected": "low", "reason": "Additional Low example."},
    898: {"expected": "low", "reason": "Additional Low example."},
    965: {"expected": "low", "reason": "Additional Low example."},
    785: {"expected": "low", "reason": "Additional Low example."},

    775: {"expected": "medium", "reason": "Additional Medium example."},
    174: {"expected": "medium", "reason": "Additional Medium example."},
    847: {"expected": "medium", "reason": "Additional Medium example."},
    340: {"expected": "medium", "reason": "Additional Medium example."},
    331: {"expected": "medium", "reason": "Additional Medium example."},

    366:  {"expected": "high", "reason": "Additional High example."},
    135:  {"expected": "high", "reason": "Additional High example."},
    1063: {"expected": "high", "reason": "Additional High example."},
    1008: {"expected": "high", "reason": "Additional High example."},
    1005: {"expected": "high", "reason": "Additional High example."},
    959:  {"expected": "high", "reason": "Additional High example."},
    821:  {"expected": "high", "reason": "Additional High example."},
    815:  {"expected": "high", "reason": "Additional High example."},
    812:  {"expected": "high", "reason": "Additional High example."},
}


def read_candidates():
    with CANDIDATES_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_index = {int(r["index"]): r for r in rows}
    missing = [idx for idx in EXAMPLES if idx not in by_index]

    if missing:
        raise SystemExit(f"Missing example indices in candidates CSV: {missing}")

    return [by_index[idx] for idx in EXAMPLES.keys()]


def level_color(expected):
    if expected == "high":
        return "#ffe0e0"
    if expected == "medium":
        return "#fff4cc"
    return "#e8f1ff"


def build_html(rows):
    counts = {"high": 0, "medium": 0, "low": 0}
    for idx in EXAMPLES:
        counts[EXAMPLES[idx]["expected"]] += 1

    cards = []

    for r in rows:
        idx = int(r["index"])
        gt = EXAMPLES[idx]
        expected = gt["expected"]
        current = r.get("confidence_level") or ""

        cards.append(f"""
        <div class="card">
          <div class="meta" style="background:{level_color(expected)}">
            <h2>#{idx} — {html.escape(r.get("text") or "")}</h2>

            <div><b>Expected by Yogesh:</b> {html.escape(expected.upper())}</div>
            <div><b>Expected reason:</b> {html.escape(gt["reason"])}</div>

            <hr/>

            <div><b>Current system level:</b> {html.escape(current.upper())}</div>
            <div><b>Subtype:</b> {html.escape(r.get("subtype") or "")}</div>
            <div><b>Orientation:</b> {html.escape(r.get("orientation") or "")}</div>
            <div><b>Current reasons:</b> {html.escape(r.get("selection_reasons") or "")}</div>

            <div><b>OI final:</b> {html.escape(r.get("oi_final_score") or "")}
                 &nbsp; <b>RD final:</b> {html.escape(r.get("rd_final_score") or "")}</div>

            <div>
              <b>OI:</b>
              cross={html.escape(r.get("oi_crossing_stroke_score") or "")},
              occ={html.escape(r.get("oi_occlusion_blob_score") or "")},
              color={html.escape(r.get("oi_colored_overlap_score") or "")},
              crowd={html.escape(r.get("oi_crowding_score") or "")}
            </div>

            <div>
              <b>RD:</b>
              cross={html.escape(r.get("rd_crossing_stroke_score") or "")},
              occ={html.escape(r.get("rd_occlusion_blob_score") or "")},
              color={html.escape(r.get("rd_colored_overlap_score") or "")},
              crowd={html.escape(r.get("rd_crowding_score") or "")}
            </div>
          </div>

          <div class="grid">
            <div>
              <div class="label">Original crop</div>
              <img src="{html.escape(r.get("crop_file") or "")}" />
            </div>
            <div>
              <div class="label">Current OI debug</div>
              <img src="{html.escape(r.get("debug_image_obstruction") or "")}" />
            </div>
            <div>
              <div class="label">Current RD debug</div>
              <img src="{html.escape(r.get("debug_image_render_diff") or "")}" />
            </div>
          </div>
        </div>
        """)

    html_text = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>Experiment Review V2</title>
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
<h1>Experiment Review V2</h1>
<div class="summary">
  <b>Purpose:</b> Controlled visual set for improving OI/RD scoring logic without touching the current pipeline.<br/>
  <b>Total examples:</b> {len(rows)}<br/>
  <b>Expected High:</b> {counts["high"]}<br/>
  <b>Expected Medium:</b> {counts["medium"]}<br/>
  <b>Expected Low:</b> {counts["low"]}<br/>
</div>
{''.join(cards)}
</body>
</html>
"""

    OUT_HTML.write_text(html_text, encoding="utf-8")


def main():
    rows = read_candidates()

    OUT_JSON.write_text(json.dumps(EXAMPLES, indent=2), encoding="utf-8")
    build_html(rows)

    print(f"Experiment examples: {len(rows)}")
    print(f"HTML written to: {OUT_HTML}")
    print(f"Ground truth JSON written to: {OUT_JSON}")

    print("\\nSummary by expected:")
    counts = {"high": 0, "medium": 0, "low": 0}
    for idx, item in EXAMPLES.items():
        counts[item["expected"]] += 1
    print(counts)

    print("\\nExamples:")
    for r in rows:
        idx = int(r["index"])
        print(
            f"#{idx} | expected={EXAMPLES[idx]['expected']} | "
            f"current={r.get('confidence_level')} | "
            f"text={r.get('text')}"
        )


if __name__ == "__main__":
    main()
