import csv
import html
import json
from pathlib import Path


ROOT = Path("output/text_crops_all_electrical_normalized")
CANDIDATES_CSV = ROOT / "all_electrical_candidates.csv"
OUT_HTML = ROOT / "experiment_10_review.html"
OUT_JSON = ROOT / "experiment_10_ground_truth.json"


EXAMPLES = {
    24: {
        "expected": "high",
        "reason": "Strong candidate for High."
    },
    6: {
        "expected": "low_or_ignored",
        "reason": "Text is clearly visible; line is not touching the text."
    },
    110: {
        "expected": "medium",
        "reason": "Text is readable but many lines cross through the text."
    },
    121: {
        "expected": "high",
        "reason": "Vertical example; line crossing covers the text and makes it unreadable."
    },
    212: {
        "expected": "medium",
        "reason": "Vertical text has line crossing but text is clearly visible."
    },
    213: {
        "expected": "high",
        "reason": "Vertical text is mixed with nearby text, making it unreadable."
    },
    633: {
        "expected": "high",
        "reason": "Clear High; symbol covers text and makes it unreadable."
    },
    657: {
        "expected": "high",
        "reason": "Multiple lines cover the text, making it unreadable."
    },
    687: {
        "expected": "high",
        "reason": "Multiple lines cover the text, making it unreadable."
    },
    771: {
        "expected": "high",
        "reason": "Clear High; symbol covers text and makes it unreadable."
    },
}


def read_candidates():
    with CANDIDATES_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_index = {int(r["index"]): r for r in rows}
    missing = [idx for idx in EXAMPLES if idx not in by_index]

    if missing:
        raise SystemExit(f"Missing example indices in candidates CSV: {missing}")

    return [by_index[idx] for idx in EXAMPLES.keys()]


def build_html(rows):
    cards = []

    for r in rows:
        idx = int(r["index"])
        gt = EXAMPLES[idx]

        current_level = r.get("confidence_level") or ""
        expected = gt["expected"]

        if expected == "high":
            bg = "#ffe0e0"
        elif expected == "medium":
            bg = "#fff4cc"
        else:
            bg = "#e8f1ff"

        cards.append(f"""
        <div class="card">
          <div class="meta" style="background:{bg}">
            <h2>#{idx} — {html.escape(r.get("text") or "")}</h2>

            <div><b>Expected by Yogesh:</b> {html.escape(expected.upper())}</div>
            <div><b>Expected reason:</b> {html.escape(gt["reason"])}</div>

            <hr/>

            <div><b>Current system level:</b> {html.escape(current_level.upper())}</div>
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
<title>Experiment 10 Review</title>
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
<h1>Experiment 10 Review</h1>
<div class="summary">
  <b>Purpose:</b> Controlled visual set for improving OI/RD scoring logic without touching the current pipeline.<br/>
  <b>Total examples:</b> {len(rows)}<br/>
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

    print("\\nExamples:")
    for r in rows:
        idx = int(r["index"])
        print(
            f"#{idx} | expected={EXAMPLES[idx]['expected']} | "
            f"current={r.get('confidence_level')} | "
            f"text={r.get('text')} | "
            f"OI cross={r.get('oi_crossing_stroke_score')} | "
            f"OI occ={r.get('oi_occlusion_blob_score')} | "
            f"RD cross={r.get('rd_crossing_stroke_score')} | "
            f"RD occ={r.get('rd_occlusion_blob_score')}"
        )


if __name__ == "__main__":
    main()
