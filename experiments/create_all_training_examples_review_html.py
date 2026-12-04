import csv
import html
import json
from pathlib import Path


ROOT = Path("output/text_crops")
CANDIDATES_CSV = ROOT / "high_confidence_overlap_candidates.csv"
MANIFEST_JSON = ROOT / "text_crops_manifest.json"
OUT_HTML = ROOT / "all_training_examples_review.html"


def load_manifest():
    items = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    return {str(item["index"]): item for item in items}


def read_rows():
    with CANDIDATES_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def sort_key(r):
        expected_order = 0 if r.get("expected") == "clean" else 1
        try:
            idx = int(r.get("index") or 0)
        except Exception:
            idx = 0
        return expected_order, idx

    return sorted(rows, key=sort_key)


def yes_no(v):
    return "YES" if str(v) == "True" else "NO"


def build_html(rows, manifest):
    cards = []

    clean_count = sum(1 for r in rows if r.get("expected") == "clean")
    pos_count = sum(1 for r in rows if r.get("expected") == "overlapped")
    selected_count = sum(1 for r in rows if r.get("selected_high_confidence") == "True")
    selected_clean = sum(1 for r in rows if r.get("expected") == "clean" and r.get("selected_high_confidence") == "True")
    selected_pos = sum(1 for r in rows if r.get("expected") == "overlapped" and r.get("selected_high_confidence") == "True")

    for r in rows:
        idx = r["index"]
        item = manifest.get(idx, {})

        expected = r.get("expected") or ""
        selected = r.get("selected_high_confidence") == "True"

        if expected == "clean":
            bg = "#e7ffe7"
        else:
            bg = "#ffe0e0"

        selected_badge = "#d7ffd7" if selected else "#f0f0f0"
        selected_text = "SELECTED" if selected else "NOT SELECTED"

        original_crop = item.get("crop_file", "")
        obstruction_debug = r.get("debug_image_obstruction", "")
        render_debug = r.get("debug_image_render_diff", "")

        cards.append(f"""
        <div class="card">
          <div class="meta" style="background:{bg}">
            <div class="topline">
              <h2>#{html.escape(idx)} — {html.escape(r.get("text") or "")}</h2>
              <div class="selected" style="background:{selected_badge}">{selected_text}</div>
            </div>

            <div><b>Expected:</b> {html.escape(expected)}</div>
            <div><b>Subtype:</b> {html.escape(r.get("subtype") or "")}</div>
            <div><b>Orientation:</b> {html.escape(r.get("orientation") or "")}</div>
            <div><b>Selection reasons:</b> {html.escape(r.get("selection_reasons") or "")}</div>

            <div class="scores">
              <div>
                <b>Obstruction-isolated</b><br/>
                final={html.escape(r.get("oi_final_score") or "")},
                cross={html.escape(r.get("oi_crossing_stroke_score") or "")},
                occ={html.escape(r.get("oi_occlusion_blob_score") or "")},
                color={html.escape(r.get("oi_colored_overlap_score") or "")},
                crowd={html.escape(r.get("oi_crowding_score") or "")}
              </div>
              <div>
                <b>Render-diff</b><br/>
                final={html.escape(r.get("rd_final_score") or "")},
                cross={html.escape(r.get("rd_crossing_stroke_score") or "")},
                occ={html.escape(r.get("rd_occlusion_blob_score") or "")},
                color={html.escape(r.get("rd_colored_overlap_score") or "")},
                crowd={html.escape(r.get("rd_crowding_score") or "")}
              </div>
            </div>
          </div>

          <div class="grid">
            <div>
              <div class="label">Original crop</div>
              <img src="{html.escape(original_crop)}" />
            </div>
            <div>
              <div class="label">Obstruction isolated debug</div>
              <img src="{html.escape(obstruction_debug)}" />
            </div>
            <div>
              <div class="label">Render-diff debug</div>
              <img src="{html.escape(render_debug)}" />
            </div>
          </div>
        </div>
        """)

    html_text = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>All Training Examples Review</title>
<style>
body {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  margin: 24px;
  background: #f7f7f7;
}}
.summary {{
  background: white;
  border: 1px solid #ddd;
  border-radius: 12px;
  padding: 14px;
  margin-bottom: 22px;
  line-height: 1.6;
}}
.card {{
  background: white;
  border: 1px solid #ddd;
  border-radius: 12px;
  margin-bottom: 30px;
  padding: 14px;
  box-shadow: 0 1px 4px rgba(0,0,0,0.08);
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
h2 {{
  margin-top: 0;
  margin-bottom: 8px;
}}
.selected {{
  border: 1px solid #aaa;
  border-radius: 999px;
  padding: 6px 12px;
  font-weight: 800;
  white-space: nowrap;
}}
.scores {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
  margin-top: 10px;
}}
.grid {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 14px;
}}
.label {{
  font-size: 13px;
  font-weight: 700;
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
<h1>All Training Examples Review</h1>

<div class="summary">
  <b>Total examples:</b> {len(rows)}<br/>
  <b>Clean / negative:</b> {clean_count}<br/>
  <b>Positive / overlapped:</b> {pos_count}<br/>
  <b>Selected high-confidence:</b> {selected_count}<br/>
  <b>Selected clean false positives:</b> {selected_clean}<br/>
  <b>Selected positives:</b> {selected_pos}<br/>
  <br/>
  This page shows all reviewed examples used to calibrate the current high-confidence selector.
</div>

{''.join(cards)}
</body>
</html>
"""

    OUT_HTML.write_text(html_text, encoding="utf-8")


def main():
    manifest = load_manifest()
    rows = read_rows()
    build_html(rows, manifest)

    print(f"All reviewed examples included: {len(rows)}")
    print(f"HTML written to: {OUT_HTML}")


if __name__ == "__main__":
    main()
