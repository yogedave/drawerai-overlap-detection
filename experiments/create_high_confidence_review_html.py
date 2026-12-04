import csv
import html
import json
from pathlib import Path


ROOT = Path("output/text_crops")
CANDIDATES_CSV = ROOT / "high_confidence_overlap_candidates.csv"
MANIFEST_JSON = ROOT / "text_crops_manifest.json"
OUT_HTML = ROOT / "high_confidence_review.html"


def load_manifest():
    items = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    return {str(item["index"]): item for item in items}


def read_candidates():
    with CANDIDATES_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    return [r for r in rows if r["selected_high_confidence"] == "True"]


def build_html(rows, manifest):
    cards = []

    for r in rows:
        idx = r["index"]
        item = manifest.get(idx, {})

        original_crop = item.get("crop_file", "")
        obstruction_debug = r.get("debug_image_obstruction", "")
        render_debug = r.get("debug_image_render_diff", "")

        cards.append(f"""
        <div class="card">
          <div class="meta">
            <h2>#{html.escape(idx)} — {html.escape(r.get("text") or "")}</h2>
            <div><b>Subtype:</b> {html.escape(r.get("subtype") or "")}</div>
            <div><b>Orientation:</b> {html.escape(r.get("orientation") or "")}</div>
            <div><b>Selection reasons:</b> {html.escape(r.get("selection_reasons") or "")}</div>
            <div><b>OI final:</b> {html.escape(r.get("oi_final_score") or "")}
                 &nbsp; <b>RD final:</b> {html.escape(r.get("rd_final_score") or "")}</div>
            <div><b>OI:</b>
              cross={html.escape(r.get("oi_crossing_stroke_score") or "")},
              occ={html.escape(r.get("oi_occlusion_blob_score") or "")},
              color={html.escape(r.get("oi_colored_overlap_score") or "")},
              crowd={html.escape(r.get("oi_crowding_score") or "")}
            </div>
            <div><b>RD:</b>
              cross={html.escape(r.get("rd_crossing_stroke_score") or "")},
              occ={html.escape(r.get("rd_occlusion_blob_score") or "")},
              color={html.escape(r.get("rd_colored_overlap_score") or "")},
              crowd={html.escape(r.get("rd_crowding_score") or "")}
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
<title>High Confidence Overlap Review</title>
<style>
body {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  margin: 24px;
  background: #f7f7f7;
}}
.summary {{
  margin-bottom: 20px;
  font-size: 16px;
}}
.card {{
  background: white;
  border: 1px solid #ddd;
  border-radius: 12px;
  margin-bottom: 28px;
  padding: 14px;
  box-shadow: 0 1px 4px rgba(0,0,0,0.08);
}}
.meta {{
  background: #fff5d6;
  padding: 12px;
  border-radius: 8px;
  margin-bottom: 14px;
  line-height: 1.55;
}}
h2 {{
  margin-top: 0;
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
<h1>High Confidence Overlap Review</h1>
<div class="summary">
Selected high-confidence candidates: <b>{len(rows)}</b><br/>
Review this page before marking the original PDF.
</div>
{''.join(cards)}
</body>
</html>
"""

    OUT_HTML.write_text(html_text, encoding="utf-8")


def main():
    manifest = load_manifest()
    rows = read_candidates()

    build_html(rows, manifest)

    print(f"Selected candidates included: {len(rows)}")
    print(f"HTML written to: {OUT_HTML}")


if __name__ == "__main__":
    main()
