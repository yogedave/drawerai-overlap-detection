import csv
import html
from pathlib import Path


ROOT = Path("output/text_crops_all_electrical_normalized")
CANDIDATES_CSV = ROOT / "all_electrical_candidates.csv"
OUT_HTML = ROOT / "high_only_all_electrical_review.html"


def read_rows():
    with CANDIDATES_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    high = [r for r in rows if r.get("confidence_level") == "high"]

    def score(r):
        try:
            return -float(r.get("oi_final_score") or 0)
        except Exception:
            return 0

    return sorted(high, key=score)


def build_html(rows):
    cards = []

    for r in rows:
        cards.append(f"""
        <div class="card">
          <div class="meta">
            <h2>#{html.escape(r.get("index") or "")} — {html.escape(r.get("text") or "")}</h2>
            <div><b>Subtype:</b> {html.escape(r.get("subtype") or "")}</div>
            <div><b>Orientation:</b> {html.escape(r.get("orientation") or "")}</div>
            <div><b>Reasons:</b> {html.escape(r.get("selection_reasons") or "")}</div>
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
              <div class="label">Obstruction isolated</div>
              <img src="{html.escape(r.get("debug_image_obstruction") or "")}" />
            </div>
            <div>
              <div class="label">Render diff</div>
              <img src="{html.escape(r.get("debug_image_render_diff") or "")}" />
            </div>
          </div>
        </div>
        """)

    html_text = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>High Only — All Electrical Labels Review</title>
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
  background: #ffe0e0;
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
<h1>High Only — All Electrical Labels Review</h1>
<div class="summary">
  <b>High candidates:</b> {len(rows)}<br/>
  Review these before allowing full-sheet marking.
</div>
{''.join(cards)}
</body>
</html>
"""
    OUT_HTML.write_text(html_text, encoding="utf-8")


def main():
    rows = read_rows()
    build_html(rows)
    print(f"High candidates included: {len(rows)}")
    print(f"HTML written to: {OUT_HTML}")


if __name__ == "__main__":
    main()
