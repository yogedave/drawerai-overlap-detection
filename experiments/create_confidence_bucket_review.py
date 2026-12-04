import csv
import html
from pathlib import Path


ROOT = Path("output/text_crops_all_electrical_normalized")
CANDIDATES_CSV = ROOT / "all_electrical_candidates.csv"
OUT_HTML = ROOT / "confidence_bucket_review.html"


LIMITS = {
    "high": None,     # all high
    "medium": 120,   # enough to judge if medium is too broad
    "low": 80,
    "ignored": 60,
}


def read_rows():
    with CANDIDATES_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def score_key(r):
        def n(v):
            try:
                return float(v or 0)
            except Exception:
                return 0

        return max(
            n(r.get("oi_final_score")),
            n(r.get("rd_final_score")),
            n(r.get("oi_occlusion_blob_score")),
            n(r.get("rd_occlusion_blob_score")),
            n(r.get("oi_crossing_stroke_score")),
            n(r.get("rd_crossing_stroke_score")),
        )

    grouped = {}
    for level in ["high", "medium", "low", "ignored"]:
        group = [r for r in rows if r.get("confidence_level") == level]
        group.sort(key=score_key, reverse=True)

        limit = LIMITS[level]
        grouped[level] = group if limit is None else group[:limit]

    return grouped, rows


def card(r):
    level = r.get("confidence_level", "")

    bg_map = {
        "high": "#ffe0e0",
        "medium": "#fff4cc",
        "low": "#eef3ff",
        "ignored": "#eeeeee",
    }
    bg = bg_map.get(level, "#ffffff")

    return f"""
    <div class="card">
      <div class="meta" style="background:{bg}">
        <h3>#{html.escape(r.get("index") or "")} — {html.escape(r.get("text") or "")}</h3>
        <div><b>Level:</b> {html.escape(level.upper())}</div>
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
    """


def build_html(grouped, all_rows):
    counts = {}
    for level in ["high", "medium", "low", "ignored"]:
        counts[level] = sum(1 for r in all_rows if r.get("confidence_level") == level)

    sections = []

    for level in ["high", "medium", "low", "ignored"]:
        rows = grouped[level]
        sections.append(f"""
        <section>
          <h2>{level.upper()} — showing {len(rows)} of {counts[level]}</h2>
          {''.join(card(r) for r in rows)}
        </section>
        """)

    html_text = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>Confidence Bucket Review</title>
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
section {{
  margin-top: 40px;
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
h2 {{
  padding: 10px 0;
  border-bottom: 2px solid #ccc;
}}
</style>
</head>
<body>
<h1>Confidence Bucket Review</h1>
<div class="summary">
  <b>Total:</b> {len(all_rows)}<br/>
  <b>High:</b> {counts["high"]}<br/>
  <b>Medium:</b> {counts["medium"]}<br/>
  <b>Low:</b> {counts["low"]}<br/>
  <b>Ignored:</b> {counts["ignored"]}<br/>
  <br/>
  This page is for visually checking whether the confidence buckets are meaningful.
</div>
{''.join(sections)}
</body>
</html>
"""

    OUT_HTML.write_text(html_text, encoding="utf-8")


def main():
    grouped, all_rows = read_rows()
    build_html(grouped, all_rows)

    print(f"HTML written to: {OUT_HTML}")
    print("Counts:")
    for level in ["high", "medium", "low", "ignored"]:
        print(level, sum(1 for r in all_rows if r.get("confidence_level") == level))


if __name__ == "__main__":
    main()
