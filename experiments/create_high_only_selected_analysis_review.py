import csv
import html
import json
import shutil
from pathlib import Path


ROOT = Path("output/text_crops_all_electrical_normalized")

SCORES_CSV = ROOT / "vector_low_medium_high_experiment_v1_scores.csv"

OUT_HTML = ROOT / "high_only_selected_analysis_review.html"
OUT_CSV = ROOT / "high_only_selected_analysis_scores.csv"
OUT_JSON = ROOT / "high_only_selected_analysis_scores.json"
OUT_ASSETS = ROOT / "high_only_selected_analysis_assets"

SELECTED_HIGH_INDICES = [
    24, 121, 213, 633, 657, 687, 771, 811, 324, 525,
    366, 135, 1063, 1008, 1005, 959, 821, 815, 812
]


IMAGE_FIELDS = [
    "crop_file",
    "debug_image_obstruction",
    "debug_image_render_diff",
    "debug_image_low_only",
]


METRIC_FIELDS = [
    "expected",
    "predicted",
    "reason",
    "current_level",
    "subtype",
    "orientation",

    "unique_crossing_band_count",
    "colored_band_count",
    "thick_band_count",
    "total_band_overlap_ratio",
    "band_score",

    "compact_shape_count",
    "compact_shape_score",

    "nearby_count",
    "nearby_score",

    "raster_core_colored_density",
    "raster_core_dark_density",
    "raster_colored_core_score",

    "raster_contact_colored_density",
    "raster_contact_dark_density",
    "raster_colored_contact_score",

    "contact_line_count",
    "contact_colored_line_count",
    "contact_curve_count",
    "contact_colored_curve_count",
    "contact_rect_count",
    "contact_overlap_ratio_total",
    "contact_score",

    "high_score",
    "high_core_raster_damage",
    "high_symbol_cover_score",
    "high_multiple_core_band_score",
    "high_text_mix_score",
]


def read_rows():
    if not SCORES_CSV.exists():
        raise SystemExit(f"Missing scores CSV: {SCORES_CSV}")

    with SCORES_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_idx = {int(r["index"]): r for r in rows}

    missing = [idx for idx in SELECTED_HIGH_INDICES if idx not in by_idx]
    if missing:
        raise SystemExit(f"Missing selected indices in scores CSV: {missing}")

    return [by_idx[idx] for idx in SELECTED_HIGH_INDICES]


def copy_asset(rel_path):
    if not rel_path:
        return ""

    src = ROOT / rel_path
    if not src.exists():
        return rel_path

    dest = OUT_ASSETS / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)

    return str(Path("high_only_selected_analysis_assets") / rel_path)


def metric_table(row):
    lines = []
    for field in METRIC_FIELDS:
        lines.append(
            f"""
            <tr>
              <td class="metric-name">{html.escape(field)}</td>
              <td class="metric-value">{html.escape(str(row.get(field, "")))}</td>
            </tr>
            """
        )
    return "\n".join(lines)


def build_html(rows):
    cards = []

    for r in rows:
        idx = int(r["index"])
        expected = r.get("expected", "")
        predicted = r.get("predicted", "")
        ok = "OK" if expected == predicted else "MISS"

        crop = copy_asset(r.get("crop_file", ""))
        oi = copy_asset(r.get("debug_image_obstruction", ""))
        rd = copy_asset(r.get("debug_image_render_diff", ""))
        vector = copy_asset(r.get("debug_image_low_only", ""))

        status_class = "ok" if ok == "OK" else "miss"

        cards.append(f"""
        <div class="card {status_class}">
          <div class="header">
            <h2>{ok} — #{idx} — {html.escape(r.get("text", ""))}</h2>
            <div class="sub">
              Expected High-set label: <b>{html.escape(expected.upper())}</b>
              &nbsp; | &nbsp;
              Current prediction: <b>{html.escape(predicted.upper())}</b>
              &nbsp; | &nbsp;
              Reason: <b>{html.escape(r.get("reason", ""))}</b>
            </div>
          </div>

          <div class="grid">
            <div>
              <div class="img-title">Original crop</div>
              <img src="{html.escape(crop)}" />
            </div>
            <div>
              <div class="img-title">Old OI debug</div>
              <img src="{html.escape(oi)}" />
            </div>
            <div>
              <div class="img-title">Old RD debug</div>
              <img src="{html.escape(rd)}" />
            </div>
            <div>
              <div class="img-title">Current vector / high debug</div>
              <img src="{html.escape(vector)}" />
            </div>
          </div>

          <details open>
            <summary>All metrics</summary>
            <table>
              {metric_table(r)}
            </table>
          </details>
        </div>
        """)

    detected_high = sum(1 for r in rows if r.get("predicted") == "high")
    missed_high = len(rows) - detected_high

    html_text = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>Selected High-only Analysis Review</title>
<style>
body {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  margin: 24px;
  background: #f7f7f7;
  color: #111;
}}
.summary, .card {{
  background: white;
  border: 1px solid #ddd;
  border-radius: 12px;
  padding: 14px;
  margin-bottom: 24px;
}}
.card.ok {{
  border-left: 8px solid #1c8c3a;
}}
.card.miss {{
  border-left: 8px solid #d97706;
}}
.header {{
  background: #fff3d8;
  border-radius: 8px;
  padding: 12px;
  margin-bottom: 14px;
}}
h1, h2 {{
  margin: 0 0 8px 0;
}}
.sub {{
  line-height: 1.5;
}}
.grid {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 12px;
  margin-bottom: 14px;
}}
.img-title {{
  font-weight: 700;
  font-size: 13px;
  margin-bottom: 6px;
}}
img {{
  width: 100%;
  border: 1px solid #aaa;
  background: white;
}}
details {{
  margin-top: 8px;
}}
summary {{
  cursor: pointer;
  font-weight: 700;
  padding: 8px 0;
}}
table {{
  border-collapse: collapse;
  width: 100%;
  font-size: 13px;
}}
td {{
  border-bottom: 1px solid #eee;
  padding: 6px 8px;
  vertical-align: top;
}}
.metric-name {{
  width: 280px;
  font-weight: 700;
  color: #333;
}}
.metric-value {{
  font-family: Menlo, Consolas, monospace;
}}
</style>
</head>
<body>
<h1>Selected High-only Analysis Review</h1>

<div class="summary">
  <b>Purpose:</b> Visual analysis only. No logic change here.<br/>
  <b>Selected examples:</b> {len(rows)}<br/>
  <b>Current predicted High:</b> {detected_high}<br/>
  <b>Current missed as Medium/Low:</b> {missed_high}<br/>
  <br/>
  This page includes only the selected High examples. Low/Medium comparison examples are intentionally excluded.
</div>

{''.join(cards)}
</body>
</html>
"""

    OUT_HTML.write_text(html_text, encoding="utf-8")


def main():
    OUT_ASSETS.mkdir(parents=True, exist_ok=True)

    rows = read_rows()

    OUT_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    build_html(rows)

    print(f"Selected High examples: {len(rows)}")
    print(f"HTML: {OUT_HTML}")
    print(f"CSV: {OUT_CSV}")
    print(f"JSON: {OUT_JSON}")
    print(f"Assets: {OUT_ASSETS}")

    print("\\nSelected High analysis result:")
    for r in rows:
        flag = "HIGH" if r.get("predicted") == "high" else "NOT_HIGH"
        print(
            f"#{r['index']} | {flag:<8} | predicted={r.get('predicted'):<7} | "
            f"reason={r.get('reason')} | "
            f"highScore={r.get('high_score')} | "
            f"coreDamage={r.get('high_core_raster_damage')} | "
            f"symbolCover={r.get('high_symbol_cover_score')} | "
            f"multiBands={r.get('high_multiple_core_band_score')} | "
            f"textMix={r.get('high_text_mix_score')} | "
            f"text={r.get('text')}"
        )


if __name__ == "__main__":
    main()
