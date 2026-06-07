import csv
import html
import json
import shutil
from pathlib import Path


ROOT = Path("output/text_crops_all_electrical_normalized")

SOURCE_CSV = ROOT / "vector_low_medium_high_experiment_v1_scores.csv"

OUT_HTML = ROOT / "high_only_rule_experiment_v2_review.html"
OUT_CSV = ROOT / "high_only_rule_experiment_v2_scores.csv"
OUT_JSON = ROOT / "high_only_rule_experiment_v2_scores.json"
OUT_ASSETS = ROOT / "high_only_rule_experiment_v2_assets"

SELECTED_HIGH_INDICES = [
    24, 121, 213, 633, 657, 687, 771, 811, 324, 525,
    366, 135, 1063, 1008, 1005, 959, 821, 815, 812
]


def f(row, key, default=0.0):
    try:
        return float(row.get(key, default) or default)
    except Exception:
        return default


def i(row, key, default=0):
    try:
        return int(float(row.get(key, default) or default))
    except Exception:
        return default


def apply_high_v2_rules(row):
    """
    High-only rule experiment based on visual/metric research.

    This is analysis-only and applies only to selected High examples.
    It does not modify the production/locked Low+Medium code.
    """

    shape = f(row, "compact_shape_score")
    symbol_cover = f(row, "high_symbol_cover_score")
    raster_core = f(row, "raster_colored_core_score")
    raster_contact = f(row, "raster_colored_contact_score")
    core_damage = f(row, "high_core_raster_damage")

    bands = i(row, "unique_crossing_band_count")
    colored_bands = i(row, "colored_band_count")
    thick_bands = i(row, "thick_band_count")
    band_score = f(row, "band_score")
    multi_bands = f(row, "high_multiple_core_band_score")

    text_mix = f(row, "high_text_mix_score")
    orientation = (row.get("orientation") or "").lower()

    contact_score = f(row, "contact_score")
    contact_lines = i(row, "contact_line_count")
    contact_curves = i(row, "contact_curve_count")
    contact_colored_lines = i(row, "contact_colored_line_count")
    contact_colored_curves = i(row, "contact_colored_curve_count")

    reasons = []

    # Group A — Shape cover High
    if shape >= 95:
        reasons.append("A1_shapeScore_very_high")
    elif shape >= 60 and core_damage >= 55:
        reasons.append("A2_shapeScore_moderate_plus_coreDamage")
    elif shape >= 40 and core_damage >= 75:
        reasons.append("A3_shapeScore_low_moderate_plus_strong_coreDamage")

    # Group B — Severe core pollution
    if core_damage >= 90 and raster_core >= 50 and raster_contact >= 70:
        reasons.append("B1_severe_core_pollution")
    elif (
        core_damage >= 80
        and raster_core >= 45
        and contact_score >= 80
        and (
            shape >= 35
            or contact_colored_lines >= 1
            or contact_colored_curves >= 1
        )
    ):
        reasons.append("B2_core_pollution_with_contact_support")

    # Group C — Multiple / single severe band obstruction
    if bands >= 3 and band_score >= 95 and core_damage >= 60:
        reasons.append("C1_multiple_bands_high")
    elif (
        bands >= 1
        and core_damage >= 90
        and raster_core >= 80
        and (
            colored_bands >= 1
            or thick_bands >= 1
            or band_score >= 45
        )
    ):
        reasons.append("C2_single_or_few_bands_severe_core_damage")

    # Group D — Text mix / character confusion
    # Useful for both orientations, but vertical gets a slightly more sensitive rule.
    if orientation == "vertical":
        if core_damage >= 90 and text_mix >= 80:
            reasons.append("D1_vertical_textMix_severe")
        elif (
            core_damage >= 60
            and text_mix >= 70
            and (
                colored_bands >= 1
                or contact_colored_lines >= 1
                or contact_colored_curves >= 1
            )
        ):
            reasons.append("D2_vertical_textMix_moderate_with_colored_contact")
    else:
        if core_damage >= 90 and text_mix >= 85:
            reasons.append("D3_horizontal_textMix_severe")
        elif (
            core_damage >= 75
            and text_mix >= 75
            and (
                colored_bands >= 1
                or contact_colored_lines >= 1
                or contact_colored_curves >= 1
                or raster_contact >= 60
            )
        ):
            reasons.append("D4_horizontal_textMix_with_support")

    predicted_high_v2 = "high" if reasons else "not_high"

    return predicted_high_v2, ";".join(reasons) if reasons else "no_high_rule_matched"


def copy_asset(rel_path):
    if not rel_path:
        return ""

    src = ROOT / rel_path
    if not src.exists():
        return rel_path

    dest = OUT_ASSETS / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)

    return str(Path("high_only_rule_experiment_v2_assets") / rel_path)


def metric_line(row):
    return (
        f"shapeScore={row.get('compact_shape_score', '')}, "
        f"high_symbol_cover_score={row.get('high_symbol_cover_score', '')}, "
        f"rasterColorCore={row.get('raster_colored_core_score', '')}, "
        f"high_core_raster_damage={row.get('high_core_raster_damage', '')}, "
        f"bands={row.get('unique_crossing_band_count', '')}, "
        f"bandScore={row.get('band_score', '')}, "
        f"high_multiple_core_band_score={row.get('high_multiple_core_band_score', '')}, "
        f"high_text_mix_score={row.get('high_text_mix_score', '')}, "
        f"rasterColorContact={row.get('raster_colored_contact_score', '')}, "
        f"contactScore={row.get('contact_score', '')}, "
        f"contactLines={row.get('contact_line_count', '')}, "
        f"contactCurves={row.get('contact_curve_count', '')}, "
        f"contactColoredLines={row.get('contact_colored_line_count', '')}, "
        f"contactColoredCurves={row.get('contact_colored_curve_count', '')}"
    )


def read_selected_rows():
    if not SOURCE_CSV.exists():
        raise SystemExit(f"Missing source CSV: {SOURCE_CSV}")

    with SOURCE_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_idx = {int(r["index"]): r for r in rows}

    missing = [idx for idx in SELECTED_HIGH_INDICES if idx not in by_idx]
    if missing:
        raise SystemExit(f"Missing indices in source CSV: {missing}")

    selected = []

    for idx in SELECTED_HIGH_INDICES:
        row = dict(by_idx[idx])
        predicted_high_v2, reason_high_v2 = apply_high_v2_rules(row)
        row["high_v2_selected_prediction"] = predicted_high_v2
        row["high_v2_selected_reason"] = reason_high_v2
        selected.append(row)

    return selected


def build_html(rows):
    cards = []

    for row in rows:
        idx = int(row["index"])
        pred = row["high_v2_selected_prediction"]
        old_pred = row.get("predicted", "")

        card_class = "hit" if pred == "high" else "miss"

        crop = copy_asset(row.get("crop_file", ""))
        oi = copy_asset(row.get("debug_image_obstruction", ""))
        rd = copy_asset(row.get("debug_image_render_diff", ""))
        vector = copy_asset(row.get("debug_image_low_only", ""))

        cards.append(f"""
        <div class="card {card_class}">
          <div class="head">
            <h2>{html.escape(pred.upper())} — #{idx} — {html.escape(row.get("text", ""))}</h2>
            <div class="line">
              Expected High-set label: <b>HIGH</b>
              &nbsp; | &nbsp;
              Previous prediction: <b>{html.escape(old_pred.upper())}</b>
              &nbsp; | &nbsp;
              New High-only prediction: <b>{html.escape(pred.upper())}</b>
              &nbsp; | &nbsp;
              Reason: <b>{html.escape(row.get("high_v2_selected_reason", ""))}</b>
            </div>
            <div class="metric-line">
              {html.escape(metric_line(row))}
            </div>
          </div>

          <div class="grid">
            <div>
              <div class="img-title">Original crop</div>
              <img src="{html.escape(crop)}" />
            </div>
            <div>
              <div class="img-title">Old OI</div>
              <img src="{html.escape(oi)}" />
            </div>
            <div>
              <div class="img-title">Old RD</div>
              <img src="{html.escape(rd)}" />
            </div>
            <div>
              <div class="img-title">Current vector / high debug</div>
              <img src="{html.escape(vector)}" />
            </div>
          </div>
        </div>
        """)

    high_count = sum(1 for r in rows if r["high_v2_selected_prediction"] == "high")
    not_high_count = len(rows) - high_count

    html_text = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>High-only Rule Experiment V2</title>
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
.card.hit {{
  border-left: 8px solid #1c8c3a;
}}
.card.miss {{
  border-left: 8px solid #d97706;
}}
.head {{
  background: #fff3d8;
  border-radius: 8px;
  padding: 12px;
  margin-bottom: 14px;
}}
h1, h2 {{
  margin: 0 0 8px 0;
}}
.line {{
  font-size: 15px;
  margin-bottom: 8px;
}}
.metric-line {{
  font-family: Menlo, Consolas, monospace;
  font-size: 13px;
  line-height: 1.6;
}}
.grid {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 12px;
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
</style>
</head>
<body>
<h1>High-only Rule Experiment V2</h1>

<div class="summary">
  <b>Purpose:</b> Test proposed High rules only on selected High examples.<br/>
  <b>Selected examples:</b> {len(rows)}<br/>
  <b>Predicted High by new High-only rules:</b> {high_count}<br/>
  <b>Still Not High:</b> {not_high_count}<br/>
  <br/>
  This does not modify locked Low/Medium logic or the main pipeline.
</div>

{''.join(cards)}
</body>
</html>
"""

    OUT_HTML.write_text(html_text, encoding="utf-8")


def main():
    OUT_ASSETS.mkdir(parents=True, exist_ok=True)

    rows = read_selected_rows()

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

    print("\nHigh-only V2 result:")
    for row in rows:
        print(
            f"#{row['index']} | new={row['high_v2_selected_prediction']:<8} | "
            f"old={row.get('predicted'):<7} | "
            f"reason={row['high_v2_selected_reason']} | "
            f"shape={row.get('compact_shape_score')} | "
            f"core={row.get('raster_colored_core_score')} | "
            f"coreDamage={row.get('high_core_raster_damage')} | "
            f"bands={row.get('unique_crossing_band_count')} | "
            f"bandScore={row.get('band_score')} | "
            f"textMix={row.get('high_text_mix_score')} | "
            f"text={row.get('text')}"
        )


if __name__ == "__main__":
    main()
