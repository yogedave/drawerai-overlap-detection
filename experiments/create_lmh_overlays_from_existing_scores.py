import csv
import json
import ast
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("output/text_crops_all_electrical_normalized")

SCORES_CSV = ROOT / "all_electrical_lmh_scores.csv"
PAGE_IMAGE = ROOT / "page0.png"

FULL_OVERLAY = ROOT / "all_electrical_lmh_full_overlay.png"
REVIEW_OVERLAY = ROOT / "all_electrical_lmh_medium_high_overlay.png"


def parse_bbox(value):
    if not value:
        return None
    try:
        return json.loads(value)
    except Exception:
        try:
            return ast.literal_eval(value)
        except Exception:
            return None


def read_rows():
    if not SCORES_CSV.exists():
        raise SystemExit(f"Scores CSV not found: {SCORES_CSV}")
    with SCORES_CSV.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def draw_overlay(rows, mode):
    if not PAGE_IMAGE.exists():
        raise SystemExit(f"Page image not found: {PAGE_IMAGE}")

    img = Image.open(PAGE_IMAGE).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")

    colors = {
        "high": (255, 0, 0, 255),
        "medium": (255, 165, 0, 255),
        "low": (0, 160, 0, 180),
    }

    fill_colors = {
        "high": (255, 0, 0, 45),
        "medium": (255, 165, 0, 35),
        "low": (0, 160, 0, 18),
    }

    font = ImageFont.load_default()

    counts = {"high": 0, "medium": 0, "low": 0}
    shown = 0

    for r in rows:
        pred = r.get("predicted", "unknown")

        if pred in counts:
            counts[pred] += 1

        if mode == "review" and pred not in ["high", "medium"]:
            continue

        if pred not in colors:
            continue

        bbox = parse_bbox(r.get("bbox"))
        if not bbox:
            continue

        x0, y0, x1, y1 = [float(v) for v in bbox]

        outline = colors[pred]
        fill = fill_colors[pred]
        width = 5 if pred == "high" else 3 if pred == "medium" else 1

        draw.rectangle([x0, y0, x1, y1], outline=outline, fill=fill, width=width)

        if pred in ["high", "medium"]:
            label = f"#{r['index']} {pred}"
            lx, ly = x0, max(0, y0 - 14)
            draw.rectangle([lx, ly, lx + 95, ly + 13], fill=(255, 255, 255, 220))
            draw.text((lx + 2, ly + 1), label, fill=outline, font=font)

        shown += 1

    # Legend
    draw.rectangle([20, 20, 590, 125], fill=(255, 255, 255, 235), outline=(0, 0, 0, 255), width=2)
    draw.text((35, 35), f"LMH overlay mode: {mode}", fill=(0, 0, 0, 255), font=font)
    draw.text((35, 55), "Red = High | Orange = Medium | Green = Low", fill=(0, 0, 0, 255), font=font)
    draw.text((35, 75), f"High: {counts['high']} | Medium: {counts['medium']} | Low: {counts['low']}", fill=(0, 0, 0, 255), font=font)
    draw.text((35, 95), f"Boxes drawn in this overlay: {shown}", fill=(0, 0, 0, 255), font=font)

    out = FULL_OVERLAY if mode == "full" else REVIEW_OVERLAY
    img.convert("RGB").save(out, quality=95)
    print("Overlay written:", out)


def main():
    rows = read_rows()
    draw_overlay(rows, "review")
    draw_overlay(rows, "full")


if __name__ == "__main__":
    main()
