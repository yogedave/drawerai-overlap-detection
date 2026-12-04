import csv
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("output/text_crops_all_electrical_normalized")

SCORES_CSV = ROOT / "all_electrical_lmh_scores.csv"
MANIFEST_JSON = ROOT / "text_crops_manifest.json"
PAGE_IMAGE = ROOT / "page0_review_100dpi.png"

REVIEW_OVERLAY = ROOT / "all_electrical_lmh_medium_high_overlay_CROPBOX_100dpi.png"
FULL_OVERLAY = ROOT / "all_electrical_lmh_full_overlay_CROPBOX_100dpi.png"

# manifest coordinates are PDF points; 100 DPI render = 100/72 pixels per point
SCALE = 100 / 72


def read_scores():
    with SCORES_CSV.open("r", encoding="utf-8") as f:
        return {int(r["index"]): r for r in csv.DictReader(f)}


def read_manifest():
    data = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    return {int(m["index"]): m for m in data}


def draw_overlay(mode):
    scores = read_scores()
    manifest = read_manifest()

    img = Image.open(PAGE_IMAGE).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")
    font = ImageFont.load_default()

    colors = {
        "high": (255, 0, 0, 255),
        "medium": (255, 165, 0, 255),
        "low": (0, 160, 0, 220),
    }

    counts = {"high": 0, "medium": 0, "low": 0}
    shown = 0

    for idx, r in scores.items():
        pred = r.get("predicted", "unknown")

        if pred in counts:
            counts[pred] += 1

        if mode == "review" and pred not in ["high", "medium"]:
            continue

        if pred not in colors:
            continue

        m = manifest.get(idx)
        if not m:
            continue

        # Use crop_bbox, not tight bbox, for visual review
        x0, y0, x1, y1 = [float(v) * SCALE for v in m["crop_bbox"]]

        outline = colors[pred]
        width = 4 if pred == "high" else 3 if pred == "medium" else 1

        draw.rectangle([x0, y0, x1, y1], outline=outline, width=width)

        if pred in ["high", "medium"]:
            label = f"#{idx} {pred}"
            lx, ly = x0, max(0, y0 - 13)
            draw.rectangle([lx, ly, lx + 85, ly + 12], fill=(255, 255, 255, 235))
            draw.text((lx + 2, ly), label, fill=outline, font=font)

        shown += 1

    draw.rectangle([20, 20, 650, 125], fill=(255, 255, 255, 235), outline=(0, 0, 0, 255), width=2)
    draw.text((35, 35), f"LMH overlay using crop_bbox | mode={mode}", fill=(0, 0, 0, 255), font=font)
    draw.text((35, 55), "Red outline = High | Orange outline = Medium | Green outline = Low", fill=(0, 0, 0, 255), font=font)
    draw.text((35, 75), f"High: {counts['high']} | Medium: {counts['medium']} | Low: {counts['low']}", fill=(0, 0, 0, 255), font=font)
    draw.text((35, 95), f"Boxes drawn: {shown}", fill=(0, 0, 0, 255), font=font)

    out = REVIEW_OVERLAY if mode == "review" else FULL_OVERLAY
    img.convert("RGB").save(out, quality=95)
    print("Written:", out)


draw_overlay("review")
draw_overlay("full")
