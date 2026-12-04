import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("output/text_crops_all_electrical_normalized")

SOURCE_CANDIDATES = ROOT / "all_electrical_candidates.csv"
SOURCE_MANIFEST = ROOT / "text_crops_manifest.json"

# Our current best LMH scoring script
LMH_SCRIPT = Path("scripts/score_text_vector_low_medium_high_experiment_v1.py")

OUT_CSV = ROOT / "all_electrical_lmh_scores.csv"
OUT_JSON = ROOT / "all_electrical_lmh_scores.json"
OUT_SUMMARY_JSON = ROOT / "all_electrical_lmh_summary.json"

FULL_OVERLAY = ROOT / "all_electrical_lmh_full_overlay.png"
REVIEW_OVERLAY = ROOT / "all_electrical_lmh_medium_high_overlay.png"

PAGE_IMAGE = ROOT / "page0.png"


def backup_file(path):
    if path.exists():
        backup = path.with_suffix(path.suffix + ".before_all_lmh_backup")
        shutil.copy2(path, backup)
        return backup
    return None


def write_temp_ground_truth(indices):
    """
    The LMH script expects experiment_ground_truth_v2.json.
    For all-label prediction, we create a temporary dummy GT where expected=current unknown.
    We only need predictions, not correctness.
    """
    gt_path = ROOT / "experiment_ground_truth_v2.json"
    backup = backup_file(gt_path)

    data = {
        str(idx): {
            "expected": "unknown",
            "reason": "temporary all-label prediction run"
        }
        for idx in indices
    }

    gt_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return gt_path, backup


def restore_ground_truth(gt_path, backup):
    if backup and backup.exists():
        shutil.copy2(backup, gt_path)


def patch_temp_indices(indices):
    """
    Create a temporary copy of the LMH script that runs all indices.
    """
    temp_script = Path("scripts/run_lmh_all_labels_temp.py")
    text = LMH_SCRIPT.read_text(encoding="utf-8")

    start = text.find("LOW_INDICES =")
    end = text.find("def clamp(", start)
    if start == -1 or end == -1:
        raise RuntimeError("Could not locate index block in LMH script.")

    index_block = (
        "LOW_INDICES = []\n\n"
        "MEDIUM_INDICES = []\n\n"
        "HIGH_INDICES = []\n\n"
        f"TEST_INDICES = {indices!r}\n\n"
    )

    text = text[:start] + index_block + text[end:]

    # Rename outputs for all-label run
    replacements = {
        "vector_low_medium_high_experiment_v1_scores.json": "all_electrical_lmh_scores.json",
        "vector_low_medium_high_experiment_v1_scores.csv": "all_electrical_lmh_scores.csv",
        "vector_low_medium_high_experiment_v1_review.html": "all_electrical_lmh_crop_review.html",
        "vector_low_medium_high_experiment_v1_debug": "all_electrical_lmh_debug",
        "vector_low_medium_high_experiment_v1_debug/": "all_electrical_lmh_debug/",
        "Low + Medium + High Vector Experiment V1": "All Electrical Labels LMH Prediction Review",
        "LMH-V1=": "ALL-LMH=",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # Avoid correctness condition depending on expected low/medium/high.
    text = text.replace(
        '''        ok = (
            (r["expected"] == "low" and r["predicted"] in ["low", "ignored"])
            or (r["expected"] == "medium" and r["predicted"] == "medium")
            or (r["expected"] == "high" and r["predicted"] == "high")
        )''',
        '''        ok = True'''
    )

    text = text.replace(
        '''        ok = (
            (r["expected"] == "low" and r["predicted"] in ["low", "ignored"])
            or (r["expected"] == "medium" and r["predicted"] == "medium")
            or (r["expected"] == "high" and r["predicted"] == "high")
        )''',
        '''        ok = True'''
    )

    temp_script.write_text(text, encoding="utf-8")
    return temp_script


def read_manifest_indices():
    items = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    return [int(item["index"]) for item in items]


def summarize_scores():
    with OUT_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    counts = {}
    for r in rows:
        pred = r.get("predicted", "unknown")
        counts[pred] = counts.get(pred, 0) + 1

    summary = {
        "total": len(rows),
        "counts": counts,
        "high": [int(r["index"]) for r in rows if r.get("predicted") == "high"],
        "medium": [int(r["index"]) for r in rows if r.get("predicted") == "medium"],
        "low": [int(r["index"]) for r in rows if r.get("predicted") == "low"],
    }

    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nAll-label LMH summary:")
    print("Total:", summary["total"])
    for k in ["high", "medium", "low", "ignored", "unknown"]:
        if k in counts:
            print(f"{k}: {counts[k]}")

    return rows, summary


def get_page_image():
    if PAGE_IMAGE.exists():
        return PAGE_IMAGE

    # fallback search
    candidates = [
        ROOT / "page_1.png",
        Path("output/page0.png"),
        Path("output/text_crops_all_electrical/page0.png"),
        Path("output/text_crops_all_electrical_normalized/page0.png"),
    ]
    for p in candidates:
        if p.exists():
            return p

    raise RuntimeError(
        "Could not find full page PNG. Expected output/text_crops_all_electrical_normalized/page0.png"
    )


def draw_overlay(rows, mode):
    page_path = get_page_image()
    img = Image.open(page_path).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")

    colors = {
        "high": (255, 0, 0, 255),
        "medium": (255, 165, 0, 255),
        "low": (0, 160, 0, 180),
    }

    fill_colors = {
        "high": (255, 0, 0, 45),
        "medium": (255, 165, 0, 35),
        "low": (0, 160, 0, 20),
    }

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    shown = 0

    for r in rows:
        pred = r.get("predicted", "unknown")
        if mode == "review" and pred not in ["high", "medium"]:
            continue
        if pred not in colors:
            continue

        bbox = json.loads(r["bbox"].replace("'", '"')) if isinstance(r.get("bbox"), str) and r.get("bbox", "").startswith("[") else None

        if bbox is None:
            # Scores CSV may not contain bbox directly depending on script version.
            # Use crop/manifest fallback impossible here if not present.
            continue

        x0, y0, x1, y1 = [float(v) for v in bbox]

        outline = colors[pred]
        fill = fill_colors[pred]
        width = 5 if pred == "high" else 3 if pred == "medium" else 1

        draw.rectangle([x0, y0, x1, y1], outline=outline, fill=fill, width=width)

        if pred in ["high", "medium"]:
            label = f"#{r['index']} {pred}"
            lx, ly = x0, max(0, y0 - 14)
            draw.rectangle([lx, ly, lx + 85, ly + 13], fill=(255, 255, 255, 210))
            draw.text((lx + 2, ly + 1), label, fill=outline, font=font)

        shown += 1

    # Legend
    draw.rectangle([20, 20, 520, 115], fill=(255, 255, 255, 230), outline=(0, 0, 0, 255), width=2)
    draw.text((35, 35), f"LMH overlay mode: {mode}", fill=(0, 0, 0, 255), font=font)
    draw.text((35, 55), "Red = High | Orange = Medium | Green = Low", fill=(0, 0, 0, 255), font=font)
    draw.text((35, 75), f"Boxes drawn: {shown}", fill=(0, 0, 0, 255), font=font)

    out = FULL_OVERLAY if mode == "full" else REVIEW_OVERLAY
    img.convert("RGB").save(out, quality=95)
    print(f"Overlay written: {out}")


def enrich_bbox_from_manifest(rows):
    manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    bbox_by_idx = {int(m["index"]): m["bbox"] for m in manifest}

    for r in rows:
        idx = int(r["index"])
        r["bbox"] = json.dumps(bbox_by_idx[idx])

    # rewrite enriched CSV/JSON for easier inspection
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    OUT_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def main():
    indices = read_manifest_indices()
    print(f"All electrical label indices: {len(indices)}")

    gt_path, backup = write_temp_ground_truth(indices)
    temp_script = patch_temp_indices(indices)

    try:
        print("Running all-label LMH scoring...")
        subprocess.run([sys.executable, str(temp_script)], check=True)
    finally:
        restore_ground_truth(gt_path, backup)

    rows, summary = summarize_scores()
    enrich_bbox_from_manifest(rows)

    draw_overlay(rows, mode="review")
    draw_overlay(rows, mode="full")

    print("\nDone.")
    print(f"Review overlay: {REVIEW_OVERLAY}")
    print(f"Full overlay:   {FULL_OVERLAY}")
    print(f"Scores CSV:     {OUT_CSV}")
    print(f"Scores JSON:    {OUT_JSON}")
    print(f"Summary JSON:   {OUT_SUMMARY_JSON}")


if __name__ == "__main__":
    main()
