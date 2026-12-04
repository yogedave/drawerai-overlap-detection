import json
import csv
from pathlib import Path
from PIL import Image
import numpy as np


ROOT = Path("output/text_crops")
MANIFEST_PATH = ROOT / "text_crops_manifest.json"
GROUND_TRUTH_PATH = ROOT / "ground_truth_examples.json"
OUT_CSV = ROOT / "scoring_diagnostic.csv"
OUT_JSON = ROOT / "scoring_diagnostic.json"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def compute_features(image_path: Path):
    img = Image.open(image_path).convert("RGB")
    arr = np.asarray(img).astype(np.int16)

    # Basic masks
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Dark pixels: black text/lines/symbols
    dark_mask = (r < 90) & (g < 90) & (b < 90)

    # Red bbox pixels from our crop exporter. We exclude them from feature calculation.
    red_box_mask = (r > 160) & (g < 80) & (b < 80)

    valid_mask = ~red_box_mask

    dark_count = int((dark_mask & valid_mask).sum())
    valid_count = int(valid_mask.sum())
    dark_density = dark_count / max(valid_count, 1)

    # Colored/highlight pixels: catches yellow cloud/markup and non-black obstruction.
    color_spread = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])
    colored_mask = (color_spread > 50) & valid_mask & (~dark_mask)
    colored_density = int(colored_mask.sum()) / max(valid_count, 1)

    # Detect long stroke-like rows/columns inside crop.
    dark_valid = dark_mask & valid_mask
    row_density = dark_valid.mean(axis=1)
    col_density = dark_valid.mean(axis=0)

    strong_rows = int((row_density > 0.18).sum())
    strong_cols = int((col_density > 0.18).sum())

    # Center-band density: obstruction through text usually damages center area.
    h, w = dark_valid.shape
    y0 = int(h * 0.30)
    y1 = int(h * 0.70)
    x0 = int(w * 0.10)
    x1 = int(w * 0.90)
    center = dark_valid[y0:y1, x0:x1]
    center_dark_density = float(center.mean()) if center.size else 0.0

    # Very simple first score. This is diagnostic, not final.
    score = (
        dark_density * 280
        + colored_density * 180
        + center_dark_density * 320
        + min(strong_rows, 20) * 1.5
        + min(strong_cols, 20) * 1.5
    )

    score = round(min(score, 100), 2)

    return {
        "dark_density": round(dark_density, 5),
        "colored_density": round(colored_density, 5),
        "center_dark_density": round(center_dark_density, 5),
        "strong_rows": strong_rows,
        "strong_cols": strong_cols,
        "score": score,
    }


def main():
    manifest = load_json(MANIFEST_PATH)
    gt = load_json(GROUND_TRUTH_PATH)

    by_index = {item["index"]: item for item in manifest}

    negative = set(gt["negative_clean_crop_indices"])
    positive = set(gt["positive_overlapped_crop_indices"])
    selected = sorted(negative | positive)

    rows = []

    for idx in selected:
        item = by_index.get(idx)
        if not item:
            print(f"WARNING: crop index missing in manifest: {idx}")
            continue

        crop_path = ROOT / item["crop_file"]
        if not crop_path.exists():
            print(f"WARNING: crop image missing: {crop_path}")
            continue

        features = compute_features(crop_path)

        expected = "overlapped" if idx in positive else "clean"

        rows.append({
            "index": idx,
            "text": item["text"],
            "expected": expected,
            "crop_file": item["crop_file"],
            **features,
        })

    # Sort by score descending so we can see strongest suspected overlaps first.
    rows_sorted = sorted(rows, key=lambda r: r["score"], reverse=True)

    OUT_JSON.write_text(json.dumps(rows_sorted, indent=2), encoding="utf-8")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "index",
                "text",
                "expected",
                "score",
                "dark_density",
                "colored_density",
                "center_dark_density",
                "strong_rows",
                "strong_cols",
                "crop_file",
            ],
        )
        writer.writeheader()
        writer.writerows(rows_sorted)

    print(f"Reviewed examples scored: {len(rows_sorted)}")
    print(f"CSV written to: {OUT_CSV}")
    print(f"JSON written to: {OUT_JSON}")

    print("\nTop 25 by score:")
    for r in rows_sorted[:25]:
        print(
            f"#{r['index']:>3} | {r['expected']:<10} | "
            f"score={r['score']:>6} | "
            f"dark={r['dark_density']:<8} | "
            f"center={r['center_dark_density']:<8} | "
            f"color={r['colored_density']:<8} | "
            f"text={r['text']}"
        )

    print("\nBottom 15 by score:")
    for r in rows_sorted[-15:]:
        print(
            f"#{r['index']:>3} | {r['expected']:<10} | "
            f"score={r['score']:>6} | "
            f"dark={r['dark_density']:<8} | "
            f"center={r['center_dark_density']:<8} | "
            f"color={r['colored_density']:<8} | "
            f"text={r['text']}"
        )


if __name__ == "__main__":
    main()
