import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path


def backup_file(path: Path):
    if path.exists():
        backup = path.with_suffix(path.suffix + ".before_job_lmh_backup")
        shutil.copy2(path, backup)
        return backup
    return None


def write_temp_ground_truth(root: Path, indices):
    """
    The LMH scoring script expects experiment_ground_truth_v2.json inside ROOT.
    For all-label prediction, we create temporary dummy GT where expected=unknown.
    """
    gt_path = root / "experiment_ground_truth_v2.json"
    backup = backup_file(gt_path)

    data = {
        str(idx): {
            "expected": "unknown",
            "reason": "temporary job all-label prediction run"
        }
        for idx in indices
    }

    gt_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return gt_path, backup


def restore_ground_truth(gt_path: Path, backup):
    if backup and backup.exists():
        shutil.copy2(backup, gt_path)


def patch_temp_indices(root: Path, lmh_script: Path, indices, pdf_path: Path):
    """
    Create a job-local temporary copy of the LMH script.

    We do not modify the original LMH scoring script.
    We only patch:
    - ROOT path
    - PDF_PATH
    - TEST_INDICES
    - output filenames
    - correctness check to always OK because this is prediction mode
    """
    temp_script = root / "_run_lmh_job_temp.py"
    text = lmh_script.read_text(encoding="utf-8")

    # Patch ROOT hardcoded path.
    text = text.replace(
        'ROOT = Path("output/text_crops_all_electrical_normalized")',
        f'ROOT = Path({str(root)!r})'
    )

    # Patch PDF_PATH hardcoded path.
    text = text.replace(
        'PDF_PATH = Path("output/normalized/sample_normalized.pdf")',
        f'PDF_PATH = Path({str(pdf_path)!r})'
    )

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

    replacements = {
        "vector_low_medium_high_experiment_v1_scores.json": "all_electrical_lmh_scores.json",
        "vector_low_medium_high_experiment_v1_scores.csv": "all_electrical_lmh_scores.csv",
        "vector_low_medium_high_experiment_v1_review.html": "all_electrical_lmh_crop_review.html",
        "vector_low_medium_high_experiment_v1_debug": "all_electrical_lmh_debug",
        "vector_low_medium_high_experiment_v1_debug/": "all_electrical_lmh_debug/",
        "Low + Medium + High Vector Experiment V1": "All Electrical Labels LMH Prediction Review",
        "LMH-V1=": "JOB-LMH=",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # Reconstruct candidates directly from manifest to run without candidates.csv
    old_candidates_block = '    with CANDIDATES_CSV.open("r", encoding="utf-8") as f:\n        candidates = {int(r["index"]): r for r in csv.DictReader(f)}'
    
    new_candidates_block = """    # Reconstruct candidates directly from manifest to run without candidates.csv
    import re
    def text_subtype(text: str):
        t = text.upper().strip()
        if '"' in t and "C" in t and "(" in t and ")" in t:
            return "long_conduit_label"
        if '"' in t and "C" in t:
            return "conduit_label"
        if "-" in t and any(t.startswith(p) for p in ["CL", "NL", "QL", "LL", "NH", "CH", "LH", "LINV", "NTX", "CTX", "CLD"]):
            return "circuit_panel_label"
        if re.fullmatch(r"(L\d+-\d+R|5-\d+R)", t):
            return "device_nema_label"
        return "other"

    candidates = {}
    for m in manifest:
        text_rect = fitz.Rect(m["bbox"])
        candidates[int(m["index"])] = {
            "index": int(m["index"]),
            "text": m["text"],
            "subtype": text_subtype(m["text"]),
            "orientation": "vertical" if text_rect.height > text_rect.width * 1.4 else "horizontal",
            "confidence_level": "ignored",
            "crop_file": m.get("crop_file", ""),
            "debug_image_obstruction": "",
            "debug_image_render_diff": "",
        }"""
        
    text = text.replace(old_candidates_block, new_candidates_block)

    old_ok_block = '''        ok = (
            (r["expected"] == "low" and r["predicted"] in ["low", "ignored"])
            or (r["expected"] == "medium" and r["predicted"] == "medium")
            or (r["expected"] == "high" and r["predicted"] == "high")
        )'''

    text = text.replace(old_ok_block, "        ok = True")

    # Disable verbose print in temp script to speed up subprocess stdout reading
    old_print_block = """        print(
            f"{'OK' if ok else 'MISS'} #{r['index']} | "
            f"expected={r['expected']:<5} predicted={r['predicted']:<7} "
            f"current={str(r['current_level']):<7} "
            f"bands={r['unique_crossing_band_count']:<3} "
            f"bandScore={r['band_score']:<6} "
            f"shapeScore={r['compact_shape_score']:<6} "
            f"text={r['text']}"
        )"""
    text = text.replace(old_print_block, "        pass")

    temp_script.write_text(text, encoding="utf-8")
    return temp_script


def read_manifest_indices(root: Path):
    manifest_path = root / "text_crops_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")

    items = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [int(item["index"]) for item in items]


def summarize_scores(root: Path):
    out_csv = root / "all_electrical_lmh_scores.csv"
    out_json = root / "all_electrical_lmh_scores.json"
    out_summary_json = root / "all_electrical_lmh_summary.json"

    if not out_csv.exists():
        raise FileNotFoundError(f"LMH scores CSV not found: {out_csv}")

    with out_csv.open("r", encoding="utf-8") as f:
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

    out_summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Make sure JSON mirrors the enriched rows if later enriched.
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print("\nJob LMH summary:")
    print("Total:", summary["total"])
    for k in ["high", "medium", "low", "ignored", "unknown"]:
        if k in counts:
            print(f"{k}: {counts[k]}")

    return rows, summary


def enrich_bbox_from_manifest(root: Path, rows):
    manifest = json.loads((root / "text_crops_manifest.json").read_text(encoding="utf-8"))
    bbox_by_idx = {int(m["index"]): m["bbox"] for m in manifest}

    for r in rows:
        idx = int(r["index"])
        r["bbox"] = json.dumps(bbox_by_idx[idx])

    out_csv = root / "all_electrical_lmh_scores.csv"
    out_json = root / "all_electrical_lmh_scores.json"

    if rows:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Job output folder containing text_crops_manifest.json and crops/")
    parser.add_argument("--lmh-script", default="scripts/score_text_vector_low_medium_high_experiment_v1_PROD_NODEBUG.py")
    parser.add_argument("--pdf", required=True, help="Normalized PDF path matching this job manifest/crops")
    args = parser.parse_args()

    root = Path(args.root)
    lmh_script = Path(args.lmh_script)
    pdf_path = Path(args.pdf)

    if not root.exists():
        raise FileNotFoundError(f"Job root does not exist: {root}")

    if not lmh_script.exists():
        raise FileNotFoundError(f"LMH script not found: {lmh_script}")

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    indices = read_manifest_indices(root)
    print(f"Job electrical label indices: {len(indices)}")

    gt_path, backup = write_temp_ground_truth(root, indices)
    temp_script = patch_temp_indices(root, lmh_script, indices, pdf_path)

    try:
        print("Running job all-label LMH scoring...")
        if getattr(sys, 'frozen', False):
            subprocess.run([sys.executable, "--run-script", str(temp_script)], check=True)
        else:
            subprocess.run([sys.executable, str(temp_script)], check=True)
    finally:
        restore_ground_truth(gt_path, backup)

    rows, summary = summarize_scores(root)
    enrich_bbox_from_manifest(root, rows)

    print("\nDone.")
    print(f"Scores CSV:   {root / 'all_electrical_lmh_scores.csv'}")
    print(f"Scores JSON:  {root / 'all_electrical_lmh_scores.json'}")
    print(f"Summary JSON: {root / 'all_electrical_lmh_summary.json'}")


if __name__ == "__main__":
    main()
