import argparse
import json
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import fitz


JOBS_ROOT = Path("storage/lmh_jobs")


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def run_step(name, cmd, timings):
    print(f"\n=== {name} ===")
    print("Command:", " ".join(str(x) for x in cmd))

    start = time.time()
    subprocess.run(cmd, check=True)
    elapsed = round(time.time() - start, 2)

    timings[name] = elapsed
    print(f"{name} completed in {elapsed} seconds")


def normalize_pdf(input_pdf: Path, normalized_pdf: Path):
    doc = fitz.open(input_pdf)
    normalized_pdf.parent.mkdir(parents=True, exist_ok=True)

    doc.save(
        normalized_pdf,
        garbage=4,
        deflate=True,
        clean=True,
    )

    page_count = doc.page_count
    page_size = str(doc[0].rect) if page_count else ""
    doc.close()

    return {
        "page_count": page_count,
        "page_1_size": page_size,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Input PDF to process")
    parser.add_argument("--job-id", default="", help="Optional stable job id")
    parser.add_argument("--crop-dpi", type=int, default=300)
    parser.add_argument("--padding-pt", type=float, default=18)
    parser.add_argument("--limit", type=int, default=0, help="0 means no limit")
    args = parser.parse_args()

    input_pdf = Path(args.pdf)
    if not input_pdf.exists():
        raise FileNotFoundError(f"Input PDF not found: {input_pdf}")

    job_id = args.job_id.strip() or f"lmh_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    uploaded_pdf = job_dir / "uploaded.pdf"
    normalized_pdf = job_dir / "normalized.pdf"
    summary_json = job_dir / "processing_summary.json"

    timings = {}
    total_start = time.time()

    print("Job ID:", job_id)
    print("Job folder:", job_dir)
    print("Input PDF:", input_pdf)

    shutil.copy2(input_pdf, uploaded_pdf)

    print("\n=== normalize_pdf ===")
    start = time.time()
    pdf_info = normalize_pdf(uploaded_pdf, normalized_pdf)
    timings["normalize_pdf"] = round(time.time() - start, 2)
    print(f"Normalized PDF: {normalized_pdf}")
    print(f"normalize_pdf completed in {timings['normalize_pdf']} seconds")

    if getattr(sys, 'frozen', False):
        export_cmd = [sys.executable, "--export-crops"]
    else:
        export_cmd = [sys.executable, "scripts/export_text_crops.py"]

    run_step(
        "export_text_crops",
        export_cmd + [
            "--pdf",
            str(normalized_pdf),
            "--out-dir",
            str(job_dir),
            "--dpi",
            str(args.crop_dpi),
            "--padding-pt",
            str(args.padding_pt),
            "--limit",
            str(args.limit),
        ],
        timings,
    )

    # Skip candidate_generation since it is redundant and not needed by scoring anymore.
    # run_step(
    #     "candidate_generation",
    #     [
    #         sys.executable,
    #         "scripts/run_all_electrical_pipeline.py",
    #         "--input-dir",
    #         str(job_dir),
    #     ],
    #     timings,
    # )

    if getattr(sys, 'frozen', False):
        bundle_dir = Path(sys._MEIPASS)
        lmh_script_path = bundle_dir / "scripts" / "score_text_vector_low_medium_high_experiment_v1_PROD_NODEBUG.py"
        scoring_cmd = [sys.executable, "--run-lmh"]
    else:
        lmh_script_path = Path("scripts/score_text_vector_low_medium_high_experiment_v1_PROD_NODEBUG.py")
        scoring_cmd = [sys.executable, "scripts/run_lmh_on_job_labels.py"]

    run_step(
        "lmh_scoring",
        scoring_cmd + [
            "--root",
            str(job_dir),
            "--pdf",
            str(normalized_pdf),
            "--lmh-script",
            str(lmh_script_path),
        ],
        timings,
    )

    # Copy files to preserve output structure and backwards compatibility
    shutil.copy2(job_dir / "all_electrical_lmh_scores.csv", job_dir / "all_electrical_candidates.csv")
    shutil.copy2(job_dir / "all_electrical_lmh_scores.json", job_dir / "all_electrical_candidates.json")

    review_html = job_dir / "lmh_interactive_fullpage_review.html"

    if getattr(sys, 'frozen', False):
        review_cmd = [sys.executable, "--create-review"]
    else:
        review_cmd = [sys.executable, "scripts/create_lmh_interactive_fullpage_review_job.py"]

    run_step(
        "review_html_generation",
        review_cmd + [
            "--pdf",
            str(normalized_pdf),
            "--scores-csv",
            str(job_dir / "all_electrical_lmh_scores.csv"),
            "--manifest-json",
            str(job_dir / "text_crops_manifest.json"),
            "--out-html",
            str(review_html),
            "--source-name",
            input_pdf.name,
        ],
        timings,
    )

    total_elapsed = round(time.time() - total_start, 2)

    lmh_summary_path = job_dir / "all_electrical_lmh_summary.json"
    lmh_summary = {}
    if lmh_summary_path.exists():
        lmh_summary = json.loads(lmh_summary_path.read_text(encoding="utf-8"))

    processing_summary = {
        "job_id": job_id,
        "status": "done",
        "created_at": now_iso(),
        "input_pdf": str(input_pdf),
        "uploaded_pdf": str(uploaded_pdf),
        "normalized_pdf": str(normalized_pdf),
        "job_dir": str(job_dir),
        "review_html": str(review_html),
        "pdf_info": pdf_info,
        "timings_seconds": timings,
        "total_elapsed_seconds": total_elapsed,
        "lmh_summary": lmh_summary,
        "outputs": {
            "manifest": str(job_dir / "text_crops_manifest.json"),
            "candidates_csv": str(job_dir / "all_electrical_candidates.csv"),
            "lmh_scores_csv": str(job_dir / "all_electrical_lmh_scores.csv"),
            "lmh_scores_json": str(job_dir / "all_electrical_lmh_scores.json"),
            "lmh_summary_json": str(job_dir / "all_electrical_lmh_summary.json"),
            "review_html": str(review_html),
        },
    }

    summary_json.write_text(json.dumps(processing_summary, indent=2), encoding="utf-8")

    print("\n=== DONE ===")
    print("Job ID:", job_id)
    print("Total elapsed seconds:", total_elapsed)
    print("Summary JSON:", summary_json)
    print("Review HTML:", review_html)
    print("")
    print("Open review:")
    print(f"open {review_html}")


if __name__ == "__main__":
    main()
