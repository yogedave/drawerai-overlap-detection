import json
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, Any

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Force PyInstaller to bundle libraries used by dynamically executed scripts
import fitz
import PIL
import PIL.Image
import PIL.ImageDraw
import numpy

# Handle path resolutions based on frozen/compiled state
if getattr(sys, 'frozen', False):
    # PyInstaller temporary extraction folder
    BUNDLE_ROOT = Path(sys._MEIPASS)
    ROOT = BUNDLE_ROOT
    UI_ROOT = BUNDLE_ROOT / "ui"
    OUTPUT_ROOT = BUNDLE_ROOT / "output" / "text_crops_all_electrical_normalized"
    # Persistent storage folder next to the executable
    EXE_DIR = Path(sys.executable).resolve().parent
    UPLOAD_DIR = EXE_DIR / "storage" / "lmh_uploads"
    JOB_DIR = EXE_DIR / "storage" / "lmh_jobs"
else:
    ROOT = Path(__file__).resolve().parent
    UI_ROOT = ROOT / "ui"
    OUTPUT_ROOT = ROOT / "output" / "text_crops_all_electrical_normalized"
    UPLOAD_DIR = ROOT / "storage" / "lmh_uploads"
    JOB_DIR = ROOT / "storage" / "lmh_jobs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
JOB_DIR.mkdir(parents=True, exist_ok=True)
# Generated output folder; created on start because it is not tracked in git.
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="DrawerAI LMH Review Server")

jobs: Dict[str, Dict[str, Any]] = {}
uploads: Dict[str, Dict[str, Any]] = {}


@app.get("/")
def home():
    ui_path = UI_ROOT / "lmh_upload_process_ui.html"
    if not ui_path.exists():
        return JSONResponse(
            {"error": f"UI file not found: {ui_path}"},
            status_code=404,
        )
    return FileResponse(
        ui_path,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/conduit-calculator")
def conduit_calculator():
    calc_path = UI_ROOT / "conduit_calculator.html"
    if not calc_path.exists():
        return JSONResponse(
            {"error": f"Calculator file not found: {calc_path}"},
            status_code=404,
        )
    return FileResponse(
        calc_path,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/review")
def review_latest_sample_fallback():
    """
    Backward-compatible fallback for the old fixed sample review.
    Real processed jobs should use /review/{job_id}.
    """
    review_path = OUTPUT_ROOT / "lmh_interactive_fullpage_review.html"
    if not review_path.exists():
        return JSONResponse(
            {"error": f"Review file not found: {review_path}"},
            status_code=404,
        )
    return FileResponse(
        review_path,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/review/{job_id}")
def review_job(job_id: str):
    review_path = JOB_DIR / job_id / "lmh_interactive_fullpage_review.html"
    if not review_path.exists():
        return JSONResponse(
            {"error": f"Review file not found for job {job_id}: {review_path}"},
            status_code=404,
        )
    return FileResponse(
        review_path,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        return JSONResponse({"error": "Only PDF files are supported."}, status_code=400)

    file_id = str(uuid.uuid4())
    safe_name = Path(file.filename).name
    saved_path = UPLOAD_DIR / f"{file_id}_{safe_name}"

    with saved_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    uploads[file_id] = {
        "file_id": file_id,
        "filename": safe_name,
        "saved_path": str(saved_path),
        "size_bytes": saved_path.stat().st_size,
    }

    return uploads[file_id]


def read_processing_summary(job_id: str):
    summary_path = JOB_DIR / job_id / "processing_summary.json"
    if not summary_path.exists():
        return None

    try:
        return json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def extract_final_summary(job_id: str):
    processing_summary = read_processing_summary(job_id)
    if not processing_summary:
        return None

    lmh = processing_summary.get("lmh_summary") or {}
    counts = lmh.get("counts") or {}

    active_total = counts.get("high", 0) + counts.get("medium", 0) + counts.get("low", 0)

    return {
        "labels_total": active_total,
        "total_processed": lmh.get("total", 0),
        "high": counts.get("high", 0),
        "medium": counts.get("medium", 0),
        "low": counts.get("low", 0),
        "review_url": f"/review/{job_id}",
        "total_elapsed_seconds": processing_summary.get("total_elapsed_seconds"),
        "timings_seconds": processing_summary.get("timings_seconds", {}),
    }


def run_processing_job(job_id: str, file_id: str):
    started_at = time.time()

    upload = uploads.get(file_id)
    if not upload:
        jobs[job_id].update({
            "status": "error",
            "stage": "error",
            "stage_label": "Upload not found",
            "progress": 0,
            "error": f"Could not find uploaded file for file_id={file_id}",
            "elapsed_seconds": round(time.time() - started_at, 2),
        })
        return

    pdf_path = Path(upload["saved_path"])

    if getattr(sys, 'frozen', False):
        cmd = [
            sys.executable,
            "--pipeline",
            "--pdf",
            str(pdf_path),
            "--job-id",
            job_id,
            "--crop-dpi",
            "150",
        ]
        cwd_dir = str(EXE_DIR)
    else:
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "run_lmh_pipeline_for_pdf.py"),
            "--pdf",
            str(pdf_path),
            "--job-id",
            job_id,
            "--crop-dpi",
            "150",
        ]
        cwd_dir = str(ROOT)

    jobs[job_id].update({
        "status": "running",
        "stage": "pipeline_started",
        "stage_label": "Real LMH pipeline running",
        "progress": 5,
        "elapsed_seconds": 0,
        "command": " ".join(cmd),
    })

    try:
        process = subprocess.Popen(
            cmd,
            cwd=cwd_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        logs = []

        assert process.stdout is not None

        for line in process.stdout:
            line = line.rstrip()
            if line:
                logs.append(line)
                logs = logs[-80:]

            elapsed = round(time.time() - started_at, 2)

            stage = jobs[job_id].get("stage", "pipeline_running")
            stage_label = jobs[job_id].get("stage_label", "Real LMH pipeline running")
            progress = jobs[job_id].get("progress", 10)

            lower = line.lower()

            if "=== normalize_pdf ===" in line:
                stage = "normalize_pdf"
                stage_label = "Normalizing PDF"
                progress = 8
            elif "=== export_text_crops ===" in line:
                stage = "export_text_crops"
                stage_label = "Extracting electrical label crops"
                progress = 20
            elif "=== candidate_generation ===" in line:
                stage = "candidate_generation"
                stage_label = "Generating readability candidates"
                progress = 40
            elif "=== lmh_scoring ===" in line:
                stage = "lmh_scoring"
                stage_label = "Running LMH scoring"
                progress = 70
            elif "=== review_html_generation ===" in line:
                stage = "review_html_generation"
                stage_label = "Generating review UI"
                progress = 92
            elif "=== done ===" in lower:
                stage = "finalizing"
                stage_label = "Finalizing output"
                progress = 98

            jobs[job_id].update({
                "status": "running",
                "stage": stage,
                "stage_label": stage_label,
                "progress": progress,
                "elapsed_seconds": elapsed,
                "logs": logs,
            })

        return_code = process.wait()
        elapsed = round(time.time() - started_at, 2)

        if return_code != 0:
            jobs[job_id].update({
                "status": "error",
                "stage": "error",
                "stage_label": "Processing failed",
                "progress": jobs[job_id].get("progress", 0),
                "elapsed_seconds": elapsed,
                "error": f"Pipeline failed with exit code {return_code}",
                "logs": logs,
            })
            return

        final_summary = extract_final_summary(job_id)

        jobs[job_id].update({
            "status": "done",
            "stage": "done",
            "stage_label": "Processing complete",
            "progress": 100,
            "elapsed_seconds": elapsed,
            "summary": final_summary or {
                "labels_total": 0,
                "high": 0,
                "medium": 0,
                "low": 0,
                "review_url": f"/review/{job_id}",
            },
            "logs": logs,
        })

    except Exception as e:
        jobs[job_id].update({
            "status": "error",
            "stage": "error",
            "stage_label": "Processing failed",
            "progress": jobs[job_id].get("progress", 0),
            "elapsed_seconds": round(time.time() - started_at, 2),
            "error": str(e),
        })


@app.post("/api/process/{file_id}")
def process_pdf(file_id: str):
    if file_id not in uploads:
        return JSONResponse({"error": "Uploaded file not found"}, status_code=404)

    job_id = f"ui_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

    jobs[job_id] = {
        "job_id": job_id,
        "file_id": file_id,
        "filename": uploads[file_id]["filename"],
        "status": "queued",
        "stage": "queued",
        "stage_label": "Queued",
        "progress": 0,
        "elapsed_seconds": 0,
        "summary": None,
        "logs": [],
    }

    thread = threading.Thread(
        target=run_processing_job,
        args=(job_id, file_id),
        daemon=True,
    )
    thread.start()

    return {"job_id": job_id}


@app.get("/api/status/{job_id}")
def job_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        return JSONResponse({"error": "Job not found"}, status_code=404)

    # Keep elapsed time live while running.
    return job


@app.post("/api/clear-storage")
def clear_storage():
    try:
        # Clear uploads directory content
        for item in UPLOAD_DIR.iterdir():
            if item.is_file() or item.is_symlink():
                item.unlink()
            elif item.is_dir():
                shutil.rmtree(item)

        # Clear jobs directory content
        for item in JOB_DIR.iterdir():
            if item.is_file() or item.is_symlink():
                item.unlink()
            elif item.is_dir():
                shutil.rmtree(item)

        # Reset in-memory dictionaries
        jobs.clear()
        uploads.clear()

        return {"status": "success", "message": "Storage cache cleared successfully."}
    except Exception as e:
        return JSONResponse(
            {"status": "error", "message": f"Failed to clear storage: {str(e)}"},
            status_code=500,
        )


app.mount(
    "/output/text_crops_all_electrical_normalized",
    StaticFiles(directory=str(OUTPUT_ROOT)),
    name="lmh_output",
)

app.mount(
    "/output",
    StaticFiles(directory=str(ROOT / "output")),
    name="output",
)

app.mount(
    "/storage/lmh_jobs",
    StaticFiles(directory=str(JOB_DIR)),
    name="lmh_jobs",
)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    if getattr(sys, 'frozen', False):
        multiprocessing.set_executable(sys.executable)
    if len(sys.argv) > 1 and sys.argv[1] == "--pipeline":
        import scripts.run_lmh_pipeline_for_pdf as pipeline
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        pipeline.main()
    elif len(sys.argv) > 1 and sys.argv[1] == "--export-crops":
        import scripts.export_text_crops as export_crops
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        export_crops.main()
    elif len(sys.argv) > 1 and sys.argv[1] == "--run-lmh":
        import scripts.run_lmh_on_job_labels as run_lmh
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        run_lmh.main()
    elif len(sys.argv) > 1 and sys.argv[1] == "--create-review":
        import scripts.create_lmh_interactive_fullpage_review_job as create_review
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        create_review.main()
    elif len(sys.argv) > 2 and sys.argv[1] == "--run-script":
        script_path = Path(sys.argv[2])
        script_code = script_path.read_text(encoding="utf-8")
        sys.argv = [sys.argv[0]] + sys.argv[3:]
        exec(script_code, globals(), globals())
    else:
        import uvicorn
        uvicorn.run(app, host="127.0.0.1", port=8000)
