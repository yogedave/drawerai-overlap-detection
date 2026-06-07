import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "input"
JOB_DIR = ROOT / "storage" / "lmh_jobs"
SUMMARY_FILE = JOB_DIR / "batch_summary.html"

def get_pdf_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 2)

def main():
    print("====================================================")
    print("DrawerAI Batch PDF Processing & Performance Analyzer")
    print("====================================================\n")

    # Find all sample[0-9]+.pdf files
    pdf_paths = []
    for p in INPUT_DIR.glob("sample*.pdf"):
        name = p.stem
        # Filter out 'sample.pdf' to only process sample1.pdf through sample10.pdf
        if name != "sample" and name.startswith("sample") and name[6:].isdigit():
            pdf_paths.append(p)
    
    # Sort numerically (sample1, sample2, ... sample10)
    pdf_paths.sort(key=lambda x: int(x.stem[6:]))

    if not pdf_paths:
        print("No sample test PDFs found in input/ directory.")
        return

    print(f"Found {len(pdf_paths)} test PDFs to process:")
    for p in pdf_paths:
        print(f" - {p.name} ({get_pdf_size_mb(p)} MB)")
    print("")

    results = []

    for idx, pdf_path in enumerate(pdf_paths, 1):
        job_id = f"job_{pdf_path.stem}"
        pdf_size = get_pdf_size_mb(pdf_path)
        
        print(f"\n[{idx}/{len(pdf_paths)}] Processing {pdf_path.name} ({pdf_size} MB)...")
        print(f"Job ID: {job_id}")
        
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "run_lmh_pipeline_for_pdf.py"),
            "--pdf",
            str(pdf_path),
            "--job-id",
            job_id,
            "--crop-dpi",
            "150"
        ]
        
        # Check if job is already completed
        job_summary_path = JOB_DIR / job_id / "processing_summary.json"
        summary_data = {}
        if job_summary_path.exists():
            try:
                summary_data = json.loads(job_summary_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        start_time = time.time()
        success = False
        error_msg = ""
        
        skip_execution = False
        if summary_data.get("status") == "done":
            print(" -> Already successfully completed. Skipping execution.")
            success = True
            elapsed = summary_data.get("total_elapsed_seconds", 0.0)
            skip_execution = True
        
        if not skip_execution:
            try:
                # Execute the pipeline script streaming output directly to avoid pipe buffer deadlocks
                # Timeout is set to 300 seconds (5 minutes) as requested by the user
                res = subprocess.run(cmd, cwd=str(ROOT), timeout=300)
                elapsed = round(time.time() - start_time, 2)
                
                if res.returncode == 0:
                    success = True
                    print(f" -> Success! Processed in {elapsed} seconds.")
                else:
                    error_msg = f"Pipeline failed with exit code {res.returncode}"
                    print(f" -> FAILED with exit code {res.returncode}")
            except subprocess.TimeoutExpired:
                elapsed = round(time.time() - start_time, 2)
                error_msg = "Skipped (exceeded 5 minute limit)"
                print(f" -> TIMEOUT! {error_msg}")
            except Exception as e:
                elapsed = round(time.time() - start_time, 2)
                error_msg = str(e)
                print(f" -> ERROR during execution: {error_msg}")

        # Try to read the job output summary
        job_summary_path = JOB_DIR / job_id / "processing_summary.json"
        summary_data = {}
        if job_summary_path.exists():
            try:
                summary_data = json.loads(job_summary_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        # Unpack metrics
        lmh = summary_data.get("lmh_summary", {})
        counts = lmh.get("counts", {})
        pdf_info = summary_data.get("pdf_info", {})
        timings = summary_data.get("timings_seconds", {})

        job_result = {
            "name": pdf_path.name,
            "job_id": job_id,
            "success": success,
            "pdf_size_mb": pdf_size,
            "elapsed_seconds": elapsed,
            "error_msg": error_msg,
            "total_labels": lmh.get("total", 0),
            "high": counts.get("high", 0),
            "medium": counts.get("medium", 0),
            "low": counts.get("low", 0),
            "ignored": counts.get("ignored", 0),
            "page_count": pdf_info.get("page_count", 1),
            "page_1_size": pdf_info.get("page_1_size", "Unknown"),
            "timings": timings
        }
        
        results.append(job_result)
        
        # Write intermediate HTML dashboard so the user can inspect progress live!
        write_dashboard(results)

    print("\n====================================================")
    print("Batch processing completed!")
    print(f"Summary Dashboard: {SUMMARY_FILE}")
    print("====================================================")

def write_dashboard(results):
    rows_html = ""
    for r in results:
        if r["success"]:
            status_badge = '<span class="badge badge-success">Success</span>'
            action_btn = f'<a href="/review/{r["job_id"]}" target="_blank" class="btn">Launch Review Map 🔍</a>'
            metrics_html = f'''
                <span class="m-val m-high">{r["high"]}</span>
                <span class="m-val m-med">{r["medium"]}</span>
                <span class="m-val m-low">{r["low"]}</span>
            '''
        elif "Skipped" in r["error_msg"]:
            status_badge = '<span class="badge badge-warning">Skipped</span>'
            action_btn = '<span class="txt-muted">N/A</span>'
            metrics_html = '<span class="txt-muted" style="font-size: 12px; font-weight: 600;">Skipped (&gt;5m)</span>'
        else:
            status_badge = '<span class="badge badge-error">Failed</span>'
            action_btn = f'<span class="txt-error">{r["error_msg"][:40]}</span>'
            metrics_html = '<span class="txt-muted">N/A</span>'

        # Build detailed timing breakdown
        t = r["timings"]
        timing_breakdown = ""
        if t:
            timing_breakdown = " / ".join(f"{k}: {v}s" for k, v in t.items())
        else:
            timing_breakdown = r["error_msg"][:120] if r["error_msg"] else "Processing error"

        rows_html += f'''
        <tr>
            <td class="txt-bold">{r["name"]}</td>
            <td>{status_badge}</td>
            <td>{r["pdf_size_mb"]} MB</td>
            <td>{r["page_count"]}</td>
            <td>{r["total_labels"]}</td>
            <td>
                <div class="metrics-row">
                    {metrics_html}
                </div>
            </td>
            <td class="txt-bold text-accent">{r["elapsed_seconds"]}s</td>
            <td class="txt-small txt-muted">{timing_breakdown}</td>
            <td>{action_btn}</td>
        </tr>
        '''

    total_time = round(sum(r["elapsed_seconds"] for r in results), 1)
    total_labels = sum(r["total_labels"] for r in results)
    total_high = sum(r["high"] for r in results)
    total_med = sum(r["medium"] for r in results)
    total_low = sum(r["low"] for r in results)
    success_count = sum(1 for r in results if r["success"])

    html_content = f'''<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>DrawerAI Overlap Detection - Batch Performance Dashboard</title>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap" rel="stylesheet">
<style>
    :root {{
        --bg: #090d16;
        --panel: rgba(17, 24, 39, 0.7);
        --border: rgba(255, 255, 255, 0.08);
        --text: #f3f4f6;
        --text-muted: #9ca3af;
        --accent: #3b82f6;
        --accent-glow: rgba(59, 130, 246, 0.15);
        --high: #ef4444;
        --med: #f59e0b;
        --low: #10b981;
    }}

    body {{
        margin: 0;
        padding: 0;
        background-color: var(--bg);
        color: var(--text);
        font-family: 'Plus Jakarta Sans', sans-serif;
        background-image: 
            radial-gradient(at 0% 0%, rgba(59, 130, 246, 0.1) 0px, transparent 50%),
            radial-gradient(at 100% 100%, rgba(16, 185, 129, 0.05) 0px, transparent 50%);
        min-height: 100vh;
        padding: 40px 20px;
        box-sizing: border-box;
    }}

    .container {{
        max-width: 1300px;
        margin: 0 auto;
    }}

    header {{
        margin-bottom: 40px;
        border-bottom: 1px solid var(--border);
        padding-bottom: 24px;
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
    }}

    h1 {{
        font-family: 'Outfit', sans-serif;
        font-size: 32px;
        font-weight: 800;
        margin: 0 0 8px 0;
        background: linear-gradient(135deg, #ffffff 30%, #a5b4fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.02em;
    }}

    .subtitle {{
        color: var(--text-muted);
        font-size: 15px;
        margin: 0;
    }}

    .meta-badge {{
        background: var(--panel);
        border: 1px solid var(--border);
        padding: 8px 16px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 600;
        color: var(--accent);
        backdrop-filter: blur(8px);
    }}

    .stats-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 20px;
        margin-bottom: 40px;
    }}

    .stat-card {{
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 24px;
        backdrop-filter: blur(12px);
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.2);
    }}

    .stat-val {{
        font-family: 'Outfit', sans-serif;
        font-size: 36px;
        font-weight: 800;
        line-height: 1;
        margin-bottom: 8px;
    }}

    .stat-lbl {{
        color: var(--text-muted);
        font-size: 13px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}

    .color-accent {{ color: var(--accent); }}
    .color-high {{ color: var(--high); }}
    .color-med {{ color: var(--med); }}
    .color-low {{ color: var(--low); }}

    .table-container {{
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 20px;
        overflow: hidden;
        backdrop-filter: blur(12px);
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.3);
    }}

    table {{
        width: 100%;
        border-collapse: collapse;
        text-align: left;
    }}

    th {{
        background: rgba(255, 255, 255, 0.02);
        padding: 18px 24px;
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--text-muted);
        border-bottom: 1px solid var(--border);
    }}

    td {{
        padding: 20px 24px;
        border-bottom: 1px solid var(--border);
        font-size: 14px;
    }}

    tr:last-child td {{
        border-bottom: none;
    }}

    tr:hover td {{
        background: rgba(255, 255, 255, 0.01);
    }}

    .txt-bold {{ font-weight: 700; }}
    .txt-muted {{ color: var(--text-muted); }}
    .txt-small {{ font-size: 12px; }}
    .txt-error {{ color: var(--high); font-weight: 600; }}
    .text-accent {{ color: var(--accent); }}

    .badge {{
        display: inline-flex;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.02em;
    }}

    .badge-success {{
        background: rgba(16, 185, 129, 0.1);
        color: var(--low);
        border: 1px solid rgba(16, 185, 129, 0.2);
    }}

    .badge-error {{
        background: rgba(239, 68, 68, 0.1);
        color: var(--high);
        border: 1px solid rgba(239, 68, 68, 0.2);
    }}

    .badge-warning {{
        background: rgba(245, 158, 11, 0.1);
        color: var(--med);
        border: 1px solid rgba(245, 158, 11, 0.2);
    }}

    .metrics-row {{
        display: flex;
        gap: 8px;
    }}

    .m-val {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-width: 28px;
        height: 22px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 700;
        padding: 0 6px;
    }}

    .m-high {{ background: rgba(239, 68, 68, 0.1); color: var(--high); border: 1px solid rgba(239, 68, 68, 0.2); }}
    .m-med {{ background: rgba(245, 158, 11, 0.1); color: var(--med); border: 1px solid rgba(245, 158, 11, 0.2); }}
    .m-low {{ background: rgba(16, 185, 129, 0.1); color: var(--low); border: 1px solid rgba(16, 185, 129, 0.2); }}

    .btn {{
        display: inline-flex;
        align-items: center;
        background: var(--accent);
        color: white;
        border: none;
        padding: 8px 16px;
        border-radius: 10px;
        font-size: 13px;
        font-weight: 600;
        cursor: pointer;
        text-decoration: none;
        transition: all 0.2s ease;
        box-shadow: 0 4px 14px rgba(59, 130, 246, 0.3);
    }}

    .btn:hover {{
        background: #2563eb;
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(59, 130, 246, 0.4);
    }}

    .btn:active {{
        transform: translateY(0);
    }}
</style>
</head>
<body>
<div class="container">
    <header>
        <div>
            <h1>DrawerAI Overlap Detection</h1>
            <p class="subtitle">Batch Performance & Accuracy Evaluation Dashboard (10 Test Drawings)</p>
        </div>
        <div class="meta-badge">
            FastAPI Live Server Connected
        </div>
    </header>

    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-val color-accent">{success_count} / {len(results)}</div>
            <div class="stat-lbl">Jobs Completed</div>
        </div>
        <div class="stat-card">
            <div class="stat-val">{total_time}s</div>
            <div class="stat-lbl">Total Processing Time</div>
        </div>
        <div class="stat-card">
            <div class="stat-val">{total_labels:,}</div>
            <div class="stat-lbl">Total Labels Analyzed</div>
        </div>
        <div class="stat-card">
            <div class="stat-val color-high">{total_high}</div>
            <div class="stat-lbl">High Overlaps 🔴</div>
        </div>
        <div class="stat-card">
            <div class="stat-val color-med">{total_med}</div>
            <div class="stat-lbl">Medium Overlaps 🟠</div>
        </div>
    </div>

    <div class="table-container">
        <table>
            <thead>
                <tr>
                    <th>Test Drawing</th>
                    <th>Status</th>
                    <th>File Size</th>
                    <th>Pages</th>
                    <th>Total Labels</th>
                    <th>Risk Counts (H / M / L)</th>
                    <th>Elapsed</th>
                    <th>Pipeline Timing Breakdown</th>
                    <th>Action</th>
                </tr>
            </thead>
            <tbody>
                {rows_html}
            </tbody>
        </table>
    </div>
</div>
</body>
</html>
'''
    SUMMARY_FILE.write_text(html_content, encoding="utf-8")

if __name__ == "__main__":
    main()
