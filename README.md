# Drawing Label Overlap Review

A local review tool for finding electrical drawing labels that may be obscured by other text or geometry in a PDF. It extracts PDF text spans, examines nearby vector objects and rendered pixels, assigns **high, medium, low, or ignored** review priority, and generates an interactive page that connects each finding to its location on the drawing. The labels are rule-based review priorities, not calibrated probabilities or a guarantee that a drawing is legible.

This is the **readability and overlap** workflow. It is separate from the YOLO symbol-detection project and from the XML circuit validator.

## Try the synthetic drawing

[`examples/generate_demo_pdf.py`](examples/generate_demo_pdf.py) creates a PDF with invented labels, deliberately overlapping text, and drawn obstructions. It is not a client drawing or an electrical design. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/generate_demo_pdf.py
python scripts/run_lmh_pipeline_for_pdf.py --pdf examples/demo_synthetic_drawing.pdf --job-id synthetic_demo
```

Open `storage/lmh_jobs/synthetic_demo/lmh_interactive_fullpage_review.html` in a browser. The same job folder contains `processing_summary.json`, `text_crops_manifest.json`, and `all_electrical_lmh_scores.csv` and `.json`. In the local run used to document this example, the pipeline processed **eight text spans**: **two high** and **six ignored**. The two high findings refer to deliberately superimposed labels. Treat those counts as a fixture walkthrough, not an accuracy result on real drawings. A different dependency or rendering environment may yield different priorities.

To use the upload interface instead, start the local server:

```bash
python app_lmh_review_server.py
```

Open `http://127.0.0.1:8000`, upload the synthetic PDF, start processing, then open the generated review page. The server saves uploads and job outputs under ignored `storage/` directories. Use non-confidential files for a local evaluation; the app has no account system or hosted access controls.

## How it works

1. `scripts/run_lmh_pipeline_for_pdf.py` saves a normalized copy of the PDF and orchestrates the job.
2. `scripts/export_text_crops.py` extracts text spans and their page coordinates, then writes a manifest.
3. `scripts/run_lmh_on_job_labels.py` runs the current scoring script, `scripts/score_text_vector_low_medium_high_experiment_v1_PROD_NODEBUG.py`. The rules combine text overlap, vector crossings/contact, shapes, and raster evidence, with guards to reduce noisy flags.
4. `scripts/create_lmh_interactive_fullpage_review_job.py` produces a page-level review with colored boxes and details for findings. Structured CSV and JSON allow inspection beyond the UI.
5. `app_lmh_review_server.py` provides the local upload, background processing, status, and review endpoints. The HTML upload interface and the conduit-fill calculator page are in `ui/`.

`scripts/` holds only the current pipeline and its batch helpers. Earlier scoring and review iterations are archived in [`experiments/`](experiments/); they are not used by the pipeline, and a filename such as `LOCKED_42of45` is an experiment marker, not a published accuracy claim.

## Engineering choices and limits

- Geometry and raster evidence make each flagged location inspectable. This implementation does **not** use an LLM or a trained classifier for overlap priority.
- High is intended for severe interference; lower priorities preserve cases for human review. Thresholds and guards reflect iterative tuning, not a general benchmark across unseen drawings.
- It relies on extractable PDF text and page geometry. Scanned PDFs without a text layer, unusual fonts, rotations, or different drawing conventions may require separate preprocessing or evaluation.
- A local job is a review aid. Its classifications are not an electrical-code, safety, or drawing-quality certification.
- The repository also contains a conduit-fill calculator screen, but this walkthrough covers only overlap review; no calculator compliance claim is made here.
