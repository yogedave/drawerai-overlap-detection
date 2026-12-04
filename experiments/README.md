# Experiments (archived)

Earlier scoring, review and debugging iterations kept for reference. None of these files is used by the current pipeline, the upload server or the Windows build.

The working pipeline lives in [`scripts/`](../scripts):

- `run_lmh_pipeline_for_pdf.py`: orchestrates a job
- `export_text_crops.py`: extracts text spans and coordinates
- `run_lmh_on_job_labels.py` with `score_text_vector_low_medium_high_experiment_v1_PROD_NODEBUG.py`: scores each label
- `create_lmh_interactive_fullpage_review_job.py`: builds the review page
- `run_batch_pipeline.py`, `update_batch_summary.py`, `rescue_completed_job.py`: batch helpers

Scripts here were written to run from `scripts/` against earlier folder layouts, so they may need path changes before they run. Suffixes such as `before_…_fix`, `LOCKED_…` or `v2` mark iterations during rule tuning, not published accuracy results.
