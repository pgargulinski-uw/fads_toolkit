# Notebook templates

- `run_template.ipynb` — steps 2a–5 for one recording (step 2a added in 0.4.0)
- `intake_template.ipynb` — step 1 (to do)
- `comparison_template.ipynb` — step 6 (to do)
- `experiment_description_template.md` — written experiment description for the operators; save as `description.md` in the data folder. Step 1 (`run_intake_timing`) checks its run log against the raw files.
- `experiment_form_A5.pdf` — paper form filled by hand during the session (A5 pages, two per A4 landscape sheet; cut along the dashed line). Records only what the raw files do not hold; copy it into `description.md` afterwards. Built by `make_experiment_form_a5.py` (Playwright), which also writes `experiment_form_A5.html`.
