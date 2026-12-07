# Changelog — fads_toolkit

## 0.4.0.dev14 — 2026-12-07 (backlog item 13 – concentration-0 populations in step 4)
- **Step 4 handles concentration 0** (e.g. a positive control without scatterer; previously k = centre / 0 = ∞ and the centre came from the wrong peak – day 4 SADS 05 took a single 3.7 V event, SADS 06 lost the C− population):
  - k is fitted and peaks matched on the concentrations > 0 only (unchanged method);
  - new `blank_center(amp, ref_v, bw, min_frac, max_ratio)`: concentration-0 centre = strongest KDE peak of the singles below the dimmest other centre ÷ `blank_max_ratio` (new param, default 3; KDE on that subset, so a small dim population is not lost next to a bright one), or of all singles when it is the only population;
  - `manual_centers` still override (also for concentration 0); the dim search uses the reviewed (manual) centres of the other populations;
  - `calibration.csv` for runs with concentration 0: model_V and deviation_pct n/a (were 0 / ∞), k n/a when concentration 0 is the only population (was ∞); new columns `center_auto_V` (automatic centre, also when overridden) and `center_rule`; step 4 info flag with the centre, the rule and how to adjust it; the peak used is no longer listed as 'unassigned'. Title / summary show "k = n/a (concentration 0 only)".
- Runs without concentration 0 take the old code path – nothing changes for them.
- Verified (`test_040_zeroconc.py`, scratch copies of day 4 SADS 04–08, lens 04–05): as accepted (manual centres kept) centres, gated / nearest counts, outside %, gate composition and population labels identical for all 7 runs; k / model / deviation identical for the 4 runs without concentration 0. Automatic (manual centres removed): SADS 05 0.0609 V (manual 0.061), SADS 06 0.0683 V (0.0685) + 3.549 V (3.549), lens 05 0.7408 V (0.741) – all within 0.4 %, gated counts identical (202; 38 + 2789; 85). Manual override used and automatic value reported. Note: SADS 06 k is now 7.09 V/(mg/mL) from C− alone (accepted table: 2.37, distorted by the concentration-0 fit; deviation of C− 200 % → 0.2 %). All earlier tests: output identical except the version line.

## 0.4.0.dev13 — 2026-12-07 (git + anonymized for GitHub)
- Toolkit under git (private GitHub repository). **No calculation changed**: `fads_tools.py` differs from dev12 only in the version and three comments (grant name removed).
- Real data folder names and local paths moved out of the code: tests and `dev/` scripts refer to datasets by alias (`day1`, `day2`, `day3`) through the new `testdata.py`, which reads **`local_datasets.yaml`** (stays on this computer, in `.gitignore`; template `local_datasets.example.yaml`). Partner name, grant name, personal paths and a colleague's initials removed from code and docs.
- `test_030_figs.py` now writes its figures to `%TEMP%/fads_test_030_figs` instead of the 261130 analysis folder.
- Verified: all tests re-run and their output compared with the dev12 run (see below).

## 0.4.0.dev12 — 2026-12-04 (step 2a checkpoint layout)
- `plot_step2a_checkpoint`: the level differences (baseline − laser off, baseline − flow without droplets, flow without droplets − laser off) moved from a box inside the "levels (medians)" bar panel to the text panel under the limits table – the box covered the lowest bar ("VT before"; Paweł 2026-12-04, 261203 SADS run 04). Styling only: tables unchanged (checked on 261203 SADS run 04: baseline_run.csv / baseline_traces.csv identical).

## 0.4.0.dev11 — 2026-12-04 (backlog item 10 – VT-pulse readout)
- **New, threshold-independent readout from the VT traces** (Paweł 2026-12-04: VT files more useful when the threshold is badly placed; 261202 day 3):
  - `vt_local_pulses(x, sampling_us=5, det_v=0.08, min_dur_us=200, smooth_us=50, base_window_ms=40)`: droplet pulses above the **local** baseline (~40 ms running median); detection on the 50 µs-smoothed trace; per pulse raw-max and smoothed amplitude, FWHM (smoothed), duration, local baseline; attrs noise SD and duration.
  - `vt_local_populations(p, bands, fwhm_us=(400, 2400), spread=1.5)`: main population per amplitude search band (KDE mode on log10, ±1.5×, FWHM 400–2400 µs); other pulses typed long / short / other.
  - `threshold_capture(p, thresholds_above_base=None, threshold_V=None, target=0.95)`: share of pulses a fixed threshold would capture; actual threshold gap and share reached; advice = highest threshold above the baseline that still captures 95 %.
  - `run_vt_readout(run, bands=None)`: optional per-run step (VT before + after pooled) → `cache/vt_local_pulses.csv`, `tables/vt_readout.csv`, `tables/threshold_capture.csv`, `vt_readout_checkpoint.png`, `vt_readout_summary.md`. The advice uses the main population only (the day 3 prototype used all pulses: run 02 0.11 V vs 0.18 V here).
- Verified (`test_040_vtpulses.py`): reproduces the 261202 prototype (`06_comparison/step6.py`, `pre/vt_pulse_analysis.py`) **to the decimal** – pulses of 8 runs (day 3 + day 2, 6 columns), pulse types, main populations (n, median, IQR, mode, CV), day 1 validation medians (7 runs), run 02 threshold capture (2.3 % reached, gap 0.431 V, advice 0.11 V on all pulses); `run_vt_readout` on a scratch copy of run 02 gives the same population. First port mismatch was only the timestamp (5th decimal, float order 5×1e-6 vs 5e-6) – fixed to match. `test_040_timing.py`, `test_040_docdates.py` unchanged (OK).

## 0.4.0.dev10 — 2026-12-04 (step 1 – document dates vs experiment date)
- **`document_dates_checks(paths, session_date, desc_text=None)`** (Paweł 2026-12-04: check whether description and notes were written on the day of the experiment): info per document (description, `notes.md`) with creation / modification date and days after the experiment date (date of the earliest raw file); warning when the description's `Written by / when:` line has no YYYY-MM-DD date; info when it states a date other than the experiment date ("cross-check with extra care"). File times change on copying – reported as a cross-check only; the written date counts. Wired into `run_intake_timing` (timing_checks.csv, checkpoint flags, summary).
- Template `experiment_description_template.md`: `Written by / when` asks for a YYYY-MM-DD date; new **Document history** section (each document and source: who, date written, days after the experiment, based on what; later changes).
- Verified: `test_040_docdates.py` (same day / later day / no date / file dates); `test_040_timing.py` unchanged (all OK). Day 3: description written 2026-12-04 (+2 d) flagged as info.

## 0.4.0.dev9 — 2026-12-04 (backlog item 7 – amplitude-following single-droplet window)
- **New `window_mode: ridge`** for step 3 (opt-in; default `bands` unchanged): single = FWHM (or width) within a window that follows the typical FWHM at each amplitude. `fwhm_ridge` (typical FWHM vs amplitude: strongest KDE peak per equal-count amplitude bin, walked from the densest bin with steps of at most +0.05 dex up / −0.25 dex down – FWHM may drop steeply towards the threshold but not jump up onto long-event clusters), `suggest_ridge_window` (FWHM / typical collapses to one peak; *narrow* factors at 10 % of the peak or a valley < 50 %, *wide* at 0.5 % or a valley < 20 %; widened near the threshold where the local scatter is larger, widening only shrinking with amplitude), `ridge_bounds`, `ridge_at`. Params `ridge_option` (wide default, narrow shown alongside with its single count), `ridge_factors` (manual [lo, hi]). Subpop in ridge mode: doubles > `subpop_amp_ratio` from every amplitude peak of the singles. New table `tables/fwhm_ridge.csv`; `cleaning_window.csv` gets `window_mode`, factors of both options, ridge range, `n_single_other_option`. Checkpoint: collapsed histogram, window curves on amplitude vs width, info flag when the typical FWHM changes > 1.2× over the amplitude range.
- Why: the per-band suggestion collapsed to slivers around sharp peaks (e.g. 1140–1160 µs) and every pool window was set by hand. FPGA FWHM = number of samples above half of the (threshold-relative) amplitude × 5 µs (Paweł 2026-12-04); re-measuring 06b / 14b VT pulses at threshold + (peak − threshold)/2 reproduces the droplets-file FWHM. Day 2 (threshold 0.13 V above background) FWHM grows 2.6× with amplitude, partly this threshold effect, partly real (width at true half height still 1.5×); day 1 flat.
- Verified (`test_040_ridge.py`): band mode identical for 14a, 14b, 06b, 261130 08, 261201 01 (classes + cleaning_window); ridge wide vs the manual bands, steps 3–5 on scratch copies: all 24 pool populations found, counts within 4 % (most within 1 %), medians within 1 %, CV within 0.07 pp; single runs 08 / 01 within 2 %. Narrow option loses up to 20 % of the day 2 0.1 population.

## 0.4.0.dev8 — 2026-12-04 (step 1 – written experiment description)
- **Written experiment description is part of step 1** (Paweł 2026-12-04): `run_intake_timing(…, description=None)` finds `description*` in the data / raw folder (`find_description`), copies it to `00_intake/copy_of_<name>`, writes its run log to `tables/description_runs.csv` and adds `description_checks` to `timing_checks.csv`, the checkpoint flags and the summary (new section "Experiment description" with the instruction to cross-check every free-text statement).
- `read_description(path)`: text, headings and the run-log table (first markdown table whose first column is 'run…'; columns mapped by keyword to run_id / vt_file / droplets_file / sample / threshold / flow / time / comment). .docx / .pdf are found but not parsed (read by hand).
- `description_checks(desc, t)`: warnings – no description; run described without files; files of a run missing from the run log; file named in the description not found; concentration / threshold / flow differing from the file names. Info – not plain text, no run log (free text only), described time > 10 min from the save times.
- New `templates/experiment_description_template.md` (aim, setup, samples, protocol, run log table, events with clock times, known problems).
- Description files are not listed as 'other' files in the timing table.
- Verified (`test_040_timing.py`): day 1 (no description) → warning; synthetic day 3 description with six planted errors (wrong threshold, wrong file name, wrong concentration, wrong time, a run without files, a run missing from the log) → all six flagged, no flags for the correct runs.

## 0.4.0.dev7 — 2026-12-04 (step 1 – file timing check at intake)
- **New step 1 checkpoint `run_intake_timing(out_dir, experiment_dir=… | data_dir=…, raw_dir=…)`** – first thing to run on a new session (Paweł 2026-12-04): `tables/file_timing.csv`, `tables/timing_checks.csv`, `step1_timing_checkpoint.png` (Fig. 1 with warned files ringed red and all flags listed below), `step1_timing_summary.md`. Raw data only read.
- `timing_checks(t, runs_csv=None, …)`: warnings – runs.csv file missing on disk, data file not in runs.csv, file on another date or > 2 h from any other file (edited / re-saved later?), order within a run violated (VT → droplets → VT after) or not confirmable (saved within 3 s), run numbers out of time order, file names of one run disagreeing (concentration, flow, run number), file names disagreeing with runs.csv (run number, populations, threshold, flows), suspected clog; info – VT → droplets > 10 min, runs with only a VT or only a droplets file, a token missing in a name when most files of that kind carry it, VT size ±30 % from typical, different runs saved within 3 s, and on request protocol expectations (`expect_vt_after`, `expect_laser_off`).
- `parse_file_name(name)`: kind, run number, concentrations ('01mgml' → 0.1, '1+01mgml' → 1 + 0.1; leading zero = decimal point), flows ('15+15ulh'), threshold ('noise085' → 0.85), VT name ending ' 2', remaining words.
- `file_timing_table` now also works **without runs.csv** (runs grouped by the number in the file names; concentrations / thresholds from the names, marked 'file name'), keeps runs.csv entries whose file is missing (`exists` False), and adds `size_MB`, `in_runs_csv`, `conc_source` and the parsed name columns. Signature compatible (`experiment_dir` first).
- `fig1_file_timing(…, flags=None, title=None, warn_files=None)`.
- Verified (`test_040_timing.py`): 261201 table unchanged (timeline + baselines exact); day 3 (no runs.csv) flags exactly the known questions – run 01 VT after and droplets saved in the same second, run 02 '11mgml' vs '01mgml', run 03 VT only, no VT after for 05 / 06, no laser-off trace; day 1 flags run 07 (droplets saved 22 s before its VT); every day 1 / day 2 name agrees with runs.csv.

## 0.4.0.dev6 — 2026-12-04 (backlog item 6 – Fig. 1 design + file timing)
- `file_timing_table(experiment_dir, sig=2, data_dir=None)`: every raw file of a session at its save time (file modification time) – VT, droplets, VT after, laser-off / no-droplets references, and other files (screenshots, camera images) – from `runs.csv` and the raw files only (works at intake). Droplets files: threshold (runs.csv; an assumed value from the run's config flagged 'assumed'; otherwise 'unknown') and VT→droplets delay (to the VT that runs.csv lists for that run, also when shared with another run). VT / reference traces: signal-PMT baseline (median) and 20th-percentile range over 10 segments, read from the raw trace; `clog_suspect` = baseline > 3× the session's median VT baseline (step 2a rule).
- `fig1_file_timing(t, out_png, notes=None, …)`: top – files at save time and concentration, joined per run, suspected clogs shaded; bottom – VT baselines with their within-file range and thresholds (value written only when it changes; 'unknown' / 'assumed' written out), one panel per gain. `notes` = {file: label} for screenshots etc. Labels are staggered for dense sessions.
- Generalises 261201 `summary_figures/make_summary_figures.py` Fig. 1 (hard-coded file list). The older `fig1_design` (loadings / flows from `time_saved`) is unchanged.
- Verified (`test_040_timing.py`): 261201 save times = `00_intake/timeline.csv` (13 files), baselines and segment ranges = `06_comparison/tables/baseline_over_day.csv` (7 VTs), thresholds 01 0.60 assumed / 04, 05 unknown / 06b 0.85, run 03 the only clog suspect; Fig. 1 drawn for day 1 and day 2.

## 0.4.0.dev5 — 2026-12-04 (backlog item 5 – pool composition counted both ways)
- `nearest_population_counts(d, pops, sig=2, max_ratio=1.4)`: one recording's composition from gated singles (±15 % gates, as reported) and from ALL singles assigned to the nearest population centre in log amplitude (singles > 40 % from every centre stay unassigned). Per concentration: n / fraction both ways, difference in percentage points, run totals and number unassigned.
- `pool_composition_both(exp, pool_ids, sig=2, max_ratio=1.4)`: the same for each pool run (long table).
- `plot_step6b_checkpoint(..., pcn=None)`: with `pcn` = `pool_composition_both` output, panel (c) adds a black tick per bar (nearest-population fraction) and the number of unassigned singles per pool. Without `pcn` the figure is unchanged.
- Ported from 261201 `07_day1_vs_day2/compare_days.py` part C. Verified (`test_040_composition.py`): reproduces `pool_composition_gated_vs_nearest.csv` exactly (14a, 14b, 06b: 24 rows + totals); n_gated = populations_summary n.

## 0.4.0.dev4 — 2026-12-03 (standard readouts wired into steps 5 and 6)
- **Step 5:** `run_step5` now also runs `step5_readouts(run, d, populations)` → `tables/drift_chunks.csv`, `drift_summary.csv`, `snr_droplets.csv`, `snr_vt.csv`, `signal_to_background.csv`, and a new bottom row in `step5_readouts_checkpoint.png`: (a) drift per chunk for each population + common offset, (b) SNR per population (droplets file bars, VT pulses ×), (c) readout table (signal above baseline, SNR, SNR VT, CV, noise floor, S/B). Uses the run's own VT (qc_summary: baseline_V – mean of VT before/after when two – and noise_sd_V) and `run.threshold`; with a step 2a laser-off level also signal / optical background. Nothing assumed: no own VT → SNR not available (info); threshold unknown → only threshold-free VT SNR for single-population runs (info). `populations_summary.csv` unchanged. Step 5 summary lists drift and SNR numbers.
- **Step 6C – `run_step6_readouts(exp, ds, pool_ids, out_dir, seed=1)`** (new): `snr_all_runs` (uses the step 6A detection settings, incl. VT of another run and baseline status), `snr_vt_all_runs`, `drift_within_recordings`, `drift_chunks`, `pool_sensitivity`, `noise_in_amplitude` (each pool its own generator `default_rng(seed)` → independent of which pools are listed), `vt_background`, `signal_to_background_pools`; `step6c_readouts_checkpoint.png` (3 × 3: SNR, c(3σ), CV vs noise floor | drift per recording, pool common offset per chunk, noise in amplitude | VT baseline over the day, S/B, notes) and `step6c_summary.md`.
- `drift_in_recording` returns (None, None) for files with fewer than n_chunks × min_n events (no qcut error).
- Verified (`test_040_wiring.py`, scratch copies of all 21 runs with populations of 261130 + 261201): step 5 `populations_summary.csv` identical for all runs; step 5 per-run drift / SNR (own VT) / VT SNR / pool S/B = the 07_day1_vs_day2 tables; step 6C = the 07 tables, noise in amplitude exact for day 1, day 2 within Monte-Carlo scatter (≤ 0.2 mV; the 07 script carried one generator from day 1 into day 2 – `test_040_readouts.py` reproduces that exactly). `test_030.py`, `test_040_baseline.py`, `test_040_step2.py`, `test_040_readouts.py` OK.

## 0.4.0.dev3 — 2026-12-03 (backlog item 4 – standard readouts)
- **Standard readouts** ported from 261201 `07_day1_vs_day2/` (`compare_days.py` part A, `snr.py`, `noise_in_amplitude.py`, `baseline.py`). Per-recording functions take data; experiment-level wrappers take explicit run lists.
  - Drift inside a droplets file: `drift_in_recording(d, sig, n_chunks=8, min_n=20, …)` → per-chunk deviations of each gated population, common offset, additive vs multiplicative part (≥ 4 populations ≥ 0.2), each population's own shift in mV and %; `drift_within_recordings(exp, pool_ids)`. (The earlier 06b-only `06_comparison/step6_drift.py` is superseded by this general version.)
  - SNR: `snr_per_population(pops, threshold, baseline, noise_sd)` (signal above baseline / VT noise SD, droplet SD, CV floor 1/SNR, upper bound of the noise share), `snr_droplets(exp, ds)` (runs with a known threshold), `snr_vt(pulses, pops, noise_sd, expected)` / `snr_vt_table(exp, multi_ids, snr_df)` (threshold-free, from VT pulses), `pool_sensitivity(pops, noise_sd, snr_rows)` (k, k/σ, c(3σ) = 3σ/k).
  - Noise in the raw-maximum amplitude: `noise_in_amplitude(x, baseline, expected, droplet_sd, cv, rng)` – real VT noise added to moving-average pulse shapes, bias and spread of the raw maximum, noise share of the droplet variance; `rng` is passed in so a sequence can be reproduced.
  - Background: `vt_background(x)` / `vt_background_table(exp)` (baseline level, pulse-free noise SD, peak-to-peak, wander, pulse-free fraction), `signal_to_background(snr_rows, baseline, dark_level=None)` – with a laser-off level also signal / optical background (new; not in the 261201 scripts).
- Not yet in the step 5 / step 6 checkpoints (functions and tables only).
- Verified: `test_040_readouts.py` reproduces all nine 261201 `07_day1_vs_day2/tables` (drift_within_recordings, drift_chunks, snr_droplets, snr_vt_threshold_free, snr_sensitivity_pools, noise_in_amplitude, vt_baseline_noise_both_days, vt_baseline_noise_summary, signal_to_background_pools; 288 rows) – every common column identical. `test_030.py`, `test_040_baseline.py`, `test_040_step2.py` OK.

## 0.4.0.dev2 — 2026-12-03 (new step 2a – baseline)
- **New step 2a – Baseline**, the first per-run step, before step 2 (Paweł: baseline behaviour within a recording is the starting point of every analysis). `run_step2a(run)` → `step2a_checkpoint.png`, `step2a_summary.md`, `tables/baseline_traces.csv` (one row per trace), `tables/baseline_run.csv` (run baseline, before/after change, reference levels, flags), `cache/baseline_<role>.csv` (50 ms baseline series).
  - Traces: VT (or VT before + VT after) and the optional session references `laser_off_file` / `no_droplets_file`.
  - `baseline_trace`: droplet pulses cut out (± 0.5 × pulse length), median of the remaining samples every 50 ms. `baseline_decompose`: **TREND** = straight-line change over the recording; **SLOW SWING** = range of the 0.5 s running median after removing the line (shifts lasting ≥ 0.5 s); **FAST SWING** = SD of the rest (< 0.5 s). All relative to the trace's own baseline (median).
  - Flags (limits agreed 2026-12-03): |trend| > 2 %, slow swing > 4 %, fast swing SD > 0.6 %, before→after change > 3 %, possible clog (dip fraction > 1 %, or baseline > 3× median of runs analysed so far). VT traces → warning; flow-without-droplets trace → info; laser-off trace → level only (near 0 V, relative swings meaningless).
  - Checkpoint: per trace raw signal with pulses greyed, 50 ms baseline and straight line | slow swing | fast swing (titles red over the limit); run baseline timeline (VT before / droplets file / VT after), levels, limits table.
- **Step 2:** baseline flags, reference traces and the baseline row of the checkpoint moved to step 2a; step 2 figure back to three rows. Step 2 still writes `baseline_V` (mean of VT before/after), the before/after columns and `baseline_wander_*` (column kept, **flag removed** – replaced by the step 2a slow-swing flag). Info flag when step 2a has not been run.
- `add_note(run, "2a", ...)` supported (step keys like `2a`).
- `defaults.yaml`: step 2a parameters (`baseline_window_ms`, `baseline_mask_margin`, `baseline_min_coverage`, `baseline_slow_window_s`, `flag_max_baseline_trend_rel` / `_slow_rel` / `_fast_rel` / `_change_rel`, clog parameters); `flag_max_baseline_wander_rel` removed. `DEFAULT_BASELINE` in code for configs that predate them. `qc_trace` removed (replaced by `analyse_baseline`).
- Template `run_template.ipynb`: step 2a cell; `RUN_UNTIL` takes `'2a'`, 2, 3, 4, 5.
- Development material: `dev/baseline_within_recording_explained.png` (what the three measures mean, all 30 VTs of days 1–3), `dev/baseline_metrics_all_VTs.csv`, `dev/explain.py`, `dev/fine_baseline.py`.
- Verified: `test_040_baseline.py` – toolkit trend / slow / fast on all 30 VTs = independent explainer numbers; `test_040_step2.py` – two-VT and reference cases, step 2a and step 2 give the same run baseline; `test_040_regress.py` – step 2a + step 2 on all 25 runs of 261130 / 261201: every 0.3.2 step 2 column identical, no flag lost; step 2a warnings only for 261201 runs 02 (trend −2.1 %), 03 (clog) and 04 (slow swing 8.9 %), none for day 1; `test_030.py` checks 1–7 OK.

## 0.4.0.dev1 — 2026-12-03 (backlog items 1–3; items 4–7 still to do for 0.4.0)
- **Two VTs per run** (VT → droplets → VT, from 261202 day 3): new optional `runs.csv` column `vt_file_after` (`Run.vt_after_path`). Step 2 analyses both VTs; `qc_summary.csv` gets `vt_before_baseline_V`, `vt_after_baseline_V`, `baseline_change_V`, `baseline_change_rel`, `baseline_unc_V` (= half the change) and `vt_after_*` (noise SD, duration, pulse rate, plateau, wander, dip fraction). **`baseline_V` = mean of both** (Paweł 2026-12-03); `threshold_minus_baseline_V` uses the mean. VT pulse statistics stay those of the VT before (`cache/vt_pulses.csv`; after → `cache/vt_pulses_after.csv`). Only a VT after → used as the run's VT. New column `baseline_source` (`VT` / `mean of VT before/after` / `none`).
- **Session reference traces**, each optional (both / laser-off only / flow-only / neither): `laser_off_file` and `no_droplets_file` in `experiment.yaml` (or `experiment:` in `config.yaml`), file names relative to the raw folder (`Run.session_trace_path`). Step 2 reports `dark_level_V`, `optical_background_V` (= baseline − laser off), `no_droplets_level_V`, `baseline_minus_no_droplets_V`, `no_droplets_minus_dark_V`; missing file → warning.
- **Step 2 flags (`baseline_flags`)**, all relative (Paweł): before→after change > `flag_max_baseline_change_rel` (3 %); wander within a VT (range of 10 segment 20th percentiles, `baseline_wander_V` / `_rel`) > `flag_max_baseline_wander_rel` (3 %); possible clog when > `clog_dip_fraction` (1 %) of samples are > `clog_dip_v` (0.3 V) below baseline (`frac_below_baseline_dip`) or the baseline is > `clog_baseline_factor` (3×) the median of runs analysed so far. Defaults in `defaults.yaml` and `DEFAULT_STEP2` (used for configs that predate them).
- Step 2 checkpoint: new row 4 – baseline over time (segment baselines of VT before / after, run baseline) and reference levels; VT snippet baseline line = that VT's own baseline; key numbers list baseline change and wander.
- `collect_populations`: new columns `vt_baseline_source`, `vt_baseline_change_V` (existing columns unchanged).
- Validation on known cases (all VTs of 261130 / 261201): dip fraction 0 % everywhere except the 261201 run 03 clog (17.5 %, baseline 9× the day median); wander ≤ 1.7 % (day 1), ≤ 2.7 % (day 2) except run 04 (6.0 %, 91 % noise triggers) and the clog (6.2 %). 261201 06 pool → pool 2: +29 mV (+4.2 %), as in the day-2 analysis.
- Verified: `test_030.py` checks 1–7 OK; step 2 re-run on all 25 runs of 261130 + 261201 with 0.3.2 and 0.4.0 (`test_040_regress.py`): all 0.3.2 columns identical, no flag lost; new flags only for 261201 run 03 (wander + both clog criteria) and run 04 (wander). `test_040_step2.py`: two-VT and reference-trace cases OK (laser-off trace synthetic – no real one recorded yet).

## 0.3.2 — 2026-12-02
- **Unknown thresholds stay unknown** (Paweł: "not a good idea to produce this much data from assumed values"). A run without a threshold in `runs.csv` and without `threshold_assumed_v` now runs through steps 2–5 instead of crashing:
  - new `Run.saturation_level(amps)`: known threshold → `detector_max_v − threshold − margin` (unchanged); unknown → from a pile of ≥ `saturation_min_pile` events at the maximum amplitude (as step 2 `threshold_inferred_V`), otherwise none (no event reached the detector limit). Used in steps 3 and 4; the step 4 saturation line is omitted when there is none.
  - `Run.threshold_flags()` adds a warning for unknown thresholds.
  - `collect_populations`: non-numeric threshold → NaN, so `thr_minus_base_V` and `median_base_corr_V` (above VT baseline) are NaN – not available rather than guessed. `vt_amplitude_check` skips such runs. `compare_windows` accepts `threshold=None`.
- `threshold_assumed_v` (0.3.1) is kept for values with independent evidence (e.g. a screenshot of the setting), always flagged.
- Runs with a threshold in `runs.csv` are unaffected. Verified: `test_030.py` checks 1–7 OK; 261201 run 01 (assumed path) reproduces its 0.3.1 tables.

## 0.3.1 — 2026-12-02
- **Unknown thresholds** (261201 day 2: thresholds of runs 01–05 not recorded). `Run.threshold` now falls back to `params.threshold_assumed_v` (config.yaml, optional note in `threshold_assumed_note`) when `runs.csv` has no value or `unknown`. New `Run.threshold_source` (`metadata` / `assumed` / `unknown`), saved as `threshold_source` in `qc_summary.csv`. Steps 2–5 add a warning flag when the threshold is assumed; the step 2 figure labels it "(ASSUMED)".
- The threshold only enters the saturation level (10 V − threshold) and threshold − baseline; amplitudes are not changed.
- Runs with a threshold in `runs.csv` are unaffected. Verified: `test_030.py` checks 1–7 OK.

## 0.3.0 — 2026-12-02
**Step 6 (comparison across runs) moved into the toolkit**, ported from the 261130 scripts (`step6_collect.py`, `step6a_reference.py`, `step6b_counts.py`, `make_summary_figures.py`). Functions take explicit arguments (run lists, pairs, pool IDs); the notebook supplies the experiment-specific lists. Verified on 261130: all step 6 tables reproduced to the decimal (`test_030.py`, `test_030_figs.py`).
- **Step 3 helper:** `compare_windows()` – width- vs FWHM-based single-droplet window for multi-sample runs (class counts, cross-tab, side-by-side figure) before choosing `window_param`.
- **Shared helpers:** `_conc_color()` (log colour scale, default 0.1–1), `_ring()` (red "uncertain" ring), `_cal_label()`, `_DEFAULT_LC` (loading colours).
- **Step 6 data:** `collect_populations`, `reference_for`, `vt_amplitude_check`, `baseline_status_map`, `annotate_baseline_status`, `detection_settings_table`, `signal_ratio_to_pool`, `pool_calibration` (optional single-run fit via `single_subset`), `flow_effect`, `vt_spacing`, `vt_rates`, `mixture_composition` (incl. `ratio_text`), `pool_composition`, `subpop_fractions`, `cv_table`.
- **Step 6 checkpoints:** `plot_step6a_checkpoint` (detection settings, VT check, pool pair, signal ratios, calibration, flow effect; optional `single_subset`, `exp_label`), `plot_step6b_checkpoint` (detection settings, VT rates, mixture and pool composition, subpopulations, CV, pool counts; optional `exp_label`).
- **Summary figures:** `fig0_goals`, `fig1_design`, `fig2_pipeline`, `fig3_results`, `fig5_quality`, `fig6_suggestions`, `fig8_open`, `fig_tldr`, `fig_tldr_background`, `make_summary_figures`.
- **Report:** `render_report()` – Markdown → HTML (images embedded) → PDF (Playwright). Needs `pip install markdown`; PDF needs `playwright`.
- Column names: `concentration` (not `conc_mgml`), `k_V_per_conc` (not `k_V_per_mgml`), `n_per_conc_*` – values identical to the 261130 tables.
- Fixes made during verification: VT-inferred note wording ("baseline of VT …") as in 261130; 6A panel (b) expected-offset line had the wrong sign (lower threshold → larger threshold-relative amplitude, +0.15 V for 14a vs 14b); 6A panel (e) now shows single runs with uncertainty rings; 6A panel (f) shows only pairs with a flow change; loading shading in 6A (c)/(d).
- Steps 2–5 unchanged.

## 0.2.4 — 2026-12-01
- **New step 3 class `subpop`** (Paweł): events longer than the single-droplet window whose amplitude differs from the band's singles by more than `subpop_amp_ratio` (default 1.25×) – long events and ~1.5–2× groups, subpopulations of unknown origin. `double` now means longer than the window at single-droplet amplitude (touching pairs). Rows are always kept.
- Step 5: subpopulation rows (`population = -5`) per band with n, median amplitude, CV, width, FWHM; listed in the summary and checkpoint table. Step 4 gate composition and all-events panel include the new class.
- Population statistics unchanged.

## 0.2.3 — 2026-12-01
- **Step 5 checkpoint redesigned** (Paweł): row 1 UNFILTERED (all events grey, gated populations in colour), row 2 FILTERED (singles only; singles outside gates grey), each with area / FWHM / width vs amplitude, gates dashed, saturated events as red circles; row 3 = population table + event classes and windows. Style rule: all data in grey, identified populations in colour.
- Log axes: one tick per decade when the range exceeds 3 decades (`_log_ticks`).
- Numbers unchanged.

## 0.2.2 — 2026-12-01
- **Step 4 checkpoint redesigned** (Paweł): A = singles only (linear and log y, stacked by population), **B = all events, nothing removed, stacked by step 3 class (log y)**, same x axis with gates, saturation and noise cut; calibration; tables of per-population outside fraction and of **all events inside each gate by class**.
- New table `gate_composition.csv` (per population gate: n of all events, noise / satellite / single / double).
- Numbers unchanged.

## 0.2.1 — 2026-12-01
- Step 4: **outside-gate fraction per population** (nearest centre, no gate) in `calibration.csv` (`n_nearest`, `outside_pct`) and flagged above `max_outside_fraction` (261130 03a: 15.8 % of 0.1 mg/mL singles outside, overall only 2.3 %).
- Step 5: the "all singles" row (`population = -9`) is now **one row per amplitude band** (`band` column); a single row "all" without bands.
- Step 5 checkpoint: table placed under its title for any number of rows.
- **Notes in `config.yaml`** (`notes: {step2: [...], ...}`) are written into `stepN_summary.md` every time the step runs; `add_note(run, step, text)` adds one and refreshes the summary. Re-running a step no longer loses notes.
- `size_check(analysis_dir)` writes `manifest.csv`.
- Plain tick labels on log axes in step 3 and step 5 figures.
- Saturation-beyond-gate warning only when ≥ 3 events and ≥ 0.5 % of singles (a single saturated outlier no longer triggers it).

## 0.2.0 — 2026-12-01
- **Step 3: amplitude bands** (`params.window_bands`: list of `{name, amp_v: [lo, hi], window_us: [lo, hi] or null}`) – a separate single-droplet window per amplitude band, for mixtures/pools whose populations differ in width (261130 run 03a: 0.1 mg/mL singles ~1630 µs, 1 mg/mL ~2290 µs). Without `window_bands` behaviour is unchanged (one band).
- `droplets_clean.csv` gets a `band` column; `cleaning_window.csv` has one row per band.
- `suggest_window` unchanged (tested alternatives were either too tight or too loose on 261130 runs); windows for bright runs and mixtures are set manually and confirmed at step 3. Improving it is on the to-do list.
- Window comparison with earlier runs only when the same parameter (width/FWHM) and a single band are used.

## 0.1.4 — 2026-12-01
- Step 4: warning when saturated singles lie above the top gate (gate top < saturation level), so gated statistics exclude them (261130 run 02a).
- **Fix:** re-running step 4 duplicated the `population`/`concentration` columns in `droplets_clean.csv` (now dropped before re-assignment).
- Step 5: `populations_summary.csv` gets an "all singles" row (`population = -9`) with median, CV and % saturated of all single droplets; shown in the checkpoint table.

## 0.1.3 — 2026-12-01
- **Fix:** step 2 comparison flags named the last analysed run even when the value came from an earlier one (e.g. baseline from 01a labelled "run 01b", which has no VT). Now the run that has the value is named.

## 0.1.2 — 2026-12-01
- Step 5 checkpoint: readable population table ("outside" label, integer n, % of singles) and event-class line from step 3. Figure only; numbers unchanged.

## 0.1.1 — 2026-12-01
- **Fix:** `kde_bandwidth_log10` is now an absolute bandwidth in log10 units (it was passed to scipy as a factor of the data SD, which gave a spiky KDE with dozens of peaks for a single narrow population – 261130 run 01a). For pooled 8-population data the old effective bandwidth was ~0.008 log units, now 0.02.
- Flags in step 3–5 checkpoints moved below the panels (no overlap).

## 0.1.0 — 2026-12-01
- First version of `fads_tools.py`, built from earlier analysis notebooks (261103, 261113, 261117).
- **Run context** (`Run`): reads the run's `config.yaml`, the experiment's `runs.csv` and finds raw files; `data_root` from `FADS_DATA_ROOT`, `~/.fads_local.yaml` or `FADS_analysis/local_config.yaml`.
- **Signal PMT is a parameter** (`signal_pmt: 1 | 2`); all steps work on that channel (previously PMT1 was hard-coded).
- **Loading:** decimal separator detected per file; droplets and VT files.
- **Step 2 – QC:** event counts, noise fraction, saturation (threshold inferred from the pile at max amplitude when ≥ 3 events), FWHM modes, VT baseline / noise / drift, VT pulse segmentation (level = max(0.03 V, 5 × noise SD)), droplet-like VT pulses below the threshold, other-PMT activity; flags; comparison with runs already analysed; checkpoint + summary.
- **Step 3 – Cleaning:** single-droplet window suggested from the log FWHM (or width) histogram; classes noise / satellite / single / double; saturation flag. Rows are flagged, not deleted.
- **Step 4 – Populations:** KDE on log10(amp) + monotonic matching to expected concentrations (amp = k·c), ±15 % gates, manual centres; works for 1 or many concentrations.
- **Step 5 – Readouts:** per-population n, fraction, median, CV, % saturated, area/width/FWHM medians; optional positive fraction.
- `create_run_folder()` copies the tools, writes `config.yaml` and the notebook from `templates/run_template.ipynb`.
- Not yet ported: VT satellite / touching-droplet analysis (261117 `PMT_VT_satellites`), parameter-grid figures, comparison (step 6) tools, intake template.
