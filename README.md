# fads_toolkit — shared analysis tools

- `fads_tools.py` — shared functions (loading, QC, cleaning, populations, readouts, plots, step 6 comparison, summary figures, report). Version 0.4.0.dev18 (2026-12-07).
- `test_030.py`, `test_030_figs.py` — verification of the step 6 functions against the 261130 tables and checkpoint figures.
- `test_040_baseline.py`, `test_040_step2.py`, `test_040_regress.py`, `test_040_readouts.py`, `test_040_wiring.py`, `test_040_composition.py`, `test_040_timing.py`, `test_040_ridge.py`, `test_040_zeroconc.py`, `test_040_vtdefaults.py`, `test_040_intakenames.py`, `test_040_dataroot.py`, `test_040_window.py` — step 2a metrics on all VTs, two-VT / reference-trace cases, step 2a + 2 regression against 0.3.2, standard readouts against the 261201 day-1-vs-day-2 tables, steps 5 / 6C with the readouts.
- `testdata.py` + `local_datasets.yaml` — where the tests find their data (see *Test datasets* below).
- `templates/` — notebook templates: intake, per-run (steps 2a–5), comparison.
- `dev/` — development material (e.g. `baseline_within_recording_explained.png`: what the step 2a measures mean).
- `defaults.yaml` — documented default parameters.
- `CHANGELOG.md` — changes to the tools (version + date).
- `DECISIONS.md` — method choices and the reasons for them.

**Test datasets:** tests and `dev/` scripts name datasets only by alias (`day1`, `day2`, `day3`); `testdata.py` turns an alias into the real folder via **`local_datasets.yaml`**, which holds the real folder names and paths and stays on this computer (`.gitignore`). On a new computer: copy `local_datasets.example.yaml` to `local_datasets.yaml` and fill it in. Run tests from this folder, e.g. `python test_030.py`.

**Copy-in rule:** when a run or comparison folder is created, the current tools are copied into its `tools/` subfolder and the version is recorded. Analyses import only their local copy, so finished analyses never change when the tools change.

## Step 1 – file timing check (intake, 0.4.0) – run first
```python
r = f.run_intake_timing(ANALYSIS / '00_intake', data_dir=DATA, raw_dir=DATA / 'SADS chip',   # or experiment_dir=ANALYSIS
                        exp_label='261202 day 3', expect_vt_after=True, expect_laser_off=True)
```
Every raw file at its save time + checks on order, dates, run numbering and file names (also against runs.csv when it exists; works without it). Outputs `00_intake/step1_timing_checkpoint.png`, `step1_timing_summary.md`, `tables/file_timing.csv`, `tables/timing_checks.csv`. Answer each warning (correct runs.csv or record why) before step 2a.

**Written experiment description** (`description.md` in the data folder; template `templates/experiment_description_template.md`): found automatically (or `description=path`), copied to `00_intake/`, its run log checked against the files (`description_checks`); no description = warning. Every free-text statement is cross-checked by hand against data, screenshots and file times. **Document dates (0.4.0.dev10):** step 1 reports when the description and `notes.md` were created / modified and whether the description's `Written by / when` date is the experiment day (warning if no date) – template section *Document history*.

## Starting a run
```python
import sys; sys.path.insert(0, r'<path to fads_toolkit>'); import fads_tools as f, yaml
p = yaml.safe_load(open(r'...\fads_toolkit\defaults.yaml'))['params']
f.create_run_folder(r'...\FADS_analysis\<experiment>', '01a', r'...\fads_toolkit',
                    experiment={'name': '<experiment>', 'data_folder': '<raw folder name>'}, signal_pmt=2, params=p,
                    populations={'expected': [0.1], 'unit': 'mg/mL'})
```
Then open `runs/run_01a/run_01a.ipynb` (VS Code, working directory = that folder), set `RUN_UNTIL` (`'2a'`, 2, 3, 4, 5) and run. Per-run steps: **2a baseline** → 2 QC → 3 cleaning → 4 populations → 5 readouts.
`data_root` is read from `FADS_DATA_ROOT`, `~/.fads_local.yaml` or the nearest `local_config.yaml` in the analysis folder or any folder above it, normally `FADS_analysis/local_config.yaml` (`data_root: <path to FADS_data>`); chip-subfolder analyses (`<experiment>/SADS`) find it too since 0.4.0.dev17.

## Step 2a – baseline (0.4.0)
First per-run step. For each VT (VT before/after) and the optional session references, the baseline every 50 ms (droplet pulses cut out) is split into **trend** (straight line over the recording), **slow swing** (up-and-down ≥ 0.5 s) and **fast swing** (< 0.5 s); warnings above 2 % / 4 % / 0.6 % of the baseline, before→after change > 3 %, possible clog. Explanation with all VTs of days 1–3: `dev/baseline_within_recording_explained.png`.

## VT readout (0.4.0.dev11, optional per run)
Threshold-independent droplet amplitudes from the VT trace(s) – use when the droplets-file threshold sat far above or at the background (261202). Pulses above the local baseline, main population per amplitude band, and what a threshold would capture (bench advice).
```python
r = f.Run(r'...unsun_02'); out = f.run_vt_readout(r, bands={'0.1': (0.12, 0.5)})   # bands optional; None = one population
```
Settings (0.4.0.dev15): detection `det_v=` / `params.vt_det_v` (default 0.03 V above the local baseline), droplet FWHM range `fwhm_us=` / `params.vt_fwhm_us` (default 400–2400 µs; a warning names the band when > 30 % of its pulses fall outside – e.g. long flat lens pulses – widen it after review). The values used are written to `vt_readout.csv` and the summary. Noise SD from a fixed ±0.04 V window (independent of det_v).
Outputs `cache/vt_local_pulses.csv`, `tables/vt_readout.csv`, `tables/threshold_capture.csv`, `vt_readout_checkpoint.png`, `vt_readout_summary.md`. Lower-level: `vt_local_pulses`, `vt_local_populations`, `threshold_capture`.

## Useful parameters and helpers (steps 2–5)
- **Pools / FWHM growing with amplitude (0.4.0):** `window_mode: ridge` in the run config → step 3 uses an amplitude-following window (typical FWHM at each amplitude × factors; `ridge_option: wide | narrow`, `ridge_factors: [lo, hi]` by hand). Checkpoint shows both options and their single counts; `tables/fwhm_ridge.csv`.
- `runs.csv` column `vt_file_after`: VT recorded after the droplets file (VT → droplets → VT). Run baseline = mean of both; the change is flagged in step 2a above 3 % (`flag_max_baseline_change_rel`).
- `experiment.yaml` keys `laser_off_file` (dark offset), `no_droplets_file` (flow without droplets) and `laser_off_droplets_file` (laser off, droplets flowing; 0.4.0.dev16), each optional; step 2a reports baseline − laser off (optical background), baseline − flow without droplets and laser off with − without droplets. Without runs.csv, step 1 recognises them by name: 'laser off' / 'no laser' / 'dark' (+ 'droplets on' or a concentration = droplets flowing), 'no droplets'.
- `params.window_param`: `fwhm` or `width`; `params.single_window_us: [lo, hi]` to fix the window. Without it the window is suggested (`window_suggest: peak`, 0.4.0.dev18): the highest KDE peak of log FWHM at or above `min_droplet_fwhm_us` (200 µs; shorter events are never the droplet peak – info flag when they outnumber the droplets), from the peak to where the density falls to 20 % of it or to a valley below 30 %; `window_suggest: nearest_min` = the rule before (nearest KDE minima), kept for re-running runs accepted with it.
- **Concentration 0 in `populations.expected` (0.4.0.dev14):** not on the k·c line; its centre = strongest KDE peak of the singles below the dimmest other centre ÷ `params.blank_max_ratio` (default 3), or of all singles when it is the only population. After review, set it by hand with `params.manual_centers: {0.0: <V>}` (any concentration); `calibration.csv` keeps the automatic value in `center_auto_V` and the rule in `center_rule`.
- `params.window_bands`: for mixtures/pools, one window per amplitude band, e.g. `[{name: dim, amp_v: [0, 3], window_us: [1400, 2000]}, {name: bright, amp_v: [3, 10], window_us: [2000, 2800]}]`.
- `fads.add_note(run, step, text)`: note stored in `config.yaml`, shown in `stepN_summary.md` (survives re-runs).
- `fads.size_check(analysis_dir)`: writes `manifest.csv`.

## Step 6 — comparison across runs (0.3.0)
All functions take explicit arguments; the comparison notebook defines the experiment-specific lists (VT source map, flow pairs, mixture and pool run IDs).

| Group | Functions |
|---|---|
| Step 3 helper | `compare_windows(df, sig, threshold, p)` – width vs FWHM window for mixtures/pools |
| Collect | `collect_populations(exp_dir, vt_source_map, rc, sig)` – one row per run × population (`concentration`, threshold-relative and baseline-corrected medians, VT baseline) |
| Baseline | `vt_amplitude_check`, `baseline_status_map(d, vt_check, unc_tol, extra_uncertain)`, `annotate_baseline_status`, `detection_settings_table` |
| Amplitude | `reference_for(kind_a, kind_b)`, `signal_ratio_to_pool`, `pool_calibration(d, pool_ids, single_subset=…)`, `flow_effect(d, pairs)` |
| Counts | `vt_spacing`, `vt_rates`, `mixture_composition`, `pool_composition`, `pool_composition_both` / `nearest_population_counts` (gated vs nearest population; pass as `pcn=` to `plot_step6b_checkpoint`), `subpop_fractions`, `cv_table` |
| Checkpoints | `plot_step6a_checkpoint`, `plot_step6b_checkpoint` |
| Summary | `fig0_goals`, `fig1_design`, `file_timing_table` + `fig1_file_timing` (Fig. 1: every file at its save time, VT baselines, thresholds), `fig2_pipeline`, `fig3_results`, `fig5_quality`, `fig6_suggestions`, `fig8_open`, `fig_tldr`, `fig_tldr_background`, `make_summary_figures` |
| Report | `render_report(md_path, out_html, out_pdf=None)` – needs `markdown`; PDF needs `playwright` + `playwright install chromium` |

Example (261130): see `test_030.py` and `test_030_figs.py`.

## Standard readouts (0.4.0)
| Readout | Functions |
|---|---|
| Drift inside a droplets file (8 chunks; additive vs multiplicative) | `drift_in_recording(d, sig)`, `drift_within_recordings(exp, pool_ids)` |
| SNR per population | `snr_per_population(pops, thr, base, noise)`, `snr_droplets(exp, ds)`, `snr_vt(...)` / `snr_vt_table(exp, multi_ids, snr_df)` (threshold-free), `pool_sensitivity(pops, noise, snr_rows)` |
| Noise in the raw-maximum amplitude | `noise_in_amplitude(x, base, expected, droplet_sd, cv, rng)` |
| Background level, signal-to-background | `vt_background(x)`, `vt_background_table(exp)`, `signal_to_background(snr_rows, base, dark_level=None)` |

**Step 5** runs the per-run readouts automatically (drift, SNR, S/B; new tables and a checkpoint row). **Step 6C:**
```python
ds = f.detection_settings_table(d2, status_map)          # from step 6A
r = f.run_step6_readouts(EXP, ds, pool_ids=['14a', '14b'], out_dir=EXP / '06_comparison', exp_label='261130 day 1')
```
→ `06_comparison/tables/*`, `step6c_readouts_checkpoint.png`, `step6c_summary.md`. Examples: `test_040_readouts.py`, `test_040_wiring.py`.

**VT area + length rule C (optional, since 0.4.0.dev21)** – threshold-free readout for spiky / partly digested droplets (day 4):
```python
r = f.run_vt_area(f.Run(EXP / 'runs' / 'run_04'))     # per run: droplet count, rate, area / amplitude / length / fill
out = f.run_vt_area_comparison(EXP, {'C−': '04', 'C+': '05', 'Enzyme 1': '07', 'Enzyme 2': '08'}, EXP / '06_comparison',
                               amp_range={'C+': (0, 2.5)})   # optional amplitude cut per sample
```
→ `06_comparison/tables/vt_area_readouts.csv` (area / amplitude vs C− under rule C), `vt_area_classes_rule_C.csv`, `step6_vt_area_checkpoint.png`. One chip and one gain per call. Example: `test_040_vtarea.py`.

## Backlog (agreed with Paweł, 2026-12-02 – from 261201 day 2) – **all items (1–17) done, released as 0.4.0 on 2026-12-08**
Planned as **0.4.0, before the 261202 (day 3) analysis** – items 1–3 first. **Items 1–3 done in 0.4.0.dev1 (2026-12-03); baseline checks moved into the new step 2a in 0.4.0.dev2** (+ within-recording trend / slow / fast swings), see CHANGELOG.
1. ✅ **Two VTs per run** (VT → droplets → VT from day 3 on): `vt_file_after` in `runs.csv`; step 2 reports both baselines and the change between them. Test case: 261201 06a/06b.
2. ✅ **Laser-off trace** (+ flow-without-droplets trace, each optional) (optional, per session): step 2 reports optical background = baseline − dark offset.
3. ✅ **Step 2 flags:** possible clog (baseline > ~3× the day's median, or > 1 % of samples > 0.3 V below baseline; reference 261201 run 03) and baseline wander within the VT (now step 2a trend / slow / fast swing; wander flag replaced).
4. ✅ (0.4.0.dev3 functions, 0.4.0.dev4 wired into step 5 and step 6C) **Standard readouts (step 5/6)**, ported from the 261201 (day 2) analysis: `06_comparison/step6_drift.py` and `07_day1_vs_day2/` (`compare_days.py`, `snr.py`, `baseline.py`, `noise_in_amplitude.py`): drift inside each droplets file (8 chunks; additive vs multiplicative), SNR per population, noise in the raw-maximum amplitude, background level and signal-to-background.
5. ✅ (0.4.0.dev5) **Composition both ways:** gated and all singles by nearest population.
6. ✅ (0.4.0.dev6) **Fig. 1 design + file timing:** every VT and droplets file at its save time, VT baseline and thresholds below (from `261201 summary_figures/make_summary_figures.py`).
7. ✅ (0.4.0.dev9, `window_mode: ridge`) **Pools whose FWHM grows with amplitude:** start from per-band windows (`window_bands`); one suggested window fails (261130 and 261201).
Verification: each port must reproduce the 261201 tables to the decimal (as `test_030.py`).

### Backlog – after 0.4.0 (Paweł, 2026-12-04, from 261202 day 3 intake)
8. ✅ (0.4.0.dev19, `Run.chip`, `chip_checks`) **Record the microfluidic chip** used for every experiment / run (e.g. SADS chip, lens chip): a `chip` field in `experiment.yaml` and `runs.csv` (per run, since a session may compare chips), checked at intake against the description (`Setup → Chip`) and the data folder name, and shown in the step 1 figure, the run summaries and the report header. Day 3 data sit in a `SADS chip/` subfolder – the subfolder name alone is not enough.
9. ✅ (0.4.0.dev20, raised baseline AND dips) **Clog flag false positive at high droplet rate** (261202 run 03: 67 pulses/s, 1 + 0.1 mg/mL; Paweł: no clog observed): dim droplets not cut out as pulses raise the between-pulse baseline and its swings (9.8 % dips). Make the clog rule aware of the pulse rate / dim pulses, or require the clog signature seen on 261201 run 03 (baseline ≫ day median **and** droplets as dips).
10. ✅ (0.4.0.dev11, `run_vt_readout`) **VT-pulse readout as a toolkit function** (Paweł 2026-12-04: VT files more useful when the threshold is badly placed): pulses in the VT measured above the local baseline (running median ~40 ms; detection on the 50 µs-smoothed trace, ≥ 200 µs), raw-max and smoothed amplitude, FWHM, rate. Prototype in the 261202 (day 3) analysis: `06_comparison/pre/vt_pulse_analysis.py`, validated on day 1 singles (0.2–1 mg/mL within ±1.7 %; 0.1 mg/mL −9 %) and day 3 run 01 (−4 %). Also: share of pulses a given threshold captures (threshold advice at the bench).

### Backlog – from 261203 (day 4, enzyme test, two chips; Paweł, 2026-12-04)
11. ✅ (0.4.0.dev21, `run_vt_area`, `run_vt_area_comparison`) **VT-area readout + length rule** as toolkit functions: area = Σ(raw − local baseline) over the pulse (threshold-free); length rule C = remove only droplets longer than the negative control's p95 (merged), keep shorter ones (digested droplets can be short / spiky). Port from the day 4 analysis scripts; must reproduce their tables to the decimal.
12. ✅ (0.4.0.dev18, `window_suggest: peak`) **Automatic step 3 window misplaced** (3 of 5 SADS runs on day 4): run 04 lower edge at the FWHM mode (cut the cluster in half); run 05 picked the short ~100 µs events instead of the droplets.
13. ✅ (0.4.0.dev14, `blank_max_ratio`) **Concentration-0 populations in step 4** (positive control): k = centre / concentration = ∞ and the centre is taken from the wrong peak → manual centre needed.
14. ✅ (0.4.0.dev15, `vt_det_v` / `vt_fwhm_us`) **`run_vt_readout` defaults:** detection 0.08 V misses dim populations (~0.07 V; 0.03 V validated on the no-droplets trace); the 400–2400 µs FWHM filter drops long flat pulses (lens chip).
15. ✅ (0.4.0.dev16, `laser_off_droplets`) **Intake file names:** without runs.csv, `no laser` in a file name is not recognised (reported "no laser-off trace"); no role for a "laser off, droplets flowing" reference; the name parser misses `PET0 mgml` (space before the unit). Also added: day 4 flow notation `droplets30` / `droplets15+15` (sample) and `oil600` (oil), µL/h, now checked in step 1.
16. ✅ (0.4.0.dev19, `select_run_logs`) **Per-chip run logs at intake:** the description parser reads only the first run-log table; a session on two chips needs one run log per chip (goes with item 8).
17. ✅ (0.4.0.dev17) **`find_data_root` in chip-subfolder analyses** misses `local_config.yaml` one level deeper (currently needs `FADS_DATA_ROOT`).
