# Experiment description – <YYMMDD> <short name>

<!-- Save as `description.md` in the data folder (next to runs.csv / the raw files), written by the people who
     measured, on the day or as soon as possible after. Free text is fine everywhere; leave a field empty rather
     than guessing, and write "unknown" when something was not recorded. The run log table is checked
     automatically against the raw files at intake (step 1); everything else is read and cross-checked by hand.
     Do not copy text from an earlier experiment without checking every line. -->

**Date:** 
**Operators:** 
**Written by / when:** <!-- name(s) + date written, YYYY-MM-DD (same day as the experiment? say so) -->

## Aim
What was measured and why; what this session should answer.

## Setup
- Chip (type + version, one line per chip if several – same name as `chip` in experiment.yaml / runs.csv, e.g. SADS v9, LENS v4):
- Optical setup (e.g. two-fiber, fiber + objective), Z position:
- Laser (model, wavelength, power % / mW):
- PMT roles and gains (PMT1 / PMT2, control voltage):
- Oil, surfactant, RI-matching:
- Acquisition (FPGA program version, sampling time, anything non-default):

## Samples
What the samples are, how and when they were prepared (fresh / stored), concentrations, what the pool contains.

## Protocol
Order of recordings (e.g. VT → droplets → VT for every run), reference traces (laser off, flow without droplets),
how thresholds were set, how flows were set.

## Run log
One row per run, in the order recorded. Run numbers as in the file names; several files in one cell separated by `;`.
**One table per chip**, each under a `**Chip:** <name>` line (step 1 checks only the table of the chip being analysed).
Sample as concentration(s) (`0.1`, `0.1 + 1`, `pool`); threshold in V; flows in µL/h (`30`, `15 + 15`); time = clock time (HH:MM).

**Chip:** 

| run | VT file(s) | droplets file | sample | threshold [V] | flow [µL/h] | time | comment |
|---|---|---|---|---|---|---|---|
| 01 |  |  |  |  |  |  |  |

## Events and changes during the session
Clock time + what happened: realignment, setting changes (gain, threshold, laser), clogs, bubbles, leaks, chip changes,
files recorded twice or renamed later (and why).

## Known problems / things to check in the data

## Document history
<!-- When each document was written, relative to the experiment date – checked at intake (step 1 compares the file
     dates and the 'Written by / when' date with the date of the raw files). File dates change when a file is copied,
     so write the dates here; they are what counts. -->
| document | written by | date written (YYYY-MM-DD) | days after the experiment | based on |
|---|---|---|---|---|
| description.md |  |  |  | (lab notebook, Benchling note of <date>, memory, …) |
| notes.md |  |  |  |  |
| other sources (Benchling note, lab notebook page, screenshots) |  |  |  |  |

Later changes: date – what changed – who.

