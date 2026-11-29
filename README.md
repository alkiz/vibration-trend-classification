# vibration-trend-classification

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/alkiz/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/alkiz/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify a vibration series and estimate when its baseline changed. A pure-Python (stdlib only) program that reads a JSON line of `timestamps` and `values` and writes one JSON line with `label` and `onset_time`: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`.

## Run it

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

For each `*.in` file in the input directory it writes the matching `*.out` file. Also accepts explicit input paths: `python3 main.py case.in`.

## How it works

1. **Separate the inactive floor from the active signal.** The series is split into components at large consecutive log-amplitude jumps; a component whose level sits far below a neighbour is an inactive "floor" block (a sensor logging a low floor while idle, or a recurring low operating level) and its readings are excluded from level fitting — but they still count as timestamps for the data-sufficiency rules.
2. **Flag glitches.** Isolated readings more than ~3× away from their local median are excluded from level fitting, but still count for the counting rules.
3. **Rules A and B.** Fewer than 15 active readings, or an active span under 14 days, is `insufficient_data`.
4. **Find the dominant change.** The active readings are binned in time (median log-value per bin, 3-point smoothing) and the split with the largest median level difference is tested for significance.
5. **Shape.** From the post-onset segment: still climbing (post slope and late-vs-early level) is a `sustained_rise`; a sustained peak that recovers toward the pre-level is a `spike_recovery`; otherwise a `step_stable`.
6. **Onset.** Abrupt changes use a level-departure walk (first bin clearly above the pre-change level whose predecessor still sat at it, so a restart transient cannot trigger it), refined with the raw readings bracketing the departure. Gradual rises use a slope kink (first bin whose local slope turns clearly positive for two bins running). A change is only confirmed with ≥6 pre-onset readings spanning ≥10 days and ≥7 post-onset readings spanning ≥14 days; a clear upward departure confined to the last few readings with under 7 days to the end is `insufficient_data` (rule C).

## Verification

Against the kit's 8 public dev cases and its reference checker: **8/8 pass** (labels and onsets within tolerance). Running the program twice over the same inputs produces byte-identical outputs (deterministic). A synthetic 20,947-reading series runs in ~0.14 s, well inside the 1.2 s per-case limit.

---

<sub>Entered on [make.fun](https://make.fun/?ref=shsdrk82&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
