# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/indra260/vibration-trend-classifier/rank.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/indra260/vibration-trend-classifier/reward.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

An entry for the [make.fun](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
competition **u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08** —
"Vibration Trend Classification and Onset Estimation".

`main.py` reads one irregularly sampled vibration series (timestamps in
elapsed days, positive amplitudes) and classifies its trend — `sustained_rise`,
`step_stable`, `spike_recovery`, `no_change`, or `insufficient_data` — and, for
a change, estimates the onset time when the baseline first departs.

## Method

Python 3.13 standard library only, fully deterministic, no network, no
randomness:

- Work in log space (amplitudes are multiplicative).
- Drop low "floor" readings logged while the machine is inactive: the
  largest gap in the sorted log values (accepted only when the upper cluster
  sits at least 1 log unit above the lower one), plus a local pass that drops
  any reading sitting far below the active level on both sides of it in time.
- Rules A/B: fewer than 15 active readings, or an active span under 14 days,
  is `insufficient_data`. Rule C: a clear upward departure confined to the
  last 2–5 active readings, within 7 days of the end, is `insufficient_data`
  (a lone glitch, a decaying restart transient or a return to an earlier high
  regime does not trigger it).
- Otherwise fit four shapes to binned medians of the active series (flat /
  step / flat-then-linear rise / spike with recovery) and pick by BIC with a
  noise floor, guarded by materiality thresholds (a step must also be tight
  inside each of its segments, and a spike must stand clear of the bin-median
  noise). Bin values are despiked first, so one glitch reading cannot fake a
  step or a spike, and a spike's bump boundaries are tightened on the raw
  readings before the sustained-second-half test.

## Layout

- `main.py` — the entry: reads a JSON line `{"timestamps": [...], "values":
  [...]}` from `MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON
  line `{"label": ..., "onset_time": ...}` per case to `MAKEFUN_OUTPUT_DIR`
  (default `/output`), using the same stem.

## How it was checked

- Kit dev set: **8/8 PASS** (labels correct, onsets within the checker's
  4-day tolerance), run twice with byte-identical outputs; ~0.01 s per case
  against the 1.2 s cap.
- Synthetic battery of 24 generated cases (irregular sampling, floor
  readings, operating levels, glitches, restart transients, correlated
  heavy-tail noise): 23/24 labels correct, 20/24 full pass.
