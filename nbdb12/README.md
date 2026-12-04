# NBDB-12: protocol-adjusted OL 5-yard slide-drill metric (12/2026)

Run from the repo root (needs the competition CSVs in `data/`, not committed):
`python3 nbdb12/audit_and_variants.py && python3 nbdb12/supplement.py && python3 nbdb12/make_fig7.py`

Files: `slide_features.py` (push-off windows, smoothing, jerk), `audit_and_variants.py` (8 variants, distributions, associations, reliability, 3-cone/short-shuttle audit), `supplement.py` (2023+24 pooled; where the old peak happens), `make_fig7.py` (Figure 7), `out/` (aggregate results only, no player rows).
Data loading, pressures-allowed outcome (`ol_table`, 100+ pass-block snaps, n 66) and size controls (class, role, weight, height) are reused from `v2/v2_analysis.py` and the notebook cell `v3/ol_cell_v7.py`. The reproduced old metric matches the notebook exactly (ρ −0.50 pooled; −0.43, −0.76, +0.04 by class).

## Choices (fixed before looking at associations)
- Primary: first push-off peak acceleration (V1). Window = movement onset (speed reaches 1 yd/s, walked back to the speed minimum) to the first speed peak (smoothed speed, prominence 1 yd/s) or the first direction change over 90 degrees, whichever comes first. Acceleration = largest 0.1-s speed gain, the same definition as the old whole-drill metric.
- Smoothing: Savitzky-Golay on speed, 5 samples (0.5 s), quadratic, for peak detection and the smoothed acceleration; jerk uses 7 samples, cubic, second derivative of speed (V2), or 9 samples, order 4, third derivative of smoothed position (V2b).
- Common window (V3): first 10.8 s after onset (10th percentile of recorded time after onset; 11 of 120 linemen have less and keep what they have).
- Within-class percentiles 0-100 (V4 old metric, V5 primary).
- 8 versions in total (old reference + 7 new). BH over the 7 new pooled p-values; the primary is reported without correction because it was named first.
- Association = Spearman vs rate of pressures allowed (negative = more of the metric, fewer pressures), size-adjusted pooled; raw by class (same basis as Figure 5) and size-adjusted by class; 2,000 bootstrap resamples, 10,000 permutations, seed 2027. Draft slot, pick and round are never used.

## Results (aggregate)
See `out/results_nbdb12.json`, `out/supplement_nbdb12.json` and the protocol audit CSVs in `out/`. Summary in RESULTS_LOG.md (12/2026 NBDB-12).
