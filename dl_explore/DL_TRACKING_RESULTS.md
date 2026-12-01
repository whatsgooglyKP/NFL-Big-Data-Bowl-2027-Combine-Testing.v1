# DL Combine-tracking to game-tracking results

Exploratory analysis on `main` under `dl_explore/`, 12/01/2026. The live v2 writeup and public Kaggle notebook were not changed. Draft slot, pick, and round were never used as variables. Aggregate results only: no player names or IDs.

## Sample

nfl_position in [DE, OLB, DT, NT]; role=Edge if DE/OLB else Interior; lined up EDGE or INTERIOR_LINE; regular-season non-nullified plays. Matches v2 dl_table.

- Listed defensive linemen in the competition files: **118** (66 Edge, 52 Interior).
- Analysis sample (at least 20 regular-season pass-rush snaps): **89** (50 Edge, 39 Interior). By draft class: {2023: 32, 2024: 26, 2025: 31}.
- Snap counts used: 49,766 defensive lineup snaps, 28,800 pass-rush snaps, 25,243 with official get-off, 2,689 with time-to-pressure, 2,744 with time-to-hurry.
- Tracking coverage: 49,766 player-snaps extracted, 28,800 pass-rush, 28,800 with a first-second window after `ball_snap`.

### Combine-feature coverage (analysis sample / listed DL)

| Feature | n in analysis sample | n listed |
|---|---:|---:|
| tracked 40 top speed | 71 | 93 |
| 40 peak acceleration | 71 | 93 |
| 40 first-second speed | 71 | 93 |
| 40 first-second acceleration | 71 | 93 |
| tracked 10-yard split | 71 | 93 |
| official 40-yard dash | 72 | 94 |
| official 10-yard split | 72 | 94 |
| vertical jump | 78 | 102 |
| broad jump | 76 | 97 |
| 3-cone drill | 34 | 43 |
| short shuttle | 35 | 46 |
| bench press | 42 | 54 |
| NFL athleticism score | 89 | 118 |
| Pass Rush Drill top speed | 86 | 114 |
| Pass Rush Drill peak acceleration | 86 | 114 |
| Pass Rush Drill first-second speed | 86 | 114 |
| Front Start Wave Drill And Lateral Reaction top speed | 85 | 112 |
| Front Start Wave Drill And Lateral Reaction peak acceleration | 85 | 112 |
| Front Start Wave Drill And Lateral Reaction first-second speed | 85 | 112 |
| Four Bag Agility Drill top speed | 85 | 112 |
| Four Bag Agility Drill peak acceleration | 85 | 112 |
| Four Bag Agility Drill first-second speed | 85 | 112 |
| Run And Club Drill top speed | 85 | 112 |
| Run And Club Drill peak acceleration | 85 | 112 |
| Run And Club Drill first-second speed | 85 | 112 |
| Body Control Drill top speed | 85 | 111 |
| Body Control Drill peak acceleration | 85 | 111 |
| Body Control Drill first-second speed | 85 | 111 |
| Run The Hoop Drill top speed | 81 | 109 |
| Run The Hoop Drill peak acceleration | 81 | 109 |
| Run The Hoop Drill first-second speed | 81 | 109 |
| Back Pedal And React top speed | 42 | 55 |
| Back Pedal And React peak acceleration | 42 | 55 |
| Back Pedal And React first-second speed | 42 | 55 |
| Short Zone Breaks top speed | 30 | 36 |
| Short Zone Breaks peak acceleration | 30 | 36 |
| Short Zone Breaks first-second speed | 30 | 36 |
| Combine weight | 89 | 118 |
| Combine height | 89 | 118 |

### In-game outcome coverage (analysis sample)

| Outcome | n players |
|---|---:|
| median get-off (faster = better) | 88 |
| fast-tail (10th-pct) get-off (faster = better) | 88 |
| median time to pressure (faster = better) | 60 |
| median time to QB hurry (faster = better) | 60 |
| pass-rush top speed (90th-pct) | 89 |
| pass-rush peak acceleration (90th-pct) | 89 |
| first-second rush speed (90th-pct) | 89 |
| first-second rush acceleration (90th-pct) | 89 |
| pursuit top speed, all defensive snaps (90th-pct) | 89 |

A player's get-off median / 10th percentile is used only with at least 20 get-off readings. Time-to-pressure and time-to-hurry medians require at least 8 events (these are much rarer).

## Methods (short)

- Primary test: size-adjusted rank partial correlation, holding draft year, Combine weight, Combine height, and role (Edge vs Interior) fixed.
- Uncertainty: 10,000-shuffle Freedman–Lane permutation *p*, 2,000-draw bootstrap 95% CI, Benjamini–Hochberg *q* both family-wide (every primary cell) and within each outcome. Minimum detectable effect (MDE) is the smallest |ρ| seen 80% of the time.
- Also run: class+role only (no size control); weight and height as predictors holding year and role fixed; Edge vs Interior splits and a role-interaction check on leads; draft-class consistency; leave-one-class-out R² gain over a size-only baseline; snap-level clustered-SE OLS (and mixed-effects when it converges), controlling for year, size, role, down, and distance.
- A cell is tested only with n ≥ 25. Official and derived times are sign-flipped so a positive ρ always means a better Combine athlete had a better game-day outcome. Get-off and time-to-pressure / hurry are also flipped (lower raw time = better).
- **Survives** means family-wide *q* < 0.05 **and** a held-out draft-class R² gain that holds up. A **lead** is *p* < 0.01, or within-outcome *q* < 0.05, or family-wide *q* < 0.10 — it is not treated as confirmed. Nulls are labeled **NOT DETECTED (low power)** and reported with their MDE.

## What survives family-wide BH-FDR (q < 0.05)

**Nothing survived family-wide BH-FDR at q < 0.05.** There is no confirmed, judge-proof DL Combine-to-game-tracking finding to swap into the public writeup yet.

## Top leads

10 cell(s) met the lead bar. Details, including class-by-class signs, Edge vs Interior, held-out R² gain, and snap-level checks, follow.

| Combine test | In-game outcome | n | ρ | 95% CI | p | q (family) | q (within) | MDE |
|---|---|---:|---:|---|---:|---:|---:|---:|
| official 10-yard split | first-second rush speed (90th-pct) | 72 | +0.402 | +0.186 to +0.588 | 0.0003 | 0.097 | 0.011 | 0.35 |
| official 40-yard dash | first-second rush speed (90th-pct) | 72 | +0.377 | +0.150 to +0.592 | 0.001 | 0.183 | 0.022 | 0.35 |
| official 40-yard dash | fast-tail (10th-pct) get-off (faster = better) | 71 | +0.362 | +0.126 to +0.570 | 0.002 | 0.183 | 0.063 | 0.35 |
| official 40-yard dash | median get-off (faster = better) | 71 | +0.343 | +0.126 to +0.548 | 0.004 | 0.230 | 0.137 | 0.35 |
| official 10-yard split | fast-tail (10th-pct) get-off (faster = better) | 71 | +0.332 | +0.080 to +0.557 | 0.004 | 0.230 | 0.078 | 0.35 |
| Back Pedal And React first-second speed | median time to pressure (faster = better) | 33 | +0.483 | +0.153 to +0.703 | 0.005 | 0.230 | 0.147 | 0.52 |
| Body Control Drill peak acceleration | first-second rush speed (90th-pct) | 85 | +0.313 | +0.091 to +0.503 | 0.005 | 0.230 | 0.059 | 0.32 |
| vertical jump | fast-tail (10th-pct) get-off (faster = better) | 77 | +0.313 | +0.060 to +0.542 | 0.006 | 0.230 | 0.078 | 0.33 |
| Body Control Drill first-second speed | first-second rush speed (90th-pct) | 85 | +0.293 | +0.077 to +0.473 | 0.006 | 0.230 | 0.059 | 0.32 |
| vertical jump | median get-off (faster = better) | 77 | +0.288 | +0.063 to +0.502 | 0.010 | 0.297 | 0.137 | 0.33 |

### Follow-up on leads

#### official 10-yard split → first-second rush speed (90th-pct)

- Size-adjusted ρ = +0.402 (95% CI +0.186 to +0.588), n = 72, p = 0.0003, q_family = 0.097, q_within = 0.011, MDE = 0.35.
- Draft-class consistency: 2023: +0.244 (n=28); 2024: +0.587 (n=25); 2025: +0.159 (n=19).
- Edge vs Interior: Edge: +0.481 (n=39); Interior: +0.472 (n=33).
- Held-out draft-class R² gain over a size+role baseline: **+0.059** on 72 held-out players. Folds: hold 2023: gain +0.008, test ρ +0.244 (n_test=28); hold 2024: gain +0.106, test ρ +0.587 (n_test=25); hold 2025: gain +0.071, test ρ +0.159 (n_test=19). All folds positive gain: True; all folds positive ρ: True.
- Snap-level clustered-SE OLS (player-clustered, controlling for year, weight, height, role, down, and distance): standardized coef = +0.208 (SE 0.060), p = 0.0005, 22,418 snaps, 72 players.
- Snap-level mixed-effects (random intercept per player): coef = -0.000, p = n/a, converged = True.
- Weight on top of this Combine test (holding the test, height, year, and role fixed): ρ = -0.312 (95% CI -0.509 to -0.060), n = 72, p = 0.007, MDE = 0.35.

#### official 40-yard dash → first-second rush speed (90th-pct)

- Size-adjusted ρ = +0.377 (95% CI +0.150 to +0.592), n = 72, p = 0.001, q_family = 0.183, q_within = 0.022, MDE = 0.35.
- Draft-class consistency: 2023: +0.415 (n=28); 2024: +0.478 (n=25); 2025: +0.144 (n=19).
- Edge vs Interior: Edge: +0.469 (n=39); Interior: +0.476 (n=33).
- Held-out draft-class R² gain over a size+role baseline: **+0.058** on 72 held-out players. Folds: hold 2023: gain +0.073, test ρ +0.415 (n_test=28); hold 2024: gain +0.078, test ρ +0.478 (n_test=25); hold 2025: gain +0.010, test ρ +0.144 (n_test=19). All folds positive gain: True; all folds positive ρ: True.
- Snap-level clustered-SE OLS (player-clustered, controlling for year, weight, height, role, down, and distance): standardized coef = +0.165 (SE 0.067), p = 0.014, 22,418 snaps, 72 players.
- Snap-level mixed-effects (random intercept per player): coef = +0.001, p = n/a, converged = True.
- Weight on top of this Combine test (holding the test, height, year, and role fixed): ρ = -0.335 (95% CI -0.543 to -0.057), n = 72, p = 0.004, MDE = 0.35.

#### official 40-yard dash → fast-tail (10th-pct) get-off (faster = better)

- Size-adjusted ρ = +0.362 (95% CI +0.126 to +0.570), n = 71, p = 0.002, q_family = 0.183, q_within = 0.063, MDE = 0.35.
- Draft-class consistency: 2023: +0.425 (n=28); 2024: +0.339 (n=25); 2025: +0.040 (n=18).
- Edge vs Interior: Edge: +0.321 (n=39); Interior: +0.389 (n=32).
- Held-out draft-class R² gain over a size+role baseline: **+0.018** on 71 held-out players. Folds: hold 2023: gain +0.015, test ρ +0.425 (n_test=28); hold 2024: gain +0.054, test ρ +0.339 (n_test=25); hold 2025: gain -0.029, test ρ +0.040 (n_test=18). All folds positive gain: False; all folds positive ρ: True.
- Snap-level clustered-SE OLS (player-clustered, controlling for year, weight, height, role, down, and distance): standardized coef = +0.170 (SE 0.050), p = 0.0007, 19,758 snaps, 72 players.
- Snap-level mixed-effects (random intercept per player): coef = +0.000, p = 1.000, converged = True.
- Weight on top of this Combine test (holding the test, height, year, and role fixed): ρ = -0.283 (95% CI -0.498 to -0.047), n = 71, p = 0.017, MDE = 0.35.

#### official 40-yard dash → median get-off (faster = better)

- Size-adjusted ρ = +0.343 (95% CI +0.126 to +0.548), n = 71, p = 0.004, q_family = 0.230, q_within = 0.137, MDE = 0.35.
- Draft-class consistency: 2023: +0.378 (n=28); 2024: +0.489 (n=25); 2025: -0.048 (n=18).
- Edge vs Interior: Edge: +0.372 (n=39); Interior: +0.383 (n=32).
- Held-out draft-class R² gain over a size+role baseline: **+0.004** on 71 held-out players. Folds: hold 2023: gain +0.006, test ρ +0.378 (n_test=28); hold 2024: gain +0.065, test ρ +0.489 (n_test=25); hold 2025: gain -0.084, test ρ -0.048 (n_test=18). All folds positive gain: False; all folds positive ρ: False.
- Snap-level clustered-SE OLS (player-clustered, controlling for year, weight, height, role, down, and distance): standardized coef = +0.170 (SE 0.050), p = 0.0007, 19,758 snaps, 72 players.
- Snap-level mixed-effects (random intercept per player): coef = +0.000, p = 1.000, converged = True.
- Weight on top of this Combine test (holding the test, height, year, and role fixed): ρ = -0.248 (95% CI -0.465 to +0.006), n = 71, p = 0.038, MDE = 0.35.

#### official 10-yard split → fast-tail (10th-pct) get-off (faster = better)

- Size-adjusted ρ = +0.332 (95% CI +0.080 to +0.557), n = 71, p = 0.004, q_family = 0.230, q_within = 0.078, MDE = 0.35.
- Draft-class consistency: 2023: +0.306 (n=28); 2024: +0.232 (n=25); 2025: +0.291 (n=18).
- Edge vs Interior: Edge: +0.255 (n=39); Interior: +0.406 (n=32).
- Held-out draft-class R² gain over a size+role baseline: **+0.041** on 71 held-out players. Folds: hold 2023: gain +0.025, test ρ +0.306 (n_test=28); hold 2024: gain +0.076, test ρ +0.232 (n_test=25); hold 2025: gain +0.015, test ρ +0.291 (n_test=18). All folds positive gain: True; all folds positive ρ: True.
- Snap-level clustered-SE OLS (player-clustered, controlling for year, weight, height, role, down, and distance): standardized coef = +0.203 (SE 0.058), p = 0.0005, 19,758 snaps, 72 players.
- Snap-level mixed-effects (random intercept per player): coef = -0.000, p = n/a, converged = True.
- Weight on top of this Combine test (holding the test, height, year, and role fixed): ρ = -0.284 (95% CI -0.492 to -0.049), n = 71, p = 0.015, MDE = 0.35.

#### Back Pedal And React first-second speed → median time to pressure (faster = better)

- Size-adjusted ρ = +0.483 (95% CI +0.153 to +0.703), n = 33, p = 0.005, q_family = 0.230, q_within = 0.147, MDE = 0.52.
- Draft-class consistency: 2023: +0.259 (n=13); 2024: +0.541 (n=12); 2025: +0.647 (n=8).
- Edge vs Interior: Edge: +0.472 (n=31); Interior: n=2 (too small).
- Held-out draft-class R² gain over a size+role baseline: **+0.313** on 33 held-out players. Folds: hold 2023: gain +0.177, test ρ +0.259 (n_test=13); hold 2024: gain +0.342, test ρ +0.541 (n_test=12); hold 2025: gain +0.496, test ρ +0.647 (n_test=8). All folds positive gain: True; all folds positive ρ: True.
- Snap-level clustered-SE OLS (player-clustered, controlling for year, weight, height, role, down, and distance): standardized coef = +0.093 (SE 0.041), p = 0.023, 1,685 snaps, 41 players.
- Snap-level mixed-effects (random intercept per player): coef = +0.083, p = 0.146, converged = True.
- Weight on top of this Combine test (holding the test, height, year, and role fixed): ρ = +0.135 (95% CI -0.253 to +0.522), n = 33, p = 0.458, MDE = 0.52.

#### Body Control Drill peak acceleration → first-second rush speed (90th-pct)

- Size-adjusted ρ = +0.313 (95% CI +0.091 to +0.503), n = 85, p = 0.005, q_family = 0.230, q_within = 0.059, MDE = 0.32.
- Draft-class consistency: 2023: +0.306 (n=29); 2024: +0.356 (n=26); 2025: +0.422 (n=30).
- Edge vs Interior: Edge: +0.305 (n=46); Interior: +0.351 (n=39).
- Held-out draft-class R² gain over a size+role baseline: **+0.029** on 85 held-out players. Folds: hold 2023: gain +0.017, test ρ +0.306 (n_test=29); hold 2024: gain +0.005, test ρ +0.356 (n_test=26); hold 2025: gain +0.061, test ρ +0.422 (n_test=30). All folds positive gain: True; all folds positive ρ: True.
- Snap-level clustered-SE OLS (player-clustered, controlling for year, weight, height, role, down, and distance): standardized coef = +0.105 (SE 0.036), p = 0.003, 26,911 snaps, 85 players.
- Snap-level mixed-effects (random intercept per player): coef = +0.000, p = n/a, converged = True.

#### vertical jump → fast-tail (10th-pct) get-off (faster = better)

- Size-adjusted ρ = +0.313 (95% CI +0.060 to +0.542), n = 77, p = 0.006, q_family = 0.230, q_within = 0.078, MDE = 0.33.
- Draft-class consistency: 2023: +0.531 (n=28); 2024: +0.013 (n=26); 2025: +0.364 (n=23).
- Edge vs Interior: Edge: +0.211 (n=43); Interior: +0.509 (n=34).
- Held-out draft-class R² gain over a size+role baseline: **+0.030** on 77 held-out players. Folds: hold 2023: gain +0.072, test ρ +0.531 (n_test=28); hold 2024: gain -0.035, test ρ +0.013 (n_test=26); hold 2025: gain +0.054, test ρ +0.364 (n_test=23). All folds positive gain: False; all folds positive ρ: True.
- Snap-level clustered-SE OLS (player-clustered, controlling for year, weight, height, role, down, and distance): standardized coef = +0.106 (SE 0.034), p = 0.002, 21,862 snaps, 78 players.
- Snap-level mixed-effects (random intercept per player): coef = -0.000, p = n/a, converged = True.

#### Body Control Drill first-second speed → first-second rush speed (90th-pct)

- Size-adjusted ρ = +0.293 (95% CI +0.077 to +0.473), n = 85, p = 0.006, q_family = 0.230, q_within = 0.059, MDE = 0.32.
- Draft-class consistency: 2023: +0.233 (n=29); 2024: +0.395 (n=26); 2025: +0.347 (n=30).
- Edge vs Interior: Edge: +0.310 (n=46); Interior: +0.302 (n=39).
- Held-out draft-class R² gain over a size+role baseline: **+0.023** on 85 held-out players. Folds: hold 2023: gain -0.029, test ρ +0.233 (n_test=29); hold 2024: gain +0.039, test ρ +0.395 (n_test=26); hold 2025: gain +0.059, test ρ +0.347 (n_test=30). All folds positive gain: False; all folds positive ρ: True.
- Snap-level clustered-SE OLS (player-clustered, controlling for year, weight, height, role, down, and distance): standardized coef = +0.048 (SE 0.031), p = 0.125, 26,911 snaps, 85 players.
- Snap-level mixed-effects (random intercept per player): coef = +0.000, p = 1.000, converged = True.
- Weight on top of this Combine test (holding the test, height, year, and role fixed): ρ = -0.539 (95% CI -0.665 to -0.339), n = 85, p = <0.0001, MDE = 0.32.

#### vertical jump → median get-off (faster = better)

- Size-adjusted ρ = +0.288 (95% CI +0.063 to +0.502), n = 77, p = 0.010, q_family = 0.297, q_within = 0.137, MDE = 0.33.
- Draft-class consistency: 2023: +0.529 (n=28); 2024: +0.016 (n=26); 2025: +0.518 (n=23).
- Edge vs Interior: Edge: +0.189 (n=43); Interior: +0.587 (n=34).
- Held-out draft-class R² gain over a size+role baseline: **+0.039** on 77 held-out players. Folds: hold 2023: gain +0.068, test ρ +0.529 (n_test=28); hold 2024: gain -0.026, test ρ +0.016 (n_test=26); hold 2025: gain +0.078, test ρ +0.518 (n_test=23). All folds positive gain: False; all folds positive ρ: True.
- Snap-level clustered-SE OLS (player-clustered, controlling for year, weight, height, role, down, and distance): standardized coef = +0.106 (SE 0.034), p = 0.002, 21,862 snaps, 78 players.
- Snap-level mixed-effects (random intercept per player): coef = -0.000, p = n/a, converged = True.

## Size and weight (year and role fixed, no other size control)

Top 20 weight/height cells by permutation p:

| Predictor | In-game outcome | n | ρ | 95% CI | p | q (family) | q (within) | MDE |
|---|---|---:|---:|---|---:|---:|---:|---:|
| Combine weight | median get-off (faster = better) | 88 | -0.494 | -0.623 to -0.292 | <0.0001 | 0.000 | 0.000 | 0.31 |
| Combine weight | fast-tail (10th-pct) get-off (faster = better) | 88 | -0.512 | -0.650 to -0.310 | <0.0001 | 0.000 | 0.000 | 0.31 |
| Combine weight | first-second rush speed (90th-pct) | 89 | -0.585 | -0.701 to -0.415 | <0.0001 | 0.000 | 0.000 | 0.31 |
| Combine weight | pass-rush peak acceleration (90th-pct) | 89 | -0.465 | -0.637 to -0.261 | <0.0001 | 0.000 | 0.000 | 0.31 |
| Combine weight | pursuit top speed, all defensive snaps (90th-pct) | 89 | -0.443 | -0.605 to -0.215 | <0.0001 | 0.000 | 0.000 | 0.31 |
| Combine weight | pass-rush top speed (90th-pct) | 89 | -0.364 | -0.558 to -0.138 | 0.0010 | 0.003 | 0.002 | 0.31 |
| Combine weight | first-second rush acceleration (90th-pct) | 89 | -0.349 | -0.539 to -0.129 | 0.001 | 0.004 | 0.003 | 0.31 |
| Combine height | pass-rush peak acceleration (90th-pct) | 89 | -0.123 | -0.304 to +0.061 | 0.247 | 0.479 | 0.247 | 0.31 |
| Combine height | first-second rush speed (90th-pct) | 89 | -0.123 | -0.308 to +0.076 | 0.258 | 0.479 | 0.258 | 0.31 |
| Combine height | pursuit top speed, all defensive snaps (90th-pct) | 89 | -0.107 | -0.292 to +0.088 | 0.314 | 0.479 | 0.314 | 0.31 |
| Combine height | fast-tail (10th-pct) get-off (faster = better) | 88 | -0.109 | -0.310 to +0.113 | 0.317 | 0.479 | 0.317 | 0.31 |
| Combine height | pass-rush top speed (90th-pct) | 89 | -0.104 | -0.290 to +0.109 | 0.338 | 0.479 | 0.338 | 0.31 |
| Combine height | first-second rush acceleration (90th-pct) | 89 | -0.101 | -0.284 to +0.093 | 0.347 | 0.479 | 0.347 | 0.31 |
| Combine weight | median time to pressure (faster = better) | 60 | -0.111 | -0.364 to +0.168 | 0.396 | 0.479 | 0.569 | 0.37 |
| Combine height | median get-off (faster = better) | 88 | -0.090 | -0.295 to +0.125 | 0.407 | 0.479 | 0.407 | 0.31 |
| Combine weight | median time to QB hurry (faster = better) | 60 | -0.103 | -0.356 to +0.176 | 0.426 | 0.479 | 0.599 | 0.37 |
| Combine height | median time to pressure (faster = better) | 60 | -0.075 | -0.353 to +0.205 | 0.569 | 0.599 | 0.569 | 0.37 |
| Combine height | median time to QB hurry (faster = better) | 60 | -0.069 | -0.335 to +0.215 | 0.599 | 0.599 | 0.599 | 0.37 |

7 weight/height cell(s) survived family-wide q < 0.05.

## Class + role only (no size control)

This family asks whether a raw Combine–game link is mostly body size and role. Compare these ρ values with the primary (size-adjusted) table.

Top 15 no-size cells by permutation p:

| Combine test | In-game outcome | n | ρ | 95% CI | p | q (family) | MDE |
|---|---|---:|---:|---|---:|---:|---:|
| official 40-yard dash | first-second rush speed (90th-pct) | 72 | +0.600 | +0.411 to +0.731 | <0.0001 | 0.002 | 0.34 |
| official 10-yard split | median get-off (faster = better) | 71 | +0.512 | +0.312 to +0.667 | <0.0001 | 0.002 | 0.34 |
| official 40-yard dash | fast-tail (10th-pct) get-off (faster = better) | 71 | +0.569 | +0.352 to +0.717 | <0.0001 | 0.002 | 0.34 |
| official 40-yard dash | median get-off (faster = better) | 71 | +0.541 | +0.339 to +0.687 | <0.0001 | 0.002 | 0.34 |
| vertical jump | fast-tail (10th-pct) get-off (faster = better) | 77 | +0.484 | +0.256 to +0.659 | <0.0001 | 0.002 | 0.33 |
| vertical jump | median get-off (faster = better) | 77 | +0.463 | +0.252 to +0.631 | <0.0001 | 0.002 | 0.33 |
| official 10-yard split | first-second rush speed (90th-pct) | 72 | +0.612 | +0.454 to +0.725 | <0.0001 | 0.002 | 0.34 |
| official 10-yard split | fast-tail (10th-pct) get-off (faster = better) | 71 | +0.549 | +0.332 to +0.697 | <0.0001 | 0.002 | 0.34 |
| broad jump | first-second rush speed (90th-pct) | 76 | +0.504 | +0.286 to +0.666 | <0.0001 | 0.002 | 0.33 |
| broad jump | median get-off (faster = better) | 75 | +0.460 | +0.247 to +0.621 | <0.0001 | 0.002 | 0.33 |
| vertical jump | first-second rush speed (90th-pct) | 78 | +0.479 | +0.301 to +0.628 | <0.0001 | 0.002 | 0.33 |
| Body Control Drill peak acceleration | first-second rush speed (90th-pct) | 85 | +0.439 | +0.215 to +0.615 | <0.0001 | 0.002 | 0.31 |
| tracked 40 top speed | first-second rush speed (90th-pct) | 71 | +0.481 | +0.240 to +0.647 | <0.0001 | 0.002 | 0.34 |
| tracked 40 top speed | fast-tail (10th-pct) get-off (faster = better) | 70 | +0.455 | +0.159 to +0.658 | 0.0002 | 0.004 | 0.35 |
| tracked 40 top speed | median get-off (faster = better) | 70 | +0.440 | +0.180 to +0.638 | 0.0002 | 0.004 | 0.35 |

## Nulls: NOT DETECTED (low power), with MDEs

Primary family: 323 cells with n ≥ 25. Typical MDEs by outcome (median MDE among tested cells):

| Outcome | cells | median n | median MDE | strongest |ρ| | that test | p | q_family |
|---|---:|---:|---:|---:|---|---:|---:|
| first-second rush acceleration (90th-pct) | 37 | 81 | 0.33 | 0.262 | Short Zone Breaks top speed | 0.159 | 0.540 |
| first-second rush speed (90th-pct) | 37 | 81 | 0.33 | 0.402 | official 10-yard split | 0.0003 | 0.097 |
| pursuit top speed, all defensive snaps (90th-pct) | 37 | 81 | 0.33 | 0.271 | bench press | 0.084 | 0.409 |
| pass-rush peak acceleration (90th-pct) | 37 | 81 | 0.33 | 0.333 | 3-cone drill | 0.054 | 0.387 |
| pass-rush top speed (90th-pct) | 37 | 81 | 0.33 | 0.286 | Short Zone Breaks first-second speed | 0.124 | 0.489 |
| median get-off (faster = better) | 37 | 80 | 0.33 | 0.343 | official 40-yard dash | 0.004 | 0.230 |
| fast-tail (10th-pct) get-off (faster = better) | 37 | 80 | 0.33 | 0.362 | official 40-yard dash | 0.002 | 0.183 |
| median time to QB hurry (faster = better) | 32 | 56 | 0.39 | 0.426 | Back Pedal And React first-second speed | 0.014 | 0.323 |
| median time to pressure (faster = better) | 32 | 56 | 0.39 | 0.483 | Back Pedal And React first-second speed | 0.005 | 0.230 |

Any cell that is not a family-wide survivor should be read as **NOT DETECTED (low power)** at this sample size, even if it is listed as a lead. A typical MDE near 0.40 means only fairly strong effects can be reliably spotted.

## Notes

- `dropback_duration` is not populated on these defensive snaps, so snap-level models use down and distance for context instead.
- Time-to-pressure and time-to-hurry are only observed when a pressure or hurry actually happens, so those medians are a selected subset of snaps and have smaller player counts.
- These numbers were computed in `dl_explore/` on `main`. They are **not** yet in the public Kaggle notebook (version 4) or in `v2/`.
- runtime_s: 3039.7

