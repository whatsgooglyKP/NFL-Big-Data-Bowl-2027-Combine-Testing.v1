# DB coverage exploration: Combine tests vs tracking-based in-game metrics

Branch `db-coverage-explore`, 11/2026. Aggregate results only — no player names or IDs. The live v2 submission and `main` were not changed. Draft slot, pick and round were never used as variables.

## Sign convention

Time tests (laser 40, 10-yard split, derived 20-yard split, 3-cone, short shuttle) are sign-flipped so higher = faster. "Allowed" outcomes (separation, completion rate, yards, YAC) are sign-flipped so higher = tighter coverage / fewer yards allowed. A **positive rho always means a better athlete** (or a heavier/taller player, for size tests) goes with a **better DB outcome**.

## Who is in the sample, and what we built

- Listed DBs in the competition player file: **118** (CB 65, S 53; by class 2023: 35, 2024: 47, 2025: 36).
- Population: `nfl_position` in CB / SS / FS / DB, lined up at CB / SLOT_CB / HIGH_SAFETY / BOX_SAFETY, on defense, regular-season, not nullified. Role: CB if `nfl_position` is CB or DB; S if SS or FS.
- Regular-season pass-coverage snaps in the play table: **36,294** (90 DBs appeared).
- Targeted regular-season plays (a Combine-class receiver was the target): **7,843**.

**Limitation:** Game tracking and `player_play` only include 2023–2025 Combine attendees, not the other 22 men on the field. "Nearest DB" is the nearest *tracked* coverage DB. Official NGS separation can be smaller when a veteran defender is closer; the **strict** subset keeps plays where the two match.

### Metric definitions and sample sizes (DBs meeting the minimum)

| Metric | n DBs | Definition |
|---|---:|---|
| Sunday coverage speed (90th pct, all pass snaps) | 84 | 90th percentile of per-play top speed (mph) on pass-coverage snaps with tracking; min 20 tracked pass snaps. |
| Sunday coverage speed on deep (15+ air-yard) snaps | 67 | Same, restricted to snaps with `pass_length` ≥ 15 air yards; min 20 tracked deep snaps. |
| Peak acceleration on pass-coverage snaps | 84 | 90th percentile of per-play peak acceleration (tracking `a`, yd/s²); min 20. |
| Peak speed while the ball is in the air | 76 | 90th percentile of peak speed (mph) between `pass_forward` and `pass_arrived`; min 20. |
| Closing rate toward the targeted receiver (ball in air) | 47 | 90th percentile of (sep at throw − sep at arrival) / time, in mph, on assigned targets; min 10. Positive = closed the gap. |
| Separation allowed at the throw (min 10 targets) | 50 | Mean yards of separation at `pass_forward` from this DB (nearest tracked coverage DB within 10 yd of the targeted receiver). |
| Separation allowed at the throw (min 15 targets) | 43 | Same, requiring at least 15 targets. |
| Separation allowed when the DB is the true nearest defender | 36 | Same, but only targets where computed sep matches official NGS sep within 0.75 yd; min 10 strict targets. |
| Completion rate allowed | 50 | Completions (`pass_result` == C) / assigned targets; min 10. Interceptions count as incomplete (good for the DB). |
| Yards allowed per target | 50 | Mean `rec_yards` per assigned target (0 on incompletions); min 10. |
| YAC allowed per catch | 47 | Mean yards after catch on completed assigned targets; min 8 catches. |

### Target-assignment quality

- Targeted plays where the receiver has a `pass_forward` frame: **7,814**.
- Of those, assigned to a nearest tracked coverage DB within 10 yards: **1,613** (20.6%). Most throws at a Combine receiver do not have a Combine-class DB within 10 yards, so coverage outcomes are a selected subset.
- Unique DBs assigned at least one target: **80**. With ≥10 targets: **50**. With ≥15: **43**.
- Median computed separation at the throw: **4.94 yd**. Median official NGS separation on the same plays: **3.05 yd**. Correlation between the two: **+0.58**.
- Share of assigned plays where computed sep matches official sep within 0.75 yd (this DB is likely the true nearest defender): **60.5%** (976 plays; 36 DBs with ≥10 strict targets).
- Mean targets per DB (among those with ≥1): **20.2** (median 16).

## Tests that survive BH-FDR (q < 0.05)

Primary family = size-adjusted rank partial correlations, holding draft class, weight, height, and role (CB vs S) fixed. Permutation p from 10,000 Freedman–Lane shuffles; BH-FDR across all 124 tested primary cells, and again within each outcome.

**None survive family-wide BH-FDR at q < 0.05** (124 size-adjusted cells; 0 at q < 0.05). The same is true of the class+role (no size control) family (124 cells) and the direct weight / height / NGS family (36 cells).

Six cells survive **within-outcome** FDR (q_within < 0.05) but not the 124-cell family-wide bar (all have family q = 0.222). Treat these as the strongest leads, not confirmed findings:

| Test | Outcome | n | rho | 95% CI | p | q (family) | q (within outcome) |
|---|---|---:|---:|---|---:|---:|---:|
| Tracked 40 top speed | Deep Sunday coverage speed | 56 | +0.348 | +0.034 to +0.586 | 0.0063 | 0.222 | 0.042 |
| 10-yard split | Deep Sunday coverage speed | 56–57 | +0.348 | +0.075 to +0.556 | 0.0077 | 0.222 | 0.042 |
| Vertical jump | Separation allowed (min 15) | 36 | +0.429 | +0.089 to +0.694 | 0.0094 | 0.222 | 0.036 |
| Broad jump | Separation allowed (min 15) | 32 | +0.429 | −0.004 to +0.771 | 0.0143 | 0.222 | 0.036 |
| NGS athleticism score | Separation allowed (min 15) | 43 | +0.377 | +0.012 to +0.664 | 0.0134 | 0.222 | 0.036 |
| Bench-press reps | Separation allowed (min 15) | 20 | +0.535 | −0.139 to +0.897 | 0.0135 | 0.222 | 0.036 |

The bench-press cell is fragile (n = 20, CI includes 0, dies without size control, too small for a held-out check). Do not lead with it.

**Important caveat on the separation leads:** they do **not** hold on the strict nearest-defender subset (vertical vs strict sep: ρ = −0.097, n = 30, p = 0.61, MDE 0.55). Because tracked data omit veteran defenders, the looser "nearest tracked DB within 10 yards" metric may not be measuring that DB's true coverage. The deep-speed leads do not have this problem — they use the DB's own tracking on his coverage snaps.

## Top leads (p < 0.05, size-adjusted) with class, role, and held-out checks

### 1. Tracked 40 top speed vs deep Sunday coverage speed — strongest, cleanest lead

- Size-adjusted ρ **+0.348** (95% CI +0.034 to +0.586), n = 56, p = 0.0063, q = 0.222, q_within = 0.042, MDE = 0.39.
- Class+role only (no size control): ρ +0.330 (n = 56, p = 0.011). The link is not a size artifact.
- By draft class (all positive): 2023 +0.199 (n = 22); 2024 +0.443 (n = 21); 2025 +0.720 (n = 13).
- CB vs S: **CB +0.555** (n = 32); S +0.118 (n = 24). The signal is mostly in corners.
- Held-out draft-class R² gain over a size-only baseline: **+0.185** (n = 56), and **positive in all three folds** (hold 2023 +0.226; 2024 +0.152; 2025 +0.166).

This is the DB analogue of the receiver Sunday Speed finding, with a twist: tracked Combine top speed does **not** predict a DB's 90th-percentile speed on *all* pass-coverage snaps (ρ +0.008, n = 71, p = 0.95, MDE 0.35 — NOT DETECTED). It shows up when DBs have to run with **deep** balls (15+ air yards).

### 2. 10-yard split vs deep Sunday coverage speed — same story, even more consistent across classes

- Size-adjusted ρ **+0.348** (95% CI +0.075 to +0.556), n = 57, p = 0.0077, q = 0.222, q_within = 0.042, MDE = 0.39.
- No size control: ρ +0.260 (n = 57, p = 0.050) — the size-adjusted link is actually a bit stronger.
- By class (all positive): 2023 +0.439 (n = 23); 2024 +0.344 (n = 21); 2025 +0.347 (n = 13).
- CB +0.425 (n = 33); S +0.325 (n = 24) — more even across roles than top speed.
- Held-out R² gain: **+0.143**, positive in all three folds (+0.200, +0.127, +0.063).

### 3. Laser 40-yard dash vs deep Sunday coverage speed — same direction, weaker than tracked top speed

- Size-adjusted ρ **+0.299** (95% CI +0.045 to +0.526), n = 57, p = 0.0261, q = 0.360, q_within = 0.096, MDE = 0.39.
- All three classes positive; CB +0.490 (n = 33), S +0.237 (n = 24).
- Held-out R² gain: **+0.086**, positive in all three folds. Tracked top speed beats the laser time on the same outcome, as it did for receivers.

### 4. Vertical jump vs separation allowed — a live coverage lead, with the strict-subset caveat

- Min 15 targets: ρ **+0.429** (95% CI +0.089 to +0.694), n = 36, p = 0.0094, q = 0.222, q_within = 0.036, MDE = 0.50.
- Min 10 targets: ρ +0.396 (95% CI +0.090 to +0.640), n = 41, p = 0.0124, q = 0.222, q_within = 0.065, MDE = 0.46.
- Almost unchanged without size control (min 15: ρ +0.432, p = 0.008). This is not "just size."
- 2023 and 2024 both positive (min 15: +0.471 n = 13; +0.529 n = 18). 2025 has only 5–7 DBs with enough targets — too small to read.
- CB and S both positive (min 15: CB +0.460 n = 24; S +0.410 n = 12).
- Held-out R² gain is modest (+0.059 at min 15; +0.074 at min 10). The 2025 folds have n_test = 5 and 7 and should be ignored.
- **Does not appear on the strict nearest-defender subset** (ρ −0.097, n = 30, p = 0.61). Treat as a preliminary coverage lead that needs a cleaner assignment, not a confirmed finding.
- Vertical jump does **not** predict deep Sunday speed, all-snap Sunday speed, closing rate, or completion rate (all NOT DETECTED). Yards allowed per target actually leans the wrong way (ρ −0.284, n = 41, p = 0.065, MDE 0.46).

### 5. Broad jump vs separation allowed — similar to vertical, plus weaker speed leans

- Min 15: ρ **+0.429** (95% CI −0.004 to +0.771), n = 32, p = 0.0143, q = 0.222, q_within = 0.036, MDE = 0.53. CI just includes 0.
- Min 10: ρ +0.342 (95% CI −0.046 to +0.668), n = 37, p = 0.036, q = 0.402, MDE = 0.49.
- No size control still positive (min 15: ρ +0.422, p = 0.017). 2023/2024 both strong (+0.607 n = 11; +0.570 n = 17); 2025 too small. CB +0.448 (n = 21).
- Held-out gain +0.040 (min 15) is wiped out by a 2025 fold with n_test = 4 (test ρ −0.814). Without that fold, 2023 and 2024 gains are positive.
- Additional weaker p < 0.05 leans vs ball-in-air peak speed (+0.282, n = 59, p = 0.032, held-out gain only +0.012), all-snap Sunday speed (+0.248, n = 65, p = 0.046, held-out gain +0.005), and ball-in-air peak accel (+0.257, n = 59, p = 0.049, held-out gain −0.039). These do not hold out of sample.
- Same strict-subset caveat: broad jump vs strict sep is ρ −0.020, n = 27, p = 0.92, MDE 0.58.

### 6. NGS athleticism score vs separation allowed (min 15)

- Size-adjusted ρ **+0.377** (95% CI +0.012 to +0.664), n = 43, p = 0.0134, q = 0.222, q_within = 0.036, MDE = 0.45.
- Class+role only: ρ +0.337 (n = 43, p = 0.027) — not just a size proxy.
- 2023 +0.366 (n = 14); 2024 +0.383 (n = 22); 2025 too small. CB +0.304 (n = 28); S +0.397 (n = 15).
- Held-out R² gain +0.062; one fold slightly negative (hold 2023 −0.033).
- Still subject to the strict-subset caveat (size-adjusted vs strict sep: ρ +0.065, n = 36, p = 0.70, MDE 0.50).

### 7. Bench-press reps vs separation — do not lean on this

- Min 10: ρ +0.510 (n = 23, p = 0.013); min 15: ρ +0.535 (n = 20, p = 0.0135). The min-15 CI is −0.139 to +0.897 and includes 0. Without size control both cells are NS (p ≈ 0.12–0.15). Too few players for a held-out check. 2025 is tiny. This is a small-n curiosity.

## Spotlight: vertical, broad jump, 40 speed, NGS athleticism, weight, and height

Kevin asked whether DBs might be "all about athleticism and size," and whether vertical / broad jump / 40 speed show up against these richer coverage metrics.

**Short answer:** It is not all about size. The best speed lead (Combine top speed / 10-yard split → deep coverage speed on Sunday) holds after controlling for weight, height, class, and role, and it beats a size-only baseline out of sample. Vertical jump, broad jump, and NGS athleticism lean toward tighter separation even without size control — but those coverage leads are preliminary because they vanish on the strict nearest-defender subset. Height itself has a modest lead vs separation (taller → tighter, mostly in corners). Weight is not a coverage plus; if anything, heavier DBs lean toward higher completion rate allowed (mostly in safeties). Completion rate, yards allowed, YAC, and closing rate are generally **NOT DETECTED (low power)**.

### Vertical jump (size-adjusted)

| Outcome | n | rho | 95% CI | p | q | MDE | Verdict |
|---|---:|---:|---|---:|---:|---:|---|
| Separation allowed (min 15) | 36 | +0.429 | +0.089 to +0.694 | 0.0094 | 0.222 | 0.50 | lead (p < 0.05); see caveat |
| Separation allowed (min 10) | 41 | +0.396 | +0.090 to +0.640 | 0.0124 | 0.222 | 0.46 | lead (p < 0.05); see caveat |
| Yards allowed per target | 41 | −0.284 | −0.598 to +0.038 | 0.065 | 0.471 | 0.46 | NOT DETECTED (low power); MDE 0.46 |
| YAC allowed per catch | 39 | −0.261 | −0.556 to +0.090 | 0.107 | 0.578 | 0.48 | NOT DETECTED (low power); MDE 0.48 |
| Deep Sunday coverage speed | 55 | −0.017 | −0.337 to +0.324 | 0.903 | 0.974 | 0.40 | NOT DETECTED (low power); MDE 0.40 |
| Sunday coverage speed (all snaps) | 70 | −0.009 | −0.290 to +0.243 | 0.939 | 0.976 | 0.35 | NOT DETECTED (low power); MDE 0.35 |
| Closing rate | 38 | −0.062 | −0.368 to +0.283 | 0.717 | 0.965 | 0.48 | NOT DETECTED (low power); MDE 0.48 |
| Completion rate allowed | 41 | −0.021 | −0.353 to +0.321 | 0.897 | 0.974 | 0.46 | NOT DETECTED (low power); MDE 0.46 |
| Strict separation allowed | 30 | −0.097 | −0.419 to +0.343 | 0.606 | 0.906 | 0.55 | NOT DETECTED (low power); MDE 0.55 |

### Broad jump (size-adjusted)

| Outcome | n | rho | 95% CI | p | q | MDE | Verdict |
|---|---:|---:|---|---:|---:|---:|---|
| Separation allowed (min 15) | 32 | +0.429 | −0.004 to +0.771 | 0.0143 | 0.222 | 0.53 | lead (p < 0.05); CI includes 0; see caveat |
| Separation allowed (min 10) | 37 | +0.342 | −0.046 to +0.668 | 0.036 | 0.402 | 0.49 | lead (p < 0.05); see caveat |
| Ball-in-air peak speed | 59 | +0.282 | −0.061 to +0.524 | 0.032 | 0.398 | 0.38 | lead (p < 0.05); does not hold out of sample |
| Sunday coverage speed (all snaps) | 65 | +0.248 | −0.035 to +0.492 | 0.046 | 0.466 | 0.36 | lead (p < 0.05); does not hold out of sample |
| Deep Sunday coverage speed | 51 | +0.194 | −0.153 to +0.532 | 0.172 | 0.658 | 0.41 | NOT DETECTED (low power); MDE 0.41 |
| Completion rate allowed | 37 | −0.216 | −0.508 to +0.145 | 0.196 | 0.658 | 0.49 | NOT DETECTED (low power); MDE 0.49 |
| Strict separation allowed | 27 | −0.020 | −0.447 to +0.489 | 0.916 | 0.974 | 0.58 | NOT DETECTED (low power); MDE 0.58 |

### Tracked 40 top speed (size-adjusted)

| Outcome | n | rho | 95% CI | p | q | MDE | Verdict |
|---|---:|---:|---|---:|---:|---:|---|
| Deep Sunday coverage speed | 56 | +0.348 | +0.034 to +0.586 | 0.0063 | 0.222 | 0.39 | lead (p < 0.05); holds out of sample in all 3 classes |
| Sunday coverage speed (all snaps) | 71 | +0.008 | −0.237 to +0.268 | 0.948 | 0.976 | 0.35 | NOT DETECTED (low power); MDE 0.35 |
| Separation allowed (min 10) | 43 | +0.204 | −0.172 to +0.526 | 0.188 | 0.658 | 0.45 | NOT DETECTED (low power); MDE 0.45 |
| Completion rate allowed | 43 | +0.040 | −0.267 to +0.353 | 0.790 | 0.965 | 0.45 | NOT DETECTED (low power); MDE 0.45 |
| Yards allowed per target | 43 | +0.023 | −0.345 to +0.375 | 0.876 | 0.974 | 0.45 | NOT DETECTED (low power); MDE 0.45 |
| Closing rate | 40 | −0.096 | −0.430 to +0.244 | 0.562 | 0.894 | 0.47 | NOT DETECTED (low power); MDE 0.47 |

### Laser 40-yard dash (size-adjusted)

| Outcome | n | rho | 95% CI | p | q | MDE | Verdict |
|---|---:|---:|---|---:|---:|---:|---|
| Deep Sunday coverage speed | 57 | +0.299 | +0.045 to +0.526 | 0.0261 | 0.360 | 0.39 | lead (p < 0.05); weaker than tracked top speed; holds out of sample |
| Sunday coverage speed (all snaps) | 73 | +0.024 | −0.207 to +0.271 | 0.835 | 0.974 | 0.34 | NOT DETECTED (low power); MDE 0.34 |
| Separation allowed (min 10) | 44 | +0.184 | −0.145 to +0.506 | 0.223 | 0.712 | 0.45 | NOT DETECTED (low power); MDE 0.45 |
| Completion rate allowed | 44 | −0.009 | −0.357 to +0.337 | 0.953 | 0.976 | 0.45 | NOT DETECTED (low power); MDE 0.45 |

### NGS athleticism score

| Outcome | Control | n | rho | 95% CI | p | q | MDE | Verdict |
|---|---|---:|---:|---|---:|---:|---:|---|
| Separation allowed (min 15) | size-adjusted | 43 | +0.377 | +0.012 to +0.664 | 0.0134 | 0.222 | 0.45 | lead (p < 0.05); see caveat |
| Separation allowed (min 15) | class+role only | 43 | +0.337 | −0.034 to +0.647 | 0.0273 | 0.402 | 0.44 | lead (p < 0.05); not just size |
| Deep Sunday coverage speed | size-adjusted | 67 | +0.225 | −0.052 to +0.465 | 0.066 | 0.471 | 0.36 | NOT DETECTED (low power); MDE 0.36 |
| Sunday coverage speed (all snaps) | size-adjusted | 84 | +0.085 | −0.138 to +0.293 | 0.444 | 0.858 | 0.32 | NOT DETECTED (low power); MDE 0.32 |
| Completion rate allowed | size-adjusted | 50 | +0.089 | −0.235 to +0.407 | 0.540 | 0.894 | 0.42 | NOT DETECTED (low power); MDE 0.42 |

### Combine weight (class + role only)

| Outcome | n | rho | 95% CI | p | q | MDE | Verdict |
|---|---:|---:|---|---:|---:|---:|---|
| Completion rate allowed | 50 | −0.291 | −0.559 to +0.003 | 0.0400 | 0.402 | 0.41 | lead (p < 0.05); heavier → more completions allowed; CI includes 0 |
| Separation allowed (min 10) | 50 | +0.135 | −0.194 to +0.466 | 0.351 | 0.727 | 0.41 | NOT DETECTED (low power); MDE 0.41 |
| Deep Sunday coverage speed | 67 | +0.184 | −0.126 to +0.457 | 0.136 | 0.445 | 0.35 | NOT DETECTED (low power); MDE 0.35 |
| Sunday coverage speed (all snaps) | 84 | +0.005 | −0.234 to +0.234 | 0.967 | 0.978 | 0.32 | NOT DETECTED (low power); MDE 0.32 |

The weight vs completion-rate lean is **safeties, not corners** (S −0.688, n = 18; CB +0.074, n = 32) and is negative in all three classes. It does not survive FDR. A held-out size-baseline check is not meaningful when the test itself is weight.

### Combine height (class + role only)

| Outcome | n | rho | 95% CI | p | q | MDE | Verdict |
|---|---:|---:|---|---:|---:|---:|---|
| Separation allowed (min 10) | 50 | +0.320 | +0.068 to +0.528 | 0.0244 | 0.402 | 0.41 | lead (p < 0.05); taller → tighter; mostly CBs |
| Separation allowed (min 15) | 43 | +0.239 | −0.059 to +0.501 | 0.121 | 0.435 | 0.44 | NOT DETECTED (low power); MDE 0.44 |
| YAC allowed per catch | 47 | +0.247 | −0.040 to +0.509 | 0.095 | 0.427 | 0.42 | NOT DETECTED (low power); MDE 0.42 |
| Deep Sunday coverage speed | 67 | +0.140 | −0.126 to +0.403 | 0.257 | 0.660 | 0.35 | NOT DETECTED (low power); MDE 0.35 |
| Completion rate allowed | 50 | +0.100 | −0.218 to +0.365 | 0.488 | 0.798 | 0.41 | NOT DETECTED (low power); MDE 0.41 |

Height vs separation: 2023 +0.440 (n = 17), 2024 +0.271 (n = 24), 2025 +0.701 (n = 9, small). CB +0.467 (n = 32); S −0.034 (n = 18). Same strict-subset caution applies.

## Other Combine tests (no p < 0.05 in the size-adjusted family)

| Test | Cells with n ≥ 20 | n range | MDE range | Best cell | Verdict |
|---|---:|---|---|---|---|
| Derived 20-yard split | 12 | 32–71 | 0.35–0.53 | Strict sep ρ −0.326, p = 0.070 (wrong direction) | NOT DETECTED (low power) |
| 40-yard peak acceleration | 12 | 32–71 | 0.35–0.53 | Sep (min 15) ρ +0.200, p = 0.228 | NOT DETECTED (low power) |
| DB-drill peak acceleration | 12 | 36–84 | 0.32–0.50 | Strict sep ρ −0.297, p = 0.081 (wrong direction) | NOT DETECTED (low power) |
| Short shuttle | 5 | 20–22 | 0.65–0.68 | Ball-in-air speed ρ +0.321, p = 0.142 | NOT DETECTED (low power); very small n |
| 3-cone drill | 0 | — | — | No cell reached n ≥ 20 | Not tested; too few DBs ran it and had enough snaps |

Completion rate, yards/target, YAC, and closing rate had **no size-adjusted p < 0.05** except the fragile bench / broad-jump wrong-way leans already noted. Typical MDEs on those outcomes are about 0.42–0.50 (n ≈ 40–50), so only fairly large effects could have been seen reliably.

## Methods (short)

- Primary statistic: Spearman rank partial correlation, residuals after ranking the test and the outcome and regressing each on the control design (class dummies, ranked weight and height, role dummy). Helpers reused from `v2/v2_analysis.py`.
- p-values: Freedman–Lane permutation of the outcome residuals, 10,000 shuffles, seed 2027.
- Confidence intervals: 2,000-draw bootstrap of the same partial correlation.
- Multiple testing: Benjamini–Hochberg FDR across all 124 primary cells, and separately within each outcome.
- MDE: smallest |ρ| detected 80% of the time at α = 0.05 (Fisher z, 1.06 Spearman factor, k = number of control columns). A non-significant cell is labeled **NOT DETECTED (low power)** and the MDE is reported.
- Held-out check (leads only): leave-one-draft-class-out R² gain of the named test over a size-only baseline, following the v2 `loco_gain` procedure (within-class normal scores; role included).
- The derived 20-yard split uses the existing competition-tracking method (start line = max x − 40, interpolated crossing time) from the 40-yard attempt that produced the player's top speed. Official laser 10-yard and 40-yard times are used when present; there is no official 20-yard split in `combine_results`.
- DB-drill peak acceleration is the median, across attempts, of peak signed acceleration (10 Hz Δs × 10, clipped at 12 yd/s²) on the change-of-direction DB skill drills (W drill, box drill, back-pedal breaks, Teryl Austin drills, line drills).

Reproduce with `python db_explore/db_coverage_explore.py` on this branch (play-level tracking extracts are cached under `out/cache/`, which is gitignored). Aggregate outputs: `db_explore/results_db_coverage.json`, `db_explore/results_db_coverage_cells.csv`, and this file.
