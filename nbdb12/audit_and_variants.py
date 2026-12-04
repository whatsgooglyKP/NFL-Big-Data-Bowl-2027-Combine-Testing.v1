"""NBDB-12: protocol-adjusted OL 5-yard slide-drill metric + 3-cone / short-shuttle protocol audit.
Run from repo root: python3 nbdb12/audit_and_variants.py   (needs data/ with the competition CSVs; writes aggregate-only outputs to nbdb12/out/)
No draft slot/pick/round used. No per-player rows are written. Seed 2027."""
import sys, json, warnings, time
from pathlib import Path
sys.path.insert(0, "v2"); sys.path.insert(0, "nbdb12")
import numpy as np, pandas as pd
from scipy import stats
from scipy.signal import find_peaks, savgol_filter
warnings.filterwarnings("ignore")
from v2_analysis import *            # load, combine_tracking_features, ol_table, rank_partial, perm_p, boot_ci, mde, bh, SEED
from slide_features import *

OUT = Path("nbdb12/out"); OUT.mkdir(parents=True, exist_ok=True)
SZR = ("draft_year", "role", "combine_weight", "combine_height")
COMP = find_comp(); t0 = time.time()
R = {}

def cell(df, x, y, ctrl=SZR, P=10000, B=2000):
    r, n, *_ = rank_partial(df, x, y, ctrl); lo, hi = boot_ci(df, x, y, ctrl, B=B); p = perm_p(df, x, y, ctrl, P=P)
    return dict(rho=r, n=n, lo=lo, hi=hi, p=p, mde=mde(n, len(ctrl)))

# ---------------------------------------------------------------- data: same loading, outcome and size controls as the v7 notebook cell
pl, cr, pp, ct = load(COMP)
feat = combine_tracking_features(ct)
OL = ol_table(pl, cr, pp, feat)            # pressure_allowed_rate is NEGATED (+ = fewer pressures); pb_snaps >= 100
print("OL analysis sample", len(OL), OL.groupby("draft_year").size().to_dict())

# ---------------------------------------------------------------- per-player slide-drill features (one recorded attempt per player in all three classes)
sl = load_slide(COMP)
rows, rel = [], []
for (nid, att), d in sl.groupby(["nfl_id", "attempt"]):
    s = d.s.values.astype(float); xy = d[["x", "y"]].values.astype(float)
    r = dict(nfl_id=nid, draft_year=int(d.draft_year.iloc[0]), n_samples=len(s), whole_acc=float(np.nanmax(np.diff(s) * HZ)))
    fb = first_burst(s, xy)
    if fb:
        i0, i1, pk0 = fb; r.update(window_metrics(s, xy, i0, i1)); r["i0"] = i0; r["post_onset_s"] = (len(s) - i0) / HZ
    # reliability material: acc and jerk in every push-off; second channel (speed from position)
    bs = bursts(s)
    for k, (a, p) in enumerate(bs[:4]):
        r[f"b{k+1}_acc"], r[f"b{k+1}_jerk"] = burst_acc_jerk(s, a, p)
    sp2 = np.hypot(savgol_filter(xy[:, 0], 5, 2, deriv=1, delta=.1, mode="interp"), savgol_filter(xy[:, 1], 5, 2, deriv=1, delta=.1, mode="interp"))
    if fb:
        j2 = savgol_filter(sp2, 7, 3, deriv=2, delta=.1, mode="interp"); r["jerk_posspeed"] = float(j2[i0:i1 + 1].max())
        a2 = np.diff(sp2) * HZ; r["acc_posspeed"] = float(a2[i0:i1].max()) if i1 > i0 else np.nan
    rows.append(r)
F = pd.DataFrame(rows).set_index("nfl_id"); assert F.index.is_unique        # exactly one attempt per player
R["n_slide_players"] = F.groupby("draft_year").size().to_dict()
R["attempts_per_player_max"] = int(sl.groupby("nfl_id").attempt.nunique().max())

# common window: onset-aligned, W = 10th percentile of recorded post-onset time (players with less keep what they have)
W = float(np.floor(F.post_onset_s.quantile(0.10) * 10) / 10); R["common_window_s"] = W
cw = {}
for (nid, att), d in sl.groupby(["nfl_id", "attempt"]):
    s = d.s.values.astype(float); i0 = F.loc[nid, "i0"]
    if np.isnan(i0): continue
    i0 = int(i0); e = min(len(s) - 1, i0 + int(round(W * HZ))); cw[nid] = float(np.max(np.diff(s)[i0:e] * HZ)) if e > i0 else np.nan
F["common_acc"] = pd.Series(cw)
R["common_window_short_players"] = int((F.post_onset_s < W).sum())

# within-class percentiles 0-100
def pct(col): return F.groupby("draft_year")[col].rank(pct=True) * 100
F["whole_acc_pct"] = pct("whole_acc"); F["first_acc_pct"] = pct("acc")

# agree with the notebook's existing column?
chk = OL[["ol_slide_acc"]].join(F[["whole_acc"]]); R["whole_acc_matches_notebook_metric_maxabsdiff"] = float((chk.ol_slide_acc - chk.whole_acc).abs().max())

VARS = [  # key, column in F, label, kind
    ("V0", "whole_acc", "Whole-drill peak acceleration (old)", "reference"),
    ("V1", "acc", "First push-off peak acceleration", "PRIMARY"),
    ("V1b", "acc_sg", "First push-off peak acceleration, smoothed", "sensitivity"),
    ("V2", "jerk", "First push-off peak jerk (smoothed speed)", "jerk"),
    ("V2b", "jerk_vec", "First push-off peak jerk (position-based)", "jerk"),
    ("V3", "common_acc", f"Common {W:.1f}-s window peak acceleration", "common window"),
    ("V4", "whole_acc_pct", "Whole-drill peak acc., within-class percentile", "percentile"),
    ("V5", "first_acc_pct", "First push-off peak acc., within-class percentile", "percentile"),
]
R["variants_tried"] = len(VARS); R["primary"] = "V1"
OLX = OL.join(F[[c for _, c, *_ in VARS] + ["i0", "dur"]], how="left", rsuffix="_f")
for k, c, *_ in VARS: assert c in OLX.columns
OLX["rate"] = -OLX.pressure_allowed_rate

# ---------------------------------------------------------------- 1. distributions by class
def dist(col):
    out = {}
    for src, name in ((F, "all_slide_linemen"), (OLX, "analysis_sample")):
        g = {c: src[src.draft_year == c][col].dropna() for c in (2023, 2024, 2025)}
        sdp = float(src[col].dropna().std())
        d = (g[2025].mean() - (g[2023].mean() + g[2024].mean()) / 2) / sdp
        mw = stats.mannwhitneyu(g[2025], pd.concat([g[2023], g[2024]])).pvalue
        rng = np.random.default_rng(SEED); bs = []
        for _ in range(2000):
            b = {c: g[c].sample(len(g[c]), replace=True, random_state=int(rng.integers(1e9))) for c in g}
            bs.append((b[2025].mean() - (b[2023].mean() + b[2024].mean()) / 2) / sdp)
        out[name] = dict(n={c: len(g[c]) for c in g}, mean={c: float(g[c].mean()) for c in g}, median={c: float(g[c].median()) for c in g}, sd=sdp,
                         offset_sd=float(d), offset_lo=float(np.percentile(bs, 2.5)), offset_hi=float(np.percentile(bs, 97.5)), mw_p=float(mw))
    return out
R["dist"] = {k: dist(c) for k, c, *_ in VARS}

# ---------------------------------------------------------------- 2. associations with pressure rate allowed
def gap_p(df, x, P=10000):
    d = df[[x, "rate", "draft_year"]].dropna()
    f = lambda dd: stats.spearmanr(dd[dd.draft_year == 2025][x], dd[dd.draft_year == 2025].rate)[0] - np.mean([stats.spearmanr(dd[dd.draft_year == k][x], dd[dd.draft_year == k].rate)[0] for k in (2023, 2024)])
    obs = f(d); rng = np.random.default_rng(SEED); sims = []
    for _ in range(P):
        e = d.copy(); e["draft_year"] = rng.permutation(e.draft_year.values); sims.append(f(e))
    return float(obs), float((1 + np.sum(np.abs(sims) >= abs(obs))) / (P + 1))

for k, c, lab, kind in VARS:
    res = {"label": lab, "kind": kind}
    p = cell(OLX, c, "rate", SZR); res["pooled_size_adj"] = dict(rho=p["rho"], lo=p["lo"], hi=p["hi"], n=p["n"], p=p["p"], mde=p["mde"])  # rho vs RATE of pressures allowed (neg = more of the metric, fewer pressures)
    res["pooled_raw"] = {}
    q = cell(OLX, c, "rate", ())
    res["pooled_raw"] = dict(rho=q["rho"], lo=q["lo"], hi=q["hi"], n=q["n"], p=q["p"], mde=q["mde"])
    res["by_class_raw"], res["by_class_size_adj"] = {}, {}
    for yr in (2023, 2024, 2025):
        d = OLX[OLX.draft_year == yr]
        a = cell(d, c, "rate", ()); res["by_class_raw"][yr] = a
        ctrl = ("role", "combine_weight", "combine_height")
        b = cell(d, c, "rate", ctrl); res["by_class_size_adj"][yr] = b
    res["gap_raw_2025_minus_older"], res["gap_p"] = gap_p(OLX, c)
    R.setdefault("assoc", {})[k] = res
    print(k, lab, "pooled", round(p["rho"], 2), [round(res["by_class_raw"][y]["rho"], 2) for y in (2023, 2024, 2025)], f"[{time.time() - t0:.0f}s]", flush=True)
# multiple-testing: BH over the pooled size-adjusted p of the 7 non-reference variants (V0 is the old reference)
ks = [k for k, *_ in VARS if k != "V0"]; q = bh([R["assoc"][k]["pooled_size_adj"]["p"] for k in ks])
for k, qq in zip(ks, q): R["assoc"][k]["pooled_bh_q"] = float(qq)
# ---------------------------------------------------------------- 3. is jerk noise?
def rho(a, b):
    d = pd.concat([a, b], axis=1).dropna(); return float(stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0]), len(d)
rel = {}
for m, lab in (("acc", "peak acceleration"), ("jerk", "peak jerk")):
    for a_, b_ in ((1, 2), (2, 3), (1, 3)):
        r_, n_ = rho(F[f"b{a_}_{m}"], F[f"b{b_}_{m}"]); rel[f"{m}_burst{a_}_vs_burst{b_}"] = dict(rho=r_, n=n_)
    by = {}
    for yr in (2023, 2024, 2025):
        d = F[F.draft_year == yr]; r_, n_ = rho(d[f"b1_{m}"], d[f"b2_{m}"]); by[yr] = dict(rho=r_, n=n_)
    rel[f"{m}_burst1_vs_2_by_class"] = by
rel["jerk_speed_vs_position_channel"] = dict(zip(("rho", "n"), rho(F.jerk, F.jerk_posspeed)))
rel["acc_speed_vs_position_channel"] = dict(zip(("rho", "n"), rho(F.acc, F.acc_posspeed)))
rel["jerk_vs_acc_same_window"] = dict(zip(("rho", "n"), rho(F.jerk, F.acc)))
# noise floor: sample-to-sample scatter of speed around its smooth curve vs the between-player spread of the metric
res_sd = []
for (nid, att), d in sl.groupby(["nfl_id", "attempt"]):
    s = d.s.values.astype(float); res_sd.append(np.std(s - savgol_filter(s, 7, 3, mode="interp")))
rel["speed_residual_sd_yd_s_median"] = float(np.median(res_sd))
R["reliability"] = rel
# ---------------------------------------------------------------- 4. 3-cone and short shuttle audit (and the slide drill as the positive control)
cts = pd.read_csv(COMP / "combine_tracking.csv", usecols=["draft_year", "nfl_id", "entity_type", "time", "drill_type", "drill_name", "attempt", "x", "y", "s"])
cts = cts[(cts.entity_type == "PLAYER") & cts.drill_type.isin(["THREE_CONE_DRILL", "SHORT_SHUTTLE", "SKILL_DRILLS_OL"])].copy()
cts = cts[(cts.drill_type != "SKILL_DRILLS_OL") | (cts.drill_name == "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE")]
cts["t"] = pd.to_datetime(cts.time); cts = cts.sort_values(["drill_name", "nfl_id", "attempt", "t"])
pos = pd.read_csv(COMP / "combine_results.csv", usecols=["nfl_id", "combine_position"]).drop_duplicates("nfl_id").set_index("nfl_id").combine_position
grp = {"OL": "OL", "OT": "OL", "OG": "OL", "C": "OL", "DL": "DL", "DT": "DL", "DE": "DL", "EDGE": "DL", "WR": "WR", "TE": "TE", "RB": "RB", "CB": "DB", "S": "DB", "FS": "DB", "SS": "DB", "DB": "DB", "LB": "LB", "ILB": "LB", "OLB": "LB", "QB": "QB"}
aud = []
for (dn, nid, att), d in cts.groupby(["drill_name", "nfl_id", "attempt"]):
    s = d.s.values.astype(float); x = d.x.values; y = d.y.values
    sm = savgol_filter(s, 5, 2, mode="interp") if len(s) >= 5 else s
    pk = len(find_peaks(sm, prominence=1.5)[0])
    aud.append(dict(drill=dn, nfl_id=nid, attempt=att, draft_year=int(d.draft_year.iloc[0]), dur=(d.t.max() - d.t.min()).total_seconds(), samples=len(d),
                    path=float(np.hypot(np.diff(x), np.diff(y)).sum()), x_extent=float(np.ptp(x)), y_extent=float(np.ptp(y)), peak_speed=float(s.max()), peaks=pk,
                    peak_acc=float(np.nanmax(np.diff(s) * HZ)), start_speed=float(s[0])))
A = pd.DataFrame(aud); A["pos"] = A.nfl_id.map(pos).map(grp).fillna("other")
A = A.groupby(["drill", "draft_year", "nfl_id"]).mean(numeric_only=True).reset_index().merge(A.groupby("nfl_id").pos.first().reset_index(), on="nfl_id")
A["attempts"] = A.drill.map(lambda _: np.nan)
att_n = pd.DataFrame(aud).groupby(["drill", "draft_year", "nfl_id"]).attempt.nunique().groupby(["drill", "draft_year"]).mean()
cols = ["dur", "path", "x_extent", "y_extent", "peak_speed", "peaks", "peak_acc", "start_speed"]
tab = A.groupby(["drill", "draft_year"]).agg(n=("nfl_id", "size"), **{c: (c, "median") for c in cols}); tab["attempts_per_player"] = att_n
ratio = {}
for dn in A.drill.unique():
    t = tab.loc[dn]; ratio[dn] = {c: float(t.loc[2025, c] / ((t.loc[2023, c] + t.loc[2024, c]) / 2)) for c in cols}
tab.round(3).to_csv(OUT / "protocol_audit_by_class.csv"); pd.DataFrame(ratio).T.round(3).to_csv(OUT / "protocol_audit_ratio_2025_vs_2023_24.csv")
# position-mix check: same comparison inside each position group (groups with >=5 players in every class)
pm = []
for dn in ("THREE_CONE_DRILL", "SHORT_SHUTTLE"):
    for g_, d in A[A.drill == dn].groupby("pos"):
        c = d.groupby("draft_year").agg(n=("nfl_id", "size"), dur=("dur", "median"), path=("path", "median"), peaks=("peaks", "median"), peak_speed=("peak_speed", "median"))
        if len(c) == 3 and c.n.min() >= 5: pm.append(dict(drill=dn, pos=g_, n23=int(c.n[2023]), n24=int(c.n[2024]), n25=int(c.n[2025]), dur_ratio=float(c.dur[2025] / ((c.dur[2023] + c.dur[2024]) / 2)),
                                                          path_ratio=float(c.path[2025] / ((c.path[2023] + c.path[2024]) / 2)), peaks_23=float(c.peaks[2023]), peaks_24=float(c.peaks[2024]), peaks_25=float(c.peaks[2025])))
pd.DataFrame(pm).round(3).to_csv(OUT / "protocol_audit_position_groups.csv", index=False)
# official stopwatch times by class (three_cone, short_shuttle), size-free descriptive
ct_t = pd.read_csv(COMP / "combine_results.csv").drop_duplicates("nfl_id")
times = ct_t.groupby("draft_year")[["three_cone", "short_shuttle"]].agg(["count", "median", "mean"]).round(3); times.to_csv(OUT / "official_times_by_class.csv")
R["audit"] = dict(table=tab.round(3).reset_index().to_dict("records"), ratio=ratio, position_groups=pm)
# positive control check with the same tool: slide drill ratio must show the known ~25% shortening
(OUT / "results_nbdb12.json").write_text(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
print("done", f"{time.time() - t0:.0f}s")
