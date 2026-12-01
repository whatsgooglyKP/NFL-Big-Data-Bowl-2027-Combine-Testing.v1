"""DL Combine-to-game tracking follow-up (v3, 12/2026).

Same logic as dl_explore/dl_tracking_explore.py, seed 2027. Draft slot, pick and
round are never used. Aggregate output only (results_v3.json). No new figures.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# Runs inside the v3 notebook (v2 helpers already in memory) or standalone for a local check.
try:
    MPH, SEED, find_comp, rank_partial, perm_p, boot_ci, bh, mde, loco_gain, _design  # noqa: F401
except NameError:
    import sys
    _V2 = Path("/workspace/bdb2027/v2")
    if not _V2.exists():
        _V2 = Path(__file__).resolve().parents[1] / "v2"
    sys.path.insert(0, str(_V2))
    from v2_analysis import (  # noqa: E402
        MPH, SEED, _design, bh, boot_ci, find_comp, loco_gain, mde, perm_p, rank_partial,
    )

if Path("/kaggle/working").exists():
    CACHE = Path("/kaggle/working/dl_cache")
    OUT = Path("/kaggle/working")
else:
    CACHE = Path("/workspace/bdb2027/out/cache")
    OUT = Path("/workspace/bdb2027/v3")
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

ACCEL_CLIP = 12.0
DL_POS = ["DE", "OLB", "DT", "NT"]  # exact v2 dl_table population
LINEUP = ["EDGE", "INTERIOR_LINE"]
MIN_RUSH = 20
MIN_DEF = 20
MIN_GETOFF = 20
MIN_TTP = 8
MIN_CELL = 25
P_PERM = 10_000
B_BOOT = 2_000
LEAD_P = 0.01
LEAD_Q_WITHIN = 0.05
LEAD_Q_FAMILY = 0.10

# Official / derived times: lower is better; stored analysis column is negated.
TIME_TESTS = ("forty", "ten_yd_split", "three_cone", "short_shuttle", "c_t10_derived")

DL_DRILLS = {
    "PASS_RUSH_DRILL": "pass_rush",
    "FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION": "front_start",
    "FOUR_BAG_AGILITY_DRILL": "four_bag",
    "RUN_AND_CLUB_DRILL": "run_club",
    "BODY_CONTROL_DRILL": "body_control",
    "RUN_THE_HOOP_DRILL": "hoop",
    "BACK_PEDAL_AND_REACT": "back_pedal",
    "SHORT_ZONE_BREAKS": "zone_breaks",
}

TEST_LABELS = {
    "c_top_mph": "tracked 40 top speed",
    "c_40_peak_accel": "40 peak acceleration",
    "c_40_burst_mph": "40 first-second speed",
    "c_40_burst_accel": "40 first-second acceleration",
    "c_t10_derived": "tracked 10-yard split",
    "forty": "official 40-yard dash",
    "ten_yd_split": "official 10-yard split",
    "vertical": "vertical jump",
    "broad_jump": "broad jump",
    "three_cone": "3-cone drill",
    "short_shuttle": "short shuttle",
    "bench_reps": "bench press",
    "ngs_athleticism_score": "NFL athleticism score",
    "combine_weight": "Combine weight",
    "combine_height": "Combine height",
}
for _raw, _short in DL_DRILLS.items():
    TEST_LABELS[f"dl_{_short}_top_mph"] = f"{_raw.replace('_', ' ').title()} top speed"
    TEST_LABELS[f"dl_{_short}_peak_accel"] = f"{_raw.replace('_', ' ').title()} peak acceleration"
    TEST_LABELS[f"dl_{_short}_burst_mph"] = f"{_raw.replace('_', ' ').title()} first-second speed"

OUT_LABELS = {
    "get_off_med": "median get-off (faster = better)",
    "get_off_p10": "fast-tail (10th-pct) get-off (faster = better)",
    "ttp_med": "median time to pressure (faster = better)",
    "tth_med": "median time to QB hurry (faster = better)",
    "dl_rush_top_speed": "pass-rush top speed (90th-pct)",
    "dl_rush_peak_accel": "pass-rush peak acceleration (90th-pct)",
    "dl_first_sec_speed": "first-second rush speed (90th-pct)",
    "dl_first_sec_accel": "first-second rush acceleration (90th-pct)",
    "dl_pursuit_speed": "pursuit top speed, all defensive snaps (90th-pct)",
}

PRIMARY_TESTS = [
    "c_top_mph", "c_40_peak_accel", "c_40_burst_mph", "c_40_burst_accel", "c_t10_derived",
    "forty", "ten_yd_split", "vertical", "broad_jump", "three_cone", "short_shuttle",
    "bench_reps", "ngs_athleticism_score",
] + [
    f"dl_{s}_{m}" for s in DL_DRILLS.values() for m in ("top_mph", "peak_accel", "burst_mph")
]
OUTCOMES = [
    "get_off_med", "get_off_p10", "ttp_med", "tth_med",
    "dl_rush_top_speed", "dl_rush_peak_accel",
    "dl_first_sec_speed", "dl_first_sec_accel", "dl_pursuit_speed",
]
CTRL = ("draft_year", "combine_weight", "combine_height", "role")
CTRL_NOSIZE = ("draft_year", "role")
CTRL_SIZE = ("draft_year", "role")


def log(msg: str) -> None:
    print(msg, flush=True)


def play_key(gid, pid) -> pd.Series:
    return gid.astype("int64") * 1_000_000 + pid.astype("int64")


def trip_key(gid, pid, nid) -> pd.Series:
    return gid.astype("int64") * 10**12 + pid.astype("int64") * 10**6 + nid.astype("int64")


def clip_accel(s: pd.Series) -> pd.Series:
    a = s.astype(float)
    a = a.where(a.abs() <= ACCEL_CLIP, np.nan)
    return a


# ------------------------------------------------------------------ loaders
def load_core(comp: Path):
    # draft_round / pick are never read
    pl = pd.read_csv(comp / "players.csv", usecols=["nfl_id", "nfl_position", "draft_year"])
    cr = pd.read_csv(comp / "combine_results.csv").drop_duplicates("nfl_id")
    if "draft_year" in cr.columns:
        cr = cr.drop(columns="draft_year")
    for t in ("forty", "ten_yd_split", "three_cone", "short_shuttle"):
        if t in cr.columns:
            cr[t] = -cr[t]
    games = pd.read_csv(comp / "games.csv", usecols=["game_id", "season", "season_type"])
    reg = games[games.season_type == "REG"]
    pp = pd.read_csv(comp / "player_play.csv", usecols=[
        "game_id", "play_id", "nfl_id", "lined_up_position", "pass_result",
        "play_nullified_by_penalty", "player_get_off", "time_to_pressure",
        "time_to_qb_hurry", "sack", "down", "yards_to_go", "quarter",
    ])
    pp = pp[(pp.play_nullified_by_penalty == "N") & pp.game_id.isin(reg.game_id)].copy()
    pp = pp.merge(reg[["game_id", "season"]], on="game_id", how="left")
    dl = pl[pl.nfl_position.isin(DL_POS)].copy()
    dl["role"] = np.where(dl.nfl_position.isin(["DE", "OLB"]), "Edge", "Interior")
    return pl, cr, pp, dl, games


def _attempt_40(g: pd.DataFrame) -> dict:
    g = g.sort_values("time")
    t0 = pd.to_datetime(g["time"].iloc[0])
    t = (pd.to_datetime(g["time"]) - t0).dt.total_seconds().to_numpy()
    s = g["s"].to_numpy(dtype=float)
    a = clip_accel(g["a"]).to_numpy(dtype=float)
    x = g["x"].to_numpy(dtype=float)
    n = len(g)
    out = dict(max_s=np.nan, peak_accel=np.nan, burst_s=np.nan, burst_accel=np.nan, t10=np.nan)
    if n == 0 or not np.isfinite(s).any():
        return out
    out["max_s"] = float(np.nanmax(s))
    if np.isfinite(a).any():
        out["peak_accel"] = float(np.nanmax(a))
    first = t <= 1.0
    if first.any() and np.isfinite(s[first]).any():
        out["burst_s"] = float(np.nanmax(s[first]))
    if first.any() and np.isfinite(a[first]).any():
        out["burst_accel"] = float(np.nanmax(a[first]))
    if n >= 8 and np.isfinite(x).sum() >= 8:
        start_x = float(np.nanmax(x) - 40.0)
        n_fit = min(8, n)

        def t_cross(target: float) -> float:
            if x[0] >= target:
                coef = np.polyfit(t[:n_fit], x[:n_fit], 1)
                if abs(coef[0]) < 1e-6:
                    return np.nan
                return float((target - coef[1]) / coef[0])
            hit = np.where(x >= target)[0]
            if not len(hit):
                return np.nan
            i = int(hit[0])
            if i == 0 or x[i] == x[i - 1]:
                return float(t[i])
            return float(t[i - 1] + (target - x[i - 1]) / (x[i] - x[i - 1]) * (t[i] - t[i - 1]))

        t_start = t_cross(start_x)
        if np.isfinite(t_start):
            tc = t_cross(start_x + 10.0)
            if np.isfinite(tc):
                out["t10"] = float(tc - t_start)
    return out


def combine_features(comp: Path, ids) -> pd.DataFrame:
    """Tracked 40 features plus DL position-drill peak speed, peak accel, first-second burst."""
    ct = pd.read_csv(
        comp / "combine_tracking.csv",
        usecols=["nfl_id", "entity_type", "time", "drill_type", "drill_name", "attempt", "x", "s", "a"],
    )
    ct = ct[(ct.entity_type == "PLAYER") & ct.nfl_id.isin(ids)].copy()
    ct["a"] = clip_accel(ct["a"])
    ct = ct.sort_values(["nfl_id", "drill_type", "drill_name", "attempt", "time"])
    t = pd.to_datetime(ct["time"])
    ct["trel"] = t.groupby([ct.nfl_id, ct.drill_type, ct.drill_name, ct.attempt], sort=False).transform(
        lambda s: (s - s.min()).dt.total_seconds()
    )
    feat = pd.DataFrame(index=pd.Index(pd.unique(ct.nfl_id), name="nfl_id"))

    # --- 40-yard dash (best attempt = highest top speed)
    f40 = ct[ct.drill_type == "FORTY_YARD_DASH"]
    rows = []
    for (nid, att), g in f40.groupby(["nfl_id", "attempt"], sort=False):
        rec = _attempt_40(g)
        rec.update(nfl_id=int(nid), attempt=int(att))
        rows.append(rec)
    if rows:
        att = pd.DataFrame(rows)
        best = att.loc[att.groupby("nfl_id").max_s.idxmax()].set_index("nfl_id")
        feat["c_top_mph"] = best["max_s"] * MPH
        feat["c_40_peak_accel"] = best["peak_accel"]
        feat["c_40_burst_mph"] = best["burst_s"] * MPH
        feat["c_40_burst_accel"] = best["burst_accel"]
        feat["c_t10_derived"] = -best["t10"]  # negate: + = faster split

    # --- DL skill drills: mean of per-attempt peaks (v2 OL style)
    dld = ct[(ct.drill_type == "SKILL_DRILLS_DL") & ct.drill_name.isin(DL_DRILLS)]
    if len(dld):
        first = dld[dld.trel <= 1.0]
        att_all = dld.groupby(["nfl_id", "drill_name", "attempt"]).agg(
            peak_s=("s", "max"), peak_a=("a", "max")
        )
        att_b = first.groupby(["nfl_id", "drill_name", "attempt"]).agg(burst_s=("s", "max"))
        att_all = att_all.join(att_b, how="left")
        per = att_all.groupby(["nfl_id", "drill_name"]).mean()
        for raw, short in DL_DRILLS.items():
            sub = per.xs(raw, level="drill_name", drop_level=True) if raw in per.index.get_level_values("drill_name") else None
            if sub is None or sub.empty:
                continue
            # only keep drills with n >= 25 later at cell level; inventory uses all
            feat[f"dl_{short}_top_mph"] = sub["peak_s"] * MPH
            feat[f"dl_{short}_peak_accel"] = sub["peak_a"]
            feat[f"dl_{short}_burst_mph"] = sub["burst_s"] * MPH
    return feat


def play_outcomes(pp: pd.DataFrame, dl: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Player-level get-off / time-to-pressure and the snap index for tracking."""
    ids = set(dl.nfl_id)
    s = pp[pp.nfl_id.isin(ids) & pp.lined_up_position.isin(LINEUP)].copy()
    s["is_rush"] = s.pass_result.notna()
    s["pk"] = play_key(s.game_id, s.play_id)
    s["trip"] = trip_key(s.game_id, s.play_id, s.nfl_id)
    rush = s[s.is_rush]
    rows = []
    for nid, g in s.groupby("nfl_id"):
        r = g[g.is_rush]
        rec = dict(nfl_id=int(nid), def_snaps=int(len(g)), rush_snaps=int(len(r)))
        go = r.player_get_off.dropna()
        rec["n_get_off"] = int(len(go))
        if len(go) >= MIN_GETOFF:
            rec["get_off_med"] = -float(go.median())
            rec["get_off_p10"] = -float(go.quantile(0.10))
        ttp = r.time_to_pressure.dropna()
        rec["n_ttp"] = int(len(ttp))
        if len(ttp) >= MIN_TTP:
            rec["ttp_med"] = -float(ttp.median())
        tth = r.time_to_qb_hurry.dropna()
        rec["n_tth"] = int(len(tth))
        if len(tth) >= MIN_TTP:
            rec["tth_med"] = -float(tth.median())
        rows.append(rec)
    P = pd.DataFrame(rows).set_index("nfl_id")
    return P, s


def extract_snap_times(comp: Path) -> pd.Series:
    cache = CACHE / "dl_play_snap_times.parquet"
    if cache.exists():
        log(f"  cache hit {cache.name}")
        df = pd.read_parquet(cache)
        return pd.to_datetime(df["t_snap"])
    parts = []
    t0 = time.time()
    for yr in (2023, 2024, 2025):
        path = comp / f"game_tracking_{yr}.csv"
        log(f"  snap-times pass {path.name}")
        for ch in pd.read_csv(path, usecols=["game_id", "play_id", "time", "event"], chunksize=2_000_000):
            ev = ch[ch.event.isin(["ball_snap", "snap_direct"])]
            if len(ev):
                parts.append(ev)
        log(f"    {time.time()-t0:.1f}s, event-rows so far {sum(len(p) for p in parts):,}")
    ev = pd.concat(parts, ignore_index=True)
    ev["pk"] = play_key(ev.game_id, ev.play_id)
    ev["pref"] = ev.event.eq("ball_snap").astype(int)
    ev = ev.sort_values(["pk", "pref", "time"], ascending=[True, False, True])
    ev = ev.drop_duplicates("pk", keep="first")
    out = ev.set_index("pk")[["time"]].rename(columns={"time": "t_snap"})
    out.to_parquet(cache)
    log(f"  wrote {cache.name}: {len(out):,} plays")
    return pd.to_datetime(out["t_snap"])


def extract_tracking(comp: Path, snaps: pd.DataFrame, t_snap: pd.Series) -> pd.DataFrame:
    """Per-snap top speed / peak accel and first-second burst on pass-rush snaps."""
    cache = CACHE / "dl_play_tracking.parquet"
    if cache.exists():
        log(f"  cache hit {cache.name}")
        return pd.read_parquet(cache)

    def_trips = set(snaps.trip.astype("int64"))
    rush_trips = set(snaps.loc[snaps.is_rush, "trip"].astype("int64"))
    rush_pks = set(snaps.loc[snaps.is_rush, "pk"].astype("int64"))
    t_snap = t_snap.copy()
    # only keep snap times we need
    t_snap = t_snap[t_snap.index.isin(rush_pks)]

    parts = []
    t0 = time.time()
    for yr in (2023, 2024, 2025):
        path = comp / f"game_tracking_{yr}.csv"
        log(f"  tracking pass {path.name}")
        n_keep = 0
        for ch in pd.read_csv(
            path,
            usecols=["game_id", "play_id", "nfl_id", "time", "s", "a"],
            dtype={"s": "float32", "a": "float32", "nfl_id": "int32", "game_id": "int32", "play_id": "int32"},
            chunksize=2_000_000,
        ):
            ch["trip"] = trip_key(ch.game_id, ch.play_id, ch.nfl_id)
            ch = ch[ch.trip.isin(def_trips)]
            if not len(ch):
                continue
            n_keep += len(ch)
            ch["a"] = clip_accel(ch["a"])
            ch["pk"] = play_key(ch.game_id, ch.play_id)
            # all-def / rush aggregates
            agg = ch.groupby("trip", sort=False).agg(
                nfl_id=("nfl_id", "first"),
                pk=("pk", "first"),
                top_s=("s", "max"),
                peak_a=("a", "max"),
            )
            # first second after snap, pass-rush only
            rush = ch[ch.trip.isin(rush_trips) & ch.pk.isin(t_snap.index)].copy()
            first_rows = None
            if len(rush):
                rush["t"] = pd.to_datetime(rush["time"])
                rush = rush.join(t_snap.rename("t_snap"), on="pk")
                dt = (rush["t"] - rush["t_snap"]).dt.total_seconds()
                rush = rush[(dt >= -0.05) & (dt <= 1.0)]
                if len(rush):
                    first_rows = rush.groupby("trip", sort=False).agg(
                        first_s=("s", "max"),
                        first_a=("a", "max"),
                    )
            if first_rows is not None:
                agg = agg.join(first_rows, how="left")
            else:
                agg["first_s"] = np.nan
                agg["first_a"] = np.nan
            parts.append(agg.reset_index())
        log(f"    {time.time()-t0:.1f}s, kept frames this year ~{n_keep:,}, parts {len(parts)}")
    raw = pd.concat(parts, ignore_index=True)
    # a play may split across chunks: take max of maxima
    play = raw.groupby("trip", as_index=False).agg(
        nfl_id=("nfl_id", "first"),
        pk=("pk", "first"),
        top_s=("top_s", "max"),
        peak_a=("peak_a", "max"),
        first_s=("first_s", "max"),
        first_a=("first_a", "max"),
    )
    play["is_rush"] = play.trip.isin(rush_trips)
    play.to_parquet(cache, index=False)
    log(f"  wrote {cache.name}: {len(play):,} player-snaps")
    return play


def player_tracking_metrics(play: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for nid, g in play.groupby("nfl_id"):
        rec = dict(nfl_id=int(nid), n_track_def=int(len(g)))
        if len(g) >= MIN_DEF and g.top_s.notna().sum() >= MIN_DEF:
            rec["dl_pursuit_speed"] = float(g.top_s.quantile(0.9) * MPH)
        r = g[g.is_rush]
        rec["n_track_rush"] = int(len(r))
        if len(r) >= MIN_RUSH:
            if r.top_s.notna().sum() >= MIN_RUSH:
                rec["dl_rush_top_speed"] = float(r.top_s.quantile(0.9) * MPH)
            if r.peak_a.notna().sum() >= MIN_RUSH:
                rec["dl_rush_peak_accel"] = float(r.peak_a.quantile(0.9))
            if r.first_s.notna().sum() >= MIN_RUSH:
                rec["dl_first_sec_speed"] = float(r.first_s.quantile(0.9) * MPH)
            if r.first_a.notna().sum() >= MIN_RUSH:
                rec["dl_first_sec_accel"] = float(r.first_a.quantile(0.9))
        rows.append(rec)
    return pd.DataFrame(rows).set_index("nfl_id")


def build_table(dl, cr, feat, P, speed_m) -> pd.DataFrame:
    T = (
        dl.set_index("nfl_id")
        .join(cr.set_index("nfl_id"), how="left")
        .join(feat, how="left")
        .join(P, how="left")
        .join(speed_m, how="left")
    )
    # analysis sample: at least 20 pass-rush snaps (v2 threshold)
    T = T[T.rush_snaps.fillna(0) >= MIN_RUSH].copy()
    return T


# ------------------------------------------------------------------ stats
def run_family(T: pd.DataFrame, tests, outcomes, ctrl, min_n=MIN_CELL, P=P_PERM) -> pd.DataFrame:
    rows = []
    cells = [(t, o) for t in tests if t in T.columns for o in outcomes if o in T.columns]
    log(f"  family {len(cells)} possible cells, ctrl={ctrl}")
    for i, (t, o) in enumerate(cells, 1):
        d = T[[t, o, *ctrl]].dropna()
        if len(d) < min_n:
            continue
        try:
            r, n, *_ = rank_partial(d, t, o, ctrl)
        except Exception:
            continue
        if not np.isfinite(r):
            continue
        k = int(_design(d, ctrl).shape[1] - 1)
        p = perm_p(d, t, o, ctrl, P=P)
        lo, hi = boot_ci(d, t, o, ctrl, B=B_BOOT)
        rows.append(dict(
            test=t, outcome=o, n=int(n), rho=float(r), p=float(p),
            ci_lo=float(lo), ci_hi=float(hi), k=k,
            mde=float(mde(n, k=k)),
            ctrl="+".join(ctrl),
        ))
        if i % 20 == 0 or i == len(cells):
            log(f"    {i}/{len(cells)} evaluated, {len(rows)} with n>={min_n}")
    F = pd.DataFrame(rows)
    if F.empty:
        return F
    F["q"] = bh(F.p.to_numpy())
    F["q_within"] = F.groupby("outcome").p.transform(lambda s: bh(s.to_numpy()))
    return F


def class_breakdown(T, x, y, ctrl, min_n=8):
    out = {}
    sub_ctrl = tuple(c for c in ctrl if c != "draft_year")
    for yr, g in T.groupby("draft_year"):
        d = g[[x, y, *sub_ctrl]].dropna() if sub_ctrl else g[[x, y]].dropna()
        if len(d) < min_n:
            out[int(yr)] = dict(n=int(len(d)), rho=None, note="n too small")
            continue
        use = tuple(c for c in sub_ctrl if d[c].nunique() > 1)
        try:
            if use:
                r, n, *_ = rank_partial(d, x, y, use)
            else:
                r = float(pd.Series(d[x]).rank().corr(pd.Series(d[y]).rank()))
                n = len(d)
        except Exception:
            out[int(yr)] = dict(n=int(len(d)), rho=None, note="failed")
            continue
        out[int(yr)] = dict(n=int(n), rho=float(r), sign="+" if r >= 0 else "-")
    return out


def role_breakdown(T, x, y, ctrl, min_n=12):
    out = {}
    sub_ctrl = tuple(c for c in ctrl if c != "role")
    for role, g in T.groupby("role"):
        d = g[[x, y, *sub_ctrl]].dropna()
        if len(d) < min_n:
            out[str(role)] = dict(n=int(len(d)), rho=None, note="n too small")
            continue
        try:
            r, n, *_ = rank_partial(d, x, y, sub_ctrl)
        except Exception:
            out[str(role)] = dict(n=int(len(d)), rho=None, note="failed")
            continue
        out[str(role)] = dict(n=int(n), rho=float(r), sign="+" if r >= 0 else "-")
    return out


def role_interaction(T, x, y, ctrl_no_role=("draft_year", "combine_weight", "combine_height")):
    d = T[[x, y, *ctrl_no_role, "role"]].dropna().copy()
    if d.role.nunique() < 2 or len(d) < 30:
        return dict(note="not enough role contrast", n=int(len(d)))
    try:
        _, n, rx, ry, dd = rank_partial(d, x, y, ctrl_no_role)
        edge = (dd["role"].astype(str) == "Edge").astype(float).to_numpy()
        # ry ~ rx + edge + rx*edge  (residuals already rank-residualized)
        X = np.column_stack([np.ones(n), rx, edge, rx * edge])
        b, *_ = np.linalg.lstsq(X, ry, rcond=None)
        resid = ry - X @ b
        dof = max(n - X.shape[1], 1)
        s2 = float(resid @ resid) / dof
        try:
            cov = s2 * np.linalg.inv(X.T @ X)
            se = float(np.sqrt(cov[3, 3]))
        except np.linalg.LinAlgError:
            return dict(n=int(n), interaction_b=float(b[3]), note="SE failed")
        from scipy import stats as st
        z = b[3] / se if se > 0 else np.nan
        p = float(2 * st.t.sf(abs(z), dof)) if np.isfinite(z) else np.nan
        return dict(
            n=int(n), n_edge=int(edge.sum()), n_interior=int((1 - edge).sum()),
            interaction_b=float(b[3]), se=float(se), p=p,
        )
    except Exception as e:
        return dict(note=f"interaction failed: {type(e).__name__}", n=int(len(d)))


def heldout(T, test, y, extra=("role",)):
    d = T[T[y].notna() & T[test].notna() & T.combine_weight.notna() & T.combine_height.notna() & T.draft_year.notna()].copy()
    if d.draft_year.nunique() < 3 or len(d) < 30:
        return dict(note="not enough classes or n for held-out check", n=int(len(d)))
    try:
        g, n, folds = loco_gain(d, [test], y, extra=extra, min_cov=0.5, detail=True)
        clean_folds = []
        for f in folds:
            clean_folds.append({
                k: (float(v) if isinstance(v, (float, np.floating))
                    else int(v) if isinstance(v, (int, np.integer)) else v)
                for k, v in f.items()
            })
        return dict(gain=float(g), n=int(n), folds=clean_folds,
                    all_folds_positive=all(f["fold_gain"] > 0 for f in clean_folds),
                    all_folds_rho_positive=all(f["test_rho"] > 0 for f in clean_folds))
    except Exception as e:
        return dict(note=f"held-out failed: {type(e).__name__}: {e}", n=int(len(d)))


def weight_on_top_of_speed(T, speed_test, y, extra=("role",)):
    """Does weight still matter after holding Combine speed (and height, year, role) fixed?"""
    ctrl = ("draft_year", speed_test, "combine_height", *extra)
    cols = ["combine_weight", y, *ctrl]
    if any(c not in T.columns for c in cols):
        return dict(note="missing columns")
    d = T[cols].dropna()
    if len(d) < MIN_CELL:
        return dict(n=int(len(d)), note="n too small")
    try:
        r, n, *_ = rank_partial(d, "combine_weight", y, ctrl)
        p = perm_p(d, "combine_weight", y, ctrl, P=P_PERM)
        lo, hi = boot_ci(d, "combine_weight", y, ctrl, B=B_BOOT)
        k = int(_design(d, ctrl).shape[1] - 1)
        return dict(n=int(n), rho=float(r), p=float(p), ci_lo=float(lo), ci_hi=float(hi),
                    mde=float(mde(n, k=k)), ctrl="+".join(ctrl))
    except Exception as e:
        return dict(note=f"failed: {type(e).__name__}", n=int(len(d)))


def snap_level_check(T, play, snaps_pp, test, outcome_kind, extra_ctx=True):
    """Clustered-SE OLS at the snap level. outcome_kind in {get_off, first_sec_speed, first_sec_accel, rush_top, rush_accel}."""
    d = play.merge(
        T[[test, "draft_year", "combine_weight", "combine_height", "role"]].reset_index(),
        on="nfl_id", how="inner",
    )
    if outcome_kind == "get_off":
        ctx = snaps_pp[snaps_pp.is_rush][["trip", "player_get_off", "down", "yards_to_go"]].copy()
        d = d.merge(ctx, on="trip", how="inner")
        d = d[d.player_get_off.notna()].copy()
        d["y"] = -d.player_get_off.astype(float)
    elif outcome_kind == "first_sec_speed":
        d = d[d.is_rush & d.first_s.notna()].copy()
        d["y"] = d.first_s.astype(float)
        d = d.merge(snaps_pp[snaps_pp.is_rush][["trip", "down", "yards_to_go"]], on="trip", how="left")
    elif outcome_kind == "first_sec_accel":
        d = d[d.is_rush & d.first_a.notna()].copy()
        d["y"] = d.first_a.astype(float)
        d = d.merge(snaps_pp[snaps_pp.is_rush][["trip", "down", "yards_to_go"]], on="trip", how="left")
    elif outcome_kind == "rush_top":
        d = d[d.is_rush & d.top_s.notna()].copy()
        d["y"] = d.top_s.astype(float)
        d = d.merge(snaps_pp[snaps_pp.is_rush][["trip", "down", "yards_to_go"]], on="trip", how="left")
    elif outcome_kind == "rush_accel":
        d = d[d.is_rush & d.peak_a.notna()].copy()
        d["y"] = d.peak_a.astype(float)
        d = d.merge(snaps_pp[snaps_pp.is_rush][["trip", "down", "yards_to_go"]], on="trip", how="left")
    elif outcome_kind == "ttp":
        ctx = snaps_pp[snaps_pp.is_rush][["trip", "time_to_pressure", "down", "yards_to_go"]].copy()
        d = d.merge(ctx, on="trip", how="inner")
        d = d[d.time_to_pressure.notna()].copy()
        d["y"] = -d.time_to_pressure.astype(float)
    else:
        return dict(note=f"unknown outcome_kind {outcome_kind}")

    d = d.dropna(subset=["y", test, "draft_year", "combine_weight", "combine_height", "role"]).copy()
    d["x"] = d[test].astype(float)
    # z-score x and y for a unit-free coefficient
    d["yz"] = (d["y"] - d["y"].mean()) / d["y"].std(ddof=0)
    d["xz"] = (d["x"] - d["x"].mean()) / d["x"].std(ddof=0)
    if extra_ctx and "down" in d.columns:
        d["down"] = d["down"].fillna(0).astype(int)
        d["yards_to_go"] = d["yards_to_go"].astype(float)
        formula = "yz ~ xz + C(draft_year) + combine_weight + combine_height + C(role) + C(down) + yards_to_go"
    else:
        formula = "yz ~ xz + C(draft_year) + combine_weight + combine_height + C(role)"
    if d.nfl_id.nunique() < 20 or len(d) < 200:
        return dict(note="too few snaps or players", n_snaps=int(len(d)), n_players=int(d.nfl_id.nunique()))
    out = dict(n_snaps=int(len(d)), n_players=int(d.nfl_id.nunique()), outcome_kind=outcome_kind, test=test)
    try:
        res = smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": d["nfl_id"]})
        out.update(
            clustered_coef=float(res.params["xz"]),
            clustered_se=float(res.bse["xz"]),
            clustered_p=float(res.pvalues["xz"]),
        )
    except Exception as e:
        out["clustered_note"] = f"{type(e).__name__}: {e}"
    try:
        md = smf.mixedlm(formula, data=d, groups=d["nfl_id"])
        mres = md.fit(method="lbfgs", reml=True, maxiter=200)
        # params label
        out["mixedlm_coef"] = float(mres.params.get("xz", np.nan))
        pv = mres.pvalues.get("xz", np.nan) if hasattr(mres, "pvalues") else np.nan
        out["mixedlm_p"] = float(pv) if pv is not None and np.isfinite(pv) else None
        out["mixedlm_converged"] = bool(getattr(mres, "converged", False))
    except Exception as e:
        out["mixedlm_note"] = f"{type(e).__name__}: {e}"
    return out


def outcome_kind_for(outcome: str) -> str | None:
    return {
        "get_off_med": "get_off",
        "get_off_p10": "get_off",
        "ttp_med": "ttp",
        "tth_med": "ttp",
        "dl_rush_top_speed": "rush_top",
        "dl_rush_peak_accel": "rush_accel",
        "dl_first_sec_speed": "first_sec_speed",
        "dl_first_sec_accel": "first_sec_accel",
        "dl_pursuit_speed": "rush_top",  # closest snap-level analog is per-snap top speed (use all-def below if needed)
    }.get(outcome)


# ------------------------------------------------------------------ reporting
def fmt_rho(r):
    if r is None or (isinstance(r, float) and not np.isfinite(r)):
        return "n/a"
    return f"{r:+.3f}"


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    if p < 0.001:
        return f"{p:.4f}" if p >= 0.0001 else "<0.0001"
    return f"{p:.3f}"


def cell_dict(row) -> dict:
    return dict(
        test=row.test, test_label=TEST_LABELS.get(row.test, row.test),
        outcome=row.outcome, outcome_label=OUT_LABELS.get(row.outcome, row.outcome),
        n=int(row.n), rho=float(row.rho), p=float(row.p),
        q_family=float(row.q), q_within=float(row.q_within),
        ci_lo=float(row.ci_lo), ci_hi=float(row.ci_hi),
        mde=float(row.mde), k=int(row.k), ctrl=row.ctrl,
        survives_family=bool(row.q < 0.05),
        lead=bool((row.p < LEAD_P) or (row.q_within < LEAD_Q_WITHIN) or (row.q < LEAD_Q_FAMILY)),
    )


def inventory(T, feat, cr, dl, P, play, snaps) -> dict:
    listed = int(len(dl))
    sample = int(len(T))
    inv = dict(
        listed_dl=listed,
        listed_edge=int((dl.role == "Edge").sum()),
        listed_interior=int((dl.role == "Interior").sum()),
        analysis_n=sample,
        analysis_edge=int((T.role == "Edge").sum()),
        analysis_interior=int((T.role == "Interior").sum()),
        analysis_by_year={int(y): int(n) for y, n in T.draft_year.value_counts().sort_index().items()},
        min_rush_snaps=MIN_RUSH,
        min_get_off=MIN_GETOFF,
        min_ttp_events=MIN_TTP,
        min_cell=MIN_CELL,
        population="nfl_position in [DE, OLB, DT, NT]; role=Edge if DE/OLB else Interior; lined up EDGE or INTERIOR_LINE; regular-season non-nullified plays. Matches v2 dl_table.",
    )
    # combine coverage in the analysis sample
    tests = [t for t in PRIMARY_TESTS if t in T.columns] + [c for c in ("combine_weight", "combine_height") if c in T.columns]
    inv["combine_n"] = {TEST_LABELS.get(t, t): int(T[t].notna().sum()) for t in tests}
    inv["combine_n_listed"] = {}
    # listed coverage for official drills from cr
    cr_dl = cr[cr.nfl_id.isin(dl.nfl_id)] if "nfl_id" in cr.columns else cr
    for col, lab in [
        ("forty", "official 40-yard dash"),
        ("ten_yd_split", "official 10-yard split"),
        ("vertical", "vertical jump"),
        ("broad_jump", "broad jump"),
        ("three_cone", "3-cone drill"),
        ("short_shuttle", "short shuttle"),
        ("bench_reps", "bench press"),
        ("ngs_athleticism_score", "NFL athleticism score"),
        ("combine_weight", "Combine weight"),
        ("combine_height", "Combine height"),
    ]:
        if col in cr_dl.columns:
            # official times were negated; notna is unchanged
            inv["combine_n_listed"][lab] = int(cr_dl[col].notna().sum())
    if not feat.empty:
        for t in feat.columns:
            inv["combine_n_listed"][TEST_LABELS.get(t, t)] = int(feat[t].notna().sum())
    # outcomes
    inv["outcome_n"] = {OUT_LABELS.get(o, o): int(T[o].notna().sum()) for o in OUTCOMES if o in T.columns}
    inv["snap_counts"] = dict(
        def_snaps=int(snaps.shape[0]),
        rush_snaps=int(snaps.is_rush.sum()),
        get_off_snaps=int(snaps.loc[snaps.is_rush, "player_get_off"].notna().sum()),
        ttp_snaps=int(snaps.loc[snaps.is_rush, "time_to_pressure"].notna().sum()),
        tth_snaps=int(snaps.loc[snaps.is_rush, "time_to_qb_hurry"].notna().sum()),
        tracked_player_snaps=int(len(play)),
        tracked_rush_snaps=int(play.is_rush.sum()) if "is_rush" in play.columns else None,
        tracked_first_sec_snaps=int(play.first_s.notna().sum()) if "first_s" in play.columns else None,
    )
    inv["players_with_get_off"] = int((P.n_get_off.fillna(0) >= MIN_GETOFF).sum()) if "n_get_off" in P.columns else None
    inv["players_with_ttp"] = int((P.n_ttp.fillna(0) >= MIN_TTP).sum()) if "n_ttp" in P.columns else None
    inv["players_with_tth"] = int((P.n_tth.fillna(0) >= MIN_TTP).sum()) if "n_tth" in P.columns else None
    return inv


def is_lead(row) -> bool:
    return bool((row.p < LEAD_P) or (row.q_within < LEAD_Q_WITHIN) or (row.q < LEAD_Q_FAMILY))


def write_report(path: Path, inv: dict, primary: pd.DataFrame, nosize: pd.DataFrame,
                 size_f: pd.DataFrame, follow: list, notes: dict) -> None:
    L = []
    def w(s=""):
        L.append(s)

    w("# DL Combine-tracking to game-tracking results")
    w()
    w("Exploratory analysis on `main` under `dl_explore/`, 12/01/2026. The live v2 writeup and public Kaggle notebook were not changed. Draft slot, pick, and round were never used as variables. Aggregate results only: no player names or IDs.")
    w()
    w("## Sample")
    w()
    w(inv["population"])
    w()
    w(f"- Listed defensive linemen in the competition files: **{inv['listed_dl']}** ({inv['listed_edge']} Edge, {inv['listed_interior']} Interior).")
    w(f"- Analysis sample (at least {inv['min_rush_snaps']} regular-season pass-rush snaps): **{inv['analysis_n']}** ({inv['analysis_edge']} Edge, {inv['analysis_interior']} Interior). By draft class: {inv['analysis_by_year']}.")
    sc = inv["snap_counts"]
    w(f"- Snap counts used: {sc['def_snaps']:,} defensive lineup snaps, {sc['rush_snaps']:,} pass-rush snaps, {sc['get_off_snaps']:,} with official get-off, {sc['ttp_snaps']:,} with time-to-pressure, {sc['tth_snaps']:,} with time-to-hurry.")
    w(f"- Tracking coverage: {sc['tracked_player_snaps']:,} player-snaps extracted, {sc['tracked_rush_snaps']:,} pass-rush, {sc['tracked_first_sec_snaps']:,} with a first-second window after `ball_snap`.")
    w()
    w("### Combine-feature coverage (analysis sample / listed DL)")
    w()
    w("| Feature | n in analysis sample | n listed |")
    w("|---|---:|---:|")
    listed_n = inv.get("combine_n_listed", {})
    for lab, n in inv["combine_n"].items():
        w(f"| {lab} | {n} | {listed_n.get(lab, '—')} |")
    w()
    w("### In-game outcome coverage (analysis sample)")
    w()
    w("| Outcome | n players |")
    w("|---|---:|")
    for lab, n in inv["outcome_n"].items():
        w(f"| {lab} | {n} |")
    w()
    w(f"A player's get-off median / 10th percentile is used only with at least {inv['min_get_off']} get-off readings. Time-to-pressure and time-to-hurry medians require at least {inv['min_ttp_events']} events (these are much rarer).")
    w()
    w("## Methods (short)")
    w()
    w("- Primary test: size-adjusted rank partial correlation, holding draft year, Combine weight, Combine height, and role (Edge vs Interior) fixed.")
    w("- Uncertainty: 10,000-shuffle Freedman–Lane permutation *p*, 2,000-draw bootstrap 95% CI, Benjamini–Hochberg *q* both family-wide (every primary cell) and within each outcome. Minimum detectable effect (MDE) is the smallest |ρ| seen 80% of the time.")
    w("- Also run: class+role only (no size control); weight and height as predictors holding year and role fixed; Edge vs Interior splits and a role-interaction check on leads; draft-class consistency; leave-one-class-out R² gain over a size-only baseline; snap-level clustered-SE OLS (and mixed-effects when it converges), controlling for year, size, role, down, and distance.")
    w(f"- A cell is tested only with n ≥ {inv['min_cell']}. Official and derived times are sign-flipped so a positive ρ always means a better Combine athlete had a better game-day outcome. Get-off and time-to-pressure / hurry are also flipped (lower raw time = better).")
    w("- **Survives** means family-wide *q* < 0.05 **and** a held-out draft-class R² gain that holds up. A **lead** is *p* < 0.01, or within-outcome *q* < 0.05, or family-wide *q* < 0.10 — it is not treated as confirmed. Nulls are labeled **NOT DETECTED (low power)** and reported with their MDE.")
    w()

    # Survivors
    surv = primary[(primary.q < 0.05)].sort_values("q") if len(primary) else primary
    w("## What survives family-wide BH-FDR (q < 0.05)")
    w()
    if surv.empty:
        w("**Nothing survived family-wide BH-FDR at q < 0.05.** There is no confirmed, judge-proof DL Combine-to-game-tracking finding to swap into the public writeup yet.")
    else:
        w(f"{len(surv)} cell(s) have family-wide q < 0.05. Held-out checks are in the lead follow-up section; only those that also gain R² on held-out draft classes should be treated as confirmed.")
        w()
        w("| Combine test | In-game outcome | n | ρ | 95% CI | p | q (family) | q (within) | MDE |")
        w("|---|---|---:|---:|---|---:|---:|---:|---:|")
        for _, r in surv.iterrows():
            w(f"| {TEST_LABELS.get(r.test, r.test)} | {OUT_LABELS.get(r.outcome, r.outcome)} | {int(r.n)} | {r.rho:+.3f} | {r.ci_lo:+.3f} to {r.ci_hi:+.3f} | {fmt_p(r.p)} | {r.q:.3f} | {r.q_within:.3f} | {r.mde:.2f} |")
    w()

    leads = primary[primary.apply(is_lead, axis=1)].sort_values(["q", "p"]) if len(primary) else primary
    w("## Top leads")
    w()
    if leads.empty:
        w("No cell met the lead bar (p < 0.01, or q_within < 0.05, or q_family < 0.10).")
    else:
        w(f"{len(leads)} cell(s) met the lead bar. Details, including class-by-class signs, Edge vs Interior, held-out R² gain, and snap-level checks, follow.")
        w()
        w("| Combine test | In-game outcome | n | ρ | 95% CI | p | q (family) | q (within) | MDE |")
        w("|---|---|---:|---:|---|---:|---:|---:|---:|")
        for _, r in leads.iterrows():
            w(f"| {TEST_LABELS.get(r.test, r.test)} | {OUT_LABELS.get(r.outcome, r.outcome)} | {int(r.n)} | {r.rho:+.3f} | {r.ci_lo:+.3f} to {r.ci_hi:+.3f} | {fmt_p(r.p)} | {r.q:.3f} | {r.q_within:.3f} | {r.mde:.2f} |")
    w()

    if follow:
        w("### Follow-up on leads")
        w()
        for item in follow:
            lab_t = TEST_LABELS.get(item["test"], item["test"])
            lab_o = OUT_LABELS.get(item["outcome"], item["outcome"])
            c = item["cell"]
            w(f"#### {lab_t} → {lab_o}")
            w()
            w(f"- Size-adjusted ρ = {c['rho']:+.3f} (95% CI {c['ci_lo']:+.3f} to {c['ci_hi']:+.3f}), n = {c['n']}, p = {fmt_p(c['p'])}, q_family = {c['q_family']:.3f}, q_within = {c['q_within']:.3f}, MDE = {c['mde']:.2f}.")
            cl = item.get("class") or {}
            bits = []
            for yr in sorted(cl):
                v = cl[yr]
                if v.get("rho") is None:
                    bits.append(f"{yr}: n={v.get('n')} (too small)")
                else:
                    bits.append(f"{yr}: {v['rho']:+.3f} (n={v['n']})")
            if bits:
                w("- Draft-class consistency: " + "; ".join(bits) + ".")
            rb = item.get("role") or {}
            rbits = []
            for role in ("Edge", "Interior"):
                if role in rb:
                    v = rb[role]
                    if v.get("rho") is None:
                        rbits.append(f"{role}: n={v.get('n')} (too small)")
                    else:
                        rbits.append(f"{role}: {v['rho']:+.3f} (n={v['n']})")
            if rbits:
                w("- Edge vs Interior: " + "; ".join(rbits) + ".")
            inter = item.get("interaction") or {}
            if inter and "p" in inter:
                w(f"- Role-interaction (does the size-adjusted slope differ by Edge vs Interior?): b = {inter['interaction_b']:+.3f}, p = {fmt_p(inter.get('p'))}, n = {inter.get('n')} ({inter.get('n_edge')} Edge, {inter.get('n_interior')} Interior).")
            ho = item.get("heldout") or {}
            if ho.get("gain") is not None:
                folds = ho.get("folds") or []
                fl = "; ".join(
                    f"hold {f['held_out']}: gain {f['fold_gain']:+.3f}, test ρ {f['test_rho']:+.3f} (n_test={f['n_test']})"
                    for f in folds
                )
                w(f"- Held-out draft-class R² gain over a size+role baseline: **{ho['gain']:+.3f}** on {ho['n']} held-out players. Folds: {fl}. All folds positive gain: {ho.get('all_folds_positive')}; all folds positive ρ: {ho.get('all_folds_rho_positive')}.")
            elif ho:
                w(f"- Held-out check: {ho}.")
            sl = item.get("snap") or {}
            if sl and "clustered_coef" in sl:
                w(f"- Snap-level clustered-SE OLS (player-clustered, controlling for year, weight, height, role, down, and distance): standardized coef = {sl['clustered_coef']:+.3f} (SE {sl.get('clustered_se', float('nan')):.3f}), p = {fmt_p(sl.get('clustered_p'))}, {sl['n_snaps']:,} snaps, {sl['n_players']} players.")
                if sl.get("mixedlm_coef") is not None:
                    w(f"- Snap-level mixed-effects (random intercept per player): coef = {sl['mixedlm_coef']:+.3f}, p = {fmt_p(sl.get('mixedlm_p'))}, converged = {sl.get('mixedlm_converged')}.")
            elif sl:
                w(f"- Snap-level check: {sl}.")
            wt = item.get("weight_given_speed")
            if wt and "rho" in wt:
                w(f"- Weight on top of this Combine test (holding the test, height, year, and role fixed): ρ = {wt['rho']:+.3f} (95% CI {wt['ci_lo']:+.3f} to {wt['ci_hi']:+.3f}), n = {wt['n']}, p = {fmt_p(wt['p'])}, MDE = {wt['mde']:.2f}.")
            w()

    # Size / weight
    w("## Size and weight (year and role fixed, no other size control)")
    w()
    if size_f is not None and len(size_f):
        top_s = size_f.sort_values("p").head(20)
        w("Top 20 weight/height cells by permutation p:")
        w()
        w("| Predictor | In-game outcome | n | ρ | 95% CI | p | q (family) | q (within) | MDE |")
        w("|---|---|---:|---:|---|---:|---:|---:|---:|")
        for _, r in top_s.iterrows():
            w(f"| {TEST_LABELS.get(r.test, r.test)} | {OUT_LABELS.get(r.outcome, r.outcome)} | {int(r.n)} | {r.rho:+.3f} | {r.ci_lo:+.3f} to {r.ci_hi:+.3f} | {fmt_p(r.p)} | {r.q:.3f} | {r.q_within:.3f} | {r.mde:.2f} |")
        w()
        sig = size_f[size_f.q < 0.05]
        if sig.empty:
            w("No weight or height cell survived family-wide q < 0.05 in this size-as-predictor family.")
        else:
            w(f"{len(sig)} weight/height cell(s) survived family-wide q < 0.05.")
    else:
        w("Size-as-predictor family was empty.")
    w()

    # No-size
    w("## Class + role only (no size control)")
    w()
    if nosize is not None and len(nosize):
        # highlight cells that look strong without size but shrink with size
        w("This family asks whether a raw Combine–game link is mostly body size and role. Compare these ρ values with the primary (size-adjusted) table.")
        w()
        top_n = nosize.sort_values("p").head(15)
        w("Top 15 no-size cells by permutation p:")
        w()
        w("| Combine test | In-game outcome | n | ρ | 95% CI | p | q (family) | MDE |")
        w("|---|---|---:|---:|---|---:|---:|---:|")
        for _, r in top_n.iterrows():
            w(f"| {TEST_LABELS.get(r.test, r.test)} | {OUT_LABELS.get(r.outcome, r.outcome)} | {int(r.n)} | {r.rho:+.3f} | {r.ci_lo:+.3f} to {r.ci_hi:+.3f} | {fmt_p(r.p)} | {r.q:.3f} | {r.mde:.2f} |")
    w()

    # Nulls / MDEs — strongest near-misses and typical MDEs by outcome
    w("## Nulls: NOT DETECTED (low power), with MDEs")
    w()
    if len(primary):
        w(f"Primary family: {len(primary)} cells with n ≥ {inv['min_cell']}. Typical MDEs by outcome (median MDE among tested cells):")
        w()
        w("| Outcome | cells | median n | median MDE | strongest |ρ| | that test | p | q_family |")
        w("|---|---:|---:|---:|---:|---|---:|---:|")
        for o, g in primary.groupby("outcome"):
            i = g["rho"].abs().idxmax()
            r = g.loc[i]
            w(f"| {OUT_LABELS.get(o, o)} | {len(g)} | {g.n.median():.0f} | {g.mde.median():.2f} | {abs(r.rho):.3f} | {TEST_LABELS.get(r.test, r.test)} | {fmt_p(r.p)} | {r.q:.3f} |")
        w()
        w("Any cell that is not a family-wide survivor should be read as **NOT DETECTED (low power)** at this sample size, even if it is listed as a lead. A typical MDE near 0.40 means only fairly strong effects can be reliably spotted.")
    w()
    w("## Notes")
    w()
    w("- `dropback_duration` is not populated on these defensive snaps, so snap-level models use down and distance for context instead.")
    w("- Time-to-pressure and time-to-hurry are only observed when a pressure or hurry actually happens, so those medians are a selected subset of snaps and have smaller player counts.")
    w("- These numbers were computed in `dl_explore/` on `main`. They are **not** yet in the public Kaggle notebook (version 4) or in `v2/`.")
    if notes:
        for k, v in notes.items():
            w(f"- {k}: {v}")
    w()
    path.write_text("\n".join(L) + "\n")
    log(f"wrote {path}")


def jsafe(obj):
    if isinstance(obj, dict):
        return {str(k): jsafe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsafe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return x if np.isfinite(x) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if obj is None:
        return None
    return obj



def verify_block(inv, primary, size_f, follow) -> dict:
    """Numbers the writeup and the Kaggle log must match."""
    def find_cell(F, test, outcome):
        hit = F[(F.test == test) & (F.outcome == outcome)]
        if hit.empty:
            return None
        return cell_dict(hit.iloc[0])

    ten = find_cell(primary, "ten_yd_split", "dl_first_sec_speed")
    forty = find_cell(primary, "forty", "dl_first_sec_speed")
    body = find_cell(primary, "dl_body_control_peak_accel", "dl_first_sec_speed")
    w_first = find_cell(size_f, "combine_weight", "dl_first_sec_speed") if len(size_f) else None

    def follow_of(test, outcome):
        for item in follow:
            if item["test"] == test and item["outcome"] == outcome:
                return item
        return {}

    f_ten = follow_of("ten_yd_split", "dl_first_sec_speed")
    out = dict(
        analysis_n=inv["analysis_n"],
        analysis_edge=inv["analysis_edge"],
        analysis_interior=inv["analysis_interior"],
        n_primary_cells=int(len(primary)),
        n_family_survivors=int((primary.q < 0.05).sum()) if len(primary) else 0,
        ten_yd_first_sec=ten,
        forty_first_sec=forty,
        body_control_accel_first_sec=body,
        weight_vs_first_sec=w_first,
        ten_yd_role=(f_ten.get("role") or {}),
        ten_yd_class=(f_ten.get("class") or {}),
        ten_yd_heldout=(f_ten.get("heldout") or {}),
        ten_yd_snap=(f_ten.get("snap") or {}),
        ten_yd_weight_given_speed=(f_ten.get("weight_given_speed") or {}),
    )
    return out


def print_verify(v: dict) -> None:
    print("=" * 60)
    print("DL TRACKING VERIFY")
    print(f"analysis_n={v['analysis_n']} (Edge {v['analysis_edge']}, Interior {v['analysis_interior']})")
    print(f"primary_cells={v['n_primary_cells']} family_survivors_q05={v['n_family_survivors']}")
    t = v.get("ten_yd_first_sec") or {}
    print(
        f"ten_yd_split -> first_sec_speed: rho={t.get('rho')} n={t.get('n')} p={t.get('p')} "
        f"q_family={t.get('q_family')} ci=({t.get('ci_lo')}, {t.get('ci_hi')})"
    )
    role = v.get("ten_yd_role") or {}
    for k in ("Edge", "Interior"):
        r = role.get(k) or role.get(k.lower()) or {}
        print(f"  role {k}: rho={r.get('rho')} n={r.get('n')}")
    ho = v.get("ten_yd_heldout") or {}
    print(f"  heldout_gain={ho.get('gain')} n={ho.get('n')} all_folds_positive={ho.get('all_folds_positive')}")
    sl = v.get("ten_yd_snap") or {}
    print(f"  snap_clustered_p={sl.get('clustered_p')} coef={sl.get('clustered_coef')} n_snaps={sl.get('n_snaps')}")
    wt = v.get("ten_yd_weight_given_speed") or {}
    print(f"  weight_given_split: rho={wt.get('rho')} p={wt.get('p')} n={wt.get('n')}")
    w = v.get("weight_vs_first_sec") or {}
    print(f"weight vs first_sec (year+role): rho={w.get('rho')} p={w.get('p')} q={w.get('q_family')} n={w.get('n')}")
    b = v.get("body_control_accel_first_sec") or {}
    print(f"body_control_peak_accel -> first_sec_speed: rho={b.get('rho')} p={b.get('p')} q={b.get('q_family')} n={b.get('n')}")
    print("=" * 60)


def main() -> int:
    t_start = time.time()
    comp = globals().get("COMP")
    if comp is None or not Path(str(comp)).exists():
        comp = find_comp(("data", "/workspace/bdb2027/data", "../data", "../../data"))
    log(f"competition data: {comp}")

    log("Loading core tables...")
    pl, cr, pp, dl, games = load_core(comp)
    log(f"  listed DL {len(dl)} ({(dl.role=='Edge').sum()} Edge, {(dl.role=='Interior').sum()} Interior)")

    log("Building Combine features...")
    feat = combine_features(comp, set(dl.nfl_id))
    for c in feat.columns:
        log(f"    {c}: n={feat[c].notna().sum()}")

    log("Building get-off / pressure player outcomes...")
    P, snaps = play_outcomes(pp, dl)
    log(f"  rush_snaps>={MIN_RUSH}: {int((P.rush_snaps>=MIN_RUSH).sum())}")

    log("Extracting ball-snap times and 10 Hz DL tracking (chunked)...")
    t_snap = extract_snap_times(comp)
    play = extract_tracking(comp, snaps, t_snap)
    speed_m = player_tracking_metrics(play)

    T = build_table(dl, cr, feat, P, speed_m)
    log(f"Analysis table: {len(T)} DL ({(T.role=='Edge').sum()} Edge, {(T.role=='Interior').sum()} Interior)")
    for o in OUTCOMES:
        if o in T.columns:
            log(f"  outcome {o}: n={T[o].notna().sum()}")

    inv = inventory(T, feat, cr, dl, P, play, snaps)

    log("Primary family (year + weight + height + role)...")
    primary = run_family(T, PRIMARY_TESTS, OUTCOMES, CTRL)
    log(f"  {len(primary)} cells; family q<0.05: {int((primary.q<0.05).sum()) if len(primary) else 0}")

    # No-size family is omitted here to keep the Kaggle run inside a comfortable
    # window; it is not cited in the v3 writeup. Size-as-predictor is required.
    log("Size-as-predictor family (weight/height, year + role fixed)...")
    size_f = run_family(T, ["combine_weight", "combine_height"], OUTCOMES, CTRL_SIZE)
    nosize = pd.DataFrame()

    follow = []
    lead_rows = primary[primary.apply(is_lead, axis=1)].sort_values(["q", "p"]) if len(primary) else primary
    if lead_rows.empty and len(primary):
        lead_rows = primary.sort_values("p").head(5)
    log(f"Follow-up on {len(lead_rows)} cells...")
    SPEEDISH = {"c_top_mph", "c_40_burst_mph", "c_t10_derived", "forty", "ten_yd_split"}
    for _, row in lead_rows.iterrows():
        log(f"  {row.test} vs {row.outcome} (rho={row.rho:+.3f}, p={row.p:.4f}, n={int(row.n)})")
        item = dict(test=row.test, outcome=row.outcome, cell=cell_dict(row))
        item["class"] = class_breakdown(T, row.test, row.outcome, CTRL)
        item["role"] = role_breakdown(T, row.test, row.outcome, CTRL)
        item["interaction"] = role_interaction(T, row.test, row.outcome)
        item["heldout"] = heldout(T, row.test, row.outcome, extra=("role",))
        kind = outcome_kind_for(row.outcome)
        if kind:
            if row.outcome == "dl_pursuit_speed":
                try:
                    d = play.merge(
                        T[[row.test, "draft_year", "combine_weight", "combine_height", "role"]].reset_index(),
                        on="nfl_id", how="inner",
                    )
                    d = d[d.top_s.notna()].copy()
                    d = d.merge(snaps[["trip", "down", "yards_to_go"]], on="trip", how="left")
                    d = d.dropna(subset=["top_s", row.test, "draft_year", "combine_weight", "combine_height", "role"])
                    d["y"] = d.top_s.astype(float)
                    d["yz"] = (d["y"] - d["y"].mean()) / d["y"].std(ddof=0)
                    d["xz"] = (d[row.test].astype(float) - d[row.test].mean()) / d[row.test].std(ddof=0)
                    d["down"] = d["down"].fillna(0).astype(int)
                    d["yards_to_go"] = d["yards_to_go"].astype(float)
                    res = smf.ols(
                        "yz ~ xz + C(draft_year) + combine_weight + combine_height + C(role) + C(down) + yards_to_go",
                        data=d,
                    ).fit(cov_type="cluster", cov_kwds={"groups": d["nfl_id"]})
                    item["snap"] = dict(
                        n_snaps=int(len(d)), n_players=int(d.nfl_id.nunique()),
                        outcome_kind="all_def_top_speed", test=row.test,
                        clustered_coef=float(res.params["xz"]),
                        clustered_se=float(res.bse["xz"]),
                        clustered_p=float(res.pvalues["xz"]),
                    )
                except Exception as e:
                    item["snap"] = dict(note=f"pursuit snap failed: {type(e).__name__}")
            else:
                # clustered OLS only (mixedlm was singular in the explore run)
                sl = snap_level_check(T, play, snaps, row.test, kind)
                sl.pop("mixedlm_coef", None)
                sl.pop("mixedlm_p", None)
                sl.pop("mixedlm_converged", None)
                sl.pop("mixedlm_note", None)
                item["snap"] = sl
        if row.test in SPEEDISH or "top_mph" in row.test or "burst" in row.test:
            item["weight_given_speed"] = weight_on_top_of_speed(T, row.test, row.outcome)
        follow.append(item)

    notes = dict(runtime_s=round(time.time() - t_start, 1),
                 nosize_family="omitted_in_notebook_not_cited_in_writeup")
    verify = verify_block(inv, primary, size_f, follow)
    print_verify(verify)

    payload = dict(
        generated="2026-12-01",
        seed=SEED,
        inventory=inv,
        primary=[cell_dict(r) for _, r in (primary.sort_values("p").iterrows() if len(primary) else primary.iterrows())],
        size_as_predictor=[cell_dict(r) for _, r in (size_f.sort_values("p").iterrows() if len(size_f) else size_f.iterrows())],
        followup=follow,
        notes=notes,
        verify=verify,
        survivors_family_q05=[cell_dict(r) for _, r in (primary[primary.q < 0.05].iterrows() if len(primary) else [])],
        leads=[cell_dict(r) for _, r in (primary[primary.apply(is_lead, axis=1)].iterrows() if len(primary) else [])],
    )
    outj = OUT / "results_v3.json"
    outj.write_text(json.dumps(jsafe(payload), indent=2))
    log(f"wrote {outj}")
    log(f"DL TRACKING DONE in {time.time()-t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
