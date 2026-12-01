#!/usr/bin/env python3
"""DB coverage exploration (branch db-coverage-explore, 11/2026).

Build tracking-based DB in-game metrics from the BDB 2027 competition files
and test every Combine drill (plus body size) against them.

Rules:
- Draft slot / pick / round is never a variable.
- No athletic comps.
- No player names or IDs in saved aggregate outputs.
- Does not touch v2/ or kaggle_upload/. Seed 2027.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "v2"))
from v2_analysis import (  # noqa: E402
    MPH, SEED, _design, bh, boot_ci, find_comp, loco_gain, mde, perm_p, rank_partial,
)

CACHE = ROOT / "out" / "cache"
OUT = ROOT / "db_explore"
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

ACCEL_CLIP = 12.0
DB_POS = ["CB", "SS", "FS", "DB"]
LINEUP = ["CB", "SLOT_CB", "HIGH_SAFETY", "BOX_SAFETY"]
DB_COD_DRILLS = {
    "W_DRILL", "BOX_DRILL",
    "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL",
    "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION",
    "TERYL_AUSTIN_DRILL_1", "TERYL_AUSTIN_DRILL_2",
    "LINE", "LINE_DRILL",
}
# Official / derived times: lower is better, so the stored analysis column is negated.
TIME_TESTS = ("forty", "ten_yd_split", "three_cone", "short_shuttle", "c_t20_derived")
# Lower raw value is better for the defense; analysis column is negated so +rho = better athlete, better outcome.
FLIP_OUTCOMES = (
    "sep_allowed", "sep_allowed_15", "sep_strict",
    "comp_rate_allowed", "yds_per_target_allowed", "yac_per_catch_allowed",
)
DEEP_AIR = 15.0
MIN_PASS = 20
MIN_TGT = 10
MIN_TGT_ALT = 15
MIN_CATCH = 8
MIN_CELL = 20
SEP_MAX = 10.0          # yards: nearest tracked DB must be within this
STRICT_TOL = 0.75       # yards: computed sep matches official sep => likely true nearest defender
P_PERM = 10_000
B_BOOT = 2_000


def log(msg: str) -> None:
    print(msg, flush=True)


def play_key(gid, pid) -> pd.Series:
    return gid.astype("int64") * 1_000_000 + pid.astype("int64")


def trip_key(gid, pid, nid) -> pd.Series:
    return gid.astype("int64") * 10**12 + pid.astype("int64") * 10**6 + nid.astype("int64")


# ------------------------------------------------------------------ loaders
def load_core(comp: Path):
    pl = pd.read_csv(comp / "players.csv", usecols=["nfl_id", "nfl_position", "draft_year"])
    # draft_round / pick are never read
    cr = pd.read_csv(comp / "combine_results.csv").drop_duplicates("nfl_id")
    if "draft_year" in cr.columns:
        cr = cr.drop(columns="draft_year")
    games = pd.read_csv(comp / "games.csv", usecols=["game_id", "season", "season_type"])
    reg = games[games.season_type == "REG"]
    pp = pd.read_csv(comp / "player_play.csv", usecols=[
        "game_id", "play_id", "nfl_id", "lined_up_position", "pass_result",
        "play_nullified_by_penalty", "target", "rec_yards", "yards_after_catch",
        "pass_length", "separation_at_pass_forward", "team_abbr", "possession_team",
    ])
    pp = pp[(pp.play_nullified_by_penalty == "N") & pp.game_id.isin(reg.game_id)].copy()
    db = pl[pl.nfl_position.isin(DB_POS)].copy()
    db["role"] = np.where(db.nfl_position.isin(["CB", "DB"]), "CB", "S")
    return pl, cr, pp, db, games


def combine_features(comp: Path, ids) -> pd.DataFrame:
    """Tracked 40 top speed, derived 20-yd split, 40 peak accel, DB-drill peak accel."""
    ct = pd.read_csv(
        comp / "combine_tracking.csv",
        usecols=["nfl_id", "entity_type", "time", "drill_type", "drill_name", "attempt", "x", "s"],
    )
    ct = ct[(ct.entity_type == "PLAYER") & ct.nfl_id.isin(ids)].copy()
    ct = ct.sort_values(["nfl_id", "drill_type", "drill_name", "attempt", "time"])
    ct["ds"] = ct.groupby(["nfl_id", "drill_type", "drill_name", "attempt"], sort=False).s.diff() * 10.0
    ct.loc[ct.ds.abs() > ACCEL_CLIP, "ds"] = np.nan

    # --- 40-yard dash (best attempt = highest top speed)
    f40 = ct[ct.drill_type == "FORTY_YARD_DASH"]
    rows = []
    for (nid, att), g in f40.groupby(["nfl_id", "attempt"], sort=False):
        g = g.sort_values("time")
        s = g.s.to_numpy(float)
        x = g.x.to_numpy(float)
        ds = g.ds.to_numpy(float)
        if not np.isfinite(s).any():
            continue
        max_s = float(np.nanmax(s))
        finite = ds[np.isfinite(ds)]
        accel = float(np.nanmax(finite)) if finite.size else np.nan
        t20 = np.nan
        n = len(g)
        if n >= 8 and np.isfinite(x).sum() >= 8:
            t0 = pd.to_datetime(g.time.iloc[0])
            t = (pd.to_datetime(g.time) - t0).dt.total_seconds().to_numpy()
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
                tc = t_cross(start_x + 20)
                if np.isfinite(tc):
                    t20 = float(tc - t_start)
        rows.append(dict(nfl_id=int(nid), attempt=int(att), max_s=max_s, accel=accel, t20=t20))
    feat = pd.DataFrame(index=pd.Index(pd.unique(ct.nfl_id), name="nfl_id"))
    if rows:
        att = pd.DataFrame(rows)
        best = att.loc[att.groupby("nfl_id").max_s.idxmax()]
        feat["c_top_mph"] = best.set_index("nfl_id").max_s * MPH
        feat["c_40_accel"] = best.set_index("nfl_id").accel
        feat["c_t20_derived"] = best.set_index("nfl_id").t20

    # --- DB skill-drill peak accel (median of per-attempt peaks on COD drills)
    dbd = ct[(ct.drill_type == "SKILL_DRILLS_DB") & ct.drill_name.isin(DB_COD_DRILLS)]
    if len(dbd):
        peak = dbd.groupby(["nfl_id", "drill_name", "attempt"]).ds.max()
        feat["c_db_peak_accel"] = peak.groupby("nfl_id").median()
    return feat


def coverage_and_targets(pp: pd.DataFrame, db: pd.DataFrame):
    """Pass-coverage snaps and targeted plays (regular season, not nullified)."""
    ids = set(db.nfl_id)
    s = pp[pp.nfl_id.isin(ids) & pp.lined_up_position.isin(LINEUP) & (pp.team_abbr != pp.possession_team)].copy()
    cov = s[s.pass_result.notna()][["game_id", "play_id", "nfl_id", "pass_length"]].copy()
    cov["deep"] = cov.pass_length >= DEEP_AIR

    tgt = pp[pp.target == True][[  # noqa: E712
        "game_id", "play_id", "nfl_id", "pass_result", "rec_yards",
        "yards_after_catch", "pass_length", "separation_at_pass_forward",
    ]].rename(columns={"nfl_id": "recv_id", "separation_at_pass_forward": "official_sep"})
    tgt["complete"] = tgt.pass_result.eq("C")
    tgt["rec_yards"] = tgt.rec_yards.fillna(0.0)
    tgt["deep"] = tgt.pass_length >= DEEP_AIR
    return cov, tgt


# ------------------------------------------------------------------ tracking
def extract_events(comp: Path) -> pd.DataFrame:
    cache = CACHE / "db_play_events.parquet"
    if cache.exists():
        log(f"  cache hit {cache.name}")
        return pd.read_parquet(cache)
    parts = []
    t0 = time.time()
    for yr in (2023, 2024, 2025):
        path = comp / f"game_tracking_{yr}.csv"
        log(f"  events pass {path.name}")
        for ch in pd.read_csv(path, usecols=["game_id", "play_id", "time", "event"], chunksize=2_000_000):
            ev = ch[ch.event.isin(["pass_forward", "pass_arrived"])]
            if len(ev):
                parts.append(ev)
        log(f"    {time.time()-t0:.1f}s, event-rows so far {sum(len(p) for p in parts):,}")
    ev = pd.concat(parts, ignore_index=True)
    ev["t"] = pd.to_datetime(ev.time, utc=True, format="ISO8601")
    # one timestamp per play-event (first, almost always unique)
    ev = ev.sort_values(["game_id", "play_id", "event", "t"]).drop_duplicates(["game_id", "play_id", "event"], keep="first")
    fwd = ev[ev.event == "pass_forward"][["game_id", "play_id", "t"]].rename(columns={"t": "t_fwd"})
    arr = ev[ev.event == "pass_arrived"][["game_id", "play_id", "t"]].rename(columns={"t": "t_arr"})
    out = fwd.merge(arr, on=["game_id", "play_id"], how="outer")
    out.to_parquet(cache, index=False)
    log(f"  wrote {len(out):,} plays with pass_forward and/or pass_arrived -> {cache.name}")
    return out


def extract_tracking(comp: Path, cov: pd.DataFrame, tgt: pd.DataFrame, events: pd.DataFrame):
    speed_cache = CACHE / "db_cov_play_speed.parquet"
    ev_cache = CACHE / "db_event_frames.parquet"
    if speed_cache.exists() and ev_cache.exists():
        log(f"  cache hit {speed_cache.name} and {ev_cache.name}")
        return pd.read_parquet(speed_cache), pd.read_parquet(ev_cache)

    cov_keys = set(trip_key(cov.game_id, cov.play_id, cov.nfl_id))
    ev_play = set(play_key(events.game_id, events.play_id))
    ev_map = events.set_index(["game_id", "play_id"])[["t_fwd", "t_arr"]]

    # plays where we want ball-in-air peak speed: coverage snaps that have both events
    cov_plays = cov[["game_id", "play_id"]].drop_duplicates().merge(
        events.dropna(subset=["t_fwd", "t_arr"])[["game_id", "play_id"]], on=["game_id", "play_id"]
    )
    air_play = set(play_key(cov_plays.game_id, cov_plays.play_id))

    speed_parts, ev_parts = [], []
    t0 = time.time()
    usecols = ["game_id", "play_id", "nfl_id", "time", "x", "y", "s", "a"]
    for yr in (2023, 2024, 2025):
        path = comp / f"game_tracking_{yr}.csv"
        log(f"  tracking pass {path.name}")
        n_ch = 0
        for ch in pd.read_csv(path, usecols=usecols, dtype={"s": "float32", "a": "float32", "x": "float32", "y": "float32"},
                              chunksize=2_000_000):
            n_ch += 1
            pk = play_key(ch.game_id, ch.play_id)
            tk = trip_key(ch.game_id, ch.play_id, ch.nfl_id)

            # per-play max s / a on coverage snaps
            sub = ch.loc[tk.isin(cov_keys), ["game_id", "play_id", "nfl_id", "s", "a", "time"]]
            if len(sub):
                # all-play peaks
                agg = sub.groupby(["game_id", "play_id", "nfl_id"], sort=False).agg(max_s=("s", "max"), max_a=("a", "max"))
                # ball-in-air peaks (need times)
                air = sub[pk.loc[sub.index].isin(air_play)].copy()
                if len(air):
                    air = air.merge(events, on=["game_id", "play_id"], how="left")
                    air["t"] = pd.to_datetime(air.time, utc=True, format="ISO8601")
                    win = air[air.t.notna() & air.t_fwd.notna() & air.t_arr.notna()
                              & (air.t >= air.t_fwd) & (air.t <= air.t_arr)]
                    if len(win):
                        aagg = win.groupby(["game_id", "play_id", "nfl_id"], sort=False).agg(
                            max_s_air=("s", "max"), max_a_air=("a", "max")
                        )
                        agg = agg.join(aagg, how="left")
                speed_parts.append(agg.reset_index())

            # all tracked players at pass_forward / pass_arrived timestamps
            evch = ch.loc[pk.isin(ev_play), ["game_id", "play_id", "nfl_id", "time", "x", "y", "s", "a"]].copy()
            if len(evch):
                evch["t"] = pd.to_datetime(evch.time, utc=True, format="ISO8601")
                evch = evch.merge(events, on=["game_id", "play_id"], how="left")
                dt_fwd = (evch.t - evch.t_fwd).dt.total_seconds().abs()
                dt_arr = (evch.t - evch.t_arr).dt.total_seconds().abs()
                fwd = evch[evch.t_fwd.notna() & (dt_fwd <= 0.05)].copy()
                arr = evch[evch.t_arr.notna() & (dt_arr <= 0.05)].copy()
                if len(fwd):
                    fwd["event"] = "pass_forward"
                    ev_parts.append(fwd[["game_id", "play_id", "nfl_id", "event", "x", "y", "s", "a"]])
                if len(arr):
                    arr["event"] = "pass_arrived"
                    ev_parts.append(arr[["game_id", "play_id", "nfl_id", "event", "x", "y", "s", "a"]])
        log(f"    {path.name} done in {time.time()-t0:.1f}s ({n_ch} chunks)")

    if not speed_parts:
        raise RuntimeError("No coverage tracking frames found.")
    speed = pd.concat(speed_parts, ignore_index=True)
    for c in ("max_s_air", "max_a_air"):
        if c not in speed.columns:
            speed[c] = np.nan
    speed = speed.groupby(["game_id", "play_id", "nfl_id"], as_index=False).agg(
        max_s=("max_s", "max"), max_a=("max_a", "max"),
        max_s_air=("max_s_air", "max"), max_a_air=("max_a_air", "max"),
    )
    evf = pd.concat(ev_parts, ignore_index=True) if ev_parts else pd.DataFrame(
        columns=["game_id", "play_id", "nfl_id", "event", "x", "y", "s", "a"]
    )
    evf = evf.drop_duplicates(["game_id", "play_id", "nfl_id", "event"], keep="first")
    speed.to_parquet(speed_cache, index=False)
    evf.to_parquet(ev_cache, index=False)
    log(f"  wrote {len(speed):,} coverage play-rows and {len(evf):,} event frames")
    return speed, evf


# ------------------------------------------------------------------ player metrics
def player_speed_metrics(cov: pd.DataFrame, speed: pd.DataFrame) -> pd.DataFrame:
    d = cov.merge(speed, on=["game_id", "play_id", "nfl_id"], how="left")
    rows = []
    for nid, g in d.groupby("nfl_id"):
        n = int(g.max_s.notna().sum())
        n_deep = int(g.loc[g.deep, "max_s"].notna().sum())
        n_air = int(g.max_s_air.notna().sum())
        rec = dict(nfl_id=int(nid), n_pass_snaps=int(len(g)), n_pass_tracked=n,
                   n_deep_snaps=int(g.deep.sum()), n_deep_tracked=n_deep, n_air=n_air)
        rec["db_sunday_speed"] = float(g.max_s.quantile(0.9) * MPH) if n >= MIN_PASS else np.nan
        rec["db_peak_accel"] = float(g.max_a.quantile(0.9)) if n >= MIN_PASS else np.nan
        rec["db_sunday_speed_deep"] = float(g.loc[g.deep, "max_s"].quantile(0.9) * MPH) if n_deep >= MIN_PASS else np.nan
        rec["db_ballair_peak_mph"] = float(g.max_s_air.quantile(0.9) * MPH) if n_air >= MIN_PASS else np.nan
        rec["db_ballair_peak_accel"] = float(g.max_a_air.quantile(0.9)) if n_air >= MIN_PASS else np.nan
        rows.append(rec)
    return pd.DataFrame(rows).set_index("nfl_id")


def assign_targets(tgt: pd.DataFrame, cov: pd.DataFrame, evf: pd.DataFrame) -> pd.DataFrame:
    """Nearest tracked coverage DB to the targeted receiver at pass_forward, within SEP_MAX yards."""
    fwd = evf[evf.event == "pass_forward"]
    arr = evf[evf.event == "pass_arrived"]
    recv = tgt.merge(
        fwd.rename(columns={"nfl_id": "recv_id", "x": "rx", "y": "ry", "s": "rs"}),
        on=["game_id", "play_id", "recv_id"], how="inner",
    )
    # coverage DBs on the same play who have a pass_forward frame
    dbs = cov[["game_id", "play_id", "nfl_id"]].merge(
        fwd, on=["game_id", "play_id", "nfl_id"], how="inner"
    )
    m = recv.merge(dbs, on=["game_id", "play_id"], how="inner")
    m["sep"] = np.hypot(m.x - m.rx, m.y - m.ry)
    # nearest DB per play among those within SEP_MAX
    m = m[m.sep <= SEP_MAX]
    if m.empty:
        return m
    m = m.sort_values(["game_id", "play_id", "sep"]).drop_duplicates(["game_id", "play_id"], keep="first")
    # arrived positions for closing rate
    rarr = arr.rename(columns={"nfl_id": "recv_id", "x": "rx_arr", "y": "ry_arr"})[
        ["game_id", "play_id", "recv_id", "rx_arr", "ry_arr"]
    ]
    darr = arr.rename(columns={"x": "x_arr", "y": "y_arr", "s": "s_arr"})[
        ["game_id", "play_id", "nfl_id", "x_arr", "y_arr", "s_arr"]
    ]
    m = m.merge(rarr, on=["game_id", "play_id", "recv_id"], how="left")
    m = m.merge(darr, on=["game_id", "play_id", "nfl_id"], how="left")
    m["sep_arr"] = np.hypot(m.x_arr - m.rx_arr, m.y_arr - m.ry_arr)
    # closing rate (yd/s) toward the receiver while the ball is in the air; + = closed the gap
    # dt is not in this frame; joined later if needed. Use event table in caller? We have sep and sep_arr.
    # Peak speed of the DB at arrival is s_arr; closing rate computed if we have events times — attach below.
    m["strict"] = (m.official_sep.notna()) & ((m.sep - m.official_sep).abs() <= STRICT_TOL)
    return m


def attach_dt(assigned: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    if assigned.empty:
        return assigned
    a = assigned.merge(events, on=["game_id", "play_id"], how="left")
    dt = (a.t_arr - a.t_fwd).dt.total_seconds()
    a["dt"] = dt
    a["close_rate_mph"] = np.where(
        (dt > 0.05) & a.sep_arr.notna(),
        (a.sep - a.sep_arr) / dt * MPH,
        np.nan,
    )
    return a


def player_target_metrics(assigned: pd.DataFrame) -> pd.DataFrame:
    if assigned.empty:
        return pd.DataFrame(columns=["nfl_id"]).set_index("nfl_id")
    rows = []
    for nid, g in assigned.groupby("nfl_id"):
        n = len(g)
        n15 = int(n)  # placeholder; we also compute a min-15 version at the player filter
        rec = dict(nfl_id=int(nid), n_targets=n, n_targets_strict=int(g.strict.sum()),
                   n_catches=int(g.complete.sum()), n_targets_deep=int(g.deep.sum()))
        rec["sep_allowed"] = float(g.sep.mean()) if n >= MIN_TGT else np.nan
        rec["sep_allowed_15"] = float(g.sep.mean()) if n >= MIN_TGT_ALT else np.nan
        rec["sep_strict"] = float(g.loc[g.strict, "sep"].mean()) if g.strict.sum() >= MIN_TGT else np.nan
        rec["comp_rate_allowed"] = float(g.complete.mean()) if n >= MIN_TGT else np.nan
        rec["yds_per_target_allowed"] = float(g.rec_yards.mean()) if n >= MIN_TGT else np.nan
        rec["yac_per_catch_allowed"] = (
            float(g.loc[g.complete, "yards_after_catch"].mean()) if g.complete.sum() >= MIN_CATCH else np.nan
        )
        rec["db_close_rate_mph"] = (
            float(g.close_rate_mph.quantile(0.9)) if g.close_rate_mph.notna().sum() >= MIN_TGT else np.nan
        )
        rec["median_official_sep"] = float(g.official_sep.median()) if g.official_sep.notna().any() else np.nan
        rec["share_strict"] = float(g.strict.mean())
        rows.append(rec)
    return pd.DataFrame(rows).set_index("nfl_id")


def build_table(db, cr, feat, speed_m, tgt_m) -> pd.DataFrame:
    T = db.set_index("nfl_id").join(cr.set_index("nfl_id")).join(feat).join(speed_m).join(tgt_m)
    # Flip time tests so + = better (faster) athlete, matching v2.
    for c in TIME_TESTS:
        if c in T.columns:
            T[c] = -T[c]
    # Flip "allowed" outcomes so + = better defense.
    for c in FLIP_OUTCOMES:
        if c in T.columns:
            T[c] = -T[c]
    forbidden = [c for c in T.columns if any(k in c.lower() for k in ("draft_round", "draft_pick", "overall_pick", "pick_within"))]
    if forbidden:
        raise RuntimeError(f"Draft slot/pick/round leaked into the analysis table: {forbidden}")
    return T


# ------------------------------------------------------------------ statistics
TEST_LABELS = {
    "c_top_mph": "Tracked 40 top speed",
    "forty": "Laser 40-yard dash",
    "ten_yd_split": "10-yard split",
    "c_t20_derived": "Derived 20-yard split (tracking)",
    "c_40_accel": "40-yard peak acceleration",
    "c_db_peak_accel": "DB-drill peak acceleration",
    "vertical": "Vertical jump",
    "broad_jump": "Broad jump",
    "three_cone": "3-cone drill",
    "short_shuttle": "Short shuttle",
    "bench_reps": "Bench-press reps",
    "ngs_athleticism_score": "NGS athleticism score",
    "combine_weight": "Combine weight",
    "combine_height": "Combine height",
}
OUT_LABELS = {
    "db_sunday_speed": "Sunday coverage speed (90th pct, all pass snaps)",
    "db_sunday_speed_deep": "Sunday coverage speed on deep (15+ air-yard) snaps",
    "db_peak_accel": "Peak acceleration on pass-coverage snaps",
    "db_ballair_peak_mph": "Peak speed while the ball is in the air",
    "db_ballair_peak_accel": "Peak acceleration while the ball is in the air",
    "db_close_rate_mph": "Closing rate toward the targeted receiver (ball in air)",
    "sep_allowed": "Separation allowed at the throw (min 10 targets)",
    "sep_allowed_15": "Separation allowed at the throw (min 15 targets)",
    "sep_strict": "Separation allowed when the DB is the true nearest defender",
    "comp_rate_allowed": "Completion rate allowed",
    "yds_per_target_allowed": "Yards allowed per target",
    "yac_per_catch_allowed": "YAC allowed per catch",
}
ATHLETIC_TESTS = [
    "c_top_mph", "forty", "ten_yd_split", "c_t20_derived", "c_40_accel", "c_db_peak_accel",
    "vertical", "broad_jump", "three_cone", "short_shuttle", "bench_reps", "ngs_athleticism_score",
]
SIZE_TESTS = ["combine_weight", "combine_height"]
SPEED_OUTS = [
    "db_sunday_speed", "db_sunday_speed_deep", "db_peak_accel",
    "db_ballair_peak_mph", "db_ballair_peak_accel", "db_close_rate_mph",
]
COV_OUTS = ["sep_allowed", "sep_allowed_15", "sep_strict", "comp_rate_allowed", "yds_per_target_allowed", "yac_per_catch_allowed"]
ALL_OUTS = SPEED_OUTS + COV_OUTS
SZR = ("draft_year", "combine_weight", "combine_height", "role")
YR = ("draft_year", "role")


def run_family(T: pd.DataFrame, tests, outcomes, ctrl, min_n=MIN_CELL, P=P_PERM) -> pd.DataFrame:
    rows = []
    cells = [(t, o) for t in tests if t in T.columns for o in outcomes if o in T.columns]
    log(f"  family {len(cells)} possible cells, ctrl={ctrl}")
    for i, (t, o) in enumerate(cells, 1):
        d = T[[t, o, *ctrl]].dropna()
        if len(d) < min_n:
            continue
        r, n, *_ = rank_partial(d, t, o, ctrl)
        k = int(_design(d, ctrl).shape[1] - 1)
        p = perm_p(d, t, o, ctrl, P=P)
        lo, hi = boot_ci(d, t, o, ctrl, B=B_BOOT)
        rows.append(dict(
            test=t, outcome=o, n=int(n), rho=float(r), p=float(p),
            ci_lo=float(lo), ci_hi=float(hi), k=k,
            mde=float(mde(n, k=k)),
            ctrl="+".join(ctrl),
        ))
        if i % 10 == 0 or i == len(cells):
            log(f"    {i}/{len(cells)} evaluated, {len(rows)} with n>={min_n}")
    F = pd.DataFrame(rows)
    if F.empty:
        return F
    F["q"] = bh(F.p.to_numpy())
    F["q_within"] = F.groupby("outcome").p.transform(lambda s: bh(s.to_numpy()))
    return F


def class_breakdown(T, x, y, ctrl, min_n=8):
    out = {}
    # drop draft_year from ctrl when splitting by class
    sub_ctrl = tuple(c for c in ctrl if c != "draft_year")
    for yr, g in T.groupby("draft_year"):
        d = g[[x, y, *sub_ctrl]].dropna() if sub_ctrl else g[[x, y]].dropna()
        if len(d) < min_n:
            out[int(yr)] = dict(n=int(len(d)), rho=None, note="n too small")
            continue
        if sub_ctrl and d[list(sub_ctrl)].nunique().min() == 1:
            # e.g. role constant in a tiny slice: drop constant controls
            use = tuple(c for c in sub_ctrl if d[c].nunique() > 1)
        else:
            use = sub_ctrl
        if use:
            r, n, *_ = rank_partial(d, x, y, use)
        else:
            r = float(pd.Series(d[x]).rank().corr(pd.Series(d[y]).rank()))
            n = len(d)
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
        r, n, *_ = rank_partial(d, x, y, sub_ctrl)
        out[str(role)] = dict(n=int(n), rho=float(r), sign="+" if r >= 0 else "-")
    return out


def heldout(T, test, y, extra=("role",)):
    d = T[T[y].notna() & T[test].notna() & T.combine_weight.notna() & T.combine_height.notna() & T.draft_year.notna()].copy()
    if d.draft_year.nunique() < 3 or len(d) < 30:
        return dict(note="not enough classes or n for held-out check", n=int(len(d)))
    try:
        g, n, folds = loco_gain(d, [test], y, extra=extra, min_cov=0.5, detail=True)
        return dict(
            gain=float(g), n=int(n),
            folds=[{k: (float(v) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (int, np.integer)) else v)
                    for k, v in f.items()} for f in folds],
        )
    except Exception as e:
        return dict(note=f"held-out failed: {type(e).__name__}", n=int(len(d)))


def fmt_rho(r):
    if r is None or (isinstance(r, float) and not np.isfinite(r)):
        return "n/a"
    return f"{r:+.3f}"


def cell_dict(row) -> dict:
    return dict(
        test=row.test, test_label=TEST_LABELS.get(row.test, row.test),
        outcome=row.outcome, outcome_label=OUT_LABELS.get(row.outcome, row.outcome),
        n=int(row.n), rho=float(row.rho), p=float(row.p),
        q=float(row.q), q_within=float(row.q_within),
        ci_lo=float(row.ci_lo), ci_hi=float(row.ci_hi),
        mde=float(row.mde), k=int(row.k), ctrl=row.ctrl,
    )


# ------------------------------------------------------------------ report
def metric_inventory(T, cov, tgt, assigned, speed_m, evf, events, qc_assign) -> dict:
    def n_ok(col, min_n):
        if col not in T.columns:
            return 0
        return int(T[col].notna().sum())

    return dict(
        db_listed=int(len(T)),
        n_cb=int((T.role == "CB").sum()) if "role" in T.columns else None,
        n_s=int((T.role == "S").sum()) if "role" in T.columns else None,
        by_class={int(k): int(v) for k, v in T.draft_year.value_counts().sort_index().items()},
        coverage_pass_snaps=int(len(cov)),
        targeted_reg_plays=int(len(tgt)),
        definitions=dict(
            population="nfl_position in CB/SS/FS/DB, lined up at CB/SLOT_CB/HIGH_SAFETY/BOX_SAFETY, on defense, regular-season, not nullified.",
            role="CB if nfl_position is CB or DB; S if SS or FS.",
            db_sunday_speed=f"90th percentile of per-play top speed (mph) on pass-coverage snaps with tracking; min {MIN_PASS} tracked pass snaps.",
            db_sunday_speed_deep=f"Same, restricted to snaps with pass_length >= {int(DEEP_AIR)} air yards; min {MIN_PASS} tracked deep snaps.",
            db_peak_accel=f"90th percentile of per-play peak acceleration (tracking a, yd/s^2) on pass-coverage snaps; min {MIN_PASS}.",
            db_ballair_peak_mph=f"90th percentile of peak speed (mph) between pass_forward and pass_arrived on coverage snaps with both events; min {MIN_PASS}.",
            db_close_rate_mph=f"90th percentile of (sep_at_throw - sep_at_arrival) / time, in mph, on assigned targets; min {MIN_TGT}. Positive = closed the gap.",
            sep_allowed=f"Mean yards of separation at pass_forward from this DB (nearest tracked coverage DB within {SEP_MAX:.0f} yd of the targeted receiver); min {MIN_TGT} targets.",
            sep_allowed_15=f"Same as separation allowed, but requiring at least {MIN_TGT_ALT} targets.",
            sep_strict=f"Same, but only targets where computed sep matches official receiver sep within {STRICT_TOL} yd (this DB is the true nearest defender); min {MIN_TGT} strict targets.",
            db_ballair_peak_accel=f"90th percentile of peak acceleration (tracking a) between pass_forward and pass_arrived; min {MIN_PASS}.",
            comp_rate_allowed=f"Completions (pass_result==C) / assigned targets; min {MIN_TGT}. Interceptions count as incomplete (good for the DB).",
            yds_per_target_allowed=f"Mean rec_yards per assigned target (0 on incompletions); min {MIN_TGT}.",
            yac_per_catch_allowed=f"Mean yards after catch on completed assigned targets; min {MIN_CATCH} catches.",
            sign_convention="Time tests (laser 40, 10-yd, 20-yd, 3-cone, shuttle) are sign-flipped so higher = faster. Allowed outcomes (separation, completion rate, yards, YAC) are sign-flipped so higher = tighter / fewer yards allowed. Therefore a positive rho always means a better athlete (or a heavier/taller player, for size tests) goes with a better DB outcome.",
            tracking_limitation="Game tracking and player_play only include 2023-2025 Combine attendees, not the other 22 men on the field. 'Nearest DB' is the nearest tracked coverage DB. Official separation (NGS) can be smaller when a veteran defender is closer; the strict subset keeps plays where the two match.",
        ),
        n_with_metric={
            "db_sunday_speed": n_ok("db_sunday_speed", MIN_PASS),
            "db_sunday_speed_deep": n_ok("db_sunday_speed_deep", MIN_PASS),
            "db_peak_accel": n_ok("db_peak_accel", MIN_PASS),
            "db_ballair_peak_mph": n_ok("db_ballair_peak_mph", MIN_PASS),
            "db_ballair_peak_accel": n_ok("db_ballair_peak_accel", MIN_PASS),
            "db_close_rate_mph": n_ok("db_close_rate_mph", MIN_TGT),
            "sep_allowed_min10": n_ok("sep_allowed", MIN_TGT),
            "sep_allowed_min15": n_ok("sep_allowed_15", MIN_TGT_ALT),
            "sep_strict_min10": n_ok("sep_strict", MIN_TGT),
            "comp_rate_allowed": n_ok("comp_rate_allowed", MIN_TGT),
            "yds_per_target_allowed": n_ok("yds_per_target_allowed", MIN_TGT),
            "yac_per_catch_allowed": n_ok("yac_per_catch_allowed", MIN_CATCH),
        },
        assignment_qc=qc_assign,
    )


def write_report(path: Path, inv: dict, primary: pd.DataFrame, nosize: pd.DataFrame,
                 size_direct: pd.DataFrame, leads: list, spotlight: dict):
    L = []
    a = L.append
    a("# DB coverage exploration: Combine tests vs tracking-based in-game metrics")
    a("")
    a("Branch `db-coverage-explore`, 11/2026. Aggregate results only — no player names or IDs. "
      "The live v2 submission and `main` were not changed. Draft slot, pick and round were never used as variables.")
    a("")
    a("## Sign convention")
    a("")
    a(inv["definitions"]["sign_convention"])
    a("")
    a("## Who is in the sample, and what we built")
    a("")
    a(f"- Listed DBs in the competition player file: **{inv['db_listed']}** "
      f"(CB {inv['n_cb']}, S {inv['n_s']}; by class {inv['by_class']}).")
    a(f"- Population: {inv['definitions']['population']} Role: {inv['definitions']['role']}")
    a(f"- Regular-season pass-coverage snaps in the play table: **{inv['coverage_pass_snaps']:,}**.")
    a(f"- Targeted regular-season plays (a Combine-class receiver was the target): **{inv['targeted_reg_plays']:,}**.")
    a("")
    a("**Limitation:** " + inv["definitions"]["tracking_limitation"])
    a("")
    a("### Metric definitions and sample sizes (DBs meeting the minimum)")
    a("")
    defs = [
        ("db_sunday_speed", "db_sunday_speed"),
        ("db_sunday_speed_deep", "db_sunday_speed_deep"),
        ("db_peak_accel", "db_peak_accel"),
        ("db_ballair_peak_mph", "db_ballair_peak_mph"),
        ("db_close_rate_mph", "db_close_rate_mph"),
        ("sep_allowed", "sep_allowed_min10"),
        ("sep_allowed_15", "sep_allowed_min15"),
        ("sep_strict", "sep_strict_min10"),
        ("comp_rate_allowed", "comp_rate_allowed"),
        ("yds_per_target_allowed", "yds_per_target_allowed"),
        ("yac_per_catch_allowed", "yac_per_catch_allowed"),
    ]
    a("| Metric | n DBs | Definition |")
    a("|---|---:|---|")
    for key, nkey in defs:
        a(f"| {OUT_LABELS[key]} | {inv['n_with_metric'].get(nkey, 0)} | {inv['definitions'][key]} |")
    a("")
    q = inv["assignment_qc"]
    a("### Target-assignment quality")
    a("")
    a(f"- Targeted plays where the receiver has a `pass_forward` frame: **{q['plays_recv_at_fwd']:,}**.")
    a(f"- Of those, assigned to a nearest tracked coverage DB within {SEP_MAX:.0f} yards: **{q['plays_assigned']:,}** "
      f"({q['share_assigned']:.1%} of receiver-at-throw plays).")
    a(f"- Unique DBs assigned at least one target: **{q['dbs_assigned']}**. "
      f"With ≥{MIN_TGT} targets: **{q['dbs_min10']}**. With ≥{MIN_TGT_ALT}: **{q['dbs_min15']}**.")
    a(f"- Median computed separation at the throw: **{q['median_computed_sep']:.2f} yd**. "
      f"Median official NGS separation on the same plays: **{q['median_official_sep']:.2f} yd**.")
    a(f"- Share of assigned plays where computed sep matches official sep within {STRICT_TOL} yd "
      f"(this DB is likely the true nearest defender): **{q['share_strict']:.1%}** "
      f"({q['plays_strict']:,} plays; DBs with ≥{MIN_TGT} strict targets: **{q['dbs_strict_min10']}**).")
    a(f"- Mean targets per DB (among those with ≥1): **{q['mean_targets_per_db']:.1f}** "
      f"(median {q['median_targets_per_db']:.0f}).")
    a("")
    a("## Tests that survive BH-FDR (q < 0.05)")
    a("")
    a("Primary family = size-adjusted rank partial correlations, holding draft class, weight, height, and role (CB vs S) fixed. "
      "Permutation p from 10,000 Freedman–Lane shuffles; BH-FDR across every tested primary cell, and again within each outcome.")
    a("")
    surv = primary[primary.q < 0.05].sort_values(["q", "p"]) if len(primary) else primary
    if surv is None or len(surv) == 0:
        a("**None.** No size-adjusted Combine-vs-DB-metric cell survives BH-FDR at q < 0.05. "
          "Cells with p < 0.05 (unadjusted) are listed below as leads, with class, role, and held-out checks.")
    else:
        a("| Test | Outcome | n | rho | 95% CI | p | q | q (within outcome) | MDE |")
        a("|---|---|---:|---:|---|---:|---:|---:|---:|")
        for _, r in surv.iterrows():
            a(f"| {TEST_LABELS.get(r.test,r.test)} | {OUT_LABELS.get(r.outcome,r.outcome)} | {int(r.n)} | "
              f"{r.rho:+.3f} | {r.ci_lo:+.3f} to {r.ci_hi:+.3f} | {r.p:.4f} | {r.q:.3f} | {r.q_within:.3f} | {r.mde:.2f} |")
    a("")
    # no-size / size-direct survivors for the 'maybe it's size' question
    a("### Without size control (class + role only), and size / NGS tested directly")
    a("")
    ns_surv = nosize[nosize.q < 0.05].sort_values("q") if len(nosize) else nosize
    sd_surv = size_direct[size_direct.q < 0.05].sort_values("q") if len(size_direct) else size_direct
    if (ns_surv is None or len(ns_surv) == 0) and (sd_surv is None or len(sd_surv) == 0):
        a("Nothing in the class+role (no size control) family or the direct weight / height / NGS family survives q < 0.05 either.")
    else:
        if len(ns_surv):
            a("Class+role (no size) survivors:")
            a("")
            a("| Test | Outcome | n | rho | 95% CI | p | q |")
            a("|---|---|---:|---:|---|---:|---:|")
            for _, r in ns_surv.iterrows():
                a(f"| {TEST_LABELS.get(r.test,r.test)} | {OUT_LABELS.get(r.outcome,r.outcome)} | {int(r.n)} | "
                  f"{r.rho:+.3f} | {r.ci_lo:+.3f} to {r.ci_hi:+.3f} | {r.p:.4f} | {r.q:.3f} |")
            a("")
        if len(sd_surv):
            a("Direct weight / height / NGS athleticism (holding class and role only) survivors:")
            a("")
            a("| Test | Outcome | n | rho | 95% CI | p | q |")
            a("|---|---|---:|---:|---|---:|---:|")
            for _, r in sd_surv.iterrows():
                a(f"| {TEST_LABELS.get(r.test,r.test)} | {OUT_LABELS.get(r.outcome,r.outcome)} | {int(r.n)} | "
                  f"{r.rho:+.3f} | {r.ci_lo:+.3f} to {r.ci_hi:+.3f} | {r.p:.4f} | {r.q:.3f} |")
            a("")
    a("## Top leads (p < 0.05, size-adjusted) with class, role, and held-out checks")
    a("")
    if not leads:
        a("No size-adjusted cell reached p < 0.05. The strongest associations are in the spotlight section and the full table in the JSON.")
    else:
        for L0 in leads:
            a(f"### {L0['test_label']} vs {L0['outcome_label']}")
            a("")
            a(f"- Size-adjusted ρ **{L0['rho']:+.3f}** (95% CI {L0['ci_lo']:+.3f} to {L0['ci_hi']:+.3f}), "
              f"n = {L0['n']}, p = {L0['p']:.4f}, q = {L0['q']:.3f}, MDE = {L0['mde']:.2f}.")
            if L0.get("rho_no_size") is not None:
                a(f"- Same cell with class+role only (no size control): ρ {L0['rho_no_size']:+.3f} "
                  f"(n = {L0.get('n_no_size', '—')}, p = {L0.get('p_no_size', float('nan')):.4f}).")
            cls = L0.get("by_class") or {}
            bits = []
            for yr in sorted(cls):
                c = cls[yr]
                bits.append(f"{yr}: {fmt_rho(c.get('rho'))} (n={c.get('n')})")
            if bits:
                a("- By draft class: " + "; ".join(bits) + ".")
            roles = L0.get("by_role") or {}
            rbits = []
            for role in ("CB", "S"):
                if role in roles:
                    c = roles[role]
                    rbits.append(f"{role}: {fmt_rho(c.get('rho'))} (n={c.get('n')})")
            if rbits:
                a("- CB vs S: " + "; ".join(rbits) + ".")
            ho = L0.get("held_out") or {}
            if "gain" in ho:
                a(f"- Held-out draft-class R² gain over a size-only baseline: **{ho['gain']:+.3f}** (n = {ho['n']}).")
                for f in ho.get("folds") or []:
                    a(f"  - Hold out {f['held_out']}: train ρ {f['train_rho']:+.3f}, test ρ {f['test_rho']:+.3f}, "
                      f"fold gain {f['fold_gain']:+.3f} (n_train={f['n_train']}, n_test={f['n_test']}).")
            elif ho.get("note"):
                a(f"- Held-out check: {ho['note']}.")
            a("")
    a("## Spotlight: vertical, broad jump, 40 speed, NGS athleticism, weight, and height")
    a("")
    a("Kevin asked specifically whether DBs are 'all about athleticism and size,' and whether vertical / broad jump / 40 speed show up against these richer coverage metrics. "
      "Primary numbers below are size-adjusted (class + weight + height + role) except weight, height, and the dedicated NGS/size rows, which hold only class and role.")
    a("")
    for name, block in spotlight.items():
        a(f"### {name}")
        a("")
        if not block:
            a("No cells reached the n ≥ 20 cutoff.")
            a("")
            continue
        a("| Outcome | Control | n | rho | 95% CI | p | q | MDE | Verdict |")
        a("|---|---|---:|---:|---|---:|---:|---:|---|")
        for r in block:
            verdict = "lead (p < 0.05)" if r["p"] < 0.05 else (
                "survives FDR" if r.get("q", 1) < 0.05 else f"NOT DETECTED (low power); MDE {r['mde']:.2f}"
            )
            if r.get("q", 1) < 0.05:
                verdict = "survives FDR (q < 0.05)"
            a(f"| {r['outcome_label']} | {r['ctrl']} | {r['n']} | {r['rho']:+.3f} | "
              f"{r['ci_lo']:+.3f} to {r['ci_hi']:+.3f} | {r['p']:.4f} | {r['q']:.3f} | {r['mde']:.2f} | {verdict} |")
        a("")
    a("## Methods (short)")
    a("")
    a("- Primary statistic: Spearman rank partial correlation, residuals after ranking the test and the outcome and regressing each on the control design (class dummies, ranked weight and height, role dummy).")
    a(f"- p-values: Freedman–Lane permutation of the outcome residuals, {P_PERM:,} shuffles, seed {SEED}.")
    a(f"- Confidence intervals: {B_BOOT:,}-draw bootstrap of the same partial correlation.")
    a("- Multiple testing: Benjamini–Hochberg FDR across all primary cells, and separately within each outcome.")
    a("- MDE: smallest |ρ| detected 80% of the time at α = 0.05 (Fisher z, 1.06 Spearman factor, k = number of control columns). A non-significant cell is labeled **NOT DETECTED (low power)** and the MDE is reported.")
    a("- Held-out check (leads only): leave-one-draft-class-out R² gain of the named test over a size-only baseline, following the v2 `loco_gain` procedure (within-class normal scores; role included).")
    a("- The derived 20-yard split uses the existing competition-tracking method (start line = max x − 40, interpolated crossing time) from the 40-yard attempt that produced the player's top speed. Official laser 10-yard and 40-yard times are used when present; there is no official 20-yard split in `combine_results`.")
    a("- DB-drill peak acceleration is the median, across attempts, of peak signed acceleration (10 Hz Δs × 10, clipped at 12 yd/s²) on the change-of-direction DB skill drills.")
    a("")
    path.write_text("\n".join(L) + "\n")
    log(f"wrote {path}")


def jcell(row) -> dict:
    d = cell_dict(row)
    # JSON-safe
    return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in d.items()}


def main():
    t_all = time.time()
    log("Finding competition data…")
    comp = find_comp((str(ROOT / "data"), str(Path("/workspace/bdb2027/data")), "data", "../data"))
    log(f"  COMP = {comp}")
    pl, cr, pp, db, games = load_core(comp)
    log(f"  listed DBs {len(db)} (CB {(db.role=='CB').sum()}, S {(db.role=='S').sum()})")

    log("Building Combine tracking features…")
    feat = combine_features(comp, set(db.nfl_id))
    log(f"  40 top speed n={feat['c_top_mph'].notna().sum() if 'c_top_mph' in feat else 0}, "
        f"20-yd n={feat['c_t20_derived'].notna().sum() if 'c_t20_derived' in feat else 0}, "
        f"40 accel n={feat['c_40_accel'].notna().sum() if 'c_40_accel' in feat else 0}, "
        f"DB-drill accel n={feat['c_db_peak_accel'].notna().sum() if 'c_db_peak_accel' in feat else 0}")

    cov, tgt = coverage_and_targets(pp, db)
    log(f"  coverage snaps {len(cov):,} players {cov.nfl_id.nunique()}; targets {len(tgt):,}")

    log("Extracting play-event times…")
    events = extract_events(comp)
    log(f"  event plays {len(events):,} with both fwd+arr {events.t_fwd.notna().mul(events.t_arr.notna()).sum():,}")

    log("Scanning game tracking (this is the slow step)…")
    speed, evf = extract_tracking(comp, cov, tgt, events)

    log("Building player-level DB metrics…")
    speed_m = player_speed_metrics(cov, speed)
    assigned = attach_dt(assign_targets(tgt, cov, evf), events)
    tgt_m = player_target_metrics(assigned)

    # assignment QC (aggregate only)
    recv_fwd = evf[evf.event == "pass_forward"].rename(columns={"nfl_id": "recv_id"})
    plays_recv = int(tgt.merge(recv_fwd[["game_id", "play_id", "recv_id"]], on=["game_id", "play_id", "recv_id"]).groupby(["game_id", "play_id"]).ngroups)
    if len(assigned):
        n_per = assigned.groupby("nfl_id").size()
        qc_assign = dict(
            plays_recv_at_fwd=plays_recv,
            plays_assigned=int(len(assigned)),
            share_assigned=float(len(assigned) / plays_recv) if plays_recv else 0.0,
            dbs_assigned=int(assigned.nfl_id.nunique()),
            dbs_min10=int((n_per >= MIN_TGT).sum()),
            dbs_min15=int((n_per >= MIN_TGT_ALT).sum()),
            dbs_strict_min10=int((assigned.groupby("nfl_id").strict.sum() >= MIN_TGT).sum()),
            plays_strict=int(assigned.strict.sum()),
            share_strict=float(assigned.strict.mean()),
            median_computed_sep=float(assigned.sep.median()),
            median_official_sep=float(assigned.official_sep.median()) if assigned.official_sep.notna().any() else None,
            mean_targets_per_db=float(n_per.mean()),
            median_targets_per_db=float(n_per.median()),
            corr_computed_vs_official_sep=float(assigned[["sep", "official_sep"]].dropna().corr().iloc[0, 1]) if assigned.official_sep.notna().sum() >= 20 else None,
        )
    else:
        qc_assign = dict(plays_recv_at_fwd=plays_recv, plays_assigned=0, share_assigned=0.0,
                         dbs_assigned=0, dbs_min10=0, dbs_min15=0, dbs_strict_min10=0,
                         plays_strict=0, share_strict=0.0, median_computed_sep=None,
                         median_official_sep=None, mean_targets_per_db=0, median_targets_per_db=0,
                         corr_computed_vs_official_sep=None)

    T = build_table(db, cr, feat, speed_m, tgt_m)
    log(f"  analysis table {len(T)} DBs; sunday-speed n={T.db_sunday_speed.notna().sum() if 'db_sunday_speed' in T else 0}; "
        f"sep n={T.sep_allowed.notna().sum() if 'sep_allowed' in T else 0}")
    for col, lab in [
        ("db_sunday_speed", "sunday speed"),
        ("db_sunday_speed_deep", "deep sunday speed"),
        ("db_peak_accel", "peak accel"),
        ("db_ballair_peak_mph", "ball-air speed"),
        ("sep_allowed", "sep min10"),
        ("sep_allowed_15", "sep min15"),
        ("sep_strict", "sep strict"),
        ("comp_rate_allowed", "comp rate"),
        ("yds_per_target_allowed", "yds/target"),
        ("yac_per_catch_allowed", "yac/catch"),
        ("db_close_rate_mph", "close rate"),
    ]:
        if col in T.columns:
            v = T[col].dropna()
            # undo flip for display of raw-ish distribution in the log only (no IDs)
            raw = -v if col in FLIP_OUTCOMES else v
            if len(raw):
                log(f"    {lab}: n={len(raw)} median={raw.median():.3f} p10={raw.quantile(0.1):.3f} p90={raw.quantile(0.9):.3f}")

    inv = metric_inventory(T, cov, tgt, assigned, speed_m, evf, events, qc_assign)

    log("Primary family (size-adjusted, year+weight+height+role)…")
    primary = run_family(T, ATHLETIC_TESTS, ALL_OUTS, SZR)
    log(f"  {len(primary)} cells; FDR survivors {(primary.q < 0.05).sum() if len(primary) else 0}; p<0.05 {(primary.p < 0.05).sum() if len(primary) else 0}")

    log("Class+role family (NO size control)…")
    nosize = run_family(T, ATHLETIC_TESTS, ALL_OUTS, YR)

    log("Direct size / NGS family (year+role only)…")
    # NGS is also in ATHLETIC_TESTS with size control; here weight, height, and NGS hold year+role only.
    size_direct = run_family(T, SIZE_TESTS + ["ngs_athleticism_score"], ALL_OUTS, YR)

    # leads: p<0.05 in primary, plus notable no-size / size-direct p<0.05 that are not already covered
    leads = []
    if len(primary):
        lead_rows = primary[primary.p < 0.05].sort_values(["p", "q"])
        for _, r in lead_rows.iterrows():
            item = cell_dict(r)
            # matching no-size cell
            hit = nosize[(nosize.test == r.test) & (nosize.outcome == r.outcome)] if len(nosize) else nosize
            if len(hit):
                item["rho_no_size"] = float(hit.iloc[0].rho)
                item["n_no_size"] = int(hit.iloc[0].n)
                item["p_no_size"] = float(hit.iloc[0].p)
                item["q_no_size"] = float(hit.iloc[0].q)
            else:
                item["rho_no_size"] = None
            item["by_class"] = class_breakdown(T, r.test, r.outcome, SZR)
            item["by_role"] = role_breakdown(T, r.test, r.outcome, SZR)
            log(f"  lead follow-up {r.test} vs {r.outcome}")
            item["held_out"] = heldout(T, r.test, r.outcome)
            leads.append(item)

    # also follow up notable size-direct leads (p<0.05) so we can answer the size question
    size_leads = []
    if len(size_direct):
        for _, r in size_direct[size_direct.p < 0.05].sort_values("p").iterrows():
            item = cell_dict(r)
            item["by_class"] = class_breakdown(T, r.test, r.outcome, YR)
            item["by_role"] = role_breakdown(T, r.test, r.outcome, YR)
            item["held_out"] = heldout(T, r.test, r.outcome, extra=("role",) if r.test not in SIZE_TESTS else ("role",))
            # For size tests, loco_gain still uses a size baseline which is circular for weight/height.
            # Still report it, but flag it.
            if r.test in SIZE_TESTS:
                item["held_out_note"] = "Held-out gain over a size-only baseline is not meaningful when the test itself is weight or height."
            size_leads.append(item)

    # Spotlight tables
    spotlight = {}
    def gather(test, src, fallback_ctrl_label=None):
        rows = []
        if src is None or not len(src):
            return rows
        sub = src[src.test == test].sort_values("p")
        for _, r in sub.iterrows():
            rows.append(cell_dict(r))
        return rows

    spotlight["Vertical jump (size-adjusted)"] = gather("vertical", primary)
    spotlight["Broad jump (size-adjusted)"] = gather("broad_jump", primary)
    spotlight["Tracked 40 top speed (size-adjusted)"] = gather("c_top_mph", primary)
    spotlight["Laser 40-yard dash (size-adjusted)"] = gather("forty", primary)
    spotlight["NGS athleticism score (size-adjusted)"] = gather("ngs_athleticism_score", primary)
    spotlight["NGS athleticism score (class+role only, no size control)"] = gather("ngs_athleticism_score", size_direct)
    spotlight["Combine weight (class+role only)"] = gather("combine_weight", size_direct)
    spotlight["Combine height (class+role only)"] = gather("combine_height", size_direct)

    # Serialize
    def frame_to_rows(F):
        return [jcell(r) for _, r in F.iterrows()] if len(F) else []

    result = dict(
        meta=dict(
            branch="db-coverage-explore",
            date="11/2026",
            seed=SEED,
            n_perm=P_PERM,
            n_boot=B_BOOT,
            min_cell=MIN_CELL,
            min_pass_snaps=MIN_PASS,
            min_targets=MIN_TGT,
            min_targets_alt=MIN_TGT_ALT,
            min_catches=MIN_CATCH,
            deep_air_yards=DEEP_AIR,
            sep_max_yards=SEP_MAX,
            strict_tol_yards=STRICT_TOL,
            sign_convention=inv["definitions"]["sign_convention"],
            draft_vars_used=False,
            seconds=round(time.time() - t_all, 1),
        ),
        inventory=inv,
        primary=frame_to_rows(primary),
        no_size=frame_to_rows(nosize),
        size_direct=frame_to_rows(size_direct),
        survivors_q05=[jcell(r) for _, r in (primary[primary.q < 0.05].iterrows() if len(primary) else [])],
        leads_p05=leads,
        size_direct_leads_p05=size_leads,
        spotlight=spotlight,
    )
    jpath = OUT / "results_db_coverage.json"
    jpath.write_text(json.dumps(result, indent=2, default=str))
    log(f"wrote {jpath}")

    write_report(OUT / "DB_COVERAGE_RESULTS.md", inv, primary, nosize, size_direct, leads, spotlight)
    # also a compact CSV of all cells (aggregate only)
    if len(primary) or len(nosize) or len(size_direct):
        bits = []
        if len(primary):
            bits.append(primary.assign(family="size_adjusted"))
        if len(nosize):
            bits.append(nosize.assign(family="class_role_only"))
        if len(size_direct):
            bits.append(size_direct.assign(family="size_or_ngs_direct"))
        fam = pd.concat(bits, ignore_index=True)
        fam.insert(0, "test_label", fam.test.map(TEST_LABELS))
        fam.insert(2, "outcome_label", fam.outcome.map(OUT_LABELS))
        fam.to_csv(OUT / "results_db_coverage_cells.csv", index=False)
        log(f"wrote {OUT / 'results_db_coverage_cells.csv'}")
    log(f"DONE in {time.time()-t_all:.1f}s")


if __name__ == "__main__":
    main()
