"""NBDB-12 feature extraction for the OL 5-yard slide drill (aggregate use only; per-player rows stay in memory)."""
import numpy as np, pandas as pd
from scipy.signal import find_peaks, savgol_filter

HZ = 10.0
ONSET_SPEED = 1.0       # yd/s: movement has started when speed first reaches this
SG_WIN, SG_POLY = 5, 2  # Savitzky-Golay on speed: 0.5 s window, quadratic (documented choice)
PEAK_PROM = 1.0         # yd/s: a speed peak must stand 1 yd/s above the surrounding dips

def first_burst(s, xy):
    """Return (i0, i1): onset index and end index of the first push-off.
    onset  = walk back from first crossing of ONSET_SPEED to the local speed minimum
    end    = first speed peak (smoothed speed, prominence PEAK_PROM) or first direction change >90 deg, whichever comes first"""
    sm = savgol_filter(s, SG_WIN, SG_POLY, mode="interp")
    cross = np.argmax(sm >= ONSET_SPEED) if (sm >= ONSET_SPEED).any() else None
    if cross is None: return None
    i0 = cross
    while i0 > 0 and sm[i0 - 1] <= sm[i0]: i0 -= 1
    pk, _ = find_peaks(np.r_[sm, 0.0], prominence=PEAK_PROM)   # trailing 0 so a final plateau can count
    pk = pk[pk > i0]
    if len(pk) == 0: return None
    i1 = pk[0]
    # direction change: velocity vector from SG-smoothed position
    vx = savgol_filter(xy[:, 0], 5, 2, deriv=1, delta=1 / HZ, mode="interp"); vy = savgol_filter(xy[:, 1], 5, 2, deriv=1, delta=1 / HZ, mode="interp")
    j = i0 + 2
    ref = np.array([vx[i0 + 1:i0 + 4].mean(), vy[i0 + 1:i0 + 4].mean()]) if i0 + 4 <= len(s) else None
    if ref is not None and np.hypot(*ref) > 0.3:
        for k in range(i0 + 3, i1 + 1):
            v = np.array([vx[k], vy[k]])
            if np.hypot(*v) > 0.8 and np.dot(v, ref) / (np.hypot(*v) * np.hypot(*ref)) < 0:
                i1 = min(i1, k); break
    return int(i0), int(i1), int(pk[0])

def window_metrics(s, xy, i0, i1):
    """acc: max 0.1-s speed gain in [i0, i1] (raw, same definition as the old whole-drill metric), yd/s^2
       acc_sg: same on SG-smoothed speed derivative; jerk_*: peak positive jerk (d^2 speed / dt^2) and vector jerk"""
    ds = np.diff(s) * HZ                              # ds[k] = gain from k to k+1
    seg = ds[i0:i1] if i1 > i0 else np.array([np.nan])
    acc = float(np.nanmax(seg)) if len(seg) else np.nan
    a_sg = savgol_filter(s, SG_WIN, SG_POLY, deriv=1, delta=1 / HZ, mode="interp")
    acc_sg = float(a_sg[i0:i1 + 1].max())
    j_sg = savgol_filter(s, 7, 3, deriv=2, delta=1 / HZ, mode="interp")     # speed jerk, 0.7 s cubic
    jerk = float(j_sg[i0:i1 + 1].max())
    # vector jerk from position: SG window 9, order 4, third derivative
    jx = savgol_filter(xy[:, 0], 9, 4, deriv=3, delta=1 / HZ, mode="interp"); jy = savgol_filter(xy[:, 1], 9, 4, deriv=3, delta=1 / HZ, mode="interp")
    jvec = float(np.hypot(jx, jy)[i0:i1 + 1].max())
    return dict(acc=acc, acc_sg=acc_sg, jerk=jerk, jerk_vec=jvec, dur=(i1 - i0) / HZ)

def load_slide(COMP, drill="FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE", dtype="SKILL_DRILLS_OL"):
    ct = pd.read_csv(COMP / "combine_tracking.csv", usecols=["draft_year", "nfl_id", "entity_type", "time", "drill_type", "drill_name", "attempt", "x", "y", "s"])
    ct = ct[(ct.entity_type == "PLAYER") & (ct.drill_type == dtype) & (ct.drill_name == drill)].copy()
    ct["t"] = pd.to_datetime(ct.time)
    return ct.sort_values(["nfl_id", "attempt", "t"])

def bursts(s):
    """Every push-off in the drill: (trough_before, speed_peak) pairs, from prominent peaks of the smoothed speed (window ends at the peak)."""
    sm = savgol_filter(s, SG_WIN, SG_POLY, mode="interp")
    pk, _ = find_peaks(np.r_[sm, 0.0], prominence=PEAK_PROM)
    out, prev = [], None
    for p in pk:
        a = 0 if prev is None else prev + int(np.argmin(sm[prev:p + 1]))
        if prev is None:
            c = np.argmax(sm >= ONSET_SPEED) if (sm >= ONSET_SPEED).any() else 0
            a = c
            while a > 0 and sm[a - 1] <= sm[a]: a -= 1
        if p > a: out.append((int(a), int(p)))
        prev = p
    return out

def burst_acc_jerk(s, a, p):
    ds = np.diff(s) * HZ
    j_sg = savgol_filter(s, 7, 3, deriv=2, delta=1 / HZ, mode="interp")
    return float(ds[a:p].max()), float(j_sg[a:p + 1].max())
