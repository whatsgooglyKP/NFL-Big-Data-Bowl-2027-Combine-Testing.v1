"""NBDB-12 supplement (aggregate only): (a) 2023+2024 pooled size-adjusted link for old / primary / common-window metrics,
(b) where in the drill the old whole-drill peak happens, (c) number of push-offs by class. Run after audit_and_variants.py."""
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, "v2"); sys.path.insert(0, "nbdb12"); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from v2_analysis import *
from slide_features import *
SZR = ("draft_year", "role", "combine_weight", "combine_height")
COMP = find_comp(); pl, cr, pp, ct = load(COMP); feat = combine_tracking_features(ct); OL = ol_table(pl, cr, pp, feat)
sl = load_slide(COMP); rows = []
W = 10.8
for (nid, att), d in sl.groupby(["nfl_id", "attempt"]):
    s = d.s.values.astype(float); xy = d[["x", "y"]].values.astype(float); i0, i1, _ = first_burst(s, xy); ds = np.diff(s) * HZ
    k = int(np.argmax(ds)); bs = bursts(s)
    where = "first push-off" if i0 <= k < i1 else ("later push-off" if any(a <= k < p for a, p in bs) else "between peaks")
    e = min(len(s) - 1, i0 + int(W * HZ))
    rows.append(dict(nfl_id=nid, draft_year=int(d.draft_year.iloc[0]), where=where, n_pushoffs=len(bs), whole=ds.max(), first=float(np.max(ds[i0:i1])) if i1 > i0 else np.nan,
                     common=float(np.max(ds[i0:e])) if e > i0 else np.nan, peak_time_frac=k / len(s), rec_s=len(s) / HZ))
F = pd.DataFrame(rows).set_index("nfl_id")
S = {}
S["peak_location_share"] = {int(c): g["where"].value_counts(normalize=True).round(3).to_dict() for c, g in F.groupby("draft_year")}
S["pushoffs_median"] = F.groupby("draft_year").n_pushoffs.median().to_dict(); S["pushoffs_mean"] = F.groupby("draft_year").n_pushoffs.mean().round(2).to_dict()
S["whole_vs_first_rho_by_class"] = {int(c): float(stats.spearmanr(g.whole, g["first"], nan_policy="omit")[0]) for c, g in F.groupby("draft_year")}
S["whole_peak_when_frac_of_recording_median"] = F.groupby("draft_year").peak_time_frac.median().round(2).to_dict()
X = OL.join(F[["whole", "first", "common"]]); X["rate"] = -X.pressure_allowed_rate
def cell(df, x, y, ctrl, P=10000, B=2000):
    r, n, *_ = rank_partial(df, x, y, ctrl); lo, hi = boot_ci(df, x, y, ctrl, B=B); return dict(rho=r, n=n, lo=lo, hi=hi, p=perm_p(df, x, y, ctrl, P=P), mde=mde(n, len(ctrl)))
S["pooled_2023_24"] = {m: cell(X[X.draft_year < 2025], m, "rate", SZR) for m in ("whole", "first", "common")}
Path("nbdb12/out/supplement_nbdb12.json").write_text(json.dumps(S, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
print(json.dumps(S, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
