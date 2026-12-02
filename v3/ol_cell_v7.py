OL = ol_table(pl, cr, pp, feat); X0, Y0 = "ol_slide_acc", "pressure_allowed_rate"   # Y0 is -(rate): + = fewer pressures
o = cell(OL, X0, Y0, SZR); R["ol"] = dict(o, rho_rate=-o["rho"], lo_rate=-o["hi"], hi_rate=-o["lo"], undrafted=int(OL.undrafted.sum()),
                                          snaps_med={int(c): float(v) for c, v in OL.groupby("draft_year").pb_snaps.median().items()})
R["ol_class"] = {}
for c in (2023, 2024, 2025):
    d = OL[OL.draft_year == c][[X0, Y0]].dropna(); f = lambda dd: stats.spearmanr(dd[X0], -dd[Y0])[0]
    lo, hi = boot_ci(d, X0, Y0, (), stat=f); R["ol_class"][c] = dict(rho=float(f(d)), n=len(d), lo=lo, hi=hi)
R["ol_2324"] = cell(OL[OL.draft_year < 2025], X0, Y0, SZR)
dd = OL[[X0, Y0, "draft_year"]].dropna()
def cdiff(df):
    a = df[df.draft_year == 2025]; return stats.spearmanr(a[X0], a[Y0])[0] - np.mean([stats.spearmanr(df[df.draft_year == k][X0], df[df.draft_year == k][Y0])[0] for k in (2023, 2024)])
rng = np.random.default_rng(SEED); obs = cdiff(dd); sims = []
for _ in range(10000):
    e = dd.copy(); e["draft_year"] = rng.permutation(e.draft_year.values); sims.append(cdiff(e))
R["ol_class_p"] = float((1 + np.sum(np.abs(sims) >= abs(obs))) / 10001)
print("OL", {k: v for k, v in R["ol"].items()}); print("by class", R["ol_class"]); print("2023+24", R["ol_2324"]["rho"], "class-difference p", R["ol_class_p"])

# ---- Why 2025 is flat: rookie-season snaps, older classes in 2025, and the slide-drill recording (aggregate only, no names or IDs)
from scipy.signal import find_peaks
olx = pl[pl.nfl_position.isin(["T", "G", "C"])].set_index("nfl_id").join(feat[[X0]]).join(cr.set_index("nfl_id")[["combine_weight", "combine_height"]])
olx["role"] = np.where(olx.nfl_position == "T", "Tackle", "Interior")
sb = pp[pp.nfl_id.isin(olx.index) & pp.pressure_allowed.notna()].copy(); sb["pa"] = sb.pressure_allowed.astype(str).eq("True")
PS = sb.groupby(["nfl_id", "season"]).agg(snaps=("pa", "size"), games=("game_id", "nunique"), rate=("pa", "mean")).reset_index()
def season_cell(c, season, m=100):
    s = PS[(PS.season == season) & (PS.snaps >= m)].set_index("nfl_id")
    d = olx[olx.draft_year == c].join(s, how="inner").dropna(subset=[X0]).reset_index(drop=True)
    f = lambda dd: stats.spearmanr(dd[X0], dd["rate"])[0]
    lo, hi = boot_ci(d, X0, "rate", (), stat=f)
    return dict(cls=c, season=season, n=len(d), rho=float(f(d)), lo=lo, hi=hi, snaps_med=float(d.snaps.median()), games_med=float(d.games.median())), d
R["ol_y1"] = {}; ROWS = [(2023, 2023), (2024, 2024), (2025, 2025), (2023, 2025), (2024, 2025)]; D25 = None
for c, s in ROWS:
    R["ol_y1"][f"{c}_in_{s}"], dcur = season_cell(c, s)
    if (c, s) == (2025, 2025): D25 = dcur
v = R["ol_y1"]
R["ol_y1_starters_2025"] = dict(n=int((D25.games >= 14).sum()), rho=float(stats.spearmanr(D25[D25.games >= 14][X0], D25[D25.games >= 14]["rate"])[0]))
for k, r in v.items():
    print(f"  {k}: n {r['n']}, rho {r['rho']:+.2f} (CI {r['lo']:+.2f} to {r['hi']:+.2f}), median rookie/season snaps {r['snaps_med']:.0f}, median games {r['games_med']:.0f}")
print("  2025 class, 14+ games only:", R["ol_y1_starters_2025"])
# slide-drill recording: length, speed peaks, lateral travel (all linemen with a slide drill); same length check on the other six OL drills
cts = pd.read_csv(COMP / "combine_tracking.csv", usecols=["draft_year", "nfl_id", "entity_type", "time", "drill_type", "drill_name", "attempt", "x", "y", "s"])
cts = cts[(cts.entity_type == "PLAYER") & (cts.drill_type == "SKILL_DRILLS_OL")].copy()
cts["drill"] = cts.drill_name.str.replace("PASS_PRO-MIRROR_DRILL", "PASS_PRO_MIRROR_DRILL"); cts["t"] = pd.to_datetime(cts.time)
dur = cts.groupby(["drill", "draft_year", "nfl_id", "attempt"]).t.agg(lambda q: (q.max() - q.min()).total_seconds()).groupby(["drill", "draft_year", "nfl_id"]).mean()
dmed = dur.groupby(["drill", "draft_year"]).median().unstack()
other = [d_ for d_ in dmed.index if d_ != "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"]
ratio = (dmed[2025] / dmed[[2023, 2024]].mean(axis=1))
R["ol_drill_len_ratio_2025"] = dict(slide=float(ratio["FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"]), other_min=float(ratio[other].min()), other_max=float(ratio[other].max()), n_other=len(other))
sl = cts[cts.drill == "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"].sort_values(["nfl_id", "attempt", "t"])
def peaks(q):
    return len(find_peaks(pd.Series(q.values).rolling(5, center=True, min_periods=1).mean().values, prominence=1.5)[0])
G = sl.groupby("nfl_id")
SL = pd.DataFrame({"draft_year": G.draft_year.first(), "dur": G.t.agg(lambda q: (q.max() - q.min()).total_seconds()), "lateral": G.y.agg(lambda q: q.max() - q.min()), "peaks": G.s.apply(peaks)})
SL = SL.join(feat[X0])
R["ol_protocol"] = {int(c): dict(n=len(g), dur_med=float(g.dur.median()), peaks_mean=float(g.peaks.mean()), lateral_mean=float(g.lateral.mean()), acc_mean_all=float(g[X0].mean()),
                                  acc_mean_sample=float(OL[OL.draft_year == c][X0].mean())) for c, g in SL.groupby("draft_year")}
for c, r in R["ol_protocol"].items(): print("  slide drill recording", c, {k: round(x, 2) for k, x in r.items()})
print("  2025 / (2023-24 mean) median drill length: slide", round(R["ol_drill_len_ratio_2025"]["slide"], 2), "| other six", round(R["ol_drill_len_ratio_2025"]["other_min"], 2), "to", round(R["ol_drill_len_ratio_2025"]["other_max"], 2))

fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.12, 1]})
lab = {(2023, 2023): "2023 class, rookie season (2023)", (2024, 2024): "2024 class, rookie season (2024)", (2025, 2025): "2025 class, rookie season (2025)",
       (2023, 2025): "2023 class, in the 2025 season", (2024, 2025): "2024 class, in the 2025 season"}
ys = [4, 3, 2, .7, -.3]
for y, (c, s) in zip(ys, ROWS):
    r = v[f"{c}_in_{s}"]; col = CLS[c]
    a.plot([r["lo"], r["hi"]], [y, y], color=col, lw=2.6, solid_capstyle="round", zorder=2)
    a.scatter([r["rho"]], [y], s=95, zorder=3, facecolor=col if c == s else "white", edgecolor=col, linewidth=2)
    a.text(.66, y, f"{r['rho']:+.2f}  (n={r['n']}, median {r['snaps_med']:.0f} snaps)", va="center", fontsize=8.8)
a.set_yticks(ys); a.set_yticklabels([lab[r] for r in ROWS], fontsize=9.3); a.axvline(0, color="k", ls=":", lw=.9); a.set_xlim(-1, 1.45); a.set_ylim(-1, 5)
a.axhspan(1.15, 2.6, color=CLS[2025], alpha=.07, zorder=0); a.grid(axis="y", alpha=0)
a.set_xlabel("ρ, slide-drill peak acceleration vs pressure rate allowed\n(negative = more acceleration, fewer pressures)")
a.set_title("A. Same snaps, same season: only the 2025 class is flat", loc="left", fontweight="bold", fontsize=11)
a.text(-.98, 4.75, "Rookie-season snaps are alike across classes (about 450–470),\nand the 2023 and 2024 classes still show the link in 2025.", fontsize=8.8, va="top", color="#333")
for c in (2023, 2024, 2025):
    d = SL[SL.draft_year == c].dropna(subset=[X0])
    b.scatter(d.dur, d[X0], s=30, color=CLS[c], edgecolor="white", lw=.5, alpha=.9, label=f"{c} class (n={len(d)})", zorder=3)
    b.scatter([d.dur.median()], [d[X0].median()], s=150, marker="D", color=CLS[c], edgecolor="k", lw=1.3, zorder=4)
P = R["ol_protocol"]
b.set_xlabel("Length of the recorded slide drill (seconds)"); b.set_ylabel("Slide-drill peak acceleration (yd/s²)")
b.set_title("B. The 2025 slide drill was a shorter, different run", loc="left", fontweight="bold", fontsize=11)
b.legend(frameon=False, loc="lower right", fontsize=9, bbox_to_anchor=(1, .06)); b.text(20.4, 2.75, "Diamonds = class medians", fontsize=8.5, color="#333", va="bottom", ha="right")
b.annotate(f"2025: median {P[2025]['dur_med']:.1f} s, about {P[2025]['peaks_mean']:.1f} side-to-side\nspeed peaks, {P[2025]['lateral_mean']:.0f} yd of lateral travel", xy=(P[2025]["dur_med"] - .8, 3.9), xytext=(9.3, 6.6), fontsize=8.8, color=CLS[2025], arrowprops=dict(arrowstyle="-", color=CLS[2025], lw=1, relpos=(.2, 0)))
b.annotate(f"2023–24: about {(P[2023]['dur_med'] + P[2024]['dur_med']) / 2:.0f} s, {(P[2023]['peaks_mean'] + P[2024]['peaks_mean']) / 2:.1f} speed peaks,\n{(P[2023]['lateral_mean'] + P[2024]['lateral_mean']) / 2:.1f} yd of lateral travel", xy=(17.5, 7.3), xytext=(14.4, 8.55), fontsize=8.8, color="#444")
b.set_ylim(2.6, 9.1); b.set_xlim(9, 20.6)
fig.suptitle("Offensive line: the flat 2025 slide-drill link is not about snaps or season; the 2025 drill was recorded shorter", x=.01, ha="left", fontweight="bold", fontsize=12.5)
footer(fig, f"Filled dots: rookie season. Hollow dots: older class in the 2025 season. Bars: 95% bootstrap CIs. Pass-block snaps 100+ in that season; raw Spearman ρ; no draft slot, pick or round used. "
       f"Panel B: every OL with a slide drill ({', '.join(str(P[c]['n']) for c in (2023, 2024, 2025))}). The other six OL drills ran within {100 * max(1 - R['ol_drill_len_ratio_2025']['other_min'], R['ol_drill_len_ratio_2025']['other_max'] - 1):.0f}% of their 2023–24 length in 2025 "
       f"(the slide drill: {100 * (1 - R['ol_drill_len_ratio_2025']['slide']):.0f}% shorter). Speed peaks count rises and falls of speed in the drill. Why the 2025 drill was shorter is not in the data. "
       f"Even 2025 linemen with 14+ games stay flat (ρ {R['ol_y1_starters_2025']['rho']:+.2f}, n={R['ol_y1_starters_2025']['n']}). All 66 in the original comparison: 2025 vs other classes permutation p {R['ol_class_p']:.3f}.")
fig.tight_layout(rect=(0, .10, 1, .94)); fig.savefig(SAVE / "fig5_ol_slide_reversal.png"); plt.show()
