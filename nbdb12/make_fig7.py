"""Figure 7: old whole-drill vs protocol-adjusted first push-off metric, by class, vs pressures allowed. Reads nbdb12/out/results_nbdb12.json (aggregates only)."""
import json, textwrap
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = json.load(open("nbdb12/out/results_nbdb12.json")); S = json.load(open("nbdb12/out/supplement_nbdb12.json"))
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "figure.dpi": 110, "savefig.dpi": 150})
CLS = {2023: "#009E73", 2024: "#E69F00", 2025: "#7570B3"}; BLUE, GREY = "#0072B2", "#8a8a8a"
def footer(fig, text): fig.text(.01, .01, "\n".join(textwrap.wrap(text, int(fig.get_size_inches()[0] * 17))), fontsize=7.5, color="#444", va="bottom")
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.25, 1]})
A = R["assoc"]; rows = []
for key, name in (("V0", "Old: whole-drill peak acceleration"), ("V1", "Adjusted: first push-off peak acceleration")):
    rows.append((name, None, None, True))
    for c in ("2023", "2024", "2025"): rows.append((f"{c} class", A[key]["by_class_raw"][c], int(c), False))
    rows.append(("All three classes (size-adjusted)", A[key]["pooled_size_adj"], None, False))
y = 11.0; ys = []
for name, r, c, hdr in rows:
    if hdr:
        a.text(-1.02, y, name, fontweight="bold", fontsize=10, va="center"); y -= .75; continue
    col = CLS[c] if c else "#333"
    a.plot([r["lo"], r["hi"]], [y, y], color=col, lw=2.6, solid_capstyle="round", zorder=2)
    a.scatter([r["rho"]], [y], s=95 if c else 120, marker="o" if c else "D", color=col, zorder=3, edgecolor="white" if c else "k", linewidth=1)
    nd = "  NOT DETECTED (low power)" if r["p"] >= 0.05 else ""
    a.text(.70, y, f"{r['rho']:+.2f}  (n={r['n']}, MDE {r['mde']:.2f}){nd}" if nd else f"{r['rho']:+.2f}  (n={r['n']})", va="center", fontsize=8.4)
    ys.append((y, name)); y -= .85 if not c is None or True else .85
    if name.startswith("All"): y -= .9
a.set_yticks([v for v, _ in ys]); a.set_yticklabels([n for _, n in ys], fontsize=9.2); a.axvline(0, color="k", ls=":", lw=.9)
a.set_xlim(-1.02, 1.95); a.set_ylim(y + .2, 11.8); a.grid(axis="y", alpha=0)
a.axhspan(ys[2][0] - .4, ys[2][0] + .4, color=CLS[2025], alpha=.07, zorder=0); a.axhspan(ys[6][0] - .4, ys[6][0] + .4, color=CLS[2025], alpha=.07, zorder=0)
a.set_xlabel("ρ, slide-drill metric vs pressure rate allowed (career, 100+ pass-block snaps)\n(negative = more acceleration, fewer pressures)")
a.set_title("A. The pressures link does not carry over", loc="left", fontweight="bold", fontsize=11)
# panel B: offset of the 2025 class versus the 2023-24 average, in standard deviations
D = R["dist"]; items = [("V0", "Old: whole drill"), ("V3", f"Same {R['common_window_s']:.1f}-s window\nfor every class"), ("V1", "Adjusted: first\npush-off only")]
for i, (k, lab) in enumerate(items[::-1]):
    d = D[k]["all_slide_linemen"]; yy = i
    col = CLS[2025] if k != "V1" else BLUE
    b.plot([d["offset_lo"], d["offset_hi"]], [yy, yy], color=col, lw=3, solid_capstyle="round"); b.scatter([d["offset_sd"]], [yy], s=120, color=col, edgecolor="white", zorder=3)
    b.text(.38, yy + .08, f"{d['offset_sd']:+.2f} SD", va="center", fontsize=9.5, fontweight="bold", color=col)
    b.text(.38, yy - .22, f"2025 mean {d['mean']['2025']:.2f} vs {d['mean']['2023']:.2f} / {d['mean']['2024']:.2f}", va="center", fontsize=7.8, color="#444")
b.set_yticks(range(3)); b.set_yticklabels([l for _, l in items[::-1]], fontsize=9.3); b.axvline(0, color="k", ls=":", lw=.9)
b.set_xlim(-2.0, 1.6); b.set_ylim(-.6, 2.95); b.grid(axis="y", alpha=0)
b.set_xlabel("2025 class vs average of 2023 and 2024, in standard deviations\n(0 = same typical value; all linemen with a slide drill)")
b.set_title("B. The 2025 gap closes…", loc="left", fontweight="bold", fontsize=11)
b.text(-1.95, 2.92, "…but by measuring a different part of the drill: the old peak\nnever happens in the first push-off (0 of 120 linemen).", fontsize=8.6, va="top", color="#333")
fig.suptitle("Offensive line: lining up the 2025 slide drill erases the gap in the numbers but does not bring back the pressures link", x=.01, ha="left", fontweight="bold", fontsize=12.5)
p, q = A["V1"]["pooled_size_adj"], A["V0"]["pooled_size_adj"]
footer(fig, f"Panel A: bars are 95% bootstrap CIs, raw Spearman ρ within class (same basis as Figure 5) and size-adjusted (class, role, weight, height) for the all-class row; Combine class only, no draft slot, pick or round used. "
       f"MDE = smallest |ρ| detectable 80% of the time at this n. First push-off = from movement onset to the first speed peak or first change of direction; common window = first {R['common_window_s']:.1f} s after movement onset. "
       f"{R['variants_tried']} versions were tried (first push-off acceleration was picked in advance as the primary); after correcting for the {R['variants_tried'] - 1} new ones (BH), only the common-window and percentile versions of the whole drill hold up, and in both the 2025 class stays flat. One recorded attempt per lineman, so rep-to-rep reliability cannot be checked directly. Jerk (rate of change of acceleration) was too noisy to use.")
fig.tight_layout(rect=(0, .13, 1, .94)); fig.savefig("kaggle_upload/writeup_v3/figs/fig7_ol_slide_adjusted.png"); print("saved")
