#!/usr/bin/env python3
"""Social thumbnail for NFL Big Data Bowl 2027 v3 findings.

Renders a 1600x900 (16:9) editorial sports-analytics graphic from 100% real
WR data: n = 62 receivers (2023-25) with a tracked Combine 40 and 20+ regular-
season deep routes (go, post, corner, wheel).

The sample is recomputed live from the competition CSVs via v2/v2_analysis.py
(same pipeline as the v2 writeup). Player names, IDs, and draft slot/pick/round
are never printed or saved. Aggregate verification only.

Output: /workspace/bdb2027/v3/social_thumbnail_v3.png
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image, ImageEnhance

warnings.filterwarnings("ignore", category=RuntimeWarning)

# --------------------------------------------------------------------------- paths
ROOT = Path("/workspace/bdb2027")
V2 = ROOT / "v2"
V3 = ROOT / "v3"
OUT_PNG = V3 / "social_thumbnail_v3.png"
RESULTS_V2 = V2 / "results_v2.json"
ANON_CACHE = Path("/tmp/bdb2027_wr_scatter_anon.csv")  # no IDs/names; reruns only

sys.path.insert(0, str(V2))
from v2_analysis import (  # noqa: E402
    SEED,
    combine_tracking_features,
    find_comp,
    funnel,
    load,
    rank_partial,
    wr_play_speeds,
    wr_table,
)

# --------------------------------------------------------------------------- palette
BG = "#0B132B"
PANEL = "#121A2F"
PANEL_EDGE = "#1E293B"
TITLE = "#F8FAFC"
BLUE = "#38BDF8"
BLUE_PT = "#7DD3FC"
CORAL = "#F97316"
CORAL_PT = "#FDBA74"
SLATE = "#94A3B8"
SLATE_DIM = "#64748B"
GRID = "#243044"
BADGE_LEFT_BG = "#0C1E36"
BADGE_RIGHT_BG = "#23150E"
FOOTER_BG = "#080E1F"
ACCENT_BAR = BLUE

# --------------------------------------------------------------------------- fonts
FONT_ROOT = Path("/usr/share/fonts/truetype/sand-box")
FONTS = {
    "barlow_regular": FONT_ROOT / "google/Barlow Condensed/BarlowCondensed-Regular.ttf",
    "barlow_medium": FONT_ROOT / "google/Barlow Condensed/BarlowCondensed-Medium.ttf",
    "barlow_semibold": FONT_ROOT / "google/Barlow Condensed/BarlowCondensed-SemiBold.ttf",
    "barlow_bold": FONT_ROOT / "google/Barlow Condensed/BarlowCondensed-Bold.ttf",
    "barlow_extrabold": FONT_ROOT / "google/Barlow Condensed/BarlowCondensed-ExtraBold.ttf",
    "ssp_regular": FONT_ROOT / "custom/Source Sans Pro/SourceSansPro-Regular.ttf",
    "ssp_semibold": FONT_ROOT / "custom/Source Sans Pro/SourceSansPro-Semibold.ttf",
    "ssp_bold": FONT_ROOT / "custom/Source Sans Pro/SourceSansPro-Bold.ttf",
}
for p in FONTS.values():
    if not p.exists():
        raise FileNotFoundError(f"Required font missing: {p}")
    fontManager.addfont(str(p))

def fp(key: str, size: float) -> FontProperties:
    return FontProperties(fname=str(FONTS[key]), size=size)


# --------------------------------------------------------------------------- data
ANON_COLS = ["c_top_mph", "sunday_speed_mph", "combine_weight", "combine_height", "draft_year"]


def _residualize(y: pd.Series, controls: pd.DataFrame) -> np.ndarray:
    """OLS residual of y on intercept + numeric controls + draft_year dummies."""
    parts = [np.ones((len(controls), 1))]
    for c in controls.columns:
        v = controls[c]
        if c == "draft_year":
            parts.append(pd.get_dummies(v.astype(str), drop_first=True).to_numpy(float))
        else:
            parts.append(v.to_numpy(float)[:, None])
    X = np.hstack(parts)
    yv = np.asarray(y, float)
    return yv - X @ np.linalg.lstsq(X, yv, rcond=None)[0]


def load_wr_sample() -> pd.DataFrame:
    """Return the n=62 analysis sample with only anonymous analysis columns."""
    if ANON_CACHE.exists():
        d = pd.read_csv(ANON_CACHE)
        if list(d.columns) == ANON_COLS and len(d) == 62 and d.isna().sum().sum() == 0:
            print("Loaded anonymous WR sample from cache (n=62).")
            return d
        ANON_CACHE.unlink()

    print("Recomputing WR sample live from competition CSVs (no names/IDs saved)...")
    comp = find_comp((str(ROOT / "data"), "data", "../data"))
    pl, cr, pp, ct = load(comp)
    feat = combine_tracking_features(ct)
    wr_ids = set(pl.loc[pl.nfl_position == "WR", "nfl_id"])
    plays = wr_play_speeds(comp, wr_ids)
    wr_all = wr_table(pl, cr, pp, feat, plays)
    _fun, wr = funnel(wr_all)
    # Drop the nfl_id index immediately; keep only anonymous analysis columns.
    wr = wr.reset_index(drop=True)[ANON_COLS].copy()
    if wr.isna().any().any():
        raise RuntimeError("Unexpected missing values in the anonymous WR sample.")
    wr.to_csv(ANON_CACHE, index=False)
    print(f"Anonymous WR sample cached (n={len(wr)}).")
    return wr


def verify(wr: pd.DataFrame) -> dict:
    """Recompute headline statistics and check them against results_v2.json."""
    with open(RESULTS_V2) as f:
        published = json.load(f)

    n = len(wr)
    slope = float(np.polyfit(wr.c_top_mph, wr.sunday_speed_mph, 1)[0])
    rho, rho_n, *_ = rank_partial(
        wr, "c_top_mph", "sunday_speed_mph",
        ("draft_year", "combine_weight", "combine_height"),
    )

    # Weight coefficient: Sunday ~ 40 top speed + weight + height + class
    X = np.column_stack([
        np.ones(n),
        wr.c_top_mph.to_numpy(float),
        wr.combine_weight.to_numpy(float),
        wr.combine_height.to_numpy(float),
        pd.get_dummies(wr.draft_year.astype(str), drop_first=True).to_numpy(float),
    ])
    wt_per_10 = float(np.linalg.lstsq(X, wr.sunday_speed_mph.to_numpy(float), rcond=None)[0][2] * 10)

    # Added-variable residuals (weight & Sunday, after height, 40 top speed, class)
    ctrl = wr[["c_top_mph", "combine_height", "draft_year"]]
    wt_resid = _residualize(wr.combine_weight, ctrl)
    sun_resid = _residualize(wr.sunday_speed_mph, ctrl)
    av_per_10 = float(np.linalg.lstsq(
        np.column_stack([np.ones(n), wt_resid]), sun_resid, rcond=None,
    )[0][1] * 10)

    checks = {
        "n": (n, published["funnel"]["both"], 0),
        "slope": (slope, published["slope"]["b"], 1e-8),
        "rho": (rho, published["gate"]["rho"], 1e-8),
        "rho_n": (rho_n, published["gate"]["n"], 0),
        "wt_per_10": (wt_per_10, published["wt_slope10"]["b"], 1e-8),
        "av_per_10": (av_per_10, published["wt_slope10"]["b"], 1e-8),
    }
    for name, (got, exp, tol) in checks.items():
        if abs(got - exp) > tol:
            raise AssertionError(f"Verification failed for {name}: got {got}, expected {exp}")

    # Same-sign checks (reported in the badges; not plotted as numbers per class)
    class_signs = {}
    for year, sub in wr.groupby("draft_year"):
        class_signs[int(year)] = float(np.corrcoef(sub.c_top_mph, sub.sunday_speed_mph)[0, 1])
    if any(v <= 0 for v in class_signs.values()):
        raise AssertionError(f"Left-panel class correlations were not all positive: {class_signs}")

    print("Verified against results_v2.json:")
    print(f"  n={n}  slope={slope:+.4f} mph/mph  size-adjusted ρ={rho:+.4f}")
    print(f"  weight catch={wt_per_10:+.4f} mph per 10 lb  (added-variable slope={av_per_10:+.4f})")
    return {
        "n": n,
        "slope": slope,
        "rho": rho,
        "wt_per_10": wt_per_10,
        "wt_resid": wt_resid,
        "sun_resid": sun_resid,
    }


# --------------------------------------------------------------------------- drawing helpers
def _style_ax(ax, accent: str) -> None:
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(PANEL_EDGE)
        spine.set_linewidth(1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors=SLATE, length=3.5, width=0.8, pad=4,
                   top=False, right=False, labeltop=False, labelright=False)
    ax.grid(True, color=GRID, linewidth=0.7, alpha=1.0)
    ax.set_axisbelow(True)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontproperties(fp("ssp_regular", 11))
        lab.set_color(SLATE)


def _label(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, fontproperties=fp("ssp_semibold", 12), color=SLATE, labelpad=8)
    ax.set_ylabel(ylabel, fontproperties=fp("ssp_semibold", 11.5), color=SLATE, labelpad=8)


def _badge(fig, x0, y0, w, h, title, sub, accent, face) -> None:
    """Rounded callout badge in figure coordinates (no overlap with scatter)."""
    axb = fig.add_axes([x0, y0, w, h], facecolor="none")
    axb.set_xlim(0, 1)
    axb.set_ylim(0, 1)
    axb.axis("off")
    patch = FancyBboxPatch(
        (0.0, 0.02), 1.0, 0.96,
        boxstyle="round,pad=0.012,rounding_size=0.10",
        facecolor=face,
        edgecolor=accent,
        linewidth=1.6,
        transform=axb.transAxes,
        clip_on=False,
        mutation_aspect=0.55,
    )
    axb.add_patch(patch)
    # Left accent bar, inset so it sits inside the rounded rect.
    axb.add_patch(Rectangle(
        (0.012, 0.10), 0.018, 0.80,
        facecolor=accent, edgecolor="none",
        transform=axb.transAxes, clip_on=False, zorder=3,
    ))
    axb.text(
        0.055, 0.60, title,
        fontproperties=fp("barlow_extrabold", 18.5),
        color=accent, va="center", ha="left", transform=axb.transAxes, zorder=4,
    )
    axb.text(
        0.055, 0.26, sub,
        fontproperties=fp("ssp_regular", 10.2),
        color=TITLE, va="center", ha="left", transform=axb.transAxes, zorder=4,
    )


def render(wr: pd.DataFrame, stats: dict) -> None:
    # Render at 2x (3200x1800) then Lanczos-downscale to 1600x900 for crisp type.
    fig = plt.figure(figsize=(16, 9), dpi=200, facecolor=BG)

    # Top accent bar
    fig.add_artist(Rectangle((0, 0.985), 1, 0.015, transform=fig.transFigure,
                             facecolor=ACCENT_BAR, edgecolor="none", zorder=10))

    # Footer strip
    fig.add_artist(Rectangle((0, 0), 1, 0.078, transform=fig.transFigure,
                             facecolor=FOOTER_BG, edgecolor="none", zorder=1))
    fig.add_artist(Rectangle((0, 0.078), 1, 0.0035, transform=fig.transFigure,
                             facecolor="#1E293B", edgecolor="none", zorder=2))

    # ---- header
    fig.text(
        0.04, 0.945,
        "NFL BIG DATA BOWL 2027    ·    10 Hz COMBINE TO GAME TRACKING",
        fontproperties=fp("barlow_semibold", 13),
        color=SLATE, ha="left", va="center", zorder=5,
    )
    fig.text(
        0.04, 0.875,
        "The Combine Works, but Read It Right",
        fontproperties=fp("barlow_extrabold", 36),
        color=TITLE, ha="left", va="center", zorder=5,
    )
    fig.text(
        0.04, 0.812,
        "Speed carries straight to Sunday—until body weight gets in the way",
        fontproperties=fp("ssp_regular", 16),
        color=SLATE, ha="left", va="center", zorder=5,
    )

    # Hairline under header
    fig.add_artist(Rectangle((0.04, 0.778), 0.92, 0.0022, transform=fig.transFigure,
                             facecolor="#1E293B", edgecolor="none", zorder=2))

    # ---- callout badges (above the charts, never on top of points)
    _badge(
        fig, 0.045, 0.690, 0.435, 0.078,
        "+0.67 mph on Sunday per Combine mph",
        "rho = +0.58    ·    n = 62    ·    holds in all 3 draft classes & out of sample",
        BLUE, BADGE_LEFT_BG,
    )
    _badge(
        fig, 0.520, 0.690, 0.435, 0.078,
        "−0.20 mph per extra 10 lb",
        "same direction in all 3 classes    ·    mirrors DL first-step weight catch",
        CORAL, BADGE_RIGHT_BG,
    )

    # ---- chart axes
    ax1 = fig.add_axes([0.078, 0.148, 0.382, 0.522])
    ax2 = fig.add_axes([0.553, 0.148, 0.382, 0.522])

    # Subtle rounded panel behind each chart (slightly larger than the axes)
    for box in ((0.045, 0.112, 0.435, 0.568), (0.520, 0.112, 0.435, 0.568)):
        fig.add_artist(FancyBboxPatch(
            (box[0], box[1]), box[2], box[3],
            boxstyle="round,pad=0.006,rounding_size=0.012",
            facecolor=PANEL, edgecolor=PANEL_EDGE, linewidth=1.0,
            transform=fig.transFigure, zorder=0,
        ))

    # ========== LEFT: Combine 40 top speed vs Sunday deep-route speed
    x = wr.c_top_mph.to_numpy(float)
    y = wr.sunday_speed_mph.to_numpy(float)
    xs = np.linspace(x.min(), x.max(), 80)
    coef = np.polyfit(x, y, 1)
    rng = np.random.default_rng(SEED)
    band = np.array([
        np.polyval(np.polyfit(x[i], y[i], 1), xs)
        for i in (rng.integers(0, len(x), len(x)) for _ in range(1000))
    ])
    lo, hi = np.percentile(band, [2.5, 97.5], axis=0)

    ax1.fill_between(xs, lo, hi, color=BLUE, alpha=0.16, linewidth=0, zorder=1)
    ax1.plot(xs, np.polyval(coef, xs), color=BLUE, lw=2.8, solid_capstyle="round", zorder=3)
    ax1.scatter(
        x, y, s=62, color=BLUE_PT, edgecolors=BG, linewidths=0.7,
        alpha=0.92, zorder=4,
    )
    # Comfortable padding so points and the CI band don't kiss the frame
    xpad = (x.max() - x.min()) * 0.10
    ypad = (y.max() - y.min()) * 0.12
    ax1.set_xlim(x.min() - xpad, x.max() + xpad)
    ax1.set_ylim(y.min() - ypad, y.max() + ypad)
    _style_ax(ax1, BLUE)
    _label(ax1, "Combine 40 top speed (mph)", "Sunday deep-route speed  (mph)")

    # ========== RIGHT: added-variable (partial residual) plot
    wr_x = stats["wt_resid"]
    wr_y = stats["sun_resid"]
    xs2 = np.linspace(wr_x.min(), wr_x.max(), 80)
    coef2 = np.polyfit(wr_x, wr_y, 1)

    ax2.axhline(0, color=SLATE_DIM, lw=0.9, ls="--", zorder=1, alpha=0.7)
    ax2.axvline(0, color=SLATE_DIM, lw=0.9, ls="--", zorder=1, alpha=0.7)
    ax2.plot(xs2, np.polyval(coef2, xs2), color=CORAL, lw=9.0, alpha=0.30, solid_capstyle="round", zorder=3)
    ax2.plot(xs2, np.polyval(coef2, xs2), color=CORAL, lw=2.8, solid_capstyle="round", zorder=4)
    ax2.scatter(
        wr_x, wr_y, s=62, color=CORAL_PT, edgecolors=BG, linewidths=0.7,
        alpha=0.92, zorder=5,
    )
    xpad2 = (wr_x.max() - wr_x.min()) * 0.10
    ypad2 = (wr_y.max() - wr_y.min()) * 0.12
    ax2.set_xlim(wr_x.min() - xpad2, wr_x.max() + xpad2)
    ax2.set_ylim(wr_y.min() - ypad2, wr_y.max() + ypad2)
    _style_ax(ax2, CORAL)
    _label(
        ax2,
        "Weight (lb), adjusted for height & 40 top speed",
        "Sunday speed\nresidual (mph)",
    )

    # ---- footer (one concise line, as specified)
    fig.text(
        0.50, 0.039,
        "Also inside:  DL 10-yd split  →  first-second rush speed lead (+0.40)"
        "     ·     OL 5-yd slide drill (2023–24)"
        "     ·     Data: NFL Big Data Bowl 2027 (CC BY-NC 4.0)",
        fontproperties=fp("ssp_regular", 10.2),
        color=SLATE, ha="center", va="center", zorder=5,
    )

    tmp = Path("/tmp/bdb2027_social_thumbnail_2x.png")
    fig.savefig(tmp, dpi=200, facecolor=BG, edgecolor="none")
    plt.close(fig)

    im = Image.open(tmp).convert("RGB")
    if im.size != (3200, 1800):
        raise RuntimeError(f"Unexpected 2x size {im.size}; expected (3200, 1800)")
    out = im.resize((1600, 900), Image.Resampling.LANCZOS)
    out = ImageEnhance.Sharpness(out).enhance(1.12)
    out.save(OUT_PNG, "PNG", dpi=(200, 200), optimize=True)
    tmp.unlink(missing_ok=True)
    print(f"Wrote {OUT_PNG}  size={out.size}  dpi=200")


def main() -> None:
    wr = load_wr_sample()
    stats = verify(wr)
    render(wr, stats)


if __name__ == "__main__":
    main()
