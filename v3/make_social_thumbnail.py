#!/usr/bin/env python3
"""Social thumbnail for NFL Big Data Bowl 2027 v3 findings.

Renders a 1600x900 (16:9) editorial sports-analytics graphic from 100% real
WR data: n = 62 receivers (2023-25) with a tracked Combine 40 and 20+ regular-
season deep routes (go, post, corner, wheel).

The sample is recomputed live from the competition CSVs via v2/v2_analysis.py
(same pipeline as the v2 writeup). Player names, IDs, and draft slot/pick/round
are never printed or saved. Aggregate verification only.

Outputs:
    /workspace/bdb2027/v3/social_thumbnail_v3.png (1600x900, 16:9)
    /workspace/bdb2027/v3/kaggle_thumbnail_2x1.png (1120x560, 2:1, Kaggle card)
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
OUT_KAGGLE = V3 / "kaggle_thumbnail_2x1.png"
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
GREEN = "#22C55E"
GREEN_PT = "#4ADE80"
RED = "#EF4444"
RED_PT = "#F87171"
SLATE = "#94A3B8"
SLATE_DIM = "#64748B"
GRID = "#243044"
BADGE_LEFT_BG = "#0A1F14"
BADGE_RIGHT_BG = "#1F0C0C"
FOOTER_BG = "#080E1F"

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


def _label(ax, xlabel: str, ylabel: str, labelpad: float = 10) -> None:
    ax.set_xlabel(xlabel, fontproperties=fp("ssp_semibold", 12), color=SLATE, labelpad=labelpad)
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


def _top_stripe(fig) -> None:
    """Full-width green-to-red accent stripe (extends cleanly across the figure)."""
    axb = fig.add_axes([0.0, 0.985, 1.0, 0.015])
    axb.set_axis_off()
    # Green → soft white → red, so the stripe matches both panels.
    grad = np.linspace(0, 1, 512).reshape(1, -1)
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "bdb_stripe", ["#22C55E", "#86EFAC", "#F8FAFC", "#FCA5A5", "#EF4444"],
    )
    axb.imshow(grad, aspect="auto", cmap=cmap, extent=[0, 1, 0, 1], interpolation="bicubic")
    axb.set_xlim(0, 1)
    axb.set_ylim(0, 1)


def _bootstrap_band(x: np.ndarray, y: np.ndarray, xs: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coef = np.polyfit(x, y, 1)
    rng = np.random.default_rng(seed)
    band = np.array([
        np.polyval(np.polyfit(x[i], y[i], 1), xs)
        for i in (rng.integers(0, len(x), len(x)) for _ in range(1000))
    ])
    lo, hi = np.percentile(band, [2.5, 97.5], axis=0)
    return np.polyval(coef, xs), lo, hi


def _save_png(fig, dest: Path, size: tuple[int, int]) -> None:
    tmp = Path(f"/tmp/bdb2027_{dest.stem}_hires.png")
    fig.savefig(tmp, dpi=200, facecolor=BG, edgecolor="none")
    plt.close(fig)
    im = Image.open(tmp).convert("RGB")
    src_aspect = im.size[0] / im.size[1]
    dest_aspect = size[0] / size[1]
    if abs(src_aspect - dest_aspect) > 1e-6:
        raise RuntimeError(f"Aspect mismatch: rendered {im.size} vs target {size}")
    if im.size[0] < size[0] or im.size[1] < size[1]:
        raise RuntimeError(f"Rendered {im.size} is smaller than target {size}")
    out = im.resize(size, Image.Resampling.LANCZOS)
    out = ImageEnhance.Sharpness(out).enhance(1.12)
    out.save(dest, "PNG", dpi=(200, 200), optimize=True)
    tmp.unlink(missing_ok=True)
    print(f"Wrote {dest}  size={out.size}  from {im.size}  dpi=200")


def render(wr: pd.DataFrame, stats: dict, kind: str = "social") -> None:
    """Render the social 16:9 thumbnail or the Kaggle 2:1 card on the same navy field."""
    if kind == "social":
        # 16:9 at 2x (3200x1800) then Lanczos-downscale to 1600x900.
        figsize = (16.0, 9.0)
        dest = OUT_PNG
        out_size = (1600, 900)
        footer_h = 0.078
        # Extra gap above the footer so x-axis descenders never kiss the bar.
        panel_box_y = 0.128
        axes_y, axes_h = 0.172, 0.498
        badge_y, badge_h = 0.690, 0.078
        header = (0.945, 0.875, 0.812)
        hairline_y = 0.778
        footer_text_y = 0.039
        xlabel_pad = 11
        title_size, sub_size = 36, 16
    elif kind == "kaggle":
        # Native 2:1 at 2x (2240x1120) then Lanczos-downscale to 1120x560.
        # Zero cropping: the full composition is drawn on #0B132B, stripe across all 1120 px.
        figsize = (16.0, 8.0)
        dest = OUT_KAGGLE
        out_size = (1120, 560)
        footer_h = 0.092
        panel_box_y = 0.148
        axes_y, axes_h = 0.198, 0.455
        badge_y, badge_h = 0.672, 0.082
        header = (0.938, 0.862, 0.798)
        hairline_y = 0.762
        footer_text_y = 0.046
        xlabel_pad = 12
        title_size, sub_size = 34, 15
    else:
        raise ValueError(f"Unknown render kind: {kind}")

    fig = plt.figure(figsize=figsize, dpi=200, facecolor=BG)
    _top_stripe(fig)

    # Footer strip (full width)
    fig.add_artist(Rectangle((0, 0), 1, footer_h, transform=fig.transFigure,
                             facecolor=FOOTER_BG, edgecolor="none", zorder=1))
    fig.add_artist(Rectangle((0, footer_h), 1, 0.0035, transform=fig.transFigure,
                             facecolor="#1E293B", edgecolor="none", zorder=2))

    # ---- header
    fig.text(
        0.04, header[0],
        "NFL BIG DATA BOWL 2027    ·    10 Hz COMBINE TO GAME TRACKING",
        fontproperties=fp("barlow_semibold", 13),
        color=SLATE, ha="left", va="center", zorder=5,
    )
    fig.text(
        0.04, header[1],
        "The Combine Works, but Read It Right",
        fontproperties=fp("barlow_extrabold", title_size),
        color=TITLE, ha="left", va="center", zorder=5,
    )
    fig.text(
        0.04, header[2],
        "Speed carries straight to Sunday—until body weight gets in the way",
        fontproperties=fp("ssp_regular", sub_size),
        color=SLATE, ha="left", va="center", zorder=5,
    )

    fig.add_artist(Rectangle((0.04, hairline_y), 0.92, 0.0022, transform=fig.transFigure,
                             facecolor="#1E293B", edgecolor="none", zorder=2))

    _badge(
        fig, 0.045, badge_y, 0.435, badge_h,
        "+0.67 mph on Sunday per Combine mph",
        "rho = +0.58    ·    n = 62    ·    holds in all 3 draft classes & out of sample",
        GREEN, BADGE_LEFT_BG,
    )
    _badge(
        fig, 0.520, badge_y, 0.435, badge_h,
        "−0.20 mph per extra 10 lb",
        "same direction in all 3 classes    ·    mirrors DL first-step weight catch",
        RED, BADGE_RIGHT_BG,
    )

    ax1 = fig.add_axes([0.078, axes_y, 0.382, axes_h])
    ax2 = fig.add_axes([0.553, axes_y, 0.382, axes_h])

    panel_h = (axes_y + axes_h + 0.010) - panel_box_y
    for box in ((0.045, panel_box_y, 0.435, panel_h), (0.520, panel_box_y, 0.435, panel_h)):
        fig.add_artist(FancyBboxPatch(
            (box[0], box[1]), box[2], box[3],
            boxstyle="round,pad=0.006,rounding_size=0.012",
            facecolor=PANEL, edgecolor=PANEL_EDGE, linewidth=1.0,
            transform=fig.transFigure, zorder=0,
        ))

    # ========== LEFT: Combine 40 top speed vs Sunday deep-route speed (green)
    x = wr.c_top_mph.to_numpy(float)
    y = wr.sunday_speed_mph.to_numpy(float)
    xs = np.linspace(x.min(), x.max(), 80)
    fit, lo, hi = _bootstrap_band(x, y, xs, SEED)

    ax1.fill_between(xs, lo, hi, color=GREEN, alpha=0.16, linewidth=0, zorder=1)
    ax1.plot(xs, fit, color=GREEN, lw=2.8, solid_capstyle="round", zorder=3)
    ax1.scatter(
        x, y, s=62, color=GREEN_PT, edgecolors=BG, linewidths=0.7,
        alpha=0.92, zorder=4,
    )
    xpad = (x.max() - x.min()) * 0.10
    ypad = (y.max() - y.min()) * 0.12
    ax1.set_xlim(x.min() - xpad, x.max() + xpad)
    ax1.set_ylim(y.min() - ypad, y.max() + ypad)
    _style_ax(ax1, GREEN)
    _label(ax1, "Combine 40 top speed (mph)", "Sunday deep-route speed  (mph)", labelpad=xlabel_pad)

    # ========== RIGHT: added-variable (partial residual) plot (red)
    wr_x = np.asarray(stats["wt_resid"], float)
    wr_y = np.asarray(stats["sun_resid"], float)
    xs2 = np.linspace(wr_x.min(), wr_x.max(), 80)
    fit2, lo2, hi2 = _bootstrap_band(wr_x, wr_y, xs2, SEED)

    ax2.axhline(0, color=SLATE_DIM, lw=0.9, ls="--", zorder=1, alpha=0.7)
    ax2.axvline(0, color=SLATE_DIM, lw=0.9, ls="--", zorder=1, alpha=0.7)
    ax2.fill_between(xs2, lo2, hi2, color=RED, alpha=0.16, linewidth=0, zorder=2)
    ax2.plot(xs2, fit2, color=RED, lw=9.0, alpha=0.28, solid_capstyle="round", zorder=3)
    ax2.plot(xs2, fit2, color=RED, lw=2.8, solid_capstyle="round", zorder=4)
    ax2.scatter(
        wr_x, wr_y, s=62, color=RED_PT, edgecolors=BG, linewidths=0.7,
        alpha=0.92, zorder=5,
    )
    xpad2 = (wr_x.max() - wr_x.min()) * 0.10
    ypad2 = (wr_y.max() - wr_y.min()) * 0.12
    ax2.set_xlim(wr_x.min() - xpad2, wr_x.max() + xpad2)
    ax2.set_ylim(wr_y.min() - ypad2, wr_y.max() + ypad2)
    _style_ax(ax2, RED)
    _label(
        ax2,
        "Weight (lb), adjusted for height & 40 top speed",
        "Sunday speed\nresidual (mph)",
        labelpad=xlabel_pad,
    )

    fig.text(
        0.50, footer_text_y,
        "Also inside:  DL 10-yd split  →  first-second rush speed lead (+0.40)"
        "     ·     OL 5-yd slide drill (2023–24)"
        "     ·     Data: NFL Big Data Bowl 2027 (CC BY-NC 4.0)",
        fontproperties=fp("ssp_regular", 10.2 if kind == "social" else 9.6),
        color=SLATE, ha="center", va="center", zorder=5,
    )

    _save_png(fig, dest, out_size)


def main() -> None:
    wr = load_wr_sample()
    stats = verify(wr)
    render(wr, stats, kind="social")
    render(wr, stats, kind="kaggle")


if __name__ == "__main__":
    main()
