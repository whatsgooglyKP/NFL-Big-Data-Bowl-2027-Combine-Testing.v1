#!/usr/bin/env python3
"""Render the NFL Big Data Bowl 2027 1080p demo video.

Outputs (under /workspace/bdb2027/v3/):
  bdb2027_demo_video.mp4         — H.264 yuv420p + AAC (en-US-AndrewNeural)
  bdb2027_demo_video_silent.mp4  — same picture, no audio
  demo_keyframes/sceneN.png      — one QA still per scene

Every printed statistic is taken from v3/writeup_for_kaggle_v3.md.
Player names, IDs, and draft slot / pick / round are never used or shown.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

# --------------------------------------------------------------------------- paths
ROOT = Path("/workspace/bdb2027")
V2 = ROOT / "v2"
V3 = ROOT / "v3"
FIGS = ROOT / "kaggle_upload" / "writeup_v3" / "figs"
ANON_CACHE = Path("/tmp/bdb2027_wr_scatter_anon.csv")
AUDIO_DIR = Path("/tmp/bdb2027_demo_audio")
BUILD = Path("/tmp/bdb2027_demo_build")
OUT_VO = V3 / "bdb2027_demo_video.mp4"
OUT_SILENT = V3 / "bdb2027_demo_video_silent.mp4"
KEYDIR = V3 / "demo_keyframes"

# --------------------------------------------------------------------------- picture
W, H, FPS = 1920, 1080, 30
BG = "#0B132B"
BG_RGB = (11, 19, 43)
PANEL = "#121A2F"
PANEL_EDGE = "#1E293B"
TITLE = "#F8FAFC"
TITLE_RGB = (248, 250, 252)
GREEN = "#22C55E"
GREEN_PT = "#4ADE80"
GREEN_RGB = (34, 197, 94)
GREEN_PT_RGB = (74, 222, 128)
RED = "#EF4444"
RED_PT = "#F87171"
RED_RGB = (239, 68, 68)
RED_PT_RGB = (248, 113, 113)
SLATE = "#94A3B8"
SLATE_RGB = (148, 163, 184)
SLATE_DIM = "#64748B"
SLATE_DIM_RGB = (100, 116, 139)
GRID = "#243044"
BADGE_GREEN_BG = "#0A1F14"
BADGE_RED_BG = "#1F0C0C"
BADGE_NAVY = "#0E1630"
FOOTER_BG = "#080E1F"
WHITE = "#FFFFFF"
HAIR = "#1E293B"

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

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(key: str, size: int) -> ImageFont.FreeTypeFont:
    k = (key, int(size))
    if k not in _FONT_CACHE:
        _FONT_CACHE[k] = ImageFont.truetype(str(FONTS[key]), int(size))
    return _FONT_CACHE[k]


def mfp(key: str, size: float) -> FontProperties:
    return FontProperties(fname=str(FONTS[key]), size=size)


# --------------------------------------------------------------------------- timing (seconds). Pads are silence after each VO clip.
# Measured from en-US-AndrewNeural at -5%. Probed again at runtime if files exist.
AUDIO_FALLBACK = {1: 13.032, 2: 14.376, 3: 14.424, 4: 15.792, 5: 15.408, 6: 16.104}
PREROLL = {1: 0.80, 2: 0.00, 3: 0.00, 4: 0.00, 5: 0.00, 6: 0.00}
TAIL = {1: 0.50, 2: 0.60, 3: 0.60, 4: 0.60, 5: 0.60, 6: 0.80}

VO_TEXT = {
    1: "Scouts still argue whether the Combine matters on Sunday. We linked ten-hertz Combine tracking directly to regular-season game tracking — receivers, defensive line, offensive line, and defensive backs.",
    2: "For receivers, tracked forty top speed carries straight to Sunday deep-route speed: plus point six seven miles an hour for every Combine mile an hour. Sixty-two players. It holds in all three draft classes, and out of sample.",
    3: "But here's the catch. Holding forty speed and height equal, every extra ten pounds still costs two-tenths of a mile an hour on Sunday deep routes — in all three classes. Same forty time, different weight: not the same Sunday receiver.",
    4: "Defensive linemen show the same pattern on the first step. The ten-yard split tracks first-second pass-rush speed — seventy-two linemen, both edge and interior. Heavier linemen still lose a step at the same split. Our strongest cross-position lead.",
    5: "Where samples are smaller — the offensive line, the secondary — or drills are noisy, we don't chase the noise. We report not detected, low power, with the smallest effect the sample could reliably see. Only two links beat a best-of-N luck check.",
    6: "Three takeaways. Grade deep speed from the tracked forty, and shade heavier players below their times. Pay for a vertical threat, not yards per route. Re-test the line leads on the next class. The Combine works — read it through position and body size.",
}

VOICE = "en-US-AndrewNeural"
RATE = "-5%"


def probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        text=True,
    ).strip()
    return float(out)


def ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * t)


def clamp01(t: float) -> float:
    return min(max(t, 0.0), 1.0)


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgba(h: str, a: int) -> tuple[int, int, int, int]:
    r, g, b = hex_rgb(h)
    return r, g, b, a


# --------------------------------------------------------------------------- data (anonymous WR sample only)
ANON_COLS = ["c_top_mph", "sunday_speed_mph", "combine_weight", "combine_height", "draft_year"]


def _residualize(y: pd.Series, controls: pd.DataFrame) -> np.ndarray:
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
    if ANON_CACHE.exists():
        d = pd.read_csv(ANON_CACHE)
        if list(d.columns) == ANON_COLS and len(d) == 62 and d.isna().sum().sum() == 0:
            return d
    sys.path.insert(0, str(V2))
    from v2_analysis import (  # type: ignore
        combine_tracking_features, find_comp, funnel, load, wr_play_speeds, wr_table,
    )
    comp = find_comp((str(ROOT / "data"), "data", "../data"))
    pl, cr, pp, ct = load(comp)
    feat = combine_tracking_features(ct)
    wr_ids = set(pl.loc[pl.nfl_position == "WR", "nfl_id"])
    plays = wr_play_speeds(comp, wr_ids)
    wr_all = wr_table(pl, cr, pp, feat, plays)
    _fun, wr = funnel(wr_all)
    wr = wr.reset_index(drop=True)[ANON_COLS].copy()
    if wr.isna().any().any():
        raise RuntimeError("Unexpected missing values in the anonymous WR sample.")
    wr.to_csv(ANON_CACHE, index=False)
    return wr


def wr_stats(wr: pd.DataFrame) -> dict:
    n = len(wr)
    slope = float(np.polyfit(wr.c_top_mph, wr.sunday_speed_mph, 1)[0])
    X = np.column_stack([
        np.ones(n),
        wr.c_top_mph.to_numpy(float),
        wr.combine_weight.to_numpy(float),
        wr.combine_height.to_numpy(float),
        pd.get_dummies(wr.draft_year.astype(str), drop_first=True).to_numpy(float),
    ])
    wt_per_10 = float(np.linalg.lstsq(X, wr.sunday_speed_mph.to_numpy(float), rcond=None)[0][2] * 10)
    ctrl = wr[["c_top_mph", "combine_height", "draft_year"]]
    wt_resid = _residualize(wr.combine_weight, ctrl)
    sun_resid = _residualize(wr.sunday_speed_mph, ctrl)
    if n != 62:
        raise AssertionError(f"Expected n=62, got {n}")
    if abs(slope - 0.67) > 0.02:
        raise AssertionError(f"Slope {slope} is not the published +0.67")
    if abs(wt_per_10 - (-0.20)) > 0.02:
        raise AssertionError(f"Weight slope {wt_per_10} is not the published -0.20")
    return {
        "n": n,
        "slope": slope,
        "wt_per_10": wt_per_10,
        "wt_resid": wt_resid,
        "sun_resid": sun_resid,
    }


def _bootstrap_band(x: np.ndarray, y: np.ndarray, xs: np.ndarray, seed: int = 2027) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coef = np.polyfit(x, y, 1)
    rng = np.random.default_rng(seed)
    band = np.array([
        np.polyval(np.polyfit(x[i], y[i], 1), xs)
        for i in (rng.integers(0, len(x), len(x)) for _ in range(800))
    ])
    lo, hi = np.percentile(band, [2.5, 97.5], axis=0)
    return np.polyval(coef, xs), lo, hi


# --------------------------------------------------------------------------- matplotlib chart layers
def _style_ax(ax) -> None:
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(PANEL_EDGE)
        spine.set_linewidth(1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors=SLATE, length=8, width=1.1, pad=8,
                   top=False, right=False, labelsize=28)
    ax.grid(True, color=GRID, linewidth=1.1)
    ax.set_axisbelow(True)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontproperties(mfp("ssp_regular", 28))
        lab.set_color(SLATE)


def _fig_to_image(fig, pw: int, ph: int) -> Image.Image:
    canvas = fig.canvas
    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba())
    im = Image.fromarray(buf)
    if im.size != (pw, ph):
        im = im.resize((pw, ph), Image.Resampling.LANCZOS)
    plt.close(fig)
    return im.convert("RGBA")


def _data_to_px(ax, fig, x, y, ph: int):
    disp = ax.transData.transform(np.column_stack([np.asarray(x, float), np.asarray(y, float)]))
    # canvas height in display coords
    canvas_h = fig.canvas.get_width_height()[1]
    px = disp[:, 0]
    py = canvas_h - disp[:, 1]
    # scale if canvas != target (shouldn't if dpi/figsize match)
    cw, ch = fig.canvas.get_width_height()
    return px, py, cw, ch


class ScatterLayer:
    """Pre-rendered axes plus pixel coordinates for an animated reveal."""

    def __init__(self, bg: Image.Image, pts: np.ndarray, line: np.ndarray,
                 band: np.ndarray, accent: str, point: str, scale: float):
        self.bg = bg
        self.pts = pts  # (n, 2) in bg-pixel space
        self.line = line
        self.band = band  # (M, 2) closed polygon in bg-pixel space
        self.accent = accent
        self.point = point
        self.scale = scale  # 2.0 if rendered at 2x

    def render(self, pt_frac: float, band_frac: float, line_frac: float, dest_w: int, dest_h: int) -> Image.Image:
        im = self.bg.copy()
        overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        scale = self.scale
        if band_frac > 0.01 and len(self.band) >= 3:
            alpha = int(90 * clamp01(band_frac))
            color = rgba(self.accent, alpha)
            d.polygon([tuple(map(float, p)) for p in self.band], fill=color)
        n = int(round(clamp01(pt_frac) * len(self.pts)))
        r = 7.0 * scale
        halo = 11.0 * scale
        acc = rgba(self.accent, 70)
        fill = hex_rgb(self.point) + (255,)
        stroke = hex_rgb(self.accent) + (220,)
        for i in range(n):
            x, y = float(self.pts[i, 0]), float(self.pts[i, 1])
            d.ellipse((x - halo, y - halo, x + halo, y + halo), fill=acc)
            d.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=stroke, width=max(1, int(scale)))
        if line_frac > 0.01:
            k = max(2, int(round(clamp01(line_frac) * len(self.line))))
            pts = [tuple(map(float, p)) for p in self.line[:k]]
            # soft under-stroke
            d.line(pts, fill=rgba(self.accent, 120), width=int(8 * scale), joint="curve")
            d.line(pts, fill=hex_rgb(self.accent) + (255,), width=int(4.2 * scale), joint="curve")
        im = Image.alpha_composite(im, overlay)
        if im.size != (dest_w, dest_h):
            im = im.resize((dest_w, dest_h), Image.Resampling.LANCZOS)
            im = ImageEnhance.Sharpness(im).enhance(1.08)
        return im


def build_scatter(x: np.ndarray, y: np.ndarray, xlabel: str, ylabel: str,
                  accent: str, point: str, xlim=None, ylim=None,
                  dest=(1240, 720), seed=2027) -> ScatterLayer:
    """Build a 2x navy scatter with pixel-mapped points, band, and line."""
    scale = 2.0
    pw, ph = int(dest[0] * scale), int(dest[1] * scale)
    dpi = 100
    fig = plt.figure(figsize=(pw / dpi, ph / dpi), dpi=dpi, facecolor=PANEL)
    # Generous margins so 28-pt tick labels and axis titles never clip.
    ax = fig.add_axes([0.15, 0.20, 0.80, 0.74])
    _style_ax(ax)
    if xlim is None:
        pad = 0.08 * (x.max() - x.min())
        xlim = (x.min() - pad, x.max() + pad)
    if ylim is None:
        pad = 0.12 * (y.max() - y.min())
        ylim = (y.min() - pad, y.max() + pad)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if xlabel.startswith("Combine 40"):
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.5))
        ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.5))
    else:
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(10))
        ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.5))
    ax.set_xlabel(xlabel, fontproperties=mfp("ssp_semibold", 32), color=SLATE, labelpad=16)
    ax.set_ylabel(ylabel, fontproperties=mfp("ssp_semibold", 30), color=SLATE, labelpad=14)
    # zero guides for residual plots
    if xlim[0] < 0 < xlim[1]:
        ax.axvline(0, color="#334155", linewidth=0.8, linestyle="--", zorder=1)
    if ylim[0] < 0 < ylim[1]:
        ax.axhline(0, color="#334155", linewidth=0.8, linestyle="--", zorder=1)
    fig.canvas.draw()
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontproperties(mfp("ssp_regular", 28))
        lab.set_color(SLATE)
    # pixel maps at canvas resolution
    xs = np.linspace(xlim[0], xlim[1], 200)
    yhat, lo, hi = _bootstrap_band(x, y, xs, seed=seed)
    px, py, cw, ch = _data_to_px(ax, fig, x, y, ph)
    lx, ly, _, _ = _data_to_px(ax, fig, xs, yhat, ph)
    # band polygon (xs, lo) then reversed (xs, hi)
    bx1, by1, _, _ = _data_to_px(ax, fig, xs, lo, ph)
    bx2, by2, _, _ = _data_to_px(ax, fig, xs[::-1], hi[::-1], ph)
    band = np.column_stack([np.concatenate([bx1, bx2]), np.concatenate([by1, by2])])
    pts = np.column_stack([px, py])
    line = np.column_stack([lx, ly])
    # sort points left-to-right so the trend is revealed in order
    order = np.argsort(x)
    pts = pts[order]
    bg = _fig_to_image(fig, pw, ph)
    # If canvas size != pw,ph the px coords are in canvas space; rescale.
    if (cw, ch) != (pw, ph):
        sx, sy = pw / cw, ph / ch
        pts = pts * np.array([sx, sy])
        line = line * np.array([sx, sy])
        band = band * np.array([sx, sy])
    return ScatterLayer(bg, pts, line, band, accent, point, scale=1.0)  # already in bg pixel space


# --------------------------------------------------------------------------- PIL primitives
def new_canvas() -> Image.Image:
    return Image.new("RGBA", (W, H), BG_RGB + (255,))


def paste_stripe(im: Image.Image) -> None:
    """Green-to-red accent bar across the top, 8 px."""
    stripe_h = 8
    arr = np.zeros((stripe_h, W, 3), dtype=np.uint8)
    colors = np.array([
        [34, 197, 94],
        [134, 239, 172],
        [248, 250, 252],
        [252, 165, 165],
        [239, 68, 68],
    ], dtype=float)
    xs = np.linspace(0, 1, W)
    # 4 segments
    pos = np.array([0, 0.25, 0.5, 0.75, 1.0])
    for i in range(W):
        t = xs[i]
        k = int(np.searchsorted(pos, t, side="right") - 1)
        k = min(k, 3)
        u = (t - pos[k]) / (pos[k + 1] - pos[k] + 1e-12)
        arr[:, i, :] = (1 - u) * colors[k] + u * colors[k + 1]
    stripe = Image.fromarray(arr, "RGB").convert("RGBA")
    im.paste(stripe, (0, 0))


def paste_footer(im: Image.Image, text: str = "NFL Big Data Bowl 2027  ·  Open Track  ·  Data: competition files (CC BY-NC 4.0)") -> None:
    d = ImageDraw.Draw(im)
    fh = 56
    d.rectangle((0, H - fh, W, H), fill=hex_rgb(FOOTER_BG) + (255,))
    d.rectangle((0, H - fh, W, H - fh + 2), fill=hex_rgb(HAIR) + (255,))
    d.text((W // 2, H - fh // 2), text, font=font("ssp_regular", 18),
           fill=SLATE_DIM_RGB + (255,), anchor="mm")


def draw_kicker(d: ImageDraw.ImageDraw, text: str, y: int = 36) -> None:
    d.text((80, y), text, font=font("barlow_semibold", 22),
           fill=SLATE_RGB + (255,), anchor="lt")


def text_wh(font_, text: str) -> tuple[int, int]:
    # Use a dummy image to measure
    bb = font_.getbbox(text)
    return bb[2] - bb[0], bb[3] - bb[1]


def draw_glow_text(im: Image.Image, xy, text, font_, fill, glow=None, radius=8, anchor="lt"):
    if glow is not None:
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).text(xy, text, font=font_, fill=glow, anchor=anchor)
        layer = layer.filter(ImageFilter.GaussianBlur(radius))
        im.alpha_composite(layer)
    ImageDraw.Draw(im).text(xy, text, font=font_, fill=fill, anchor=anchor)


def rounded_card(im: Image.Image, box, fill, outline=None, width=2, radius=18, shadow=14) -> None:
    x0, y0, x1, y1 = [int(v) for v in box]
    if shadow:
        sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        sd.rounded_rectangle((x0 + 4, y0 + 6, x1 + 4, y1 + 8), radius=radius,
                             fill=(0, 0, 0, 110))
        sh = sh.filter(ImageFilter.GaussianBlur(shadow // 2 + 2))
        im.alpha_composite(sh)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=fill,
                        outline=outline, width=width if outline else 0)


def draw_pill(im: Image.Image, xy, text, font_, fg, bg, border, pad_x=20, pad_y=9, radius=18, anchor_left=True) -> tuple[int, int]:
    tw, th = text_wh(font_, text)
    w, h = tw + 2 * pad_x, th + 2 * pad_y
    x, y = xy
    box = (x, y, x + w, y + h)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle(box, radius=radius, fill=bg, outline=border, width=2)
    # vertically center using text bbox
    d.text((x + pad_x, y + h / 2), text, font=font_, fill=fg, anchor="lm")
    return w, h


def fade_in(im: Image.Image, alpha: float) -> Image.Image:
    a = clamp01(alpha)
    if a >= 0.999:
        return im
    out = Image.new("RGBA", im.size, BG_RGB + (255,))
    return Image.blend(out, im, a)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


# Global chart layers, built once
CHARTS: dict[str, ScatterLayer] = {}
WR = None
STATS = None


def init_data() -> None:
    global WR, STATS, CHARTS
    WR = load_wr_sample()
    STATS = wr_stats(WR)
    print(f"WR sample n={STATS['n']}  slope={STATS['slope']:+.3f}  wt/10={STATS['wt_per_10']:+.3f}")
    x = WR.c_top_mph.to_numpy(float)
    y = WR.sunday_speed_mph.to_numpy(float)
    CHARTS["speed"] = build_scatter(
        x, y,
        xlabel="Combine 40 top speed (mph)",
        ylabel="Sunday deep-route speed (mph)",
        accent=GREEN, point=GREEN_PT,
        dest=(1180, 650),
    )
    CHARTS["weight"] = build_scatter(
        STATS["wt_resid"], STATS["sun_resid"],
        xlabel="Weight (lb), adjusted for height & 40 top speed",
        ylabel="Sunday speed residual (mph)",
        accent=RED, point=RED_PT,
        dest=(1180, 650),
    )


# --------------------------------------------------------------------------- scenes
KICKER = "NFL BIG DATA BOWL 2027    ·    OPEN TRACK"


def scene_shell(kicker: str = KICKER, footer: bool = True) -> Image.Image:
    im = new_canvas()
    paste_stripe(im)
    if footer:
        paste_footer(im)
    ImageDraw.Draw(im).text((80, 28), kicker, font=font("barlow_semibold", 22),
                            fill=SLATE_RGB + (255,), anchor="lt")
    return im


def render_scene1(t: float, dur: float) -> Image.Image:
    im = scene_shell()
    d = ImageDraw.Draw(im)
    # staggered fade-ins
    a_title = ease((t - 0.15) / 0.70)
    a_sub = ease((t - 0.55) / 0.70)
    a_pills = ease((t - 1.10) / 0.70)
    a_line = ease((t - 1.70) / 0.70)

    if a_title > 0:
        y = int(lerp(320, 300, a_title))
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
        draw_glow_text(
            layer, (960, y),
            "The Combine Works, but Read It Right",
            font("barlow_extrabold", 76),
            TITLE_RGB + (int(255 * a_title),),
            glow=rgba(GREEN, int(80 * a_title)),
            radius=10, anchor="mt",
        )
        im.alpha_composite(layer)

    if a_sub > 0:
        ImageDraw.Draw(im).text(
            (960, 400),
            "Position and Body Size on Sunday",
            font=font("ssp_regular", 36),
            fill=SLATE_RGB + (int(255 * a_sub),),
            anchor="mt",
        )

    # hairline
    if a_pills > 0:
        x0, x1 = 560, 1360
        y_h = 470
        ImageDraw.Draw(im).rectangle(
            (x0, y_h, x0 + int((x1 - x0) * a_pills), y_h + 2),
            fill=rgba(HAIR, int(255 * a_pills)),
        )

    if a_pills > 0:
        pills = [
            ("WR", GREEN, BADGE_GREEN_BG),
            ("DL", GREEN, BADGE_GREEN_BG),
            ("OL", GREEN, BADGE_GREEN_BG),
            ("DB", GREEN, BADGE_GREEN_BG),
        ]
        # measure total width to center
        fnt = font("barlow_bold", 32)
        labels = [p[0] for p in pills]
        widths = []
        for lab in labels:
            tw, th = text_wh(fnt, lab)
            widths.append(tw + 56)
        gap = 22
        total = sum(widths) + gap * 3
        x = (W - total) // 2
        y = 500
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
        for i, ((lab, accent, bg), w) in enumerate(zip(pills, widths)):
            # stagger
            ai = clamp01((a_pills - i * 0.12) / 0.7) if a_pills < 1 else 1
            ai = ease(ai)
            if ai <= 0:
                x += w + gap
                continue
            box = (x, y, x + w, y + 56)
            ld = ImageDraw.Draw(layer)
            fill = hex_rgb(bg) + (int(230 * ai),)
            outline = hex_rgb(accent) + (int(255 * ai),)
            ld.rounded_rectangle(box, radius=18, fill=fill, outline=outline, width=2)
            ld.text((x + w / 2, y + 28), lab, font=fnt,
                    fill=hex_rgb(accent) + (int(255 * ai),), anchor="mm")
            x += w + gap
        im.alpha_composite(layer)

    if a_line > 0:
        ImageDraw.Draw(im).text(
            (960, 640),
            "10 Hz Combine tracking linked to regular-season game tracking",
            font=font("ssp_regular", 26),
            fill=TITLE_RGB + (int(230 * a_line),),
            anchor="mt",
        )
        ImageDraw.Draw(im).text(
            (960, 690),
            "Wide receivers   ·   Defensive line   ·   Offensive line   ·   Defensive backs",
            font=font("ssp_regular", 22),
            fill=SLATE_RGB + (int(220 * a_line),),
            anchor="mt",
        )
    return im


def _badge_bar(im: Image.Image, box, title: str, sub: str, accent: str, face: str, alpha: float = 1.0) -> None:
    if alpha <= 0:
        return
    x0, y0, x1, y1 = box
    fill = hex_rgb(face) + (int(240 * alpha),)
    outline = hex_rgb(accent) + (int(255 * alpha),)
    rounded_card(im, box, fill=fill, outline=outline, width=2, radius=16, shadow=10)
    d = ImageDraw.Draw(im)
    # left accent bar
    d.rounded_rectangle((x0 + 10, y0 + 12, x0 + 18, y1 - 12), radius=3,
                        fill=hex_rgb(accent) + (int(255 * alpha),))
    d.text((x0 + 32, y0 + (y1 - y0) * 0.38), title,
           font=font("barlow_extrabold", 36),
           fill=hex_rgb(accent) + (int(255 * alpha),), anchor="lm")
    d.text((x0 + 32, y0 + (y1 - y0) * 0.72), sub,
           font=font("ssp_regular", 20),
           fill=TITLE_RGB + (int(240 * alpha),), anchor="lm")


def render_scene2(t: float, dur: float) -> Image.Image:
    im = scene_shell()
    d = ImageDraw.Draw(im)
    a_head = ease(t / 0.45)
    a_badge = ease((t - 0.25) / 0.45)
    # animation windows
    pt = ease((t - 0.40) / 2.10)
    band = ease((t - 2.10) / 0.80)
    line = ease((t - 2.30) / 1.00)
    a_side = ease((t - 3.20) / 0.70)

    d.text((80, 72), "WIDE RECEIVERS    ·    FIGURE 1",
           font=font("barlow_semibold", 22),
           fill=GREEN_PT_RGB + (int(255 * a_head),), anchor="lt")
    d.text((80, 108), "Speed carries over to Sunday",
           font=font("barlow_extrabold", 48),
           fill=TITLE_RGB + (int(255 * a_head),), anchor="lt")

    _badge_bar(
        im, (80, 170, 1240, 254),
        "+0.67 mph on Sunday per Combine mph",
        "rho  +0.58     ·     n = 62     ·     holds in all 3 draft classes & out of sample",
        GREEN, BADGE_GREEN_BG, a_badge,
    )

    # chart
    chart = CHARTS["speed"].render(pt, band, line, 1180, 650)
    # place chart in a panel card
    cx, cy = 60, 270
    # clip chart slightly to sit in the card
    card_box = (70, 272, 70 + 1200, 272 + 700)
    # we paste the chart onto the canvas with a rounded panel behind
    rounded_card(im, (70, 268, 1270, 948), fill=hex_rgb(PANEL) + (255,),
                 outline=hex_rgb(PANEL_EDGE), width=1, radius=16, shadow=12)
    im.alpha_composite(chart, (80, 280))

    # right-side class pills and held-out chip
    if a_side > 0:
        rx = 1320
        items = [
            ("2023 class", "+0.49", "n = 23"),
            ("2024 class", "+0.76", "n = 23"),
            ("2025 class", "+0.60", "n = 16"),
        ]
        y = 272
        for i, (lab, val, n) in enumerate(items):
            ai = ease(clamp01((a_side - i * 0.12) / 0.6))
            if ai <= 0:
                y += 130
                continue
            box = (rx, y, 1840, y + 112)
            rounded_card(im, box, fill=rgba(BADGE_GREEN_BG, int(240 * ai)),
                         outline=rgba(GREEN, int(220 * ai)), width=2, radius=16, shadow=8)
            dd = ImageDraw.Draw(im)
            dd.text((rx + 24, y + 28), lab, font=font("ssp_regular", 20),
                    fill=SLATE_RGB + (int(255 * ai),), anchor="lt")
            dd.text((rx + 24, y + 70), val, font=font("barlow_extrabold", 44),
                    fill=GREEN_PT_RGB + (int(255 * ai),), anchor="lm")
            dd.text((1830, y + 70), n, font=font("ssp_regular", 20),
                    fill=SLATE_RGB + (int(255 * ai),), anchor="rm")
            y += 130
        # held-out chip
        ai = ease(clamp01((a_side - 0.40) / 0.5))
        if ai > 0:
            box = (rx, y + 8, 1840, y + 128)
            rounded_card(im, box, fill=rgba(BADGE_NAVY, int(240 * ai)),
                         outline=rgba(GREEN, int(200 * ai)), width=2, radius=16, shadow=8)
            dd = ImageDraw.Draw(im)
            dd.text((rx + 24, y + 36), "Held-out R-squared", font=font("ssp_regular", 20),
                    fill=SLATE_RGB + (int(255 * ai),), anchor="lt")
            dd.text((rx + 24, y + 88), "+0.190", font=font("barlow_extrabold", 44),
                    fill=TITLE_RGB + (int(255 * ai),), anchor="lm")
            dd.text((1830, y + 88), "out of sample", font=font("ssp_regular", 20),
                    fill=SLATE_RGB + (int(255 * ai),), anchor="rm")

    # lower third above footer
    a_lt = ease((t - 0.6) / 0.5)
    if a_lt > 0:
        ImageDraw.Draw(im).text(
            (80, 986),
            "Tracked 40 top speed   to   Sunday deep-route speed",
            font=font("barlow_semibold", 24),
            fill=TITLE_RGB + (int(230 * a_lt),), anchor="lt",
        )
    return im


def render_scene3(t: float, dur: float) -> Image.Image:
    im = scene_shell()
    d = ImageDraw.Draw(im)
    a_head = ease(t / 0.45)
    a_badge = ease((t - 0.25) / 0.45)
    pt = ease((t - 0.40) / 2.10)
    band = ease((t - 2.10) / 0.80)
    line = ease((t - 2.30) / 1.00)
    a_side = ease((t - 3.20) / 0.70)

    d.text((80, 72), "WIDE RECEIVERS    ·    FIGURE 3",
           font=font("barlow_semibold", 22),
           fill=RED_PT_RGB + (int(255 * a_head),), anchor="lt")
    d.text((80, 108), "The weight catch",
           font=font("barlow_extrabold", 48),
           fill=TITLE_RGB + (int(255 * a_head),), anchor="lt")

    _badge_bar(
        im, (80, 170, 1240, 254),
        "−0.20 mph per extra 10 lb",
        "same 40 top speed and height     ·     same direction in all 3 classes",
        RED, BADGE_RED_BG, a_badge,
    )

    rounded_card(im, (70, 268, 1270, 948), fill=hex_rgb(PANEL) + (255,),
                 outline=hex_rgb(PANEL_EDGE), width=1, radius=16, shadow=12)
    chart = CHARTS["weight"].render(pt, band, line, 1180, 650)
    im.alpha_composite(chart, (80, 280))

    if a_side > 0:
        rx = 1320
        # punch line card
        box = (rx, 272, 1840, 620)
        rounded_card(im, box, fill=rgba(BADGE_RED_BG, int(240 * a_side)),
                     outline=rgba(RED, int(230 * a_side)), width=2, radius=18, shadow=10)
        dd = ImageDraw.Draw(im)
        # wrapped punch line
        lines = [
            "Same 40 time,",
            "different weight,",
            "is not the same",
            "Sunday receiver.",
        ]
        y = 320
        for line_t in lines:
            dd.text((rx + 28, y), line_t, font=font("barlow_extrabold", 40),
                    fill=TITLE_RGB + (int(255 * a_side),), anchor="lt")
            y += 58
        # three class confirmation
        y = 660
        for i, yr in enumerate(("2023", "2024", "2025")):
            ai = ease(clamp01((a_side - 0.15 * i) / 0.5))
            box = (rx, y, 1840, y + 90)
            rounded_card(im, box, fill=rgba(BADGE_RED_BG, int(230 * ai)),
                         outline=rgba(RED, int(200 * ai)), width=2, radius=14, shadow=6)
            ImageDraw.Draw(im).text((rx + 28, y + 45), f"{yr} class",
                                    font=font("ssp_semibold", 22),
                                    fill=SLATE_RGB + (int(255 * ai),), anchor="lm")
            ImageDraw.Draw(im).text((1830, y + 45), "same direction",
                                    font=font("barlow_bold", 26),
                                    fill=RED_PT_RGB + (int(255 * ai),), anchor="rm")
            y += 104

    a_lt = ease((t - 0.6) / 0.5)
    if a_lt > 0:
        ImageDraw.Draw(im).text(
            (80, 986),
            "Holding 40 speed and height equal",
            font=font("barlow_semibold", 24),
            fill=TITLE_RGB + (int(230 * a_lt),), anchor="lt",
        )
    return im


def render_scene4(t: float, dur: float) -> Image.Image:
    im = scene_shell()
    d = ImageDraw.Draw(im)
    a_head = ease(t / 0.40)
    a1 = ease((t - 0.30) / 0.55)
    a2 = ease((t - 0.85) / 0.55)
    a3 = ease((t - 1.45) / 0.55)
    a4 = ease((t - 2.10) / 0.55)

    d.text((80, 72), "DEFENSIVE LINE    ·    STRONGEST CROSS-POSITION LEAD",
           font=font("barlow_semibold", 22),
           fill=GREEN_PT_RGB + (int(255 * a_head),), anchor="lt")
    d.text((80, 108), "The same pattern on the first step",
           font=font("barlow_extrabold", 48),
           fill=TITLE_RGB + (int(255 * a_head),), anchor="lt")

    # Hero green card — left large
    if a1 > 0:
        box = (80, 200, 1120, 620)
        rounded_card(im, box, fill=rgba(BADGE_GREEN_BG, int(245 * a1)),
                     outline=rgba(GREEN, int(240 * a1)), width=2, radius=22, shadow=16)
        dd = ImageDraw.Draw(im)
        dd.text((120, 250), "10-YARD SPLIT  to  FIRST-SECOND PASS-RUSH SPEED",
                font=font("barlow_semibold", 22),
                fill=SLATE_RGB + (int(255 * a1),), anchor="lt")
        draw_glow_text(
            im, (120, 400), "rho  +0.40",
            font("barlow_extrabold", 140),
            GREEN_PT_RGB + (int(255 * a1),),
            glow=rgba(GREEN, int(70 * a1)), radius=14, anchor="lm",
        )
        dd = ImageDraw.Draw(im)
        dd.text((120, 530), "n = 72", font=font("barlow_bold", 36),
                fill=TITLE_RGB + (int(255 * a1),), anchor="lt")
        dd.text((360, 530), "q = 0.10, not confirmed",
                font=font("ssp_regular", 28),
                fill=SLATE_RGB + (int(255 * a1),), anchor="lt")

    # Edge / Interior pills
    if a2 > 0:
        for i, (lab, val) in enumerate((("Edge", "+0.48"), ("Interior", "+0.47"))):
            x0 = 80 + i * 530
            box = (x0, 650, x0 + 510, 820)
            rounded_card(im, box, fill=rgba(BADGE_GREEN_BG, int(240 * a2)),
                         outline=rgba(GREEN, int(220 * a2)), width=2, radius=18, shadow=10)
            dd = ImageDraw.Draw(im)
            dd.text((x0 + 28, 700), lab, font=font("ssp_regular", 22),
                    fill=SLATE_RGB + (int(255 * a2),), anchor="lt")
            dd.text((x0 + 28, 770), val, font=font("barlow_extrabold", 64),
                    fill=GREEN_PT_RGB + (int(255 * a2),), anchor="lm")
            dd.text((x0 + 480, 770), "positive", font=font("ssp_regular", 22),
                    fill=SLATE_RGB + (int(255 * a2),), anchor="rm")

    # Red weight card — right
    if a3 > 0:
        box = (1160, 200, 1840, 820)
        rounded_card(im, box, fill=rgba(BADGE_RED_BG, int(245 * a3)),
                     outline=rgba(RED, int(240 * a3)), width=2, radius=22, shadow=16)
        dd = ImageDraw.Draw(im)
        dd.text((1200, 250), "THE WEIGHT CATCH, AGAIN",
                font=font("barlow_semibold", 22),
                fill=SLATE_RGB + (int(255 * a3),), anchor="lt")
        draw_glow_text(
            im, (1200, 400), "rho  −0.31",
            font("barlow_extrabold", 100),
            RED_PT_RGB + (int(255 * a3),),
            glow=rgba(RED, int(70 * a3)), radius=12, anchor="lm",
        )
        # wrapped body
        body = [
            "Heavier linemen still lose",
            "first-step speed at the",
            "same 10-yard split.",
        ]
        y = 500
        for line_t in body:
            ImageDraw.Draw(im).text((1200, y), line_t, font=font("ssp_regular", 28),
                                    fill=TITLE_RGB + (int(255 * a3),), anchor="lt")
            y += 44
        ImageDraw.Draw(im).text((1200, 680), "Mirrors the receiver pattern.",
                                font=font("ssp_semibold", 24),
                                fill=RED_PT_RGB + (int(255 * a3),), anchor="lt")

    if a4 > 0:
        ImageDraw.Draw(im).text(
            (80, 986),
            "Our strongest cross-position lead    ·    a live lead, not a closed case",
            font=font("barlow_semibold", 24),
            fill=TITLE_RGB + (int(230 * a4),), anchor="lt",
        )
    return im


def _scene5_ol(t_local: float) -> Image.Image:
    im = scene_shell()
    d = ImageDraw.Draw(im)
    a_head = ease(t_local / 0.35)
    d.text((80, 72), "OFFENSIVE LINE    ·    FIGURE 5    ·    LIVE LEAD",
           font=font("barlow_semibold", 22),
           fill=SLATE_RGB + (int(255 * a_head),), anchor="lt")
    d.text((80, 108), "A live lead, not a closed case",
           font=font("barlow_extrabold", 48),
           fill=TITLE_RGB + (int(255 * a_head),), anchor="lt")

    d.text((80, 175),
           "5-yard slide-drill peak acceleration  vs  pressures allowed",
           font=font("ssp_regular", 24),
           fill=SLATE_RGB + (int(255 * a_head),), anchor="lt")

    cards = [
        ("2023", "rho  −0.43", "n = 23", GREEN, BADGE_GREEN_BG, True),
        ("2024", "rho  −0.76", "n = 23", GREEN, BADGE_GREEN_BG, True),
        ("2025", "rho  +0.04", "n = 20", SLATE, BADGE_NAVY, False),
    ]
    y = 230
    x = 80
    cw = 560
    gap = 30
    for i, (yr, val, n, accent, face, good) in enumerate(cards):
        ai = ease(clamp01((t_local - 0.25 - i * 0.18) / 0.45))
        box = (x, y, x + cw, y + 420)
        if ai > 0:
            rounded_card(im, box, fill=rgba(face, int(245 * ai)),
                         outline=rgba(accent, int(230 * ai)), width=2, radius=20, shadow=12)
            dd = ImageDraw.Draw(im)
            dd.text((x + 36, y + 50), yr, font=font("barlow_semibold", 28),
                    fill=SLATE_RGB + (int(255 * ai),), anchor="lt")
            dd.text((x + 36, y + 190), val, font=font("barlow_extrabold", 80),
                    fill=hex_rgb(accent if good else SLATE) + (int(255 * ai),), anchor="lm")
            dd.text((x + 36, y + 300), n, font=font("ssp_regular", 26),
                    fill=TITLE_RGB + (int(255 * ai),), anchor="lt")
            tag = "clears the checks" if good else "absent in this class"
            dd.text((x + 36, y + 360), tag, font=font("ssp_semibold", 22),
                    fill=hex_rgb(accent) + (int(255 * ai),), anchor="lt")
        x += cw + gap

    # overall + caption
    a_cap = ease(clamp01((t_local - 1.0) / 0.4))
    if a_cap > 0:
        ImageDraw.Draw(im).text(
            (80, 700),
            "All three classes, size-adjusted:  rho  −0.50    ·    n = 66",
            font=font("barlow_bold", 32),
            fill=TITLE_RGB + (int(255 * a_cap),), anchor="lt",
        )
        ImageDraw.Draw(im).text(
            (80, 760),
            "The one OL drill that clears every check — strong in 2023 and 2024, absent in 2025.",
            font=font("ssp_regular", 24),
            fill=SLATE_RGB + (int(255 * a_cap),), anchor="lt",
        )
        ImageDraw.Draw(im).text(
            (80, 800),
            "Treat it as a live lead to re-test on 2026 rookies.",
            font=font("ssp_semibold", 24),
            fill=TITLE_RGB + (int(255 * a_cap),), anchor="lt",
        )
    ImageDraw.Draw(im).text(
        (80, 986),
        "Figure 5    ·    We do not chase the 2025 reversal into a stronger claim",
        font=font("barlow_semibold", 24),
        fill=TITLE_RGB + (int(230 * a_head),), anchor="lt",
    )
    return im


def _scene5_nulls(t_local: float) -> Image.Image:
    im = scene_shell()
    d = ImageDraw.Draw(im)
    a_head = ease(t_local / 0.35)
    d.text((80, 72), "FIGURE 6    ·    BEST-OF-N    ·    DEFENSIVE BACKS",
           font=font("barlow_semibold", 22),
           fill=SLATE_RGB + (int(255 * a_head),), anchor="lt")
    d.text((80, 108), "We do not chase noise",
           font=font("barlow_extrabold", 48),
           fill=TITLE_RGB + (int(255 * a_head),), anchor="lt")

    a_stamp = ease(clamp01((t_local - 0.20) / 0.40))
    if a_stamp > 0:
        box = (80, 190, 1840, 330)
        rounded_card(im, box, fill=rgba(BADGE_NAVY, int(245 * a_stamp)),
                     outline=rgba(SLATE, int(200 * a_stamp)), width=2, radius=18, shadow=10)
        ImageDraw.Draw(im).text(
            (960, 260), "NOT DETECTED  (low power)",
            font=font("barlow_extrabold", 64),
            fill=TITLE_RGB + (int(255 * a_stamp),), anchor="mm",
        )

    # three info cards
    cards = [
        ("Defensive backs",
         "8 tests, about 62 players",
         "No drill link detected.",
         "MDE  rho  0.37"),
        ("Receiver production",
         "Yards per route",
         "NOT DETECTED (low power).",
         "MDE  0.34"),
        ("Best-of-N check",
         "67 tests, 9 with p < 0.05",
         "Chance alone would give about 3.",
         "Only 2 survive"),
    ]
    x = 80
    y = 360
    cw = 560
    gap = 30
    for i, (title, l1, l2, l3) in enumerate(cards):
        ai = ease(clamp01((t_local - 0.45 - i * 0.15) / 0.45))
        box = (x, y, x + cw, y + 360)
        if ai > 0:
            rounded_card(im, box, fill=rgba(BADGE_NAVY, int(245 * ai)),
                         outline=rgba(PANEL_EDGE, int(255 * ai)), width=2, radius=18, shadow=10)
            dd = ImageDraw.Draw(im)
            dd.text((x + 28, y + 36), title, font=font("barlow_bold", 28),
                    fill=SLATE_RGB + (int(255 * ai),), anchor="lt")
            dd.text((x + 28, y + 120), l1, font=font("ssp_regular", 24),
                    fill=TITLE_RGB + (int(255 * ai),), anchor="lt")
            # wrap l2 if needed
            dd.text((x + 28, y + 170), l2, font=font("ssp_regular", 24),
                    fill=TITLE_RGB + (int(255 * ai),), anchor="lt")
            dd.text((x + 28, y + 280), l3, font=font("barlow_extrabold", 36),
                    fill=GREEN_PT_RGB + (int(255 * ai),) if i == 2 else TITLE_RGB + (int(255 * ai),),
                    anchor="lt")
        x += cw + gap

    a_surv = ease(clamp01((t_local - 1.2) / 0.4))
    if a_surv > 0:
        ImageDraw.Draw(im).text(
            (80, 760),
            "The two that survive:    receiver speed to Sunday Speed    ·    OL slide-drill peak acceleration",
            font=font("ssp_semibold", 24),
            fill=TITLE_RGB + (int(255 * a_surv),), anchor="lt",
        )
    ImageDraw.Draw(im).text(
        (80, 986),
        "We report the minimum detectable effect.    We do not chase noise.",
        font=font("barlow_semibold", 24),
        fill=TITLE_RGB + (int(230 * a_head),), anchor="lt",
    )
    return im


def render_scene5(t: float, dur: float) -> Image.Image:
    split = 7.55
    fade = 0.40
    # local times: each beat starts at 0
    if t < split - fade:
        return _scene5_ol(t)
    if t >= split:
        return _scene5_nulls(t - split)
    a = (t - (split - fade)) / fade
    a = ease(a)
    im_a = _scene5_ol(split - fade)
    im_b = _scene5_nulls(0.0)
    return Image.blend(im_a, im_b, a)


def _wrap_lines(text: str, font_, max_w: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        trial = w if not cur else cur + " " + w
        if text_wh(font_, trial)[0] <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def render_scene6(t: float, dur: float) -> Image.Image:
    # Two beats: takeaway cards, then close title
    close_at = 12.05
    fade = 0.50

    def takeaways(tl: float) -> Image.Image:
        im = scene_shell()
        d = ImageDraw.Draw(im)
        a_head = ease(tl / 0.35)
        d.text((80, 72), "HOW TO USE IT",
               font=font("barlow_semibold", 22),
               fill=SLATE_RGB + (int(255 * a_head),), anchor="lt")
        d.text((80, 108), "Three takeaways for the building",
               font=font("barlow_extrabold", 48),
               fill=TITLE_RGB + (int(255 * a_head),), anchor="lt")

        cards = [
            ("1   SCOUTS", GREEN,
             "Grade receiver deep speed from tracked 40 top speed, not the NGS score. Shade heavier receivers below their 40, and heavier linemen below their 10-yard split."),
            ("2   GMs", GREEN,
             "Pay for deep speed as a vertical-threat skill, not a forecast of yards per route. Re-test the DL first-step lead and the OL slide drill on 2026 rookies."),
            ("3   COACHES", RED,
             "Match deep-route roles and pass-rush deployment to size-adjusted speed and first-step burst. Heavier players lose a step in games relative to their Combine times."),
        ]
        y = 200
        body_font = font("ssp_regular", 24)
        title_font = font("barlow_extrabold", 30)
        for i, (title, accent, body) in enumerate(cards):
            ai = ease(clamp01((tl - 0.25 - i * 0.45) / 0.50))
            box = (80, y, 1840, y + 230)
            if ai > 0:
                face = BADGE_GREEN_BG if accent == GREEN else BADGE_RED_BG
                # coaches card uses red only as a soft accent (the weight catch), not as a warning stamp
                if i < 2:
                    face, outline = BADGE_GREEN_BG, GREEN
                else:
                    face, outline = BADGE_NAVY, SLATE
                rounded_card(im, box, fill=rgba(face, int(245 * ai)),
                             outline=rgba(outline, int(220 * ai)), width=2, radius=18, shadow=10)
                dd = ImageDraw.Draw(im)
                acc_c = GREEN if i < 2 else TITLE
                dd.text((120, y + 28), title, font=title_font,
                        fill=hex_rgb(acc_c) + (int(255 * ai),), anchor="lt")
                lines = _wrap_lines(body, body_font, 1640)
                yy = y + 88
                for ln in lines:
                    dd.text((120, yy), ln, font=body_font,
                            fill=TITLE_RGB + (int(255 * ai),), anchor="lt")
                    yy += 36
            y += 250
        return im

    def closer(tl: float) -> Image.Image:
        im = scene_shell()
        a = ease(clamp01(tl / 0.4))
        draw_glow_text(
            im, (960, 340),
            "The Combine works —",
            font("barlow_extrabold", 80),
            TITLE_RGB + (int(255 * a),),
            glow=rgba(GREEN, int(80 * a)), radius=12, anchor="mt",
        )
        draw_glow_text(
            im, (960, 440),
            "read it through position and body size",
            font("barlow_extrabold", 64),
            GREEN_PT_RGB + (int(255 * a),),
            glow=rgba(GREEN, int(70 * a)), radius=10, anchor="mt",
        )
        a2 = ease(clamp01((tl - 0.35) / 0.45))
        if a2 > 0:
            ImageDraw.Draw(im).text(
                (960, 580),
                "kaggle.com/code/kevinpolymath/read-the-combine-through-body-size",
                font=font("ssp_semibold", 28),
                fill=TITLE_RGB + (int(255 * a2),), anchor="mt",
            )
            ImageDraw.Draw(im).text(
                (960, 650),
                "NFL Big Data Bowl 2027  ·  Open Track",
                font=font("ssp_regular", 24),
                fill=SLATE_RGB + (int(255 * a2),), anchor="mt",
            )
        return im

    if t < close_at - fade:
        return takeaways(t)
    if t >= close_at:
        return closer(t - close_at)
    a = ease((t - (close_at - fade)) / fade)
    return Image.blend(takeaways(close_at - fade), closer(0.0), a)


RENDERERS = {
    1: render_scene1,
    2: render_scene2,
    3: render_scene3,
    4: render_scene4,
    5: render_scene5,
    6: render_scene6,
}


# --------------------------------------------------------------------------- audio + TTS
def ensure_voiceover() -> dict[int, float]:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    durs = {}
    for i, text in VO_TEXT.items():
        dest = AUDIO_DIR / f"scene{i}.mp3"
        if not dest.exists() or dest.stat().st_size < 1000:
            _synthesize(text, dest)
        durs[i] = probe_duration(dest)
        print(f"  VO scene {i}: {durs[i]:.3f}s  ({dest})")
    return durs


def _synthesize(text: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Prefer the throwaway venv, then PATH, then gTTS
    candidates = [
        Path("/tmp/bdb-tts-venv/bin/python"),
        Path(sys.executable),
    ]
    err = None
    for py in candidates:
        if not py.exists():
            continue
        code = (
            "import asyncio, edge_tts, sys\n"
            "async def m():\n"
            "    c = edge_tts.Communicate(sys.argv[1], sys.argv[2], rate=sys.argv[3])\n"
            "    await c.save(sys.argv[4])\n"
            "asyncio.run(m())\n"
        )
        try:
            subprocess.check_call([str(py), "-c", code, text, VOICE, RATE, str(dest)])
            if dest.exists() and dest.stat().st_size > 1000:
                return
        except Exception as e:  # noqa: BLE001
            err = e
            continue
    # gTTS fallback
    try:
        py = Path("/tmp/bdb-tts-venv/bin/python")
        if py.exists():
            subprocess.check_call([
                str(py), "-c",
                "from gtts import gTTS; import sys; gTTS(sys.argv[1], lang='en').save(sys.argv[2])",
                text, str(dest),
            ])
            return
    except Exception as e:  # noqa: BLE001
        err = e
    raise RuntimeError(f"Could not synthesize voiceover for {dest}: {err}")


def scene_frame_counts(audio_durs: dict[int, float]) -> dict[int, int]:
    counts = {}
    for i in range(1, 7):
        sec = PREROLL[i] + audio_durs[i] + TAIL[i]
        counts[i] = int(round(sec * FPS))
    return counts


def build_audio_track(audio_durs: dict[int, float], counts: dict[int, int], dest: Path) -> None:
    """Pad each VO clip to the exact scene length (preroll + audio + tail)."""
    parts = []
    tmp = dest.parent
    for i in range(1, 7):
        src = AUDIO_DIR / f"scene{i}.mp3"
        length = counts[i] / FPS
        delay_ms = int(round(PREROLL[i] * 1000))
        out = tmp / f"scene{i}_padded.wav"
        # adelay then apad to exact length; resample to 48k stereo for clean concat
        af = f"adelay={delay_ms}|{delay_ms},apad=whole_dur={length:.6f},aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
        subprocess.check_call([
            "ffmpeg", "-y", "-i", str(src),
            "-af", af, "-t", f"{length:.6f}",
            "-ar", "48000", "-ac", "2",
            str(out),
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        parts.append(out)
    # concat
    lst = tmp / "audio_concat.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    subprocess.check_call([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
        "-c:a", "pcm_s16le", str(dest),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # sanity
    got = probe_duration(dest)
    want = sum(counts.values()) / FPS
    print(f"Audio track {got:.3f}s  (video target {want:.3f}s)")


# --------------------------------------------------------------------------- render + encode
def write_keyframe(im: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = im.convert("RGB")
    rgb = ImageEnhance.Sharpness(rgb).enhance(1.06)
    rgb.save(path, "PNG", optimize=True)
    print(f"  keyframe {path}  {rgb.size}")


def encode_scene_clip(scene: int, nframes: int, dest: Path) -> None:
    """Render unique frames where the picture is changing; hold the rest."""
    renderer = RENDERERS[scene]
    dur = nframes / FPS
    # Decide which frames to uniquely render: first ~4s (or mid-scene for s5/s6) at 30fps,
    # then every frame around internal transitions, then a hold.
    unique_times = set()
    # always render first 4.2 seconds (title / scatter / card choreography)
    anim_end = min(dur, 4.20)
    n_anim = int(round(anim_end * FPS))
    for f in range(n_anim):
        unique_times.add(f)
    # scene 5 internal crossfade around 7.55s
    if scene == 5:
        for f in range(int((7.55 - 0.45) * FPS), min(nframes, int((7.55 + 0.55) * FPS) + 1)):
            unique_times.add(f)
        # a few frames into beat B so badges finish arriving, then hold
        for f in range(int(7.55 * FPS), min(nframes, int((7.55 + 2.2) * FPS))):
            unique_times.add(f)
    # scene 6 close around 12.05s
    if scene == 6:
        for f in range(int((12.05 - 0.55) * FPS), min(nframes, int((12.05 + 0.9) * FPS) + 1)):
            unique_times.add(f)
    unique_times.add(nframes - 1)
    unique_times = sorted(t for t in unique_times if 0 <= t < nframes)

    frame_dir = BUILD / f"frames_s{scene}"
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True)

    unique_set = set(unique_times)
    path_at: dict[int, Path] = {}
    last_im_path = None
    rendered = 0
    for f in range(nframes):
        if f in unique_set or last_im_path is None:
            t = f / FPS
            im = renderer(t, dur).convert("RGB")
            im = ImageEnhance.Sharpness(im).enhance(1.05)
            outp = frame_dir / f"u{f:05d}.jpg"
            im.save(outp, "JPEG", quality=93, subsampling=1)
            last_im_path = outp
            rendered += 1
        path_at[f] = last_im_path
        if (f + 1) % 90 == 0 or f == nframes - 1:
            print(f"    scene {scene}: {f + 1}/{nframes}  ({rendered} unique frames)")

    # Concat demuxer: one entry per frame, but reuse the same JPEG for holds.
    lst = frame_dir / "concat.txt"
    lines = []
    for f in range(nframes):
        lines.append(f"file '{path_at[f]}'")
        lines.append(f"duration {1 / FPS:.6f}")
    lines.append(f"file '{path_at[nframes - 1]}'")
    lst.write_text("\n".join(lines) + "\n")

    subprocess.check_call([
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(lst),
        "-vsync", "cfr",
        "-r", str(FPS),
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "19",
        "-pix_fmt", "yuv420p",
        "-profile:v", "high",
        "-level", "4.1",
        "-movflags", "+faststart",
        str(dest),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"  encoded {dest}")


def concat_scenes(clips: list[Path], dest: Path) -> None:
    lst = BUILD / "video_concat.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in clips))
    subprocess.check_call([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
        "-c:v", "libx264", "-preset", "medium", "-crf", "19",
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.1",
        "-movflags", "+faststart",
        str(dest),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def mux(video: Path, audio: Path | None, dest: Path) -> None:
    cmd = ["ffmpeg", "-y", "-i", str(video)]
    if audio is not None:
        cmd += ["-i", str(audio), "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                "-ac", "2", "-ar", "48000", "-shortest"]
    else:
        cmd += ["-c:v", "copy", "-an"]
    cmd += ["-movflags", "+faststart", str(dest)]
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def ffprobe_report(path: Path) -> str:
    return subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration,size,bit_rate:stream=codec_name,codec_type,width,height,r_frame_rate,pix_fmt,sample_rate,channels",
        "-of", "json", str(path),
    ], text=True)


def render_stills(which: list[int] | None = None) -> None:
    KEYDIR.mkdir(parents=True, exist_ok=True)
    # Representative moment: late in the scene, after all reveals (and after scene 5/6 second beat)
    still_t = {
        1: 5.0,
        2: 6.0,
        3: 6.0,
        4: 4.0,
        5: 10.5,  # beat B, fully revealed
        6: 14.0,  # closer card
    }
    # also mid-animation stills for 2, 3, and 5A / 6 takeaways
    extras = {
        2: ("scene2_midreveal", 1.6),
        3: ("scene3_midreveal", 1.6),
        5: ("scene5_ol", 5.0),
        6: ("scene6_takeaways", 6.0),
    }
    scenes = which or [1, 2, 3, 4, 5, 6]
    for s in scenes:
        dur = 16.0
        im = RENDERERS[s](still_t[s], dur)
        write_keyframe(im, KEYDIR / f"scene{s}.png")
        if s in extras:
            name, t = extras[s]
            write_keyframe(RENDERERS[s](t, dur), KEYDIR / f"{name}.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills-only", action="store_true")
    ap.add_argument("--scene", type=int, default=0)
    ap.add_argument("--no-audio", action="store_true",
                    help="Skip TTS and write only the silent cut")
    args = ap.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    KEYDIR.mkdir(parents=True, exist_ok=True)
    init_data()

    if args.stills_only:
        which = [args.scene] if args.scene else None
        render_stills(which)
        return

    audio_durs = AUDIO_FALLBACK.copy()
    audio_wav = None
    if not args.no_audio:
        print("Ensuring voiceover clips…")
        audio_durs = ensure_voiceover()
    counts = scene_frame_counts(audio_durs)
    total_frames = sum(counts.values())
    total_s = total_frames / FPS
    print("Scene frame counts:", counts, f"total {total_frames} frames / {total_s:.3f}s")

    # Keyframes at representative times, clipped to each scene's real duration
    still_frac = {1: 5.0, 2: 6.0, 3: 6.0, 4: 4.0, 5: 10.5, 6: 14.0}
    for s, n in counts.items():
        dur = n / FPS
        t = min(still_frac[s], dur - 0.15)
        write_keyframe(RENDERERS[s](t, dur), KEYDIR / f"scene{s}.png")

    clips = []
    for s, n in counts.items():
        print(f"Rendering scene {s} ({n} frames, {n / FPS:.3f}s)…")
        clip = BUILD / f"scene{s}.mp4"
        encode_scene_clip(s, n, clip)
        clips.append(clip)

    silent_raw = BUILD / "silent_concat.mp4"
    print("Concatenating scenes…")
    concat_scenes(clips, silent_raw)

    if not args.no_audio:
        audio_wav = BUILD / "narration.wav"
        print("Building padded narration track…")
        build_audio_track(audio_durs, counts, audio_wav)
        mux(silent_raw, audio_wav, OUT_VO)
        mux(silent_raw, None, OUT_SILENT)
    else:
        mux(silent_raw, None, OUT_SILENT)
        # also copy as the main file if no audio
        shutil.copyfile(OUT_SILENT, OUT_VO)

    for p in (OUT_VO, OUT_SILENT):
        if p.exists():
            rep = ffprobe_report(p)
            print("=" * 60, p.name, p.stat().st_size / 1e6, "MB")
            print(rep)


if __name__ == "__main__":
    main()
