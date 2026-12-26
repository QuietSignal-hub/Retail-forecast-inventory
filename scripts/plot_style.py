"""Shared chart style for every report figure (static PNG, light surface).

Colorblind-safe categorical order validated with the dataviz palette validator
(adjacent CVD dE >= 11.8 for the first four slots). Text never wears a series
color; light fills (orange, aqua, yellow) always carry visible labels.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import config as C  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
SEQ_BLUE = LinearSegmentedColormap.from_list("hm_blue", BLUE_RAMP)

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
CRITICAL = "#dc3c3d"
NEUTRAL_FILL = "#efefef"

SOURCE_NOTE = f"Source: {C.COMPANY} analysis of M5 Forecasting (Walmart) unit sales."


def apply() -> None:
    plt.rcParams.update({
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1,
        "axes.facecolor": SURFACE,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "grid.color": GRID,
        "grid.linewidth": 1,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "figure.facecolor": SURFACE,
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.facecolor": SURFACE,
    })


def label_ink(hex_color: str) -> str:
    """White or near-black label for text placed inside a fill (by luminance)."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "#0b0b0b" if lum > 0.36 else "#ffffff"


def _content_extent(fig) -> tuple[float, float]:
    """Bottom and top of all axes incl. tick labels, in figure fraction."""
    r = fig.canvas.get_renderer()
    boxes = [a.get_tightbbox(r) for a in fig.axes] + [lg.get_window_extent(r) for lg in fig.legends]
    h = fig.bbox.height
    return min(b.y0 for b in boxes) / h, max(b.y1 for b in boxes) / h


def header(fig, title: str, sub: str | None = None) -> None:
    """Left-aligned title and optional subtitle just above the plot content."""
    from matplotlib.transforms import offset_copy
    base = fig.transFigure
    y_sub = _content_extent(fig)[1] + 0.01
    if sub:
        fig.text(0.01, y_sub, sub, transform=offset_copy(base, fig=fig, y=4, units="points"),
                 color=INK_2, fontsize=9.5, ha="left", va="bottom")
    fig.text(0.01, y_sub, title, transform=offset_copy(base, fig=fig, y=22 if sub else 4, units="points"),
             color=INK, fontsize=13, fontweight="bold", ha="left", va="bottom")


def footnote(fig, text: str = SOURCE_NOTE) -> None:
    from matplotlib.transforms import offset_copy
    y = _content_extent(fig)[0]
    fig.text(0.01, y, text, transform=offset_copy(fig.transFigure, fig=fig, y=-8, units="points"),
             color=INK_2, fontsize=8, ha="left", va="top")


def save(fig, name: str) -> None:
    C.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.IMAGES_DIR / name)
    plt.close(fig)
    print(f"  chart -> docs/images/{name}")
