"""One shared chart style for every notebook and the app.

* Categorical colors are used in a fixed order (never cycled). Scatter-type
  charts use at most the first three; more groups are shown as small multiples.
* Magnitude uses one blue ramp (light → dark). Values with a meaningful
  midpoint (z-scores, log-lift) use a blue ↔ gray ↔ red diverging map.
* Thin marks, light grid, text in neutral inks, one y-axis per chart.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MUTED = "#c8c8c8"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#1757ac", "#519ced", "#efefef", "#f27b7c", "#b52a2b"])


def set_style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.grid.axis": "both",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2,
        "font.family": "sans-serif",
    })


def forest(ax, labels, est, lo, hi, ref=1.0, color=SERIES[0], xlabel="Lift (95% CI)"):
    """Horizontal point-and-interval plot, top row = first label."""
    y = np.arange(len(labels))[::-1]
    ax.hlines(y, lo, hi, color=color, linewidth=2)
    ax.scatter(est, y, s=40, color=color, edgecolor="white", linewidth=1.5, zorder=3)
    ax.axvline(ref, color=TEXT_2, linewidth=1, linestyle="--")
    ax.set_yticks(y, labels)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    return ax


def savefig(fig, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
