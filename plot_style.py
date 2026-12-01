"""Shared matplotlib styling for report figures.

Both plotting scripts import `apply_report_style()` so their figures share
identical fonts sizes, line widths, grid, and legend treatment. The default
font family is kept; only sizes and spacing are unified for a one-column
report at ~6.5 in text width.
"""

import matplotlib


def apply_report_style():
    """Apply consistent rcParams for report figures. Call before creating axes."""
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 1.5,
        "lines.markersize": 5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "savefig.dpi": 300,
    })
