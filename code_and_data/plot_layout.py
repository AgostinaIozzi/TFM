"""Shared layout helpers for legends outside plotted data."""

from matplotlib.axes import Axes
from matplotlib.legend import Legend


def outside_legend(axis: Axes, *, fontsize: int = 8) -> Legend:
    """Reserve space to the right of an axis for its legend."""
    return axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0, fontsize=fontsize)
