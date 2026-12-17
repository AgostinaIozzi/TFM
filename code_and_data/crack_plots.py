#!/usr/bin/env python3
"""Stage 2 of the pipeline: draw every figure and histogram video from the saved result data.

``crack_deformation.py`` (stage 1) analyses the photographs once and writes *all* of its measurements to
the results folder (``plot_data.npz``, ``frame_metrics.csv``, ``analysis_settings.json``).  Nothing in
this module reads a photograph: every function here is a pure function of those saved arrays.  The same
``render_all`` call draws the plots at the end of a first analysis and when the plots are regenerated with
``python crack_deformation.py --replot FOLDER``, so changing a plot's format never requires recomputing
the analysis.

Rendering is parallel: each static figure is an independent job, and the matplotlib histogram videos
are rendered frame-by-frame by worker processes while one process encodes the frames in order, so the MP4
files are identical to those from a sequential render.
"""

from __future__ import annotations

import concurrent.futures
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import cv2
import matplotlib
import numpy as np

# The Agg backend draws to memory, so plots can be produced without a display (and in worker processes).
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

from colour_plot_data import cumulative_colour_derivative as _cumulative_colour_derivative, frame_lag_label, frame_step_series, lag_result_keys
from plot_layout import outside_legend
import real_colour
from progress import Progress, log


@dataclass(frozen=True)
class Circle:
    """Specimen circle in working-image pixels."""
    x: float
    y: float
    radius: float


# Colour magnitudes whose per-frame histograms are studied: (key, label, low, high).
# Values outside the range are clipped into the first/last bin.
HISTOGRAM_MAGNITUDES = (
    ("L_star", "L* (lightness)", 0.0, 100.0),
    ("a_star", "a* (green-red)", -128.0, 128.0),
    ("b_star", "b* (blue-yellow)", -128.0, 128.0),
    ("delta_E76", "ΔE*ab vs first frame", 0.0, 50.0),
    ("red", "Red (0-255)", 0.0, 256.0),
    ("green", "Green (0-255)", 0.0, 256.0),
    ("blue", "Blue (0-255)", 0.0, 256.0),
    ("hue", "Hue (OpenCV 0-180)", 0.0, 180.0),
    ("saturation", "Saturation (0-255)", 0.0, 256.0),
    ("value", "Value (0-255)", 0.0, 256.0),
)
DELTA_E_HISTOGRAM_RANGE = (0.0, 50.0)

def delta_e_histogram_counts(values: np.ndarray, bins: int) -> np.ndarray:
    """Count per-pixel ΔE*ab values in fixed bins, clipping values above the displayed range."""
    low, high = DELTA_E_HISTOGRAM_RANGE
    clipped = np.clip(values, low, np.nextafter(high, low))
    return np.histogram(clipped, bins=bins, range=(low, high))[0]


# Time series stored in plot_data.npz as float64 ("ts_" + key); CSV values are a rounded fallback.
TIME_SERIES_COLUMNS = {
    "mean_delta_e": "mean_colour_delta_e76",
    "mean_lstar": "mean_lstar",
    "mean_astar": "mean_astar",
    "mean_bstar": "mean_bstar",
    "fractal_dimension": "fractal_dimension_box_count",
    "euler_number": "euler_number_n_minus_h",
    "surroundings_mean_delta_e": "surroundings_mean_delta_e76",
    "surroundings_p99_delta_e": "surroundings_p99_delta_e76",
    "surroundings_mean_dl": "surroundings_mean_delta_lstar",
    "surroundings_mean_da": "surroundings_mean_delta_astar",
    "surroundings_mean_db": "surroundings_mean_delta_bstar",
}


def format_elapsed(seconds: float) -> str:
    """Format elapsed seconds as decimal hours."""
    return f"{seconds / 3600:.3f} h"


def start_label(start: Optional[datetime]) -> str:
    """Text stating when the experiment started."""
    return f"Experiment start: {start:%Y-%m-%d %H:%M:%S}" if start else "Experiment start time unavailable"


def time_axis(axis, start: Optional[datetime]) -> None:
    """Label a horizontal axis as elapsed hours and state the experiment start below it."""
    axis.set_xlabel(f"Elapsed time since experiment start [h]\n{start_label(start)}")


# ---------------------------------------------------------------------------------------------------------
# Spatial maps drawn over the reference photograph
# ---------------------------------------------------------------------------------------------------------

def save_scalar_heatmap(
    output: Path,
    base: np.ndarray,
    values: np.ndarray,
    mask: np.ndarray,
    title: str,
    colourbar_label: str,
    cmap: str = "turbo",
    transparent_zeros: bool = False,
) -> None:
    """Save a non-negative per-pixel map overlaid on the reference photograph."""
    # Mask the outside of the specimen and optionally hide zero-valued pixels.
    masked = np.ma.array(values, mask=(mask == 0) | (transparent_zeros & (values <= 0)))
    valid = masked.compressed()
    if valid.size:
        # Use a robust upper limit so outliers do not flatten the colour scale.
        vmax = max(float(np.percentile(valid, 99.0)), 1e-8)
    else:
        vmax = 1.0
    figure, axis = plt.subplots(figsize=(10, 7), dpi=180)
    axis.imshow(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
    map_image = axis.imshow(masked, cmap=cmap, vmin=0, vmax=vmax, alpha=0.68)
    # axis.set_title(title)
    # A photograph overlay needs no axes; the colour bar carries the scale.
    axis.axis("off")
    colourbar = figure.colorbar(map_image, ax=axis, fraction=0.047, pad=0.02)
    colourbar.set_label(colourbar_label)
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def save_crack_emergence_map(
    output: Path,
    base: np.ndarray,
    emergence_seconds: np.ndarray,
    mask: np.ndarray,
    start: Optional[datetime] = None,
    method: str = "",
) -> None:
    """Save the first detected time for every crack-candidate pixel."""
    # Keep only finite emergence times inside the specimen; pixels that never cracked stay transparent.
    valid = np.isfinite(emergence_seconds) & (mask > 0)
    display = np.ma.array(emergence_seconds / 3600.0, mask=~valid)
    figure, axis = plt.subplots(figsize=(10, 7), dpi=180)
    axis.imshow(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
    cmap = plt.get_cmap("plasma").copy()
    cmap.set_bad(alpha=0)
    map_image = axis.imshow(display, cmap=cmap, alpha=0.82)
    # axis.set_title(f"Crack-candidate emergence time{method}\n{start_label(start)}")
    axis.axis("off")
    colourbar = figure.colorbar(map_image, ax=axis, fraction=0.047, pad=0.02)
    colourbar.set_label(f"First detected at elapsed time [h]\n{start_label(start)}")
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def save_signed_heatmap(
    output: Path,
    base: np.ndarray,
    values: np.ndarray,
    mask: np.ndarray,
    title: str,
    colourbar_label: str,
) -> None:
    """Save a zero-centred map, used for lightness increases/decreases."""
    masked = np.ma.array(values, mask=mask == 0)
    valid = masked.compressed()
    # Symmetric limits give positive and negative changes equal visual weight.
    limit = max(float(np.percentile(np.abs(valid), 99.0)) if valid.size else 0.0, 1e-8)
    figure, axis = plt.subplots(figsize=(10, 7), dpi=180)
    axis.imshow(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
    map_image = axis.imshow(masked, cmap="coolwarm", vmin=-limit, vmax=limit, alpha=0.68)
    # axis.set_title(title)
    axis.axis("off")
    colourbar = figure.colorbar(map_image, ax=axis, fraction=0.047, pad=0.02)
    colourbar.set_label(colourbar_label)
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def save_full_frame_change_map(
    output: Path, max_delta_e: np.ndarray, circle: Circle, tolerance: float
) -> None:
    """Save the per-pixel maximum ΔE*ab reached over all frames across the entire frame."""
    figure, axis = plt.subplots(figsize=(8, 6), dpi=180)
    vmax = max(float(np.percentile(max_delta_e, 99.5)), tolerance, 1e-6)
    image = axis.imshow(max_delta_e, cmap="magma", vmin=0, vmax=vmax)
    axis.add_patch(
        plt.Circle((circle.x, circle.y), circle.radius * 1.12, fill=False, color="cyan", linewidth=1.5)
    )
    # axis.set_title("Entire frame: maximum ΔE*ab vs first frame (cyan = specimen + margin)")
    axis.axis("off")
    colourbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.02)
    colourbar.set_label("Maximum ΔE*ab (CIE76) over all frames\nCyan = specimen + margin")
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


# ---------------------------------------------------------------------------------------------------------
# Time series and time-versus-position maps
# ---------------------------------------------------------------------------------------------------------

def save_colour_time_series(
    output: Path,
    elapsed: list[float],
    mean_delta_e: list[float],
    mean_lstar: list[float],
    mean_astar: list[float],
    mean_bstar: list[float],
    start: Optional[datetime] = None,
) -> None:
    """Plot average colour departure and average Lab channels over time."""
    # The top plot shows change magnitude; the lower plot shows the three Lab channels.
    figure, (difference_axis, lab_axis) = plt.subplots(
        2, 1, figsize=(10, 7), dpi=180, sharex=True, layout="constrained"
    )
    elapsed = np.asarray(elapsed) / 3600.0
    difference_axis.plot(elapsed, mean_delta_e, color="tab:purple", linewidth=2)
    difference_axis.set_ylabel("Mean ΔE*ab (CIE76)")
    # difference_axis.set_title("Specimen colour evolution relative to the first frame")
    difference_axis.grid(alpha=0.25)
    lab_axis.plot(elapsed, mean_lstar, label="L* (lightness)", color="tab:gray", linewidth=1.8)
    lab_axis.plot(elapsed, mean_astar, label="a* (green ↔ red)", color="tab:red", linewidth=1.8)
    lab_axis.plot(elapsed, mean_bstar, label="b* (blue ↔ yellow)", color="tab:blue", linewidth=1.8)
    time_axis(lab_axis, start)
    lab_axis.set_ylabel("Mean CIE Lab value")
    lab_axis.grid(alpha=0.25)
    outside_legend(lab_axis)
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def save_fracture_geometry_time_series(
    output: Path,
    elapsed: list[float],
    fractal_dimension: list[float],
    euler_number: list[float],
    start: Optional[datetime] = None,
) -> None:
    """Save time series for the crack-pattern geometry metrics."""
    # These metrics describe how the detected crack network changes frame by frame.
    figure, (fractal_axis, euler_axis) = plt.subplots(
        2, 1, figsize=(10, 7), dpi=180, sharex=True, layout="constrained"
    )
    elapsed = np.asarray(elapsed) / 3600.0
    fractal_axis.plot(elapsed, fractal_dimension, color="tab:blue", linewidth=2)
    fractal_axis.set_ylabel("Fractal dimension")
    # fractal_axis.set_title("Crack network geometry")
    fractal_axis.grid(alpha=0.25)
    euler_axis.plot(elapsed, euler_number, color="tab:orange", linewidth=2)
    time_axis(euler_axis, start)
    euler_axis.set_ylabel("Euler number (N - H)")
    euler_axis.grid(alpha=0.25)
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def save_crack_methods_comparison(
    output: Path, elapsed: list[float], series: dict, start: Optional[datetime] = None,
) -> None:
    """Compare available crack detectors over time."""
    panels = (("area_percent", "Crack area [% of specimen]"), ("components", "Isolated crack components"),
              ("fractal_dimension", "Fractal dimension"), ("euler_number", "Euler number (N - H)"))
    figure, axes = plt.subplots(len(panels), 1, figsize=(10, 10), dpi=180, sharex=True, layout="constrained")
    hours = np.asarray(elapsed) / 3600.0
    for axis, (name, label) in zip(axes, panels):
        for method, colour, method_label in (("colour", "tab:blue", "Colour"),
                                             ("darkness", "tab:orange", "Darkness"),
                                             ("combined", "tab:green", "Combined")):
            if method + "_" + name in series:
                axis.plot(hours, series[method + "_" + name], color=colour, linewidth=2, label=method_label)
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
    # axes[0].set_title("Crack detection methods compared")
    outside_legend(axes[0])
    time_axis(axes[-1], start)
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def save_colour_radius_time_map(
    output: Path,
    elapsed: list[float],
    radial_delta_e: np.ndarray,
    start: Optional[datetime] = None,
) -> None:
    """Save a time-space map: average Delta E by normalized radius and time."""
    # Ignore missing bins when choosing the colour scale ceiling.
    valid = radial_delta_e[np.isfinite(radial_delta_e)]
    vmax = max(float(np.percentile(valid, 99.0)) if valid.size else 0.0, 1e-8)
    elapsed = np.asarray(elapsed) / 3600.0
    first_time = elapsed[0]
    last_time = elapsed[-1] if elapsed[-1] > first_time else first_time + 1.0
    figure, axis = plt.subplots(figsize=(10, 5), dpi=180)
    # Transpose so horizontal position is time and vertical position is centre-to-edge radius.
    image = axis.imshow(
        radial_delta_e.T,
        origin="lower",
        aspect="auto",
        extent=(first_time, last_time, 0.0, 1.0),
        cmap="magma",
        vmin=0,
        vmax=vmax,
    )
    # axis.set_title("Colour-change evolution by position")
    time_axis(axis, start)
    axis.set_ylabel("Normalised radius (0 = centre, 1 = edge)")
    colourbar = figure.colorbar(image, ax=axis, fraction=0.047, pad=0.02)
    colourbar.set_label("Mean ΔE*ab (CIE76) vs first frame")
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def save_surroundings_time_series(
    output: Path,
    elapsed: list[float],
    mean_delta_e: list[float],
    p99_delta_e: list[float],
    mean_dl: list[float],
    mean_da: list[float],
    mean_db: list[float],
    tolerance: float,
    start: Optional[datetime] = None,
) -> None:
    """Plot the colour change of the surroundings of the sample relative to frame zero."""
    figure, (de_axis, lab_axis) = plt.subplots(
        2, 1, figsize=(10, 7), dpi=180, sharex=True, layout="constrained"
    )
    elapsed = np.asarray(elapsed) / 3600.0
    de_axis.plot(elapsed, mean_delta_e, color="tab:purple", linewidth=2, label="Mean ΔE*ab")
    de_axis.plot(elapsed, p99_delta_e, color="tab:orange", linewidth=1.5, label="99th percentile ΔE*ab")
    de_axis.axhline(tolerance, color="tab:red", linestyle="--", label=f"Tolerance = {tolerance:g}")
    de_axis.set_ylabel("ΔE*ab (CIE76)")
    # de_axis.set_title("Surroundings of the sample: colour change vs first frame (ideal = 0)")
    de_axis.grid(alpha=0.25)
    outside_legend(de_axis)
    lab_axis.plot(elapsed, mean_dl, label="ΔL*", color="tab:gray", linewidth=1.8)
    lab_axis.plot(elapsed, mean_da, label="Δa*", color="tab:red", linewidth=1.8)
    lab_axis.plot(elapsed, mean_db, label="Δb*", color="tab:blue", linewidth=1.8)
    time_axis(lab_axis, start)
    lab_axis.set_ylabel("Mean signed Lab difference")
    lab_axis.grid(alpha=0.25)
    outside_legend(lab_axis)
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def save_cumulative_colour_series(
    output: Path, elapsed: list[float], series: list[tuple[str, np.ndarray]], start: Optional[datetime] = None
) -> None:
    """Compare the mean cumulative colour change of every frame-lag version over time.

    ``series`` holds (label, mean cumulative ΔE*ab after every frame).
    """
    figure, axis = plt.subplots(figsize=(10, max(6, len(series) * 0.25 + 1)), dpi=180, layout="constrained")
    hours = np.asarray(elapsed) / 3600.0
    for label, values in series:
        axis.plot(hours, values, linewidth=1.8, label=label)
    # axis.set_title("Cumulative colour change: comparison of the frame-lag versions")
    axis.set_ylabel("Mean cumulative ΔE*ab over the specimen")
    time_axis(axis, start)
    #axis.set_ylim(0,50)
    axis.grid(alpha=0.25)
    outside_legend(axis)
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def save_frame_colour_difference_series(
    output: Path, elapsed: list[float], series: list[tuple[str, np.ndarray]], start: Optional[datetime] = None
) -> None:
    """Plot the mean ΔE*ab between each frame and the frame ``lag`` earlier against time.

    ``series`` holds (label, mean ΔE*ab of every frame against its comparison frame); NaN where undefined.
    """
    figure, axis = plt.subplots(figsize=(10, max(6, len(series) * 0.25 + 1)), dpi=180, layout="constrained")
    hours = np.asarray(elapsed) / 3600.0
    for label, values in series:
        axis.plot(hours, values, linewidth=1.2, label=label)
    # Colour difference of each frame against its comparison frame, over time.
    axis.set_ylabel("Mean ΔE*ab between compared frames")
    time_axis(axis, start)
    axis.grid(alpha=0.25)
    outside_legend(axis)
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def save_cumulative_colour_derivative(
    output: Path, elapsed: list[float], series: list[tuple[str, np.ndarray]], start: Optional[datetime] = None
) -> None:
    """Plot the finite-difference rate of cumulative colour change for each frame lag."""
    figure, axis = plt.subplots(figsize=(10, max(6, len(series) * 0.25 + 1)), dpi=180, layout="constrained")
    for label, values in series:
        midpoints, rates = _cumulative_colour_derivative(elapsed, values)
        axis.plot(midpoints, rates, linewidth=1.8, label=label)
    # axis.set_title("Rate of cumulative colour change: comparison of the frame-lag versions")
    axis.set_ylabel("Rate of mean cumulative ΔE*ab [ΔE*ab/hour]")
    time_axis(axis, start)
    #axis.set_ylim(0,50)
    axis.grid(alpha=0.25)
    outside_legend(axis)
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


# ---------------------------------------------------------------------------------------------------------
# Histogram figures and the histogram video
# ---------------------------------------------------------------------------------------------------------

def histogram_percentiles(counts: np.ndarray, low: float, high: float, fractions: tuple[float, ...]) -> np.ndarray:
    """Value below which the given fractions of the pixels lie, for every frame (shape: frames x fractions).

    Computed from the binned counts by linear interpolation inside the bin, so it is exact to the bin width.
    """
    counts = counts.astype(np.float64)
    cumulative = np.cumsum(counts, axis=1)
    total = np.maximum(cumulative[:, -1], 1.0)
    edges = np.linspace(low, high, counts.shape[1] + 1)
    result = np.empty((counts.shape[0], len(fractions)))
    for row in range(counts.shape[0]):
        padded = np.concatenate(([0.0], cumulative[row] / total[row]))
        result[row] = np.interp(fractions, padded, edges)
    return result


def save_histogram_evolution(
    output: Path, elapsed: list[float], counts: dict[str, np.ndarray], start: Optional[datetime] = None,
    ranges: Optional[dict[str, tuple[float, float]]] = None,
) -> None:
    """Save time-versus-value maps of the normalised histogram of every colour magnitude.

    Each panel is a heat map (time on x, value on y, colour = share of pixels, square-root scaled so faint
    tails stay visible) with the median (white line) and the 10th-90th percentile band (dashed) drawn on
    top, so the typical value and the spread can be read directly.  With ``ranges`` each panel's value
    axis runs from the smallest to the largest value observed; without it the nominal range is used.
    """
    columns = 2
    rows = (len(HISTOGRAM_MAGNITUDES) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(13, 3.2 * rows), dpi=150, layout="constrained")
    # Plot title: Colour histogram evolution over time.
    figure.supxlabel(f"White line = median, dashed lines = 10th and 90th percentile\n{start_label(start)}", fontsize=9)
    elapsed = np.asarray(elapsed) / 3600.0
    first_time = elapsed[0]
    last_time = elapsed[-1] if elapsed[-1] > first_time else first_time + 1.0
    for axis, (key, label, low, high) in zip(axes.flat, HISTOGRAM_MAGNITUDES):
        if ranges is not None:
            low, high = ranges[key]
            if low == high:
                low, high = low - 0.5, high + 0.5
        density = counts[key].astype(np.float64)
        density /= np.maximum(density.sum(axis=1, keepdims=True), 1.0)
        image = axis.imshow(
            density.T,
            origin="lower",
            aspect="auto",
            extent=(first_time, last_time, low, high),
            cmap="viridis",
            norm=PowerNorm(0.5, vmin=0.0, vmax=max(float(density.max()), 1e-12)),
        )
        if len(elapsed) > 1:
            low_q, median, high_q = histogram_percentiles(counts[key], low, high, (0.1, 0.5, 0.9)).T
            axis.plot(elapsed, median, color="white", linewidth=1.3)
            axis.plot(elapsed, low_q, color="white", linewidth=0.9, linestyle="--")
            axis.plot(elapsed, high_q, color="white", linewidth=0.9, linestyle="--")
        if ranges is not None:
            axis.set_yticks(np.linspace(low, high, 5))
        # axis.set_title(label)
        axis.set_xlabel("Elapsed time since experiment start [h]")
        axis.set_ylabel(label)
        figure.colorbar(image, ax=axis, fraction=0.04, pad=0.02, label="Pixel fraction (sqrt scale)")
    for axis in list(axes.flat)[len(HISTOGRAM_MAGNITUDES):]:
        axis.axis("off")
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def save_histogram_snapshots(
    output: Path, elapsed: list[float], counts: dict[str, np.ndarray], start: Optional[datetime] = None
) -> None:
    """Overlay the histograms of five frames (first, 25 %, 50 %, 75 %, last) for every magnitude."""
    chosen = real_colour.snapshot_indices(len(elapsed))
    columns = 2
    rows = (len(HISTOGRAM_MAGNITUDES) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(13, 3.2 * rows), dpi=150, layout="constrained")
    # Plot title: Colour histogram snapshots.
    figure.supxlabel(start_label(start), fontsize=9)
    for axis, (key, label, low, high) in zip(axes.flat, HISTOGRAM_MAGNITUDES):
        bins = counts[key].shape[1]
        centres = low + (np.arange(bins) + 0.5) * (high - low) / bins
        for frame_index in chosen:
            row = counts[key][frame_index].astype(np.float64)
            axis.plot(
                centres,
                row / max(row.sum(), 1.0),
                linewidth=1.6,
                label=f"frame {frame_index} (t = {elapsed[frame_index] / 3600:.3f} h)",
            )
        # axis.set_title(label)
        axis.set_xlabel(label)
        axis.set_ylabel("Pixel fraction")
        axis.grid(alpha=0.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=2, fontsize=7)
    for axis in list(axes.flat)[len(HISTOGRAM_MAGNITUDES):]:
        axis.axis("off")
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


class HistogramVideoRenderer:
    """Draws the frames of the histogram video: one panel per magnitude, with fixed value axes.

    Every panel shows the magnitude's value on the horizontal axis (its full nominal range) and the
    fraction of specimen pixels on the vertical axis (fixed to the largest fraction ever reached), so the
    scale is the same in every frame.  The figure is built once and can redraw any frame in any order.
    """

    size = (1280, 720)

    def __init__(self, elapsed: list[float], counts: dict[str, np.ndarray], start: Optional[datetime]) -> None:
        self.elapsed, self.start = elapsed, start
        self.figure, axes = plt.subplots(5, 2, figsize=(12.8, 7.2), dpi=100, layout="constrained")
        self.lines = []
        for axis, (key, label, low, high) in zip(axes.flat, HISTOGRAM_MAGNITUDES):
            density = counts[key].astype(np.float64)
            density /= np.maximum(density.sum(axis=1, keepdims=True), 1.0)
            bins = density.shape[1]
            centres = low + (np.arange(bins) + 0.5) * (high - low) / bins
            line, = axis.plot(centres, density[0], linewidth=1.4)
            axis.set_xlim(low, high)
            axis.set_ylim(0, max(float(density.max()) * 1.05, 0.01))
            axis.set_title(label, fontsize=9)
            axis.set_ylabel("Pixel fraction", fontsize=8)
            axis.tick_params(labelsize=7)
            axis.grid(alpha=0.25)
            line.set_animated(True)
            self.lines.append((line, density))
        self.title = self.figure.suptitle(
            "Colour histograms | frame 000000/000000 | 000.000 h elapsed | Experiment start time unavailable"
        )
        self.figure.canvas.draw()
        self.figure.set_layout_engine(None)
        self.title.set_animated(True)
        self.figure.canvas.draw()
        self._background = self.figure.canvas.copy_from_bbox(self.figure.bbox)

    def frame(self, index: int, before_draw: Optional[Callable[[], None]] = None) -> np.ndarray:
        """Return video frame ``index`` as an 8-bit BGR image."""
        for line, density in self.lines:
            line.set_ydata(density[index])
        self.title.set_text(
            f"Colour histograms | frame {index + 1}/{len(self.elapsed)} | "
            f"{format_elapsed(self.elapsed[index])} elapsed"
            f" | {start_label(self.start)}"
        )
        if before_draw is not None:
            before_draw()
            self.figure.canvas.draw()
            self._background = self.figure.canvas.copy_from_bbox(self.figure.bbox)
        else:
            self.figure.canvas.restore_region(self._background)
        for axis, (line, _) in zip(self.figure.axes, self.lines):
            axis.draw_artist(line)
        self.figure.draw_artist(self.title)
        self.figure.canvas.blit(self.figure.bbox)
        return cv2.cvtColor(np.asarray(self.figure.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)

    def close(self) -> None:
        plt.close(self.figure)


class ColourDifferenceHistogramRenderer:
    """Render a per-frame histogram of the latest frame-to-frame or lagged ΔE*ab comparison."""

    size = (1280, 720)

    def __init__(
        self, elapsed: list[float], counts: np.ndarray, source_frames: np.ndarray,
        label: str, threshold: float, start: Optional[datetime],
    ) -> None:
        self.elapsed, self.source_frames, self.label, self.start = elapsed, source_frames, label, start
        low, high = DELTA_E_HISTOGRAM_RANGE
        density = counts.astype(np.float64)
        density /= np.maximum(density.sum(axis=1, keepdims=True), 1.0)
        self.density = density
        centres = low + (np.arange(counts.shape[1]) + 0.5) * (high - low) / counts.shape[1]
        self.figure, self.axis = plt.subplots(figsize=(12.8, 7.2), dpi=100, layout="constrained")
        self.line, = self.axis.plot(centres, density[0], linewidth=1.8)
        self.axis.axvline(
            min(max(threshold, low), high), color="tab:red", linestyle="--",
            label=f"Included from ΔE*ab {threshold:g}",
        )
        self.axis.set_xlim(low, high)
        self.axis.set_ylim(0, max(float(density.max()) * 1.05, 0.01))
        self.axis.set_xlabel("Per-pixel ΔE*ab (values above 50 are clipped into the last bin)")
        self.axis.set_ylabel("Fraction of specimen pixels")
        self.axis.set_title(label)
        self.axis.grid(alpha=0.25)
        outside_legend(self.axis)
        self.title = self.figure.suptitle(
            f"{label} | frame 000000/000000 | 000.000 h elapsed | no comparison yet | "
            "Experiment start time unavailable"
        )
        self.figure.canvas.draw()
        self.figure.set_layout_engine(None)
        self.line.set_animated(True)
        self.title.set_animated(True)
        self.figure.canvas.draw()
        self._background = self.figure.canvas.copy_from_bbox(self.figure.bbox)

    def frame(self, index: int, before_draw: Optional[Callable[[], None]] = None) -> np.ndarray:
        self.line.set_ydata(self.density[index])
        source = int(self.source_frames[index])
        compared = f"latest comparison: frame {source + 1}" if source >= 0 else "no comparison yet"
        self.title.set_text(
            f"{self.label} | frame {index + 1}/{len(self.elapsed)} | "
            f"{format_elapsed(self.elapsed[index])} elapsed | {compared} | {start_label(self.start)}"
        )
        if before_draw is not None:
            before_draw()
            self.figure.canvas.draw()
            self._background = self.figure.canvas.copy_from_bbox(self.figure.bbox)
        else:
            self.figure.canvas.restore_region(self._background)
        self.axis.draw_artist(self.line)
        self.figure.draw_artist(self.title)
        self.figure.canvas.blit(self.figure.bbox)
        return cv2.cvtColor(np.asarray(self.figure.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)

    def close(self) -> None:
        plt.close(self.figure)


# Frames each worker renders per task; small enough to keep only a few MB of frames in flight.
VIDEO_CHUNK = 4
_renderer = None


def _init_renderer(factory: Callable, arguments: tuple) -> None:
    """Build this worker process's renderer once (the arrays are pickled once per worker)."""
    global _renderer
    _renderer = factory(*arguments)


def _render_range(start: int, stop: int) -> list[np.ndarray]:
    return [_renderer.frame(index) for index in range(start, stop)]


def render_video_parallel(
    output: Path, fps: float, count: int, factory: Callable, arguments: tuple, workers: int, label: str
) -> None:
    """Write ``count`` frames drawn by ``factory(*arguments).frame(i)`` to an MP4.

    With several workers, frame ranges are drawn concurrently in worker processes, but the frames are
    encoded here strictly in order, so the file is identical to a sequential render.
    """
    size = factory.size
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not create MP4: {output}")
    # Worker processes make the lines non-interactive: one line per 10 % keeps concurrent videos readable.
    bar = Progress(label, count, interactive=False)
    try:
        if workers <= 1:
            renderer = factory(*arguments)
            try:
                for index in range(count):
                    writer.write(renderer.frame(index))
                    bar.update()
            finally:
                renderer.close()
            return
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_renderer,
                                 initargs=(factory, arguments)) as pool:
            pending: deque = deque()
            next_start = 0
            while next_start < count or pending:
                # Keep a bounded number of chunks in flight so rendered frames never pile up in memory.
                while next_start < count and len(pending) < 2 * workers:
                    stop = min(next_start + VIDEO_CHUNK, count)
                    pending.append(pool.submit(_render_range, next_start, stop))
                    next_start = stop
                for frame in pending.popleft().result():
                    writer.write(frame)
                    bar.update()
    finally:
        writer.release()


def save_histogram_timelapse(
    output: Path, elapsed: list[float], counts: dict[str, np.ndarray], fps: float,
    start: Optional[datetime] = None, progress_label: Optional[str] = None, workers: int = 1,
) -> None:
    """Write one histogram frame per observation using fixed axes across time."""
    render_video_parallel(output, fps, len(elapsed), HistogramVideoRenderer, (elapsed, counts, start),
                          workers, progress_label or "Histogram video")


# ---------------------------------------------------------------------------------------------------------
# Loading the saved data and drawing everything
# ---------------------------------------------------------------------------------------------------------

def load_results(folder: Path, elapsed: list[float], start: Optional[datetime],
                 column: Callable[[str], list[float]]) -> dict:
    """Read the saved plot data of a results folder into one dictionary.

    ``elapsed`` and ``start`` come from the caller (they are also stored in the cache by new versions).
    ``column(name)`` returns a frame_metrics.csv column and is the fallback for time series that older
    caches did not store at full precision.  The dictionary has ``cache`` False when no cache exists.
    """
    results: dict = {"elapsed": np.asarray(elapsed, dtype=np.float64), "start": start, "cache": False}
    cache = folder / "plot_data.npz"
    data: dict = {}
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as stored:
            data = {key: stored[key] for key in stored.files}
        results["cache"] = True
    results.update(data)
    results["series"] = {}
    for key, name in TIME_SERIES_COLUMNS.items():
        if "ts_" + key in data:
            results["series"][key] = data["ts_" + key]
        else:
            try:
                results["series"][key] = np.array(column(name))
            except KeyError:
                # Column absent: only the figures that need this series would fail.
                continue
    return results


@dataclass
class _Job:
    """One independent figure: ``function(*arguments)`` writes its output file."""
    function: Callable
    arguments: tuple


def _run_job(job: _Job) -> None:
    job.function(*job.arguments)


def _figure_jobs(folder: Path, results: dict) -> list[_Job]:
    """Describe every static figure that the saved data allows."""
    elapsed, start, series = results["elapsed"], results["start"], results["series"]
    jobs = [
        _Job(save_colour_time_series, (folder / "colour_time_series.png", elapsed, series["mean_delta_e"],
                                       series["mean_lstar"], series["mean_astar"], series["mean_bstar"], start)),
        _Job(save_fracture_geometry_time_series, (folder / "fracture_geometry_time_series.png", elapsed,
                                                  series["fractal_dimension"], series["euler_number"], start)),
    ]
    if not results["cache"]:
        return jobs
    reference, mask = results["reference"], results["mask"]
    unit = str(results["displacement_unit"])
    if "min_colour_threshold" in results:
        threshold = float(results["min_colour_threshold"])
        title = f"Cumulative frame-to-frame colour change (steps ≥ {threshold:g} ΔE*ab)"
        colourbar = f"Cumulative ΔE*ab; steps < {threshold:g} excluded"
    else:
        # Results from the first versions excluded large steps instead of small ones.
        threshold = float(results["colour_threshold"])
        title = f"Cumulative frame-to-frame colour change (steps ≤ {threshold:g} ΔE*ab)"
        colourbar = f"Cumulative ΔE*ab; steps > {threshold:g} excluded"
    tolerance = float(results["tolerance"])
    counts = {key: results["hist_" + key] for key, _, _, _ in HISTOGRAM_MAGNITUDES}
    has_evolution = all("evolution_hist_" + key in results and "evolution_range_" + key in results
                        for key, _, _, _ in HISTOGRAM_MAGNITUDES)
    if has_evolution:
        evolution = {key: results["evolution_hist_" + key] for key, _, _, _ in HISTOGRAM_MAGNITUDES}
        ranges = {key: tuple(results["evolution_range_" + key]) for key, _, _, _ in HISTOGRAM_MAGNITUDES}
        jobs.append(_Job(save_histogram_evolution, (folder / "colour_histograms_evolution.png", elapsed,
                                                    evolution, start, ranges)))
    else:
        log("Histogram cache has no observed ranges: using the original fixed ranges. "
            "Run a full analysis to obtain actual-range histograms.")
        jobs.append(_Job(save_histogram_evolution, (folder / "colour_histograms_evolution.png", elapsed,
                                                    counts, start)))
    jobs += [
        _Job(save_histogram_snapshots, (folder / "colour_histograms_snapshots.png", elapsed, counts, start)),
        _Job(save_scalar_heatmap, (folder / "deformation_heatmap.png", reference, results["strain"], mask,
                                   "Cumulative apparent equivalent strain from optical flow",
                                   "Cumulative apparent strain [pixel/pixel]", "turbo", True)),
        _Job(save_scalar_heatmap, (folder / "displacement_heatmap.png", reference, results["displacement"], mask,
                                   "Net apparent displacement from optical flow",
                                   f"Net apparent displacement [{unit}]", "turbo", True)),
        _Job(save_crack_emergence_map, (folder / "crack_emergence_heatmap.png", reference,
                                        results["emergence"], mask, start)),
        _Job(save_scalar_heatmap, (folder / "colour_change_heatmap.png", reference, results["final_delta_e"], mask,
                                   "Final colour difference from the first frame", "ΔE*ab (CIE76)")),
        _Job(save_scalar_heatmap, (folder / "cumulative_colour_change_heatmap.png", reference,
                                   results["cumulative_colour"], mask, title, colourbar)),
        _Job(save_signed_heatmap, (folder / "lightness_change_heatmap.png", reference,
                                   results["final_delta_lstar"], mask, "Lightness change from the first frame",
                                   "ΔL* (positive = lighter, negative = darker)")),
        _Job(save_colour_radius_time_map, (folder / "colour_change_by_radius_time.png", elapsed,
                                           results["radial_delta_e"], start)),
        _Job(save_surroundings_time_series, (folder / "surroundings_colour_check.png", elapsed,
                                             series["surroundings_mean_delta_e"], series["surroundings_p99_delta_e"],
                                             series["surroundings_mean_dl"], series["surroundings_mean_da"],
                                             series["surroundings_mean_db"], tolerance, start)),
        _Job(save_full_frame_change_map, (folder / "full_frame_max_colour_change.png", results["max_frame_delta_e"],
                                          Circle(*results["circle"]), tolerance)),
    ]
    if "emergence_darkness" in results:
        jobs.append(_Job(save_crack_emergence_map, (folder / "crack_emergence_darkness_heatmap.png", reference,
                                                    results["emergence_darkness"], mask, start, " (darkness method)")))
        compare = {key[len("ts_cmp_"):]: results[key] for key in results if key.startswith("ts_cmp_")}
        jobs.append(_Job(save_crack_methods_comparison, (folder / "crack_methods_comparison.png", elapsed,
                                                         compare, start)))
    if "emergence_combined" in results:
        jobs.append(_Job(save_crack_emergence_map, (folder / "crack_emergence_combined_heatmap.png", reference,
                                                    results["emergence_combined"], mask, start, " (combined method)")))
    # Frame-lag versions of the cumulative colour change (absent in results from older versions).
    lags = [int(lag) for lag in results.get("lag_values", [])]
    if lags:
        thresholds = results["lag_thresholds"]
        comparison = []
        if "ts_cumulative_colour_mean" in results:
            comparison.append((f"1 frame (steps ≥ {threshold:g} ΔE*ab)", results["ts_cumulative_colour_mean"]))
        lag_settings = list(zip(lags, (float(value) for value in thresholds)))
        counts_by_lag = {lag: lags.count(lag) for lag in set(lags)}
        seen_by_lag: dict[int, int] = {}
        for key, (lag, lag_threshold) in zip(lag_result_keys(lag_settings), lag_settings):
            lag_threshold = float(lag_threshold)
            seen_by_lag[lag] = seen_by_lag.get(lag, 0) + 1
            data_key = key
            if (data_key + "_cumulative" not in results and counts_by_lag[lag] > 1):
                legacy_key = f"lag{lag}_variant{seen_by_lag[lag]}"
                if legacy_key + "_cumulative" in results:
                    data_key = legacy_key
            jobs.append(_Job(save_scalar_heatmap, (
                folder / f"cumulative_colour_change_{key}_heatmap.png", reference,
                results[data_key + "_cumulative"],
                mask, f"Cumulative colour change between frames {lag} apart "
                      f"(steps ≥ {lag_threshold:g} ΔE*ab)",
                f"Cumulative ΔE*ab; steps < {lag_threshold:g} excluded")))
            comparison.append((f"{frame_lag_label(lag)} (steps ≥ {lag_threshold:g} ΔE*ab)",
                               results[data_key + "_mean_by_frame"]))
        jobs.append(_Job(save_cumulative_colour_series, (folder / "cumulative_colour_lags_time_series.png",
                                                         elapsed, comparison, start)))
        jobs.append(_Job(save_cumulative_colour_derivative, (
            folder / "cumulative_colour_lags_time_series_derivative.png", elapsed, comparison, start)))
        steps = frame_step_series(folder, lag_settings, len(elapsed))
        if steps:
            jobs.append(_Job(save_frame_colour_difference_series, (
                folder / "frame_colour_difference_time_series.png", elapsed, steps, start)))
    if all("real_" + key in results for key in real_colour.REAL_COLOUR_KEYS):
        real = {key: results["real_" + key] for key in real_colour.REAL_COLOUR_KEYS}
        text = start_label(start)
        jobs += [
            _Job(real_colour.save_real_colour_kymographs, (folder, elapsed, real["radial"], real["sector"], text)),
            _Job(real_colour.save_real_colour_palette, (folder / "real_colour_palette_time.png", elapsed,
                                                        real["palette"], real["palette_fraction"], text)),
            _Job(real_colour.save_real_colour_histogram_snapshots, (
                folder / "real_colour_histograms_snapshots.png", elapsed, counts, real["ab"],
                HISTOGRAM_MAGNITUDES, text)),
        ]
    else:
        log("Cache has no real-colour data: a full analysis is required for the real-colour figures.")
    return jobs


def render_all(folder: Path, results: dict, workers: int = 1, videos: bool = False, fps: float = 12.0,
               video_names: Optional[set] = None) -> None:
    """Draw every figure (and optionally the data-only videos) from ``load_results`` data.

    Figures are independent, so with ``workers`` > 1 they are drawn by that many processes at once.
    ``video_names`` selects the videos drawn when ``videos`` is true. ``histograms`` includes the
    frame-to-frame and lagged ΔE*ab histogram videos; ``cumulative`` includes the lagged histograms too.
    """
    jobs = _figure_jobs(folder, results)
    log(f"Drawing {len(jobs)} figures ({max(1, min(workers, len(jobs)))} workers)")
    bar = Progress("Figures", len(jobs))
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            for future in concurrent.futures.as_completed([pool.submit(_run_job, job) for job in jobs]):
                future.result()
                bar.update()
    else:
        for job in jobs:
            _run_job(job)
            bar.update()
    bar.close()
    if not videos or not results["cache"]:
        return
    counts = {key: results["hist_" + key] for key, _, _, _ in HISTOGRAM_MAGNITUDES}
    elapsed, start = list(results["elapsed"]), results["start"]
    wanted = {"histograms", "real"} if video_names is None else set(video_names)
    tasks = []
    if "histograms" in wanted:
        tasks.append((folder / "colour_histograms_timelapse.mp4", HistogramVideoRenderer, (elapsed, counts, start),
                      "Histogram video"))
    if "real" in wanted and all("real_" + key in results for key in real_colour.REAL_COLOUR_KEYS):
        arguments = (elapsed, counts, results["real_ab"], results["real_radial"], results["real_palette"],
                     results["real_palette_fraction"], HISTOGRAM_MAGNITUDES, start_label(start), format_elapsed)
        tasks.append((folder / "real_colour_timelapse.mp4", real_colour.RealColourVideoRenderer, arguments,
                      "Real-colour video"))
    if video_names is None or {"histograms", "cumulative"} & wanted:
        if ("frame_to_frame_delta_e_histogram" in results
                and "frame_to_frame_histogram_source_frame" in results):
            tasks.append((
                folder / "colour_frame_to_frame_delta_e_histogram_timelapse.mp4",
                ColourDifferenceHistogramRenderer,
                (elapsed, results["frame_to_frame_delta_e_histogram"],
                 results["frame_to_frame_histogram_source_frame"], "Frame-to-frame ΔE*ab histogram",
                 float(results.get("min_colour_threshold", 1.0)), start),
                "Frame-to-frame ΔE*ab histogram",
            ))
        else:
            log("Cache lacks the frame-to-frame ΔE*ab histogram; rerun with --replot FOLDER "
                "--videos cumulative and the photo folder as input to compute it.")
        lag_values = [int(value) for value in results.get("lag_values", [])]
        lag_thresholds = [float(value) for value in results.get("lag_thresholds", [])]
        lag_settings = list(zip(lag_values, lag_thresholds))
        lag_keys = lag_result_keys(lag_settings)
        for key, (lag, threshold) in zip(lag_keys, lag_settings):
            counts_key = key + "_delta_e_histogram"
            source_key = key + "_histogram_source_frame"
            if counts_key not in results or source_key not in results:
                log(f"Cache lacks the ΔE*ab histogram for {key}; rerun with --replot FOLDER --videos cumulative "
                    "and the photo folder as input to compute it.")
                continue
            tasks.append((
                folder / f"colour_{key}_delta_e_histogram_timelapse.mp4",
                ColourDifferenceHistogramRenderer,
                (elapsed, results[counts_key], results[source_key],
                 f"Lag-{lag} ΔE*ab histogram (threshold {threshold:g})", threshold, start),
                f"Lag-{lag} ΔE*ab histogram",
            ))
    if not tasks:
        return
    log(f"Rendering {len(tasks)} video(s)")
    per_video = max(1, workers // len(tasks))
    if workers > 1:
        # One thread per video keeps both encoders busy; the drawing happens in the worker processes.
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as threads:
            futures = [threads.submit(render_video_parallel, output, fps, len(elapsed), factory, arguments,
                                      per_video, label) for output, factory, arguments, label in tasks]
            for future in futures:
                future.result()
    else:
        # Matplotlib is not thread-safe, so a single process draws the videos one after the other.
        for output, factory, arguments, label in tasks:
            render_video_parallel(output, fps, len(elapsed), factory, arguments, 1, label)
