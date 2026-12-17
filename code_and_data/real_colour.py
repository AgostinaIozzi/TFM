"""Real-colour (as seen) views of the specimen by position and time.

Everything here works on the aligned 8-bit BGR frame, so colours are drawn exactly as the camera
recorded them (sRGB), not as Lab/ΔE magnitudes.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib.collections import PolyCollection
import matplotlib.pyplot as plt
import numpy as np

PALETTE_SIZE = 6
PALETTE_BITS = 4
AB_BINS = 32
AB_RANGE = (-64.0, 64.0)


def sector_index(shape: tuple[int, int], centre_x: float, centre_y: float, sectors: int) -> np.ndarray:
    """Angular sector (0..sectors-1, counter-clockwise from +x in image coordinates) of every pixel."""
    grid_y, grid_x = np.indices(shape, dtype=np.float32)
    angle = np.arctan2(grid_y - centre_y, grid_x - centre_x)
    return np.minimum(((angle + np.pi) / (2 * np.pi) * sectors).astype(np.int32), sectors - 1)


def mean_colour_by_group(aligned: np.ndarray, in_roi: np.ndarray, group: np.ndarray, count: int) -> np.ndarray:
    """Mean BGR colour of the specimen pixels in each group; empty groups are NaN. Shape (count, 3)."""
    labels = group[in_roi]
    totals = np.bincount(labels, minlength=count)
    result = np.full((count, 3), np.nan, dtype=np.float32)
    for channel in range(3):
        sums = np.bincount(labels, weights=aligned[:, :, channel][in_roi], minlength=count)
        np.divide(sums, totals, out=result[:, channel], where=totals > 0)
    return result


def dominant_colours(aligned: np.ndarray, in_roi: np.ndarray, size: int = PALETTE_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Most frequent colour clusters (coarse RGB grid) as mean BGR colours and pixel fractions.

    Clusters are sorted by brightness so a stacked bar changes smoothly over time.
    """
    shift = 8 - PALETTE_BITS
    pixels = aligned[in_roi].astype(np.int32)
    code = ((pixels[:, 0] >> shift) << (2 * PALETTE_BITS)) | ((pixels[:, 1] >> shift) << PALETTE_BITS) | (pixels[:, 2] >> shift)
    levels = 1 << (3 * PALETTE_BITS)
    counts = np.bincount(code, minlength=levels)
    top = np.argsort(counts)[::-1][:size]
    colours = np.zeros((size, 3), dtype=np.float32)
    fractions = np.zeros(size, dtype=np.float32)
    nonempty = counts[top] > 0
    for channel in range(3):
        sums = np.bincount(code, weights=pixels[:, channel], minlength=levels)
        np.divide(sums[top], counts[top], out=colours[:, channel], where=nonempty)
    if code.size:
        fractions[nonempty] = counts[top[nonempty]] / code.size
    order = np.argsort(colours.sum(axis=1))
    return colours[order], fractions[order]


def ab_histogram(lab: np.ndarray, in_roi: np.ndarray) -> np.ndarray:
    """2-D histogram of a* (rows) and b* (columns) over the specimen, out-of-range values clipped to the edge."""
    low, high = AB_RANGE
    a = np.clip(lab[:, :, 1][in_roi], low, np.nextafter(high, low))
    b = np.clip(lab[:, :, 2][in_roi], low, np.nextafter(high, low))
    return np.histogram2d(a, b, bins=AB_BINS, range=(AB_RANGE, AB_RANGE))[0].astype(np.int32)


def frame_real_colour(
    aligned: np.ndarray, lab: np.ndarray, in_roi: np.ndarray, radial_bin: np.ndarray, radial_count: int,
    sector_bin: np.ndarray, sector_count: int,
) -> dict[str, np.ndarray]:
    palette, fractions = dominant_colours(aligned, in_roi)
    return {
        "radial": mean_colour_by_group(aligned, in_roi, radial_bin, radial_count),
        "sector": mean_colour_by_group(aligned, in_roi, sector_bin, sector_count),
        "palette": palette,
        "palette_fraction": fractions,
        "ab": ab_histogram(lab, in_roi),
    }


def bgr_to_rgb_float(bgr: np.ndarray) -> np.ndarray:
    """BGR values in 0..255 to RGB floats in 0..1 for matplotlib."""
    return np.clip(np.asarray(bgr, dtype=np.float64)[..., ::-1] / 255.0, 0.0, 1.0)


def lab_to_rgb_float(lightness: float, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """sRGB (0..1) of CIELAB colours sharing one lightness; out-of-gamut colours are clipped."""
    lab = np.stack([np.full(a.shape, lightness * 255.0 / 100.0), a + 128.0, b + 128.0], axis=-1)
    lab = np.clip(lab, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR).reshape(*a.shape, 3)
    return bgr_to_rgb_float(bgr)


def _histogram_mean(counts: np.ndarray, low: float, high: float) -> float:
    centres = low + (np.arange(counts.size) + 0.5) * (high - low) / counts.size
    return float((centres * counts).sum() / max(counts.sum(), 1))


def _kymograph(output: Path, elapsed, data, start_text: str, ylabel: str, title: str,
               extent_y: tuple[float, float], flip: bool = False) -> None:
    hours = np.asarray(elapsed, dtype=np.float64) / 3600.0
    last = hours[-1] if hours[-1] > hours[0] else hours[0] + 1.0
    image = bgr_to_rgb_float(np.nan_to_num(data, nan=0.0)).transpose(1, 0, 2)
    figure, axis = plt.subplots(figsize=(10, 5), dpi=180)
    axis.imshow(image, origin="lower", aspect="auto", extent=(hours[0], last, *extent_y), interpolation="nearest")
    # axis.set_title(title)
    axis.set_xlabel(f"Elapsed time since experiment start [h]\n{start_text}")
    axis.set_ylabel(ylabel)
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def save_real_colour_kymographs(output_folder: Path, elapsed, radial: np.ndarray, sector: np.ndarray,
                                start_text: str) -> None:
    """Time-by-position maps painted with the real mean colour of each ring / sector."""
    _kymograph(output_folder / "real_colour_by_radius_time.png", elapsed, radial, start_text,
               "Normalised radius (0 = centre, 1 = edge)", "Real colour by radius and time",
               (0.0, 1.0))
    _kymograph(output_folder / "real_colour_by_sector_time.png", elapsed, sector, start_text,
               "Direction around the specimen [°] (0 = right, image y downwards)",
               "Real colour by direction and time", (-180.0, 180.0))


def save_real_colour_palette(output: Path, elapsed, palette: np.ndarray, fraction: np.ndarray,
                             start_text: str) -> None:
    """Stacked dominant colours per frame: bar heights are the pixel fractions of each colour cluster."""
    hours = np.asarray(elapsed, dtype=np.float64) / 3600.0
    last = hours[-1] if hours[-1] > hours[0] else hours[0] + 1.0
    frames, size = fraction.shape
    height = 400
    image = np.zeros((height, frames, 3), dtype=np.float64)
    for frame in range(frames):
        total = max(float(fraction[frame].sum()), 1e-9)
        edges = np.round(np.concatenate([[0.0], np.cumsum(fraction[frame])]) / total * height).astype(int)
        for slot in range(size):
            image[edges[slot]:edges[slot + 1], frame] = bgr_to_rgb_float(palette[frame, slot])
    figure, axis = plt.subplots(figsize=(10, 4), dpi=180)
    axis.imshow(image, origin="lower", aspect="auto", extent=(hours[0], last, 0.0, 100.0), interpolation="nearest")
    # axis.set_title(f"Dominant real colours over time (top {size} colour clusters)")
    axis.set_xlabel(f"Elapsed time since experiment start [h]\n{start_text}")
    axis.set_ylabel("Share of the clusters' pixels [%]")
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def _frame_panel_data(counts: dict[str, np.ndarray], ab: np.ndarray, index: int,
                      limits: dict[str, tuple[float, float]], ymax: dict[str, float]):
    lstar = counts["L_star"][index].astype(np.float64)
    mean_l = _histogram_mean(lstar, *limits["L_star"])
    mean_s = _histogram_mean(counts["saturation"][index], *limits["saturation"]) / 255.0
    mean_v = _histogram_mean(counts["value"][index], *limits["value"]) / 255.0
    histograms = []
    for key in ("L_star", "hue"):
        low, high = limits[key]
        values = counts[key][index].astype(np.float64)
        fraction = values / max(values.sum(), 1.0)
        centres = low + (np.arange(values.size) + 0.5) * (high - low) / values.size
        if key == "L_star":
            colours = lab_to_rgb_float_gray(centres)
        else:
            hsv = np.stack([centres, np.full(centres.shape, mean_s * 255.0), np.full(centres.shape, mean_v * 255.0)], axis=-1)
            colours = bgr_to_rgb_float(cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_HSV2BGR).reshape(-1, 3))
        histograms.append((key, centres, fraction, colours))
    low, high = AB_RANGE
    step = (high - low) / AB_BINS
    centres = low + (np.arange(AB_BINS) + 0.5) * step
    grid_a, grid_b = np.meshgrid(centres, centres, indexing="ij")
    rgb = lab_to_rgb_float(mean_l, grid_a, grid_b)
    density = ab.astype(np.float64) / max(ab.sum(), 1.0)
    weight = np.sqrt(density / max(density.max(), 1e-12))
    shown = 1.0 - weight[..., None] * (1.0 - rgb)
    a_low, a_high, b_low, b_high = ymax["ab"]
    chromaticity = shown[a_low:a_high, b_low:b_high]
    extent = (low + b_low * step, low + b_high * step, low + a_low * step, low + a_high * step)
    return mean_l, histograms, chromaticity, extent


def _histogram_bar_vertices(centres: np.ndarray, fractions: np.ndarray, width: float) -> np.ndarray:
    left = centres - width / 2.0
    right = left + width
    bottom = np.zeros_like(fractions)
    return np.stack((
        np.stack((left, bottom), axis=-1),
        np.stack((left, fractions), axis=-1),
        np.stack((right, fractions), axis=-1),
        np.stack((right, bottom), axis=-1),
    ), axis=1)


def _draw_frame_panels(axes, counts: dict[str, np.ndarray], ab: np.ndarray, index: int,
                       limits: dict[str, tuple[float, float]], ymax: dict[str, float]) -> None:
    """Draw the colour-coded L*, hue and a*-b* histograms of one frame on three axes."""
    lightness_axis, hue_axis, ab_axis = axes
    mean_l, histograms, chromaticity, extent = _frame_panel_data(counts, ab, index, limits, ymax)
    for axis, (key, centres, fraction, colours), label in zip(
        (lightness_axis, hue_axis), histograms, ("Lightness L*", "Hue")
    ):
        low, high = limits[key]
        axis.bar(centres, fraction, width=(high - low) / fraction.size, color=colours, edgecolor="none")
        axis.set_xlim(*ymax["x_" + key])
        axis.set_ylim(0, ymax[key])
        axis.set_title(label, fontsize=9)
        axis.set_ylabel("Pixel fraction", fontsize=8)
        axis.tick_params(labelsize=7)
    hue_axis.set_xlabel("OpenCV hue 0-180 (colour at the frame's mean S and V)", fontsize=7)
    ab_axis.imshow(chromaticity, origin="lower", extent=extent,
                   aspect="equal", interpolation="nearest")
    ab_axis.set_xlabel("b* (blue-yellow)", fontsize=8)
    ab_axis.set_ylabel("a* (green-red)", fontsize=8)
    ab_axis.set_title(f"Chromaticity at L* = {mean_l:.0f}", fontsize=9)
    ab_axis.tick_params(labelsize=7)


def lab_to_rgb_float_gray(lightness: np.ndarray) -> np.ndarray:
    """Neutral grey (0..1 RGB) with the given CIE lightness values."""
    zeros = np.zeros_like(lightness)
    return lab_to_rgb_float_vector(lightness, zeros, zeros)


def lab_to_rgb_float_vector(lightness: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lab = np.stack([lightness * 255.0 / 100.0, a + 128.0, b + 128.0], axis=-1)
    lab = np.clip(lab, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    return bgr_to_rgb_float(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR).reshape(-1, 3))


def _panel_limits(magnitudes) -> dict[str, tuple[float, float]]:
    return {key: (low, high) for key, _, low, high in magnitudes}


def _common_ymax(counts: dict[str, np.ndarray], ab: np.ndarray, magnitudes) -> dict:
    """Shared display windows: y maxima, x ranges covering all observed values, and the a*-b* cell window."""
    limits = _panel_limits(magnitudes)
    result: dict = {}
    for key in ("L_star", "hue"):
        density = counts[key].astype(np.float64)
        density /= np.maximum(density.sum(axis=1, keepdims=True), 1.0)
        result[key] = max(float(density.max()) * 1.05, 0.01)
        occupied = np.flatnonzero(counts[key].sum(axis=0))
        low, high = limits[key]
        width = (high - low) / counts[key].shape[1]
        first, last = (occupied[0], occupied[-1] + 1) if occupied.size else (0, counts[key].shape[1])
        result["x_" + key] = (low + max(first - 2, 0) * width, low + min(last + 2, counts[key].shape[1]) * width)
    rows, cols = np.nonzero(ab.sum(axis=0))
    if rows.size:
        result["ab"] = (max(rows.min() - 1, 0), min(rows.max() + 2, AB_BINS),
                        max(cols.min() - 1, 0), min(cols.max() + 2, AB_BINS))
    else:
        result["ab"] = (0, AB_BINS, 0, AB_BINS)
    return result


def snapshot_indices(count: int) -> list[int]:
    """The five frames shown by every snapshot figure: first, 25 %, 50 %, 75 % and last (duplicates merged)."""
    return sorted({0, count // 4, count // 2, (3 * count) // 4, count - 1})


def save_real_colour_histogram_snapshots(output: Path, elapsed, counts, ab, magnitudes, start_text: str) -> None:
    """Five frames (see ``snapshot_indices``): colour-coded L*, hue and a*-b* histograms."""
    chosen = snapshot_indices(len(elapsed))
    limits, ymax = _panel_limits(magnitudes), _common_ymax(counts, ab, magnitudes)
    figure, axes = plt.subplots(len(chosen), 3, figsize=(13, 3.4 * len(chosen)), dpi=150, layout="constrained")
    axes = np.atleast_2d(axes)
    # Plot title: Real-colour histogram snapshots.
    figure.supxlabel(start_text, fontsize=9)
    for row, index in enumerate(chosen):
        _draw_frame_panels(axes[row], counts, ab[index], index, limits, ymax)
        # Panel titles: Lightness L*, Hue and Chromaticity at the frame's mean lightness.
        for axis in axes[row]:
            axis.set_title("")
        axes[row, 0].set_xlabel("Lightness L*")
        axes[row, 0].set_ylabel(f"Pixel fraction\nFrame {index} (t = {elapsed[index] / 3600:.3f} h)")
        mean_l = _histogram_mean(counts["L_star"][index], *limits["L_star"])
        axes[row, 2].set_xlabel(f"b* (blue-yellow)\nL* = {mean_l:.0f}")
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


REAL_COLOUR_KEYS = ("radial", "sector", "palette", "palette_fraction", "ab")


def save_real_colour_images(folder: Path, elapsed, real: dict[str, np.ndarray], counts, magnitudes,
                            start_text: str) -> None:
    """Write every static real-colour figure from the cached per-frame arrays."""
    save_real_colour_kymographs(folder, elapsed, real["radial"], real["sector"], start_text)
    save_real_colour_palette(folder / "real_colour_palette_time.png", elapsed, real["palette"],
                             real["palette_fraction"], start_text)
    save_real_colour_histogram_snapshots(folder / "real_colour_histograms_snapshots.png", elapsed, counts,
                                         real["ab"], magnitudes, start_text)


class RealColourVideoRenderer:
    """Draws the frames of the real-colour video.

    The figure is built once and redrawn for any frame index, in any order, so several worker
    processes can each own a renderer and produce disjoint frame ranges of the same video.
    """

    size = (1280, 720)

    def __init__(self, elapsed, counts, ab, radial: np.ndarray, palette: np.ndarray, fraction: np.ndarray,
                 magnitudes, start_text: str, elapsed_label: Callable[[float], str]) -> None:
        self.elapsed, self.counts, self.ab = elapsed, counts, ab
        self.radial, self.palette, self.fraction = radial, palette, fraction
        self.start_text, self.elapsed_label = start_text, elapsed_label
        # Display windows are fixed for the whole video so successive frames are comparable.
        self.limits, self.ymax = _panel_limits(magnitudes), _common_ymax(counts, ab, magnitudes)
        self.figure = plt.figure(figsize=(12.8, 7.2), dpi=100, layout="constrained")
        grid = self.figure.add_gridspec(2, 3, height_ratios=[3, 1])
        self.axes = [self.figure.add_subplot(grid[0, column]) for column in range(3)]
        self.radial_axis = self.figure.add_subplot(grid[1, 0:2])
        self.palette_axis = self.figure.add_subplot(grid[1, 2])
        _draw_frame_panels(self.axes, counts, ab[0], 0, self.limits, self.ymax)
        _, initial_histograms, _, _ = _frame_panel_data(counts, ab[0], 0, self.limits, self.ymax)
        self.histogram_collections = []
        for axis, (key, centres, values, colours) in zip(self.axes[:2], initial_histograms):
            for patch in axis.containers[-1].patches:
                patch.remove()
            low, high = self.limits[key]
            width = (high - low) / values.size
            bars = PolyCollection(_histogram_bar_vertices(centres, values, width),
                                  facecolors=colours, edgecolors="none")
            bars.set_zorder(1)
            axis.add_collection(bars, autolim=False)
            self.histogram_collections.append(bars)
        self.chromaticity_image = self.axes[2].images[0]
        self.chromaticity_title = self.axes[2].title
        strip = bgr_to_rgb_float(np.nan_to_num(radial[0], nan=0.0))[None, :, :]
        self.radial_image = self.radial_axis.imshow(
            strip, aspect="auto", extent=(0.0, 1.0, 0.0, 1.0), interpolation="nearest")
        self.radial_axis.set_yticks([])
        self.radial_axis.set_xlabel("Real mean colour by normalised radius (0 = centre, 1 = edge)", fontsize=8)
        self.radial_axis.tick_params(labelsize=7)
        edges = np.concatenate([[0.0], np.cumsum(fraction[0])])
        edges /= max(edges[-1], 1e-9)
        self.palette_bars = [
            self.palette_axis.axvspan(edges[slot], edges[slot + 1], color=bgr_to_rgb_float(palette[0, slot]))
            for slot in range(fraction.shape[1])
        ]
        self.palette_axis.set_xlim(0, 1)
        self.palette_axis.set_yticks([])
        self.palette_axis.set_xlabel("Dominant colours (share of pixels)", fontsize=8)
        self.palette_axis.tick_params(labelsize=7)
        self.title = self.figure.suptitle(
            "Real colour | frame 000000/000000 | 000.000 h elapsed | Experiment start unavailable")
        self.figure.canvas.draw()
        self.figure.set_layout_engine(None)
        for collection in self.histogram_collections:
            collection.set_animated(True)
        for artist in (self.chromaticity_image, self.chromaticity_title, self.radial_image,
                       *self.palette_bars, self.title):
            artist.set_animated(True)
        for axis in (*self.axes, self.radial_axis, self.palette_axis):
            for spine in axis.spines.values():
                spine.set_animated(True)
        self.chromaticity_title.set_animated(True)
        self.figure.canvas.draw()
        self._background = self.figure.canvas.copy_from_bbox(self.figure.bbox)

    def frame(self, index: int, before_draw: Callable[[], None] | None = None) -> np.ndarray:
        """Return video frame ``index`` as an 8-bit BGR image."""
        mean_l, histograms, chromaticity, _ = _frame_panel_data(
            self.counts, self.ab[index], index, self.limits, self.ymax)
        for collection, (key, centres, fractions, colours) in zip(self.histogram_collections, histograms):
            low, high = self.limits[key]
            collection.set_verts(_histogram_bar_vertices(centres, fractions, (high - low) / fractions.size))
            collection.set_facecolors(colours)
        self.chromaticity_image.set_data(chromaticity)
        self.chromaticity_title.set_text(f"Chromaticity at L* = {mean_l:.0f}")
        strip = bgr_to_rgb_float(np.nan_to_num(self.radial[index], nan=0.0))[None, :, :]
        self.radial_image.set_data(strip)
        edges = np.concatenate([[0.0], np.cumsum(self.fraction[index])])
        edges /= max(edges[-1], 1e-9)
        for slot, patch in enumerate(self.palette_bars):
            patch.set_bounds(edges[slot], 0, edges[slot + 1] - edges[slot], 1)
            patch.set_facecolor(bgr_to_rgb_float(self.palette[index, slot]))
        self.title.set_text(
            f"Real colour | frame {index + 1}/{len(self.elapsed)} | "
            f"{self.elapsed_label(self.elapsed[index])} elapsed | {self.start_text}"
        )
        if before_draw is not None:
            before_draw()
            self.figure.canvas.draw()
            self._background = self.figure.canvas.copy_from_bbox(self.figure.bbox)
        else:
            self.figure.canvas.restore_region(self._background)
        for axis, collection in zip(self.axes[:2], self.histogram_collections):
            axis.draw_artist(collection)
        self.axes[2].draw_artist(self.chromaticity_image)
        self.radial_axis.draw_artist(self.radial_image)
        for patch in self.palette_bars:
            self.palette_axis.draw_artist(patch)
        for axis in (*self.axes, self.radial_axis, self.palette_axis):
            for spine in axis.spines.values():
                axis.draw_artist(spine)
        self.axes[2].draw_artist(self.chromaticity_title)
        self.figure.draw_artist(self.title)
        self.figure.canvas.blit(self.figure.bbox)
        return cv2.cvtColor(np.asarray(self.figure.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)

    def close(self) -> None:
        plt.close(self.figure)
