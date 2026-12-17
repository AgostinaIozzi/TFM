#!/usr/bin/env python3
r"""
dta_analysis.py -- Rigorous analysis of MISTRAS/Physical Acoustics AEwin PCI-2 `.DTA`
Acoustic Emission (AE) data files.

Context
-------
The `.DTA` file is the *raw binary* AEwin data file (not the ASCII hit catalogue).
Its structure was reverse-engineered and cross-validated (see README notes / the
`_explore_dta*.py` scripts). Record framing:

    [uint16 LE length][1 byte message-id][length-1 bytes body]

Message ids found:
    8    -> hardware/setup block (version, date, channel config)          (1 record)
    208  -> time-mark record                                              (1 record)
    173  -> AE waveform (int16 samples, 1 per hit)                         (N_hits records)
    1    -> AE hit feature record (rise/counts/energy/duration/amp/...)    (N_hits records)
    2    -> time-driven record: 4 channels sampled every time-driven rate  (many records)

Physics captured for the clay+water sample heated by an IR lamp with 4 transducers:
  - AE hit activity (labquakes) as the wet clay heats, dries and cracks.
  - Per-hit amplitude (dB), duration (us), counts, rise time (us), average
    frequency (kHz) and *absolute energy*.
  - Continuous per-channel signal level (time-driven) and the parametric input
    (temperature) over the whole run.
  - Statistical distribution of energies + Maximum-Likelihood power-law exponent.

Usage
-----
    # Analyse every dated .DTA in the current folder (auto grouped by day):
    python dta_analysis.py

    # Analyse specific files / globs:
    python dta_analysis.py TEST_15_05_2026_01.DTA
    python dta_analysis.py "*_28_05_2026_*.DTA" "*_29_05_2026_*.DTA"

    # Force a re-parse (ignore the *.cache.npz), custom output folder:
    python dta_analysis.py --recompute --outdir results

Every file is parsed once (slow, ~1-2 min for 1 GB) then cached under
`<outdir>/cache/`; subsequent runs are instant, which makes comparing many
files / many days convenient. Fixed acquisition parameters are written to
`<outdir>/fixed_parameters.md`.

Command reference
-----------------
Run from the folder containing this script, or pass paths relative to it:

    python dta_analysis.py
        Find dated `.DTA` files recursively below the current folder, analyse
        them, write plots/CSVs/reports, and group the results by day.
    python dta_analysis.py path\to\file.DTA
        Analyse one file.
    python dta_analysis.py "2026-07-28\*.DTA"
        Analyse files matching a wildcard. Quote wildcards in PowerShell so
        the script, rather than the shell, expands them.
    python dta_analysis.py 2026-07-28
        Analyse every dated `.DTA` below a directory recursively.
    python dta_analysis.py --range 1 10
        Keep only test numbers 1 through 10 (inclusive).
    python dta_analysis.py --recompute --outdir results
        Ignore existing caches and write results to `results`.
    python dta_analysis.py --no-plots --no-csv
        Parse/cache/report data without creating PNGs or hit CSV files.
    python dta_analysis.py --no-gif
        Keep GIF export disabled explicitly (GIF generation is currently
        disabled in `main`, even without this option).
    python dta_analysis.py --lay-file Agos_4sensors_01.lay
        Verify the decoded setup against a different AEwin layout file.
    python dta_analysis.py --dpi 180 --wave-cache 40
        Increase image resolution and retain more example waveforms.

Execution overview
------------------
1. `main()` parses command-line options and discovers valid dated `.DTA` files.
2. `get_data()` loads a fresh cache or calls `parse_dta_file()` to decode the
   binary record stream. The parser collects hit fields, time-driven values,
   setup metadata, and compressed waveform copies.
3. `_calibrate_and_derive()` converts waveform counts to absolute energy.
4. `summarize()` and `write_hit_catalogue_csv()` create textual and tabular
   per-file outputs.
5. `combine_day_group()` joins files from the same date on one continuous time
   axis; `plot_single()` creates that day's figures.
6. `plot_comparison()` creates cross-file/cross-day figures when applicable.
7. The final setup consistency check and stable Markdown report record the
   acquisition parameters and flag changes between runs.

The script does not move files automatically during normal analysis. The
separate `organize_data_by_day()` helper can be called by other code when a
root-folder reorganization is explicitly desired.
"""
from __future__ import annotations

# Standard-library modules handle the CLI, binary/text files, timestamps,
# regular expressions, JSON cache metadata, and deterministic number formatting.
import argparse
from contextlib import contextmanager
import csv
from copy import copy
import datetime as dt
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
import glob
import json
import math
import os
import re
import sys
import mmap
from dataclasses import dataclass, field, asdict

# NumPy stores decoded signals and performs the vectorized calculations.
import numpy as np

# Matplotlib is forced into a non-interactive backend because this program is
# normally run in batch mode on measurement files, without a desktop display.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import gnuplot_export

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fbfbfb",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#d0d0d0",
    "grid.linewidth": 0.55,
    "grid.alpha": 0.65,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#b0b0b0",
    "legend.framealpha": 0.92,
    "savefig.facecolor": "white",
    "savefig.dpi": 180,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})


# The helpers below are installed around Figure.savefig so every generated
# figure is checked for legends hiding plotted data before it reaches disk.

def _show_progress(label, completed, total):
    fraction = completed / total if total else 1.0
    filled = min(20, int(fraction * 20))
    line = (f"  {label} [{'#' * filled}{'-' * (20 - filled)}] "
            f"{completed:,}/{total:,} ({fraction * 100:.1f}%)")
    print(line, flush=True)


_report_figure_saves = False
# Set by --gnuplot: every PNG figure is exported as editable gnuplot files instead.
GNUPLOT_MODE = False


@contextmanager
def _report_figures():
    global _report_figure_saves
    previous = _report_figure_saves
    _report_figure_saves = True
    try:
        yield
    finally:
        _report_figure_saves = previous


def _bbox_is_empty(bbox):
    # Treat missing, malformed, non-finite, or zero-area bounds as unusable.
    if bbox is None:
        return True
    try:
        pts = np.asarray(bbox.get_points(), dtype=float)
    except Exception:
        return True
    if pts.size == 0:
        return True
    if not np.all(np.isfinite(pts)):
        return True
    return bool(np.allclose(pts[:, 0], pts[0, 0]) and np.allclose(pts[:, 1], pts[0, 1]))


def _points_in_bbox(points, bbox):
    # Normalize candidate points and test whether any lies inside the legend.
    if points is None or len(points) == 0:
        return False
    pts = np.asarray(points, dtype=float)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.shape[1] != 2:
        return False
    if not np.all(np.isfinite(pts)):
        pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.size == 0:
        return False
    x0, y0, x1, y1 = bbox.extents
    xs = pts[:, 0]
    ys = pts[:, 1]
    return bool(np.any((xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)))


def _artist_points_in_legend(artist, ax, legend_box):
    # Matplotlib artists expose data in different ways, so check scatter,
    # marked lines, and path-based artists separately.
    if artist is None:
        return False
    try:
        if hasattr(artist, "get_offsets"):
            offsets = artist.get_offsets()
            if offsets is not None and len(offsets):
                pts = np.asarray(offsets)
                if pts.ndim == 2 and pts.shape[1] >= 2:
                    display = ax.transData.transform(pts[:, :2])
                    return _points_in_bbox(display, legend_box)
    except Exception:
        pass

    marker = getattr(artist, "get_marker", lambda: None)()
    is_line_like = hasattr(artist, "get_xdata") and hasattr(artist, "get_ydata")
    if is_line_like and marker not in (None, "", "None", "none"):
        try:
            xs = np.asarray(artist.get_xdata(), dtype=float)
            ys = np.asarray(artist.get_ydata(), dtype=float)
            if xs.size and ys.size:
                pts = np.column_stack([xs, ys])
                display = ax.transData.transform(pts)
                return _points_in_bbox(display, legend_box)
        except Exception:
            pass

    try:
        if hasattr(artist, "get_path") and hasattr(artist, "get_transform"):
            if not is_line_like or marker not in (None, "", "None", "none"):
                path = artist.get_path()
                if path is not None and path.vertices.size:
                    verts = artist.get_transform().transform(path.vertices)
                    if verts.size:
                        return _points_in_bbox(verts, legend_box)
    except Exception:
        pass
    return False


def _assert_no_legend_overlap(fig):
    """Raise if any legend covers a plotted data point or another legend."""
    if fig is None or not fig.axes:
        return
    # Without legends there is nothing to check, so skip the layout pass.
    if not any(ax.get_legend() is not None for ax in fig.axes):
        return
    try:
        # Lay out text and artists without rasterising them; savefig renders later.
        fig.draw_without_rendering()
        renderer = fig.canvas.get_renderer()
    except Exception:
        return

    # First collect all visible legend rectangles in display coordinates.
    legend_boxes = []
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is None:
            continue
        try:
            box = legend.get_window_extent(renderer)
        except Exception:
            continue
        if box is not None and not _bbox_is_empty(box):
            legend_boxes.append((ax, legend, box))

    # A legend must not overlap another legend, even when the axes differ.
    for i, (ax_i, _, box_i) in enumerate(legend_boxes):
        for ax_j, _, box_j in legend_boxes[i + 1:]:
            if box_i.overlaps(box_j):
                raise RuntimeError(
                    f"Legend overlap detected between two legends on {ax_i.get_title() or ax_i.get_label() or 'plot'} "
                    f"and {ax_j.get_title() or ax_j.get_label() or 'plot'}. Move one legend away from the other."
                )

    # Then check plotted artists on each axes against that axes' legend.
    for ax, legend, legend_box in legend_boxes:
        artists = list(ax.lines) + list(ax.collections) + list(ax.patches)
        for artist in artists:
            if artist is legend:
                continue
            if _artist_points_in_legend(artist, ax, legend_box):
                title = ax.get_title() or ax.get_label() or "plot"
                raise RuntimeError(
                    f"Legend overlap detected on {title}: a legend covers plotted data. Move the legend outside the data area."
                )


_LEGEND_FALLBACK_LOCS = ("upper right", "upper left", "lower left", "lower right",
                         "center right", "center left", "lower center", "upper center")


def _relocate_overlapping_legends(fig):
    """Move legends that cover data to a free corner, or outside the axes.

    Returns True when a legend had to be moved outside the axes, which needs a
    tight bounding box when saving so the legend is not clipped.
    """
    moved_outside = False
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is None:
            continue
        try:
            _assert_no_legend_overlap_for(fig, ax)
            continue
        except RuntimeError:
            pass
        placed = False
        for loc in _LEGEND_FALLBACK_LOCS:
            legend.set_loc(loc)
            legend.set_bbox_to_anchor(None)
            try:
                _assert_no_legend_overlap_for(fig, ax)
                placed = True
                break
            except RuntimeError:
                continue
        if not placed:
            legend.set_loc("upper left")
            legend.set_bbox_to_anchor((1.02, 1.0), transform=ax.transAxes)
            moved_outside = True
    return moved_outside


def _assert_no_legend_overlap_for(fig, ax):
    # Check one axes' legend against its data and against the other legends.
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    legend = ax.get_legend()
    box = legend.get_window_extent(renderer)
    for other in fig.axes:
        other_legend = other.get_legend()
        if other_legend is not None and other_legend is not legend \
                and box.overlaps(other_legend.get_window_extent(renderer)):
            raise RuntimeError("legend overlaps another legend")
    for artist in list(ax.lines) + list(ax.collections) + list(ax.patches):
        if _artist_points_in_legend(artist, ax, box):
            raise RuntimeError("legend covers plotted data")


_original_figure_savefig = matplotlib.figure.Figure.savefig


def _checked_figure_savefig(self, *args, **kwargs):
    # Preserve Matplotlib's original save operation after the safety check.
    path = args[0] if args else kwargs.get("fname")
    if _report_figure_saves and isinstance(path, (str, os.PathLike)):
        print(f"  Rendering figure: {path}", flush=True)
    # Animation frames of a figure already checked once skip the repeated layout pass.
    if not (getattr(self, "_legend_checked", False) and not isinstance(path, (str, os.PathLike))):
        # Overlaps are repaired automatically; the strict check then confirms the result.
        if any(ax.get_legend() is not None for ax in self.axes) and _relocate_overlapping_legends(self):
            kwargs.setdefault("bbox_inches", "tight")
        _assert_no_legend_overlap(self)
    if GNUPLOT_MODE and isinstance(path, (str, os.PathLike)) and str(path).lower().endswith(".png"):
        try:
            scripts = gnuplot_export.export_figure(self, str(path), dpi=kwargs.get("dpi") or 130)
        except gnuplot_export.Unsupported as exc:
            print(f"  gnuplot: {os.path.basename(str(path))} cannot be exported ({exc}); saving PNG instead.", flush=True)
        else:
            print(f"  gnuplot script: {scripts[0]}", flush=True)
            return None
    return _original_figure_savefig(self, *args, **kwargs)


matplotlib.figure.Figure.savefig = _checked_figure_savefig

# ----------------------------------------------------------------------------
# Physical / acquisition constants
# ----------------------------------------------------------------------------
# These values describe the instrument and the assumptions used when converting
# raw integer samples into physical units. Changing one changes derived results.
R_OHM = 10_000.0                 # feedback resistance for absolute energy (sec 3.2)
PREAMP_DB = 60.0                 # pre-amplifier gain  (sec 3.2 / 4.3)
AMP_OFFSET_DB = 60.0             # A(dB)=20 log10(Vmax/1uV) - 60 dB   (sec 3.2)
ADC_BITS = 16
ADC_FULLSCALE_V = 10.0           # PCI-2 max input before saturation = 10 V (=> 80 dB)
HLT_US = 1000                    # user-provided HLT override for reporting [us]

TICK_SECONDS = 0.25e-6           # AE time-of-test tick (validated: 40000 ticks = 10 ms)
FS_WAVEFORM = 1.0e6              # waveform sample rate  (validated ~1 MSPS)
TD_RATE_S = 10.0e-3             # time-driven rate (validated from id=2 spacing)
ACTIVITY_BIN_SECONDS = 20.0 * 60.0  # fixed activity histogram width [s]
WAVE_HEADER_BYTES = 15           # [01][6B time][u16 chan][3x u16] then int16 samples

# Analysis filters
ENERGY_MIN_AJ = 0.000           # discard hits with absolute energy below this value
DROP_ZERO_DURATION = True        # discard hits with duration D = 0 (electric spikes)

EPS_REFERENCE = 1.66             # theoretical energy PDF exponent (GR-equivalent)
DTA_ABS_ENERGY_SCALE = 1074.113849363076

# Message ids
MID_SETUP, MID_TIMEMARK, MID_WAVE, MID_HIT, MID_TD = 8, 208, 173, 1, 2

CACHE_VERSION = 13
WAVE_EVO_POINTS = 160
HIT_BODY_BYTES = 45


@lru_cache(maxsize=1024)
def _wave_evo_source_x(size: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, size)


_WAVE_EVO_DST_X = np.linspace(0.0, 1.0, WAVE_EVO_POINTS)

# AEwin stores the parametric channel as a 16-bit raw value. This affine
# calibration is also used when reconstructing PARA1 in the hit CSV export.
PARAM_RAW_OFFSET = 256.0
PARAM_VALUE_OFFSET = 14.702342396313368
PARAM_VALUE_PER_COUNT = 0.06122027649769584


def _calibrate_parametric(raw_value):
    """Convert AEwin's raw parametric count to the recorded physical scale."""
    return PARAM_VALUE_OFFSET + PARAM_VALUE_PER_COUNT * (raw_value - PARAM_RAW_OFFSET)


# ----------------------------------------------------------------------------
# Filename nomenclature  TEST_dd_mm_yy_testnumber.DTA   (yy may be 2 or 4 digit)
# ----------------------------------------------------------------------------
# Only files with a recognizable date and non-zero test number are accepted by
# input discovery; unrelated files in the workspace are ignored.
NOMEN_RE = re.compile(r"^[A-Z]+[_-](\d{2})[_-](\d{2})[_-](\d{2,4})[_-](\d+)(?:\.DTA|\.AST)$", re.IGNORECASE)


def _date_dir_name_from_tag(tag: FileTag | None) -> str:
    # Use a neutral folder name when a caller supplies an unparseable filename.
    if tag is None or not tag.year or not tag.month or not tag.day:
        return "results"
    return f"{tag.year:04d}-{tag.month:02d}-{tag.day:02d}"


def _auto_outdir_name(files: list[str]) -> str:
    # Keep outputs predictable: one date gets one folder, several dates get a range.
    tags = [parse_nomenclature(os.path.abspath(f)) for f in files if os.path.exists(f)]
    valid = [t for t in tags if t.year and t.month and t.day]
    if not valid:
        return "dta_results"
    dates = sorted({t.date_str for t in valid})
    if len(dates) == 1:
        return f"results_{dates[0]}"
    return f"results_{dates[0]}_to_{dates[-1]}"


@dataclass
class FileTag:
    """Filename-derived identity used for labels, grouping, and output names."""
    path: str
    day: int
    month: int
    year: int
    test: int

    @property
    def date_key(self) -> tuple:
        return (self.year, self.month, self.day)

    @property
    def date_str(self) -> str:
        return f"{self.year:04d}-{self.month:02d}-{self.day:02d}"

    @property
    def label(self) -> str:
        return f"{self.date_str} #{self.test}"


def parse_nomenclature(path: str) -> FileTag:
    """Parse TEST_dd_mm_yy_testnumber.DTA. Falls back gracefully if it does not match."""
    name = os.path.basename(path)
    m = NOMEN_RE.search(name)
    if not m:
        return FileTag(path=path, day=0, month=0, year=0, test=0)
    day, month, yy, test = (int(g) for g in m.groups())
    year = yy if yy > 99 else (2000 + yy)
    return FileTag(path=path, day=day, month=month, year=year, test=test)


def _parse_mass_filename_date(name: str):
    """Return (year, month, day) for a mass file like mass_23_07_2026 or mass_29_07_2026_2."""
    m = re.search(r"mass[_-]?(\d{2})[_-]?(\d{2})[_-]?(\d{4})(?:[_-]?\d+)?", name, re.IGNORECASE)
    if not m:
        return None
    day, month, year = (int(g) for g in m.groups())
    return (year, month, day)


def _parse_ae_setup_datetime(value):
    # Setup strings sometimes contain a leading control byte or extra text.
    if not value or not isinstance(value, str):
        return None
    text = value.strip().lstrip("\x00")
    match = re.search(r"[A-Z][a-z]{2}\s+[A-Z][a-z]{2}\s+\d+\s+\d{2}:\d{2}:\d{2}\s+\d{4}", text)
    if match:
        try:
            return dt.datetime.strptime(match.group(0), "%a %b %d %H:%M:%S %Y")
        except ValueError:
            pass
    try:
        return dt.datetime.strptime(text, "%a %b %d %H:%M:%S %Y")
    except ValueError:
        return None


def load_mass_data_for_day(day_key, mass_root: str | None = None, include_following_day: bool = False):
    """Return sorted same-day mass points as (timestamp, mass) tuples, if the mass folder contains data."""
    if isinstance(day_key, FileTag):
        day_key = (day_key.year, day_key.month, day_key.day)
    if not day_key or len(day_key) != 3:
        return []
    year, month, day = day_key
    target = (int(year), int(month), int(day))

    # Search an explicit folder first; otherwise support both common working
    # directory layouts without requiring the caller to configure a path.
    candidates = [mass_root] if mass_root else [
        os.path.join(os.getcwd(), "mass"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "mass"),
    ]
    seen = set()
    series = []
    target_date = dt.date(*target)
    accepted_dates = {target_date}
    if include_following_day:
        accepted_dates.add(target_date + dt.timedelta(days=1))
    # Keep only positive measurements from files whose encoded date and row date
    # both match the requested experiment day.
    for root in candidates:
        if not root or root in seen:
            continue
        seen.add(root)
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name)
            if not os.path.isfile(path):
                continue
            if not (name.lower().startswith("mass") or name.lower().startswith("mass_")):
                continue
            parsed_date = _parse_mass_filename_date(name)
            if parsed_date not in {(value.year, value.month, value.day) for value in accepted_dates}:
                continue
            try:
                with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as fh:
                    for raw in fh:
                        parts = [p.strip() for p in raw.replace(";", "\t").split()]
                        if len(parts) < 3:
                            continue
                        time_text, date_text, mass_text = parts[0], parts[1], parts[2]
                        try:
                            stamp = dt.datetime.strptime(f"{date_text} {time_text}", "%d/%m/%Y %H:%M:%S")
                            mass = float(mass_text.replace(",", "."))
                        except ValueError:
                            continue
                        if stamp.date() not in accepted_dates:
                            continue
                        if mass > 0:
                            series.append((stamp, mass))
            except OSError:
                continue
    if not series:
        return []
    series.sort(key=lambda item: item[0])
    return series



# ----------------------------------------------------------------------------
# Parsed data container
# ----------------------------------------------------------------------------
@dataclass
class DTAData:
    """All decoded arrays plus metadata and representative waveform samples."""
    tag: FileTag
    meta: dict = field(default_factory=dict)

    # per-hit arrays (length = n_hits)
    hit_t: np.ndarray = field(default_factory=lambda: np.empty(0))          # time [s]
    hit_ch: np.ndarray = field(default_factory=lambda: np.empty(0))         # channel 1..4
    hit_amp: np.ndarray = field(default_factory=lambda: np.empty(0))        # amplitude [dB]
    hit_dur: np.ndarray = field(default_factory=lambda: np.empty(0))        # duration [us]
    hit_counts: np.ndarray = field(default_factory=lambda: np.empty(0))     # ring-down counts
    hit_rise: np.ndarray = field(default_factory=lambda: np.empty(0))       # rise time [us]
    hit_afreq: np.ndarray = field(default_factory=lambda: np.empty(0))      # average frequency [kHz]
    hit_peak_cnt: np.ndarray = field(default_factory=lambda: np.empty(0))   # waveform peak [ADC counts]
    hit_sumsq: np.ndarray = field(default_factory=lambda: np.empty(0))      # sum of squared ADC counts
    hit_param: np.ndarray = field(default_factory=lambda: np.empty(0))      # parametric input (~temperature)
    hit_e_field: np.ndarray = field(default_factory=lambda: np.empty(0))    # stored PAC 'energy' field
    hit_raw_body: np.ndarray = field(default_factory=lambda: np.empty((0, HIT_BODY_BYTES), dtype=np.uint8))

    # derived (post-calibration)
    hit_energy_aj: np.ndarray = field(default_factory=lambda: np.empty(0))  # stored DTA absolute energy [aJ]
    hit_peak_uv: np.ndarray = field(default_factory=lambda: np.empty(0))    # waveform peak [uV at card]

    # time-driven arrays (length = n_td)
    td_t: np.ndarray = field(default_factory=lambda: np.empty(0))           # time [s]
    td_param: np.ndarray = field(default_factory=lambda: np.empty(0))       # parametric input (~temperature)
    td_level: np.ndarray = field(default_factory=lambda: np.empty((0, 4)))  # per channel signal level
    td_aux: np.ndarray = field(default_factory=lambda: np.empty((0, 4)))    # per channel aux/ASL raw

    # all waveforms compressed to a fixed number of points for evolution GIF
    wave_evo_t: np.ndarray = field(default_factory=lambda: np.empty(0))      # time [s]
    wave_evo_ch: np.ndarray = field(default_factory=lambda: np.empty(0))     # channel 1..4
    wave_evo_sig: np.ndarray = field(default_factory=lambda: np.empty((0, WAVE_EVO_POINTS)))  # counts

    # a few cached waveforms for plotting: list of dicts
    waves: list = field(default_factory=list)

    @property
    def n_hits(self) -> int:
        return 0 if self.hit_t is None else len(self.hit_t)

    @property
    def n_td(self) -> int:
        return 0 if self.td_t is None else len(self.td_t)


# ----------------------------------------------------------------------------
# Binary parsing
# ----------------------------------------------------------------------------
def _u48(buf, off):
    # AEwin stores event times as six little-endian bytes, so int.from_bytes is
    # written out here to work directly on an mmap without allocating bytes.
    return (buf[off] | (buf[off + 1] << 8) | (buf[off + 2] << 16)
            | (buf[off + 3] << 24) | (buf[off + 4] << 32) | (buf[off + 5] << 40))


def _decode_setup(body: bytes) -> dict:
    """Extract readable info + tag/value pairs from the id=8 hardware setup block."""
    out: dict = {"raw_len": len(body)}
    # ASCII strings
    strings = [m.group().decode("latin1")
               for m in re.finditer(rb"[\x20-\x7e]{3,}", body)]
    out["strings"] = strings
    for s in strings:
        if s.startswith("Version "):
            out["aewin_version"] = s.replace("Version ", "").strip()
        # date like 'cThu May 28 17:05:02 2026' (a stray control byte may precede it)
        md = re.search(r"[A-Z][a-z]{2}\s+[A-Z][a-z]{2}\s+\d+\s+\d\d:\d\d:\d\d\s+\d{4}", s)
        if md:
            out["datetime"] = md.group()
    out["streaming"] = any("STREAM" in s for s in strings)
    out["n_alarms"] = sum("ALARM" in s for s in strings)
    # enabled feature descriptor list (heuristic: the "05 10 <ids...>" block)
    idx = body.find(bytes([0x05, 0x10]))
    if idx >= 0:
        out["enabled_ddt"] = list(body[idx + 2: idx + 2 + 16])
    return out


def parse_lay_setup(path: str) -> dict:
    """Decode key acquisition settings from a binary AEwin .lay file."""
    out: dict[str, object] = {"path": path}
    if not path or not os.path.exists(path):
        out["error"] = "missing lay file"
        return out
    # Layout files are small enough to read at once; unlike DTA files they are
    # configuration snapshots rather than long measurement streams.
    b = open(path, "rb").read()
    out["size_bytes"] = len(b)
    strings = [m.group().decode("latin1") for m in re.finditer(rb"[\x20-\x7e]{3,}", b)]
    out["strings"] = strings
    out["streaming"] = any("STREAM" in s for s in strings)
    for s in strings:
        if s.startswith("Version "):
            out["aewin_version"] = s.replace("Version ", "").strip()
            break
    idx = b.find(bytes([0x05, 0x10]))
    if idx >= 0 and idx + 18 <= len(b):
        out["enabled_ddt"] = list(b[idx + 2: idx + 18])
    # Channel setup block appears once per active channel in this layout.
    channel_block = bytes.fromhex("01 04 01 00 14 00 64 00 c8 00 06 b8 0b 64 00 c8 00 90 01 e8 03 d0 07")
    out["channel_blocks_total"] = b.count(channel_block)
    first = b.find(channel_block, idx if idx >= 0 else 0)
    lead = 0
    cur = first
    while cur >= 0 and b[cur:cur + len(channel_block)] == channel_block:
        lead += 1
        cur += len(channel_block)
    out["channel_blocks"] = lead if lead > 0 else out["channel_blocks_total"]
    return out


def check_lay_consistency(datasets: list[DTAData], lay_info: dict) -> dict:
    """Compare decoded DTA setup against .lay and return detailed checks."""
    report = {"lay_file": lay_info.get("path"), "checks": []}
    if not datasets:
        report["ok"] = False
        report["reason"] = "no datasets"
        return report
    # Compare one representative dataset because the layout is shared by the
    # files in a run. Each comparison is retained for the final report.
    d0 = datasets[0]
    su = d0.meta.get("setup", {})
    if d0.n_hits:
        dta_channels = len(np.unique(d0.hit_ch))
    elif d0.wave_evo_ch.size:
        dta_channels = len(np.unique(d0.wave_evo_ch))
    elif d0.td_level.size:
        dta_channels = int(d0.td_level.shape[1])
    else:
        dta_channels = 0

    def add(name, lay_value, dta_value):
        report["checks"].append({
            "name": name,
            "lay": lay_value,
            "dta": dta_value,
            "match": lay_value == dta_value,
        })

    if "aewin_version" in lay_info and "aewin_version" in su:
        add("AEwin version", lay_info.get("aewin_version"), su.get("aewin_version"))
    if "enabled_ddt" in lay_info and "enabled_ddt" in su:
        add("Enabled DDT descriptors", lay_info.get("enabled_ddt"), su.get("enabled_ddt"))
    if "streaming" in lay_info:
        add("Waveform streaming", bool(lay_info.get("streaming")), bool(su.get("streaming")))
    if lay_info.get("channel_blocks", 0) > 0:
        add("Active channels", int(lay_info.get("channel_blocks", 0)), int(dta_channels))

    report["ok"] = all(c["match"] for c in report["checks"]) if report["checks"] else False
    return report


def parse_dta_file(path: str, n_wave_cache: int = 24, progress: bool = True) -> DTAData:
    """Single streaming pass over a `.DTA` file."""
    # Lists hold decoded values while the file is scanned once; converting them
    # to NumPy arrays happens after the mmap is closed.
    tag = parse_nomenclature(path)
    size = os.path.getsize(path)

    hit_t, hit_ch, hit_amp, hit_dur = [], [], [], []
    hit_counts, hit_rise, hit_afreq = [], [], []
    hit_peak, hit_sumsq, hit_param, hit_efield, hit_abs_energy = [], [], [], [], []
    hit_raw_body = []

    td_t, td_param = [], []
    td_level, td_aux = [], []

    setup = {}
    time_mark = None
    pending_wave = {}     # time -> (peak_cnt, sumsq)

    # waveform caches: top-K by peak (heap) + evenly spaced
    import heapq
    top_heap = []         # (peak, seq, wavedict)
    spaced = []
    seq = 0
    wave_seen = 0
    wave_evo_t, wave_evo_ch, wave_evo_sig = [], [], []

    fh = open(path, "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    pos = 0
    next_progress = 0.05
    if progress:
        _show_progress(f"Parsing {os.path.basename(path)} (bytes)", 0, size)
    try:
        # Every record begins with a two-byte body length and one-byte message
        # id. Unknown valid records are skipped by advancing to the next frame.
        while pos + 3 <= size:
            length = mm[pos] | (mm[pos + 1] << 8)
            if length == 0 or pos + 2 + length > size:
                break
            mid = mm[pos + 2]
            b0 = pos + 3                      # first body byte

            # The 45-byte layout inserts two bytes after the first 13 bytes.
            if mid == MID_HIT and length - 1 >= 42:
                # Hit features arrive after their waveform. Match both records
                # by timestamp and retain the original hit body for CSV export.
                raw_body = bytes(mm[b0:pos + 2 + length])
                t = _u48(mm, b0)
                ch = mm[b0 + 6]
                rise = mm[b0 + 7] | (mm[b0 + 8] << 8)
                counts = mm[b0 + 9] | (mm[b0 + 10] << 8)
                efield = mm[b0 + 11] | (mm[b0 + 12] << 8)
                shift = 2 if length - 1 >= 45 else 0
                dur = int.from_bytes(mm[b0 + 13 + shift:b0 + 15 + shift], "little")
                amp = mm[b0 + 17 + shift]
                afreq = mm[b0 + 20 + shift] | (mm[b0 + 21 + shift] << 8)
                param_off = 41 + shift
                param = (_calibrate_parametric(mm[b0 + param_off] | (mm[b0 + param_off + 1] << 8))
                         if length - 1 >= param_off + 2 else 0.0)
                abs_energy = float(np.frombuffer(bytes(mm[b0 + 32 + shift:b0 + 36 + shift]), dtype="<f4")[0]) / DTA_ABS_ENERGY_SCALE
                pk, ss = pending_wave.pop(t, (0, 0.0))
                hit_t.append(t); hit_ch.append(ch); hit_amp.append(amp)
                hit_dur.append(dur); hit_counts.append(counts); hit_rise.append(rise)
                hit_afreq.append(afreq); hit_peak.append(pk); hit_sumsq.append(ss)
                hit_param.append(param); hit_efield.append(efield); hit_abs_energy.append(abs_energy)
                hit_raw_body.append(np.frombuffer(raw_body, dtype=np.uint8).copy())

            elif mid == MID_WAVE:
                # Decode samples, calculate peak/sum-of-squares, and retain a
                # compact representation for later animation and examples.
                t = _u48(mm, b0 + 1)
                ch = mm[b0 + 7] | (mm[b0 + 8] << 8)
                nsamp = (length - 1 - WAVE_HEADER_BYTES) // 2
                so = b0 + WAVE_HEADER_BYTES
                w = np.frombuffer(mm[so:so + nsamp * 2], dtype="<i2")
                wf = w.astype(np.float64)
                peak = int(np.abs(wf).max()) if nsamp else 0
                ss = float(wf @ wf)
                pending_wave[t] = (peak, ss)

                # Keep a compressed copy of *all* waveforms for the evolution GIF.
                ws = w
                nz = np.flatnonzero(ws != 0)
                if nz.size:
                    ws = ws[: nz[-1] + 1]
                if ws.size >= 2:
                    src_x = _wave_evo_source_x(ws.size)
                    comp = np.interp(_WAVE_EVO_DST_X, src_x, ws).astype(np.float32)
                    wave_evo_t.append(t)
                    wave_evo_ch.append(int(ch))
                    wave_evo_sig.append(comp)
                # cache some waveforms for plotting
                keep = None
                if len(top_heap) < n_wave_cache:
                    keep = ("top",)
                elif peak > top_heap[0][0]:
                    keep = ("top",)
                if wave_seen % max(1, 20000 // 1) == 0 and len(spaced) < 12:
                    keep = keep or ("spaced",)
                if keep is not None:
                    wd = {"t": t, "ch": int(ch), "peak": peak,
                          "samples": w.astype(np.int16).copy()}
                    if keep[0] == "top":
                        heapq.heappush(top_heap, (peak, seq, wd)); seq += 1
                        if len(top_heap) > n_wave_cache:
                            heapq.heappop(top_heap)
                    else:
                        spaced.append(wd)
                wave_seen += 1

            # Time-driven records also use two layouts here:
            # - new: 45-byte body, param at +7, channel blocks at +9
            # - old: 42-byte body, no explicit param byte, channel blocks at +6
            elif mid == MID_TD and length - 1 >= 42:
                # Time-driven records contain the continuous channel traces;
                # old and new AEwin layouts place their fields at different offsets.
                t = _u48(mm, b0)
                levels = np.empty(4, np.float32)
                aux = np.empty(4, np.float32)
                if length - 1 >= 45:
                    param_raw = mm[b0 + 7] | (mm[b0 + 8] << 8)
                    param = _calibrate_parametric(param_raw)
                    block0 = b0 + 9
                    for c in range(4):
                        o = block0 + c * 9
                        aux[c] = mm[o + 1] | (mm[o + 2] << 8)
                        levels[c] = float(np.frombuffer(mm[o + 5:o + 9], dtype="<f4")[0])
                else:
                    param = 0.0
                    block0 = b0 + 6
                    for c in range(4):
                        o = block0 + c * 9
                        aux[c] = float(mm[o + 1])
                        levels[c] = float(np.frombuffer(mm[o + 5:o + 9], dtype="<f4")[0])
                td_t.append(t); td_param.append(param)
                td_level.append(levels); td_aux.append(aux)

            elif mid == MID_SETUP:
                # Setup and time-mark records are metadata, not plotted events.
                setup = _decode_setup(bytes(mm[b0:pos + 2 + length]))

            elif mid == MID_TIMEMARK:
                time_mark = _u48(mm, b0 + 2)

            pos = pos + 2 + length

            if progress:
                frac = pos / size
                if frac >= next_progress and pos < size:
                    _show_progress(f"Parsing {os.path.basename(path)} (bytes)", pos, size)
                    next_progress = frac + 0.05
    finally:
        mm.close(); fh.close()
        if progress:
            _show_progress(f"Parsing {os.path.basename(path)} (bytes)", pos, size)
    if progress:
        print(f"  Assembling decoded data: {os.path.basename(path)}", flush=True)

    # Assemble representative waveforms: strongest first, followed by spaced
    # samples so plots show both extremes and the experiment's progression.
    waves = [wd for _, _, wd in sorted(top_heap, reverse=True)]
    waves += spaced

    # Normalize all event clocks to the first observed event so plots start at 0.
    data = DTAData(tag=tag)
    hit_ticks = np.asarray(hit_t, np.float64)
    td_ticks = np.asarray(td_t, np.float64)
    # The AE time-of-test counter is absolute (starts at a large value). Reference
    # every timestamp to the first recorded event so t=0 is the experiment start.
    t0_candidates = [arr.min() for arr in (hit_ticks, td_ticks) if arr.size]
    t0 = min(t0_candidates) if t0_candidates else 0.0

    data.hit_t = (hit_ticks - t0) * TICK_SECONDS
    data.hit_ch = np.asarray(hit_ch, np.int16)
    data.hit_amp = np.asarray(hit_amp, np.float64)
    data.hit_dur = np.asarray(hit_dur, np.float64)
    data.hit_counts = np.asarray(hit_counts, np.float64)
    data.hit_rise = np.asarray(hit_rise, np.float64)
    data.hit_afreq = np.asarray(hit_afreq, np.float64)
    data.hit_peak_cnt = np.asarray(hit_peak, np.float64)
    data.hit_sumsq = np.asarray(hit_sumsq, np.float64)
    data.hit_param = np.asarray(hit_param, np.float64)
    data.hit_e_field = np.asarray(hit_efield, np.float64)
    data.hit_energy_aj = np.asarray(hit_abs_energy, np.float64)
    data.hit_raw_body = np.vstack(hit_raw_body) if hit_raw_body else np.empty((0, HIT_BODY_BYTES), dtype=np.uint8)

    if td_t:
        data.td_t = td_ticks
        data.td_t -= t0
        data.td_t *= TICK_SECONDS
        del td_ticks, td_t
        data.td_param = np.asarray(td_param, dtype=np.float32)
        del td_param
        data.td_level = np.asarray(td_level, dtype=np.float32)
        del td_level
        data.td_aux = np.asarray(td_aux, dtype=np.float32)
        del td_aux
    else:
        data.td_t = np.array([]); data.td_param = np.array([])
        data.td_level = np.zeros((0, 4)); data.td_aux = np.zeros((0, 4))

    data.waves = waves
    wave_ticks = np.asarray(wave_evo_t, np.float64)
    data.wave_evo_t = (wave_ticks - t0) * TICK_SECONDS if wave_ticks.size else np.empty(0)
    data.wave_evo_ch = np.asarray(wave_evo_ch, np.int16) if wave_evo_ch else np.empty(0)
    data.wave_evo_sig = np.vstack(wave_evo_sig) if wave_evo_sig else np.empty((0, WAVE_EVO_POINTS), np.float32)
    data.meta = {
        "path": path, "size_bytes": size, "setup": setup, "time_mark": time_mark,
        "tick_seconds": TICK_SECONDS, "fs_waveform": FS_WAVEFORM, "td_rate_s": TD_RATE_S,
        "t0_ticks": float(t0),
        "cache_version": CACHE_VERSION,
    }
    _calibrate_and_derive(data)
    return data


def _calibrate_and_derive(data: DTAData):
    """Derive plotting diagnostics while retaining AEwin's stored energy."""
    # The nominal ADC calibration is authoritative for energy; the amplitude
    # field provides an independent diagnostic of whether that scale is plausible.
    amp = data.hit_amp
    peak = data.hit_peak_cnt
    k_nominal = ADC_FULLSCALE_V * 1e6 / (2 ** (ADC_BITS - 1))   # 305.18 uV/count
    # cross-check: Vcard[uV] implied by the amplitude field = 10^((A+60)/20)
    good = (peak > 0) & np.isfinite(amp)
    if good.sum() > 20:
        vcard_uv = np.power(10.0, (amp[good] + AMP_OFFSET_DB) / 20.0)
        k_amp = float(np.median(vcard_uv / peak[good]))
    else:
        k_amp = k_nominal
    data.meta["k_uv_per_count"] = k_nominal
    data.meta["k_uv_per_count_amp_check"] = k_amp
    data.meta["adc_uv_per_count_16bit"] = k_nominal

    data.hit_peak_uv = data.hit_peak_cnt * k_nominal


# ----------------------------------------------------------------------------
# Caching
# ----------------------------------------------------------------------------
# Caches contain decoded arrays and metadata, and are invalidated by source-file
# modification time or CACHE_VERSION changes.
def cache_path(path: str, cache_dir: str | None = None) -> str:
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        return os.path.join(cache_dir, os.path.basename(path) + f".cache_v{CACHE_VERSION}.npz")
    return path + f".cache_v{CACHE_VERSION}.npz"


def save_cache(data: DTAData, cache_dir: str | None = None):
    # NumPy archives preserve large arrays efficiently; JSON stores the small
    # dictionaries/dataclass metadata in a portable, non-pickle representation.
    cp = cache_path(data.tag.path, cache_dir=cache_dir)
    wave_samples = np.zeros((len(data.waves),
                             max((len(w["samples"]) for w in data.waves), default=0)),
                            np.int16)
    wave_meta = []
    for i, w in enumerate(data.waves):
        wave_samples[i, :len(w["samples"])] = w["samples"]
        wave_meta.append([w["t"], w["ch"], w["peak"], len(w["samples"])])
    np.savez_compressed(
        cp,
        meta=json.dumps(_json_safe(data.meta)),
        tag=json.dumps(asdict(data.tag)),
        hit_t=data.hit_t, hit_ch=data.hit_ch, hit_amp=data.hit_amp, hit_dur=data.hit_dur,
        hit_counts=data.hit_counts, hit_rise=data.hit_rise, hit_afreq=data.hit_afreq,
        hit_peak_cnt=data.hit_peak_cnt, hit_sumsq=data.hit_sumsq, hit_param=data.hit_param,
        hit_energy_aj=data.hit_energy_aj,
        hit_e_field=data.hit_e_field,
        hit_raw_body=data.hit_raw_body,
        td_t=data.td_t, td_param=data.td_param, td_level=data.td_level, td_aux=data.td_aux,
        wave_evo_t=data.wave_evo_t, wave_evo_ch=data.wave_evo_ch, wave_evo_sig=data.wave_evo_sig,
        wave_samples=wave_samples, wave_meta=np.asarray(wave_meta, np.float64),
    )
    return cp


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def load_cache(path: str, cache_dir: str | None = None) -> DTAData | None:
    # Prefer the configured output cache but accept an older beside-file cache;
    # reject stale or incompatible archives so results cannot silently drift.
    cp = cache_path(path, cache_dir=cache_dir)
    legacy_cp = cache_path(path, cache_dir=None)
    candidates = [cp]
    if legacy_cp != cp:
        candidates.append(legacy_cp)
    existing = [p for p in candidates if os.path.exists(p)]
    if not existing:
        return None
    cp = max(existing, key=os.path.getmtime)
    if os.path.getmtime(cp) < os.path.getmtime(path):
        return None
    z = np.load(cp, allow_pickle=False)
    tagd = json.loads(str(z["tag"]))
    data = DTAData(tag=FileTag(**tagd))
    data.meta = json.loads(str(z["meta"]))
    if data.meta.get("cache_version") != CACHE_VERSION:
        return None
    for name in ["hit_t", "hit_ch", "hit_amp", "hit_dur", "hit_counts", "hit_rise",
                 "hit_afreq", "hit_peak_cnt", "hit_sumsq", "hit_param", "hit_e_field", "hit_energy_aj", "hit_raw_body",
                 "td_t", "td_param", "td_level", "td_aux", "wave_evo_t", "wave_evo_ch", "wave_evo_sig"]:
        setattr(data, name, z[name])
    if data.hit_energy_aj.size != data.hit_t.size:
        z.close()
        return None
    ws, wm = z["wave_samples"], z["wave_meta"]
    data.waves = [{"t": m[0], "ch": int(m[1]), "peak": m[2],
                   "samples": ws[i, :int(m[3])]} for i, m in enumerate(wm)]
    _calibrate_and_derive(data)
    return data


def get_data(path: str, recompute: bool = False, n_wave_cache: int = 24,
             cache_dir: str | None = None) -> DTAData:
    # This is the single entry point used by main(): cache hit when possible,
    # otherwise parse once, save, and return the fully calibrated dataset.
    if not recompute:
        print(f"  Checking cache: {os.path.basename(path)}", flush=True)
        d = load_cache(path, cache_dir=cache_dir)
        if d is not None:
            # Guard against stale/invalid caches that decoded to an empty dataset.
            if d.n_hits == 0 and d.n_td == 0 and os.path.getsize(path) > 5_000_000:
                print(f"  cache for {os.path.basename(path)} looks empty for a large file; reparsing ...")
            else:
                print(f"  loaded cache for {os.path.basename(path)} "
                      f"({d.n_hits:,} hits, {d.n_td:,} td)")
                return d
    print(f"  parsing {os.path.basename(path)} ...")
    d = parse_dta_file(path, n_wave_cache=n_wave_cache)
    print(f"  Writing cache: {os.path.basename(path)}", flush=True)
    save_cache(d, cache_dir=cache_dir)
    print(f"  parsed {d.n_hits:,} hits, {d.n_td:,} time-driven records; cached.")
    return d


# ----------------------------------------------------------------------------
# Statistics / power-law 
# ----------------------------------------------------------------------------
# These functions are deliberately independent of plotting so summaries,
# exports, and figures all use the same filtering and statistical definitions.
def apply_lab_filters(data: DTAData):
    """Return a mask for the configured energy and duration filters."""
    mask = np.isfinite(data.hit_energy_aj) & (data.hit_energy_aj >= ENERGY_MIN_AJ)
    if DROP_ZERO_DURATION:
        mask &= data.hit_dur > 0
    return mask


def select_hit_mask(data: DTAData, min_hits: int = 5) -> tuple[np.ndarray, str]:
    """Prefer filtered hits; fallback to raw hits when filtered set is too small.

    Returns (mask, mode) where mode is one of: "filtered", "raw-fallback", "empty".
    """
    m = apply_lab_filters(data)
    if int(m.sum()) >= min_hits:
        return m, "filtered"
    if data.n_hits >= min_hits:
        return np.ones(data.n_hits, dtype=bool), "raw-fallback"
    return np.zeros(data.n_hits, dtype=bool), "empty"


def ml_powerlaw_exponent(x, xcut):
    """Maximum-likelihood exponent eps = 1 + N'/sum ln(x/xcut)."""
    # Estimate eps only from observations above the proposed lower cutoff.
    xs = x[x > xcut]
    n = xs.size
    if n < 2:
        return math.nan, math.nan, 0
    s = np.sum(np.log(xs / xcut))
    eps = 1.0 + n / s
    sigma = (eps - 1.0) / math.sqrt(n)
    return eps, sigma, n


def ml_exponent_scan(x, n=60):
    # Evaluate many candidate cutoffs; later callers look for a stable plateau
    # instead of treating one arbitrary cutoff as physically meaningful.
    x = x[np.isfinite(x) & (x > 0)]
    if x.size < 10:
        return np.array([]), np.array([]), np.array([])
    lo, hi = np.percentile(x, 1), np.percentile(x, 99.5)
    cuts = np.logspace(np.log10(max(lo, x.min())), np.log10(hi), n)
    eps = np.full(n, np.nan); sig = np.full(n, np.nan)
    for i, xc in enumerate(cuts):
        e, s, k = ml_powerlaw_exponent(x, xc)
        if k >= 20:
            eps[i], sig[i] = e, s
    return cuts, eps, sig


def log_hist_pdf(x, bins_per_decade=6):
    """Logarithmically-binned probability density."""
    # Log bins are appropriate for energy values spanning multiple decades.
    x = x[np.isfinite(x) & (x > 0)]
    if x.size < 2:
        return np.array([]), np.array([])
    lo, hi = x.min(), x.max()
    nb = max(4, int(np.ceil(np.log10(hi / lo) * bins_per_decade)))
    edges = np.logspace(np.log10(lo), np.log10(hi), nb + 1)
    counts, _ = np.histogram(x, bins=edges)
    width = np.diff(edges)
    centers = np.sqrt(edges[:-1] * edges[1:])
    pdf = counts / (width * x.size)
    keep = counts > 0
    return centers[keep], pdf[keep]


def _parse_plot_sections(value: str) -> list[tuple[float, float]]:
    """Parse comma-separated timeline sections expressed in minutes."""
    sections = []
    for item in value.split(","):
        bounds = item.strip().split("-")
        if len(bounds) != 2:
            raise argparse.ArgumentTypeError(
                f"invalid plot section {item!r}; use START-END minutes"
            )
        try:
            start, end = (float(part.strip()) for part in bounds)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"invalid plot section {item!r}; use numeric minute bounds"
            ) from exc
        if not (np.isfinite(start) and np.isfinite(end) and 0 <= start < end):
            raise argparse.ArgumentTypeError(
                f"invalid plot section {item!r}; require 0 <= START < END"
            )
        sections.append((start, end))
    if not sections:
        raise argparse.ArgumentTypeError("at least one plot section is required")
    sections.sort()
    for previous, current in zip(sections, sections[1:]):
        if current[0] < previous[1]:
            raise argparse.ArgumentTypeError("plot sections must not overlap")
    return sections


def _section_token(section: tuple[float, float]) -> str:
    """Return a filesystem-safe token for a minute section."""
    def fmt(value):
        text = f"{value:g}"
        return text.replace(".", "p")
    return f"{fmt(section[0])}-{fmt(section[1])}min"


def _slice_data_to_section(data: DTAData, section: tuple[float, float]) -> DTAData:
    """Copy one dataset while retaining observations inside a minute range."""
    start_s, end_s = (value * 60.0 for value in section)
    view = copy(data)
    view.meta = dict(data.meta)
    view.tag = copy(data.tag)
    token = _section_token(section)
    stem, ext = os.path.splitext(view.tag.path)
    view.tag.path = f"{stem}_{token}{ext}"
    view.meta["plot_label"] = f"{data.meta.get('plot_label', data.tag.label)} [{section[0]:g}-{section[1]:g} min]"

    hit_mask = (data.hit_t >= start_s) & (data.hit_t < end_s)
    for name in (
        "hit_t", "hit_ch", "hit_amp", "hit_dur", "hit_counts", "hit_rise",
        "hit_afreq", "hit_peak_cnt", "hit_sumsq", "hit_param", "hit_e_field",
        "hit_energy_aj", "hit_peak_uv",
    ):
        setattr(view, name, np.asarray(getattr(data, name))[hit_mask])
    if data.hit_raw_body.size:
        view.hit_raw_body = data.hit_raw_body[hit_mask]
    else:
        view.hit_raw_body = data.hit_raw_body.copy()

    td_mask = (data.td_t >= start_s) & (data.td_t < end_s)
    view.td_t = data.td_t[td_mask]
    view.td_param = data.td_param[td_mask]
    view.td_level = data.td_level[td_mask]
    view.td_aux = data.td_aux[td_mask]

    wave_mask = (data.wave_evo_t >= start_s) & (data.wave_evo_t < end_s)
    view.wave_evo_t = data.wave_evo_t[wave_mask]
    view.wave_evo_ch = data.wave_evo_ch[wave_mask]
    view.wave_evo_sig = data.wave_evo_sig[wave_mask]
    view.waves = [wave for wave in data.waves if start_s <= wave["t"] < end_s]
    return view


# ----------------------------------------------------------------------------
# Textual summary
# ----------------------------------------------------------------------------
def summarize(data: DTAData) -> str:
    # The terminal summary uses the same selected mask as the plots and reports
    # raw counts alongside filtered counts so exclusions remain visible.
    m, mode = select_hit_mask(data, min_hits=5)
    L = []
    a = L.append
    a(f"===== {data.tag.label}  ({os.path.basename(data.tag.path)}) =====")
    su = data.meta.get("setup", {})
    a(f"  AEwin version : {su.get('aewin_version','?')}   acquired: {su.get('datetime','?')}")
    a(f"  file size     : {data.meta.get('size_bytes',0)/1e6:.1f} MB")
    a(f"  counts->uV    : {data.meta.get('k_uv_per_count',float('nan')):.3f} uV/count "
      f"(ADC-exact; amplitude cross-check {data.meta.get('k_uv_per_count_amp_check',float('nan')):.1f})")
    if data.n_hits:
        dur_total = max(data.hit_t.max(), data.td_t.max() if data.n_td else 0)
        a(f"  duration      : {dur_total:.1f} s  ({dur_total/60:.2f} min)")
        filtered_n = int(apply_lab_filters(data).sum())
        selected_n = int(m.sum())
        a(f"  hits (raw)    : {data.n_hits:,}   after sec6.1 filter: {filtered_n:,}")
        if mode == "raw-fallback":
            a("  plotting mode : raw-fallback (too few hits after sec6.1 filter)")
        elif mode == "empty":
            a("  plotting mode : empty (too few hits to compute hit statistics)")

        if selected_n:
            a(f"  hit rate      : {selected_n/max(dur_total,1):.1f} hits/s")
            chs, cnts = np.unique(data.hit_ch[m], return_counts=True)
            a("  per-channel   : " + ", ".join(f"CH{int(c)}={int(n):,}" for c, n in zip(chs, cnts)))
            a(f"  amplitude dB  : min {data.hit_amp[m].min():.0f}  med {np.median(data.hit_amp[m]):.0f}"
              f"  max {data.hit_amp[m].max():.0f}   (observed values, not the acquisition threshold)")
            a(f"  duration us   : med {np.median(data.hit_dur[m]):.0f}  max {data.hit_dur[m].max():.0f}")
            a(f"  counts        : med {np.median(data.hit_counts[m]):.0f}  max {data.hit_counts[m].max():.0f}")
            a(f"  avg freq kHz  : med {np.median(data.hit_afreq[m]):.0f}")
            e = data.hit_energy_aj[m]
            a(f"  abs energy aJ : min {e.min():.3g}  med {np.median(e):.3g}  max {e.max():.3g}")
            a(f"  total energy  : {e.sum():.3g} aJ = {e.sum()*1e-18:.3g} J")
            cuts, eps, sig = ml_exponent_scan(e)
            if eps.size and np.isfinite(eps).any():
                i = np.nanargmin(np.abs(cuts - np.nanmedian(e)))
                a(f"  ML exponent   : eps ~ {np.nanmedian(eps[np.isfinite(eps)]):.2f} "
                  f"(plateau; theory {EPS_REFERENCE})")
    if data.n_td:
        a(f"  time-driven   : {data.n_td:,} records @ {TD_RATE_S*1e3:.0f} ms")
        a(f"  parametric    : {data.td_param.min():.0f} .. {data.td_param.max():.0f} "
          f"(start {data.td_param[0]:.0f} -> end {data.td_param[-1]:.0f})")
    return "\n".join(L)


# ----------------------------------------------------------------------------
# Plotting: single-file
# ----------------------------------------------------------------------------
PLOT_BLACK = "#000000"
PLOT_GRAY = "#666666"
PLOT_BLUE = "#0072B2"
PLOT_ORANGE = "#E69F00"
PLOT_SKY = "#56B4E9"
PLOT_GREEN = "#009E73"
PLOT_VERMILION = "#D55E00"
PLOT_PURPLE = "#CC79A7"
PLOT_YELLOW = "#F0E442"

CH_COLORS = {1: PLOT_BLUE, 2: PLOT_ORANGE, 3: PLOT_GREEN, 4: PLOT_PURPLE}
CH_MARKERS = {1: "o", 2: "s", 3: "^", 4: "D"}


def _axis_label(magnitude: str, unit: str | None = None) -> str:
    """Format a capitalized italic magnitude with upright parenthesized units."""
    text = rf"$\mathit{{{magnitude}}}$"
    return f"{text} ({unit})" if unit else text


def _experiment_start(data: DTAData):
    value = data.meta.get("experiment_start")
    if value:
        return dt.datetime.fromisoformat(value)
    return _parse_ae_setup_datetime(data.meta.get("setup", {}).get("datetime"))


def _camera_start(day_key):
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "Images", "%04d-%02d-%02d" % day_key)
    stamps = []
    for path in glob.glob(os.path.join(folder, "*")):
        match = re.search(r"(?:WIN_)?(\d{8})_(\d{2})_(\d{2})_(\d{2})", os.path.basename(path), re.I)
        if match:
            try:
                stamps.append(dt.datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S"))
            except ValueError:
                continue
    return min(stamps) if stamps else None


def _save_day_figure(fig, path, dpi, start):
    for ax in fig.axes:
        if ax.get_xlabel() == _axis_label("Elapsed time", "h"):
            if start:
                ax.set_xlabel(f"Elapsed time since experiment start (h)\nExperiment start: {start:%Y-%m-%d %H:%M:%S}")
            else:
                ax.set_xlabel("Elapsed time since experiment start (h)\nExperiment start time unavailable")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")


def plot_fracture_photos(data, manifest, outdir, dpi=130):
    start = _experiment_start(data)
    if start is None:
        raise ValueError("Selected fracture photos require a known experiment start time.")
    if not data.meta.get("clock_aligned", True):
        raise ValueError("Cannot align selected photos: AE file clocks reset or overlap.")
    if dt.datetime.fromisoformat(manifest["experiment_start"]) != start:
        raise ValueError("Selected photos and AE plot have different experiment start times.")
    selected = manifest["frames"]
    if not selected:
        raise ValueError("The fracture photo selection is empty.")
    mask, _ = select_hit_mask(data, min_hits=5)
    t = data.hit_t[mask]
    if not t.size:
        raise ValueError("No AE hits available for the selected fracture photos.")
    end = max(float(t.max()), float(data.td_t.max()) if data.n_td else 0.0)
    events = []
    for frame in selected:
        stamp = dt.datetime.fromisoformat(frame["timestamp"])
        seconds = (stamp - start).total_seconds()
        if not 0 <= seconds <= end:
            raise ValueError(f"Selected photo {frame['path']} falls outside the AE recording.")
        if not os.path.isfile(frame["path"]):
            raise FileNotFoundError(f"Selected original photo not found: {frame['path']}")
        events.append((seconds, frame, stamp))
    events.sort(key=lambda event: event[0])
    edges = np.arange(0, end + ACTIVITY_BIN_SECONDS, ACTIVITY_BIN_SECONDS)
    rates, _ = np.histogram(t, bins=edges)
    fig = plt.figure(figsize=(max(10, len(events) * 2.5), 7), layout="constrained")
    grid = fig.add_gridspec(2, len(events), height_ratios=(1, 1.4))
    for i, (seconds, frame, stamp) in enumerate(events):
        image_axis = fig.add_subplot(grid[0, i])
        image_axis.imshow(plt.imread(frame["path"]))
        image_axis.set_title(f"{i + 1}: frame {frame['frame_index']}\n{seconds / 3600:.3f} h elapsed", fontsize=9)
        image_axis.axis("off")
    ax = fig.add_subplot(grid[1, :])
    ax.stairs(rates / ACTIVITY_BIN_SECONDS, edges / 3600, color=PLOT_BLACK)
    for i, (seconds, _, _) in enumerate(events):
        x = seconds / 3600
        ax.axvline(x, color=PLOT_VERMILION, linestyle="--")
        ax.text(x, 0.98, str(i + 1), transform=ax.get_xaxis_transform(), va="top", ha="left")
    ax.set_ylabel("AE hit rate (1/s)")
    ax.set_xlabel(_axis_label("Elapsed time", "h"))
    path = os.path.join(outdir, f"{os.path.splitext(os.path.basename(data.tag.path))[0]}_fracture_photos.png")
    _save_day_figure(fig, path, dpi, start)
    plt.close(fig)
    return path


def _rolling_mean(x, w):
    """Cheap O(n) rolling mean for trend curves (edge-padded to original length)."""
    # Use a cumulative sum for an O(n) trend, then pad the shortened result back
    # to the original timestamps so it can be plotted directly.
    x = np.asarray(x)
    if w < 3 or x.size < w:
        return x.astype(np.float64, copy=False)
    x64 = x.astype(np.float64, copy=False)
    c = np.cumsum(x64, dtype=np.float64)
    m = np.empty(x64.size - w + 1, dtype=np.float64)
    m[0] = c[w - 1]
    if m.size > 1:
        m[1:] = c[w:] - c[:-w]
    m /= w
    pad = x.size - m.size
    left = pad // 2
    return np.concatenate([np.full(left, m[0]), m, np.full(pad - left, m[-1])])


def _decimate_for_plot(x, y, max_points=10_000):
    """Return uniformly sampled plotting arrays without changing source data."""
    x = np.asarray(x)
    y = np.asarray(y)
    if x.size <= max_points:
        return x, y
    # Include both endpoints so long traces retain their full visible range.
    indices = np.linspace(0, x.size - 1, max_points, dtype=int)
    return x[indices], y[indices]


def combine_day_group(datasets: list[DTAData]) -> DTAData:
    """Combine all files from one day into a single plotting bundle."""
    if not datasets:
        raise ValueError("combine_day_group needs at least one dataset")

    # Prefer the shared acquisition tick counter when it remains monotonic.
    ordered = sorted(datasets, key=lambda d: (d.tag.test, os.path.basename(d.tag.path)))
    first = ordered[0]
    day_tag = FileTag(
        path=os.path.join(os.path.dirname(first.tag.path), f"DAY_{first.tag.date_str}.DTA"),
        day=first.tag.day,
        month=first.tag.month,
        year=first.tag.year,
        test=0,
    )
    combined = DTAData(tag=day_tag)
    combined.meta = dict(first.meta)
    combined.meta.update({
        "plot_label": f"{first.tag.date_str} (all files)",
        "combined_files": [os.path.basename(d.tag.path) for d in ordered],
        "combined_tests": [d.tag.test for d in ordered],
    })
    ticks = [d.meta.get("t0_ticks") for d in ordered]
    tick_seconds = [d.meta.get("tick_seconds") for d in ordered]
    clock_offsets = None
    if all(isinstance(tick, (int, float)) for tick in ticks) and all(
        value == TICK_SECONDS for value in tick_seconds
    ):
        offsets = [(tick - ticks[0]) * TICK_SECONDS for tick in ticks]
        ends = [max(float(d.hit_t.max()) if d.hit_t.size else 0.0,
                    float(d.td_t.max()) if d.td_t.size else 0.0,
                    float(d.wave_evo_t.max()) if d.wave_evo_t.size else 0.0) for d in ordered]
        if all(offsets[i] >= offsets[i - 1] + ends[i - 1] - TICK_SECONDS
               for i in range(1, len(offsets))):
            clock_offsets = offsets
    combined.meta["clock_aligned"] = len(ordered) == 1 or clock_offsets is not None
    if not combined.meta["clock_aligned"]:
        print("  WARNING: AE file clocks reset or overlap; files are concatenated without gaps and cannot be aligned to photographs.")
    if len(ordered) == 1:
        combined = copy(first)
        combined.tag = day_tag
        combined.meta = dict(first.meta)
        combined.meta.update({
            "plot_label": f"{first.tag.date_str} (all files)",
            "combined_files": [os.path.basename(first.tag.path)],
            "combined_tests": [first.tag.test],
            "combined_duration_s": float(max(
                first.hit_t.max() if first.hit_t.size else 0.0,
                first.td_t.max() if first.n_td else 0.0,
            )),
            "combined_n_files": 1,
        })
        return combined

    hit_fields = [
        "hit_t", "hit_ch", "hit_amp", "hit_dur", "hit_counts", "hit_rise",
        "hit_afreq", "hit_peak_cnt", "hit_sumsq", "hit_param", "hit_e_field", "hit_raw_body",
        "hit_energy_aj", "hit_peak_uv",
    ]
    hit_parts = {name: [] for name in hit_fields}
    td_t_parts = []
    td_param_parts = []
    td_level_parts = []
    td_aux_parts = []
    wave_evo_t_parts = []
    wave_evo_ch_parts = []
    wave_evo_sig_parts = []
    waves = []
    offset = 0.0

    for file_index, data in enumerate(ordered):
        if clock_offsets is not None:
            offset = clock_offsets[file_index]
        hit_t = np.asarray(data.hit_t, dtype=float)
        td_t = np.asarray(data.td_t, dtype=float)
        start_candidates = []
        if hit_t.size:
            start_candidates.append(float(hit_t.min()))
        if td_t.size:
            start_candidates.append(float(td_t.min()))
        start = min(start_candidates) if start_candidates else 0.0

        hit_shift = hit_t - start + offset if hit_t.size else hit_t
        td_shift = td_t - start + offset if td_t.size else td_t

        hit_parts["hit_t"].append(hit_shift)
        for name in hit_fields[1:]:
            hit_parts[name].append(np.asarray(getattr(data, name)))

        if td_shift.size:
            td_t_parts.append(td_shift)
            td_param_parts.append(np.asarray(data.td_param))
            td_level_parts.append(np.asarray(data.td_level))
            td_aux_parts.append(np.asarray(data.td_aux))

        if data.wave_evo_t.size:
            wave_evo_t_parts.append(np.asarray(data.wave_evo_t, dtype=float) - start + offset)
            wave_evo_ch_parts.append(np.asarray(data.wave_evo_ch))
            wave_evo_sig_parts.append(np.asarray(data.wave_evo_sig))

        for w in data.waves:
            waves.append({
                "t": float(w["t"] - start + offset),
                "ch": int(w["ch"]),
                "peak": float(w["peak"]),
                "samples": np.asarray(w["samples"]).copy(),
            })

        end_candidates = [offset]
        if hit_shift.size:
            end_candidates.append(float(hit_shift.max()))
        if td_shift.size:
            end_candidates.append(float(td_shift.max()))
        if data.wave_evo_t.size:
            end_candidates.append(float(wave_evo_t_parts[-1].max()))
        offset = max(end_candidates)

    def _concat_1d(parts, dtype=float):
        arrays = [np.asarray(p) for p in parts if np.asarray(p).size]
        if not arrays:
            return np.empty(0, dtype=dtype)
        return np.concatenate(arrays)

    combined.hit_t = _concat_1d(hit_parts["hit_t"], dtype=float)
    combined.hit_ch = _concat_1d(hit_parts["hit_ch"], dtype=float)
    combined.hit_amp = _concat_1d(hit_parts["hit_amp"], dtype=float)
    combined.hit_dur = _concat_1d(hit_parts["hit_dur"], dtype=float)
    combined.hit_counts = _concat_1d(hit_parts["hit_counts"], dtype=float)
    combined.hit_rise = _concat_1d(hit_parts["hit_rise"], dtype=float)
    combined.hit_afreq = _concat_1d(hit_parts["hit_afreq"], dtype=float)
    combined.hit_peak_cnt = _concat_1d(hit_parts["hit_peak_cnt"], dtype=float)
    combined.hit_sumsq = _concat_1d(hit_parts["hit_sumsq"], dtype=float)
    combined.hit_param = _concat_1d(hit_parts["hit_param"], dtype=float)
    combined.hit_e_field = _concat_1d(hit_parts["hit_e_field"], dtype=float)
    combined.hit_raw_body = (
        np.concatenate(hit_parts["hit_raw_body"], axis=0)
        if hit_parts["hit_raw_body"] else np.empty((0, HIT_BODY_BYTES), dtype=np.uint8)
    )
    combined.hit_energy_aj = _concat_1d(hit_parts["hit_energy_aj"], dtype=float)
    combined.hit_peak_uv = _concat_1d(hit_parts["hit_peak_uv"], dtype=float)
    combined.td_t = _concat_1d(td_t_parts, dtype=float)
    combined.td_param = _concat_1d(td_param_parts, dtype=float)
    combined.td_level = np.concatenate(td_level_parts, axis=0) if td_level_parts else np.empty((0, 4))
    combined.td_aux = np.concatenate(td_aux_parts, axis=0) if td_aux_parts else np.empty((0, 4))
    combined.wave_evo_t = _concat_1d(wave_evo_t_parts, dtype=float)
    combined.wave_evo_ch = _concat_1d(wave_evo_ch_parts, dtype=float)
    combined.wave_evo_sig = (
        np.concatenate(wave_evo_sig_parts, axis=0)
        if wave_evo_sig_parts else np.empty((0, WAVE_EVO_POINTS))
    )
    combined.waves = waves
    combined.meta["combined_duration_s"] = float(offset)
    combined.meta["combined_n_files"] = len(ordered)
    return combined


def _gp_path(path):
    return os.path.abspath(path).replace("\\", "/")


def _write_gnuplot_hit_lines(data: DTAData, outdir: str, selected, base, dpi):
    """Write data, an editable parameter file and one script per metric.

    Scripts open an interactive window by default; `gnuplot -e "png=1" script.gp`
    renders the PNG with the current parameters.
    """
    finite = selected & np.isfinite(data.hit_t) & np.isfinite(data.hit_amp) & np.isfinite(data.hit_energy_aj)
    skipped = int(np.count_nonzero(selected) - np.count_nonzero(finite))
    if skipped:
        print(f"  WARNING: {skipped:,} hit(s) have non-finite time, amplitude or energy and cannot be drawn.")
    order = np.argsort(data.hit_t[finite], kind="stable")
    table = np.column_stack([
        data.hit_t[finite][order] / 3600.0,
        data.hit_ch[finite][order].astype(float),
        data.hit_amp[finite][order],
        data.hit_energy_aj[finite][order],
    ])
    prefix = os.path.join(outdir, f"{base}_filtered_hits")
    dat_path = prefix + ".dat"
    np.savetxt(dat_path, table, fmt="%.9g",
               header="elapsed_time_h channel amplitude_dB energy_aJ", comments="# ")
    params_path = prefix + "_params.gp"
    colors = " ".join(f'"{CH_COLORS.get(c, PLOT_BLACK)}"' for c in (1, 2, 3, 4))
    with open(params_path, "w", encoding="utf-8") as fh:
        fh.write(
            "# Edit and save this file, then press 'r' in the plot window to redraw.\n"
            "# Range limits are quoted strings: '*' = automatic, otherwise a number, e.g. xmax = '12.5'.\n"
            "xmin = '*'; xmax = '*'\n"
            "amp_ymin = '0'; amp_ymax = '*'\n"
            "energy_ymin = '0'; energy_ymax = '*'\n"
            "energy_log = 0            # 1 = logarithmic energy axis (also set energy_ymin = '*')\n"
            "xlabel = 'Elapsed time (h)'\n"
            "amp_ylabel = 'Amplitude (dB)'\n"
            "energy_ylabel = 'Absolute energy (aJ)'\n"
            "amp_title = 'Filtered hits: amplitude vs. time'\n"
            "energy_title = 'Filtered hits: energy vs. time'\n"
            "linewidth = 1.0\n"
            "grid = 0                  # 1 = show grid\n"
            "key_pos = 'outside right top'\n"
            f"width = {int(round(10.5 * dpi))}; height = {int(round(4.8 * dpi))}   # PNG size in pixels\n"
            f"colors = '{colors}'\n"
        )
    paths = []
    for name, col, p in (("amplitude", 3, "amp"), ("energy", 4, "energy")):
        script = f"{prefix}_{name}_lines.gp"
        png = f"{prefix}_{name}_lines.png"
        log = "energy_log" if name == "energy" else "0"
        with open(script, "w", encoding="utf-8") as fh:
            fh.write(
                f"# Per-hit {name} lines (filtered hits only).\n"
                f"# Interactive: gnuplot -persist \"{_gp_path(script)}\"\n"
                f"# PNG:         gnuplot -e \"png=1\" \"{_gp_path(script)}\"\n"
                f"load \"{_gp_path(params_path)}\"\n"
                "if (!exists('png')) png = 0   # png=1 (via -e) writes the PNG instead of opening a window\n"
                "set macros\n"
                f"datafile = \"{_gp_path(dat_path)}\"\n"
                f"outfile = \"{_gp_path(png)}\"\n"
                "if (png) {\n"
                "    set terminal pngcairo size width,height font 'Arial,11'\n"
                "    set output outfile\n"
                f"}} else {{\n"
                f"    bind 'r' 'load \"{_gp_path(script)}\"'\n"
                "}\n"
                "set xlabel xlabel\n"
                f"set ylabel {p}_ylabel\n"
                f"set title {p}_title\n"
                f"if ({log}) {{ set logscale y }} else {{ unset logscale y }}\n"
                "eval sprintf('set xrange [%s:%s]', xmin, xmax)\n"
                f"eval sprintf('set yrange [%s:%s]', {p}_ymin, {p}_ymax)\n"
                "if (grid) { set grid } else { unset grid }\n"
                "set key @key_pos\n"
                "set border 3; set tics nomirror\n"
                "set style fill solid\n"
                f"plot for [c=1:4] datafile using ($2==c ? $1 : 1/0):{col} with impulses \\\n"
                "     lw linewidth lc rgb word(colors, c) title sprintf('CH%d', c)\n"
                "if (png) { unset output }\n"
            )
        paths.append(script)
    return paths


def _plot_hit_lines(data: DTAData, outdir: str, dpi=130):
    """Plot hits that pass the analysis filter, without the raw-hit fallback."""
    if not data.n_hits:
        return []
    selected = apply_lab_filters(data)
    if not np.any(selected):
        print("  No hits pass the analysis filter; skipping per-hit line plots.")
        return []
    base = os.path.splitext(os.path.basename(data.tag.path))[0]
    if GNUPLOT_MODE:
        return _write_gnuplot_hit_lines(data, outdir, selected, base, dpi)
    start = _experiment_start(data) if data.meta.get("clock_aligned", True) else None
    saved = []
    for values, name, ylabel, unit in (
        (data.hit_amp, "amplitude", "Amplitude", "dB"),
        (data.hit_energy_aj, "energy", "Absolute energy", "aJ"),
    ):
        finite = selected & np.isfinite(data.hit_t) & np.isfinite(values)
        missing = int(np.count_nonzero(selected) - np.count_nonzero(finite))
        if missing:
            print(f"  WARNING: {missing:,} hit(s) have non-finite time or {name} and cannot be drawn.")
        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        for channel in np.unique(data.hit_ch[finite]):
            mask = finite & (data.hit_ch == channel)
            time_h = data.hit_t[mask] / 3600.0
            heights = values[mask]
            color = CH_COLORS.get(int(channel), PLOT_BLACK)
            ax.vlines(time_h, 0, heights, color=color, linewidth=0.7,
                      label=f"CH{int(channel)}")
            zero = heights == 0
            if np.any(zero):
                ax.scatter(time_h[zero], heights[zero], s=6, color=color)
        ax.set_xlabel(_axis_label("Elapsed time", "h"))
        ax.set_ylabel(_axis_label(ylabel, unit))
        ax.set_title(f"Filtered hits: {name} vs. time")
        if np.any(finite):
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
        fig.tight_layout()
        path = os.path.join(outdir, f"{base}_filtered_hits_{name}_lines.png")
        _save_day_figure(fig, path, dpi, start)
        plt.close(fig)
        saved.append(path)
    return saved


def _channel_summary_block(channels, total_label, total_value, per_channel_values, value_fmt):
    ch_txt = " | ".join(f"CH{int(c)}={value_fmt(v)}" for c, v in zip(channels, per_channel_values))
    return f"Total {total_label}={total_value}\n{ch_txt}"


_BAR_GIF_FORMATS = {
    "int": lambda v: f"{int(round(v)):,}",
    "g3": lambda v: f"{v:.3g}",
}
_BAR_GIF_FRAMES = 36


def _render_bar_gif(vals, channels, ylabel, pth, logy, fmt_kind):
    """Animate per-channel bars growing to their final value and save a GIF."""
    fmt = _BAR_GIF_FORMATS[fmt_kind]
    fig, ax = plt.subplots(1, 1, figsize=(7.5, 4.8))
    init_vals = np.full_like(vals, 1e-12 if logy else 0.0)
    bars = ax.bar(channels, init_vals, color=[CH_COLORS[int(c)] for c in channels])
    pts = ax.plot(channels, init_vals, "ko", ms=4, label="channel value")[0]
    mean_line = ax.axhline(init_vals.mean() if init_vals.size else 0.0, color=PLOT_BLACK, ls="--", lw=1.2,
                           label="mean across channels")
    ax.set_xlabel(_axis_label("Channel"))
    axis_labels = {
        "hits": _axis_label("Hits", "N"),
        "hits/s": _axis_label(r"Hit\ rate", "N/s"),
        "energy [aJ]": _axis_label("Energy", "aJ"),
    }
    ax.set_ylabel(axis_labels[ylabel])
    ymax = max(1e-12 if logy else 1.0, np.max(vals) * 1.2)
    if logy:
        ax.set_yscale("log")
        ax.set_ylim(1e-12, ymax)
    else:
        ax.set_ylim(0, ymax)

    frame_count = _BAR_GIF_FRAMES
    total = float(np.sum(vals))
    mean_val = float(np.mean(vals)) if vals.size else 0.0
    note = ax.text(0.01, 0.99, "", transform=ax.transAxes, va="top", ha="left",
                   fontsize=8, bbox=dict(boxstyle="round", facecolor="white", alpha=0.78, edgecolor="0.7"))
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, frameon=True, fontsize=8)
    fig.subplots_adjust(right=0.80)

    def update(frame_index):
        frac = frame_index / max(1, frame_count - 1)
        for bar, target in zip(bars, vals):
            h = max(1e-12, target * frac) if logy else target * frac
            bar.set_height(h)
        cur_vals = np.array([max(1e-12, v * frac) if logy else v * frac for v in vals], dtype=float)
        pts.set_ydata(cur_vals)
        mean_line.set_ydata([max(1e-12, mean_val * frac) if logy else mean_val * frac] * 2)
        note.set_text(_channel_summary_block(channels, ylabel, fmt(total), vals, fmt) + f"\nMean={fmt(mean_val)}")
        return (*bars, pts, mean_line, note)

    ani = animation.FuncAnimation(fig, update, frames=frame_count, interval=120, blit=False)
    # The legend sits outside the axes and bars only grow, so checking the final
    # frame once covers every frame.
    update(frame_count - 1)
    _assert_no_legend_overlap(fig)
    fig._legend_checked = True
    # Every saved frame is rendered by savefig; the extra draw_idle render is redundant.
    fig.canvas.draw_idle = lambda *args, **kwargs: None
    ani.save(pth, writer="pillow", fps=8)
    plt.close(fig)
    return pth


_gif_pool = None


def _get_gif_pool():
    global _gif_pool
    if _gif_pool is None:
        from concurrent.futures import ProcessPoolExecutor
        _gif_pool = ProcessPoolExecutor(max_workers=max(1, min(3, (os.cpu_count() or 1) - 1)))
    return _gif_pool


def _submit_bar_gif(vals, channels, ylabel, pth, logy, fmt_kind):
    """Start rendering a bar GIF in a worker process; fall back to this process."""
    name = os.path.basename(pth)
    args = (np.asarray(vals, dtype=float), np.asarray(channels), ylabel, pth, logy, fmt_kind)
    if _report_figure_saves:
        _show_progress(f"Rendering {name} (frames)", 0, _BAR_GIF_FRAMES)
    future = None
    if (os.cpu_count() or 1) > 1:
        try:
            future = _get_gif_pool().submit(_render_bar_gif, *args)
        except Exception as exc:
            print(f"  GIF worker unavailable ({exc}); rendering {name} in this process.", flush=True)
    return {"future": future, "args": args, "name": name}


def _collect_bar_gif(job):
    """Wait for a submitted GIF, rendering it here if the worker failed."""
    future, args, name = job["future"], job["args"], job["name"]
    if future is not None:
        try:
            pth = future.result()
        except Exception as exc:
            print(f"  GIF worker failed for {name} ({exc!r}); rendering in this process.", flush=True)
        else:
            if _report_figure_saves:
                _show_progress(f"Rendering {name} (frames)", _BAR_GIF_FRAMES, _BAR_GIF_FRAMES)
            return pth
    pth = _render_bar_gif(*args)
    if _report_figure_saves:
        _show_progress(f"Rendering {name} (frames)", _BAR_GIF_FRAMES, _BAR_GIF_FRAMES)
    return pth


def plot_single(data: DTAData, outdir: str, dpi=130):
    # Build each figure independently so a missing optional signal (for example
    # time-driven data) only suppresses that figure rather than the whole run.
    os.makedirs(outdir, exist_ok=True)
    saved = _plot_hit_lines(data, outdir, dpi=dpi)
    m, mode = select_hit_mask(data, min_hits=5)
    if mode == "empty":
        print("  (too few hits for the remaining plots)"); return saved
    if mode == "raw-fallback":
        print("  plotting fallback: using raw hits (sec6.1 filter left too few points)")
    t = data.hit_t[m]; ch = data.hit_ch[m]
    amp = data.hit_amp[m]; energy = data.hit_energy_aj[m]
    dur = data.hit_dur[m]; base = os.path.splitext(os.path.basename(data.tag.path))[0]
    plot_label = data.meta.get("plot_label", data.tag.label)
    channels = np.array([1, 2, 3, 4], dtype=int)

    hit_counts_ch = np.array([np.sum(ch == c) for c in channels], dtype=float)
    td = max(t.max(), data.td_t.max() if data.n_td else t.max())
    hit_rates_ch = hit_counts_ch / max(td, 1e-12)
    energy_sums_ch = np.array([np.sum(energy[ch == c]) for c in channels], dtype=float)

    # Figures S, T, U: three small GIFs that animate channel totals, rates, and energy.
    # They are independent of every other figure, so they render in worker
    # processes while this process draws the rest; they are collected at the end.
    gif_jobs = [
        _submit_bar_gif(vals, channels, ylabel, os.path.join(outdir, f"{base}_{suffix}.gif"), logy, kind)
        for vals, ylabel, suffix, logy, kind in (
            (hit_counts_ch, "hits", "S_hits_per_channel", False, "int"),
            (hit_rates_ch, "hits/s", "T_hit_rate_per_channel", False, "g3"),
            (energy_sums_ch, "energy [aJ]", "U_energy_per_channel", True, "g3"),
        )
    ]

    def _summary_block(total_label, total_value, per_channel_values, value_fmt):
        return _channel_summary_block(channels, total_label, total_value, per_channel_values, value_fmt)

    def _add_note(ax, text, x=0.01, y=0.99, ha="left"):
        ax.text(x, y, text, transform=ax.transAxes, va="top", ha=ha,
                fontsize=8, bbox=dict(boxstyle="round", facecolor="white", alpha=0.78, edgecolor="0.7"))

    def _binned_trend(x, y, nb=24, logx=False):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        keep = np.isfinite(x) & np.isfinite(y)
        x = x[keep]
        y = y[keep]
        if x.size < 8:
            return np.array([]), np.array([])
        if logx:
            x = np.maximum(x, 1e-12)
            edges = np.logspace(np.log10(x.min()), np.log10(x.max()), nb + 1)
        else:
            edges = np.linspace(x.min(), x.max(), nb + 1)
        xm = []
        ym = []
        for i in range(nb):
            mloc = (x >= edges[i]) & (x < edges[i + 1])
            if mloc.sum() < 3:
                continue
            xm.append(float(np.median(x[mloc])))
            ym.append(float(np.median(y[mloc])))
        return np.asarray(xm), np.asarray(ym)

    # Figure A: bin hit timestamps into total and per-channel rates.
    fig, ax = plt.subplots(1, 1, figsize=(10.5, 4.2))
    edges = np.arange(0.0, td + ACTIVITY_BIN_SECONDS, ACTIVITY_BIN_SECONDS)
    dt_bin = (edges[1] - edges[0])
    tmid = 0.5 * (edges[:-1] + edges[1:]) / 3600.0
    rate, _ = np.histogram(t, bins=edges)
    total_rate = rate / dt_bin
    channel_rate_mat = []
    for c in channels:
        rc, _ = np.histogram(t[ch == c], bins=edges)
        channel_rate = rc / dt_bin
        channel_rate_mat.append(channel_rate)
        ax.plot(tmid, channel_rate, drawstyle='steps-mid', color=CH_COLORS[int(c)], linewidth=2, alpha=0.9, label=f"CH{int(c)}")
    channel_rate_mat = np.vstack(channel_rate_mat)
    mean_rate = np.mean(channel_rate_mat, axis=0)
    ax.plot(tmid, total_rate, drawstyle="steps-mid", lw=1.8, color=PLOT_BLACK, label="total")
    ax.plot(tmid, mean_rate, drawstyle="steps-mid", lw=1.2, color=PLOT_GRAY, ls="--", label="mean channel rate")
    ax.set_ylabel(_axis_label(r"Hit\ rate", "1/s"))
    ax.set_xlabel(_axis_label("Elapsed time", "h"))
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    _add_note(ax, _summary_block("hits", f"{int(hit_counts_ch.sum()):,}", hit_counts_ch, lambda v: f"{int(v):,}"))
    fig.tight_layout()
    p = os.path.join(outdir, f"{base}_A_timeline_rate.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
    saved.append(p)

    # Figure B: show every selected hit's amplitude over time.
    fig, ax = plt.subplots(1, 1, figsize=(10.5, 4.8))
    for c in np.unique(ch):
        s = ch == c
        ax.scatter(t[s] / 3600.0, amp[s], s=8, alpha=0.65, marker=CH_MARKERS.get(int(c), "o"),
                   color=CH_COLORS.get(int(c)), label=f"CH{int(c)}")
    ax.set_ylabel(_axis_label("Amplitude", "dB"))
    ax.set_xlabel(_axis_label("Elapsed time", "h"))
    ax.legend(markerscale=3, ncol=4, fontsize=8)
    amp_med_ch = np.array([np.median(amp[ch == c]) if np.any(ch == c) else np.nan for c in channels])
    _add_note(ax, _summary_block("hits", f"{int(hit_counts_ch.sum()):,}", hit_counts_ch, lambda v: f"{int(v):,}")
                 + "\n"
                 + _summary_block("median amp [dB]", f"{np.median(amp):.1f}", amp_med_ch,
                                  lambda v: f"{v:.1f}" if np.isfinite(v) else "nan"))
    fig.tight_layout()
    p = os.path.join(outdir, f"{base}_B_amplitude_scatter.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
    saved.append(p)

    # Figure C: stack channel rates to show which sensors drive total activity.
    if t.size:
        fig, ax = plt.subplots(1, 1, figsize=(10.5, 4.6))
        edges = np.arange(0.0, max(td, t.max(), 1e-9) + ACTIVITY_BIN_SECONDS, ACTIVITY_BIN_SECONDS)
        tmid = 0.5 * (edges[:-1] + edges[1:]) / 3600.0
        stacked = []
        labels = []
        for c in channels:
            rc, _ = np.histogram(t[ch == c], bins=edges)
            if rc.size:
                stacked.append(rc / (edges[1] - edges[0]))
                labels.append(f"CH{int(c)}")
        if stacked:
            ax.stackplot(tmid, *stacked, labels=labels, alpha=0.75)
            ax.plot(tmid, np.sum(np.vstack(stacked), axis=0), color=PLOT_BLACK, lw=1.4, label="total")
            ax.set_ylabel(_axis_label(r"Hit\ rate", "1/s"))
            ax.set_xlabel(_axis_label("Elapsed time", "h"))
            ax.legend(loc="upper right", fontsize=7, ncol=2)
            _add_note(ax, _summary_block("hits", f"{int(hit_counts_ch.sum()):,}", hit_counts_ch, lambda v: f"{int(v):,}"))
        fig.tight_layout()
        p = os.path.join(outdir, f"{base}_C_stacked_channel_activity.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
        saved.append(p)

    # Figure D: compare cumulative event count with cumulative released energy.
    fig, axb = plt.subplots(1, 1, figsize=(10.5, 4.8))
    order = np.argsort(t)
    axb.plot(t[order] / 3600.0, np.arange(1, t.size + 1), color=PLOT_BLUE, lw=2.0, label="total cumulative hits")
    axb.set_ylabel(_axis_label(r"Cumulative\ hits", "N"), color=PLOT_BLUE)
    axc = axb.twinx()
    axc.plot(t[order] / 3600.0, np.cumsum(energy[order]), color=PLOT_VERMILION, lw=2.0, label="total cumulative energy")
    for c in channels:
        s = ch == c
        tc = t[s]
        ec = energy[s]
        if tc.size:
            oc = np.argsort(tc)
            axb.plot(tc[oc] / 3600.0, np.arange(1, tc.size + 1), color=CH_COLORS[int(c)], lw=0.9, alpha=0.85,
                     label=f"CH{int(c)} hits")
            axc.plot(tc[oc] / 3600.0, np.cumsum(ec[oc]), color=CH_COLORS[int(c)], lw=0.9, ls="--", alpha=0.85,
                     label=f"CH{int(c)} energy")
    axc.set_ylabel(_axis_label(r"Cumulative\ energy", "aJ"), color=PLOT_VERMILION)
    axb.set_xlabel(_axis_label("Elapsed time", "h"))
    h1, l1 = axb.get_legend_handles_labels()
    h2, l2 = axc.get_legend_handles_labels()
    axb.legend(h1 + h2, l1 + l2, fontsize=7, ncol=2, loc="upper left")
    _add_note(axb, _summary_block("hits", f"{int(hit_counts_ch.sum()):,}", hit_counts_ch, lambda v: f"{int(v):,}")
                 + "\n"
                 + _summary_block("energy [aJ]", f"{energy.sum():.3g}", energy_sums_ch, lambda v: f"{v:.3g}"))
    fig.tight_layout()
    p = os.path.join(outdir, f"{base}_D_cumulative_hits_energy.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
    saved.append(p)

    # Figure E: encode the same activity counts as a channel-by-time heatmap.
    if t.size:
        fig, ax = plt.subplots(1, 1, figsize=(10.5, 4.5))
        edges = np.arange(0.0, max(td, t.max(), 1e-9) + ACTIVITY_BIN_SECONDS, ACTIVITY_BIN_SECONDS)
        hist = np.zeros((4, len(edges) - 1), dtype=float)
        for c in channels:
            rc, _ = np.histogram(t[ch == c], bins=edges)
            hist[int(c) - 1] = rc
        if np.any(hist > 0):
            im = ax.imshow(hist, aspect="auto", origin="lower", extent=[0, max(td, t.max(), 1e-9) / 3600.0, 0.5, 4.5],
                            cmap="viridis", interpolation="nearest")
            ax.set_yticks([1, 2, 3, 4])
            ax.set_yticklabels([f"CH{int(c)}" for c in channels])
            ax.set_xlabel(_axis_label("Elapsed time", "h"))
            ax.set_ylabel(_axis_label("Channel"))
            cbar = fig.colorbar(im, ax=ax, pad=0.02)
            cbar.set_label("hits / bin")
            _add_note(ax, _summary_block("hits", f"{int(hit_counts_ch.sum()):,}", hit_counts_ch, lambda v: f"{int(v):,}"), x=0.99, y=0.99, ha="right")
        fig.tight_layout()
        p = os.path.join(outdir, f"{base}_E_channel_activity_heatmap.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
        saved.append(p)

    # Figure F: plot continuous time-driven levels and their channel average.
    if data.n_td:
        fig, ax = plt.subplots(1, 1, figsize=(10.5, 4.8))
        w = max(3, min(401, data.n_td // 50))
        level_mean = _rolling_mean(data.td_level.mean(axis=1), w)
        for i, c in enumerate(channels):
            if data.td_level.ndim == 2 and data.td_level.shape[1] > i:
                lc = _rolling_mean(data.td_level[:, i], w)
                plot_t, plot_lc = _decimate_for_plot(data.td_t, lc)
                ax.plot(plot_t / 3600.0, plot_lc, color=CH_COLORS[int(c)], lw=0.95, alpha=0.9, label=f"CH{int(c)}")
        plot_t, plot_mean = _decimate_for_plot(data.td_t, level_mean)
        ax.plot(plot_t / 3600.0, plot_mean, color=PLOT_BLACK, lw=1.8, ls="--", label="mean level")
        ax.set_ylabel(_axis_label(r"Time\!\text{-}driven\ signal\ level"))
        ax.set_yscale("log")
        ax.set_xlabel(_axis_label("Elapsed time", "h"))
        ax.legend(loc="upper left", fontsize=8, ncol=3)
        ch_level = data.td_level.mean(axis=0) if data.td_level.ndim == 2 and data.td_level.shape[1] >= 4 else np.full(4, np.nan)
        _add_note(ax, _summary_block("level", f"{np.mean(ch_level[:4]):.2g}", ch_level[:4],
                         lambda v: f"{v:.2g}" if np.isfinite(v) else "nan"),
              x=0.99, y=0.99, ha="right")
        fig.tight_layout()
        p = os.path.join(outdir, f"{base}_F_channel_time_driven_level.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
        saved.append(p)

        # Figure G Additional distribution view: compare amplitude medians and spread.
        fig, ax = plt.subplots(1, 1, figsize=(8.5, 4.5))
        data_by_ch = [amp[ch == c] for c in channels if np.any(ch == c)]
        if data_by_ch:
            ax.boxplot(data_by_ch, patch_artist=True,
                       boxprops=dict(facecolor=PLOT_SKY, edgecolor=PLOT_BLUE), medianprops=dict(color=PLOT_BLACK))
            ax.set_xticks(range(1, len(data_by_ch) + 1),
                          [f"CH{int(c)}" for c in channels if np.any(ch == c)])
            ax.set_ylabel(_axis_label("Amplitude", "dB"))
            _add_note(ax, _summary_block("hits", f"{int(hit_counts_ch.sum()):,}", hit_counts_ch, lambda v: f"{int(v):,}"), x=0.99, y=0.99, ha="right")
        fig.tight_layout()
        p = os.path.join(outdir, f"{base}_G_amplitude_boxplot_by_channel.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
        saved.append(p)

        # Figure H Additional trace: keep the temperature-like parametric input separate.
        fig, ax = plt.subplots(1, 1, figsize=(10.5, 4.6))
        plot_t, plot_param = _decimate_for_plot(data.td_t, data.td_param)
        ax.plot(plot_t / 3600.0, plot_param, color=PLOT_ORANGE, lw=0.4, alpha=0.20)
        prm = _rolling_mean(data.td_param, w)
        prm_mean = float(np.mean(prm))
        plot_t, plot_prm = _decimate_for_plot(data.td_t, prm)
        ax.plot(plot_t / 3600.0, plot_prm, color=PLOT_VERMILION, lw=1.8, label="parametric (rolling mean)")
        ax.axhline(prm_mean, color=PLOT_BLACK, ls="--", lw=1.1, label=f"mean={prm_mean:.2f}")
        ax.set_ylabel(_axis_label(r"Temperature", "ºC"))
        ax.set_xlabel(_axis_label("Elapsed time", "h"))
        ax.legend(loc="upper left", fontsize=8)
        _add_note(ax, f"Mean parametric={prm_mean:.2f}", x=0.99, y=0.99, ha="right")
        fig.tight_layout()
        p = os.path.join(outdir, f"{base}_H_parametric_only.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
        saved.append(p)

    # Figure I: compare log-binned energy probability densities.
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5.2))
    centers, pdf = log_hist_pdf(energy)
    ax.loglog(centers, pdf, "o", ms=4, color=PLOT_BLACK, label="total")
    for c in channels:
        ec = energy[ch == c]
        cc, pp = log_hist_pdf(ec)
        if cc.size:
            ax.loglog(cc, pp, marker="o", ms=2.5, lw=0.9, color=CH_COLORS[int(c)], alpha=0.9, label=f"CH{int(c)}")
    if centers.size:
        # power-law guide with theoretical exponent
        c0 = centers[len(centers) // 5]; p0 = pdf[len(centers) // 5]
        guide = p0 * (centers / c0) ** (-EPS_REFERENCE)
        ax.loglog(centers, guide, "--", color=PLOT_VERMILION, label=f"slope -{EPS_REFERENCE}")
    ax.set_xlabel(_axis_label(r"Absolute\ energy", "aJ")); ax.set_ylabel(_axis_label("g(E)", "1/aJ"))
    ax.legend()
    _add_note(ax, _summary_block("energy [aJ]", f"{energy.sum():.3g}", energy_sums_ch, lambda v: f"{v:.3g}"))
    fig.tight_layout()
    p = os.path.join(outdir, f"{base}_I_energy_pdf.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
    saved.append(p)

    # Figure I2: logarithmically-binned duration probability density.
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5.2))
    duration_centers, duration_pdf = log_hist_pdf(dur)
    if duration_centers.size:
        ax.loglog(duration_centers, duration_pdf, "o-", ms=3.5, lw=1.0, color=PLOT_BLUE)
    ax.set_xlabel(_axis_label("Duration", "us")); ax.set_ylabel(_axis_label("g(D)", "1/us"))
    fig.tight_layout()
    p = os.path.join(outdir, f"{base}_I2_duration_pdf.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
    saved.append(p)

    # Figure J: reveal whether the fitted power-law exponent has a plateau.
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5.2))
    cuts, eps, sig = ml_exponent_scan(energy)
    if eps.size:
        ax.semilogx(cuts, eps, "-o", ms=3, color=PLOT_BLUE, label="total")
        ax.fill_between(cuts, eps - sig, eps + sig, alpha=0.2, color=PLOT_SKY)
        for c in channels:
            ec = energy[ch == c]
            ccut, ceps, _ = ml_exponent_scan(ec)
            if ceps.size:
                ax.semilogx(ccut, ceps, "-", lw=1.0, alpha=0.9, color=CH_COLORS[int(c)], label=f"CH{int(c)}")
        ax.axhline(EPS_REFERENCE, color=PLOT_ORANGE, ls="--", label=f"theory {EPS_REFERENCE}")
        ax.set_ylim(1, 3); ax.legend()
    ax.set_xlabel(_axis_label(r"Cutoff\ E_{cut}", "aJ")); ax.set_ylabel(_axis_label(r"ML\ exponent\ \epsilon"))
    _add_note(ax, _summary_block("energy [aJ]", f"{energy.sum():.3g}", energy_sums_ch, lambda v: f"{v:.3g}"))
    fig.tight_layout()
    p = os.path.join(outdir, f"{base}_J_ml_exponent.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
    saved.append(p)

    # Figure K: test how event duration relates to energy.
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5.2))
    for c in channels:
        s = ch == c
        if np.any(s):
            ax.scatter(dur[s], energy[s], s=6, alpha=0.5, marker=CH_MARKERS[int(c)], color=CH_COLORS[int(c)], label=f"CH{int(c)}")
            xm, ym = _binned_trend(dur[s], energy[s], nb=22, logx=True)
            if xm.size:
                ax.plot(xm, ym, color=CH_COLORS[int(c)], lw=1.2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(_axis_label("Duration", "us")); ax.set_ylabel(_axis_label("Energy", "aJ"))
    ax.legend(fontsize=4, ncol=2)
    _add_note(ax, _summary_block("energy [aJ]", f"{energy.sum():.3g}", energy_sums_ch, lambda v: f"{v:.3g}"))
    fig.tight_layout()
    p = os.path.join(outdir, f"{base}_K_duration_vs_energy.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
    saved.append(p)

    # Figure L: compare amplitude with log-scaled energy.
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5.2))
    for c in channels:
        s = ch == c
        if np.any(s):
            ax.scatter(amp[s], np.log10(energy[s]), s=6, alpha=0.5, marker=CH_MARKERS[int(c)], color=CH_COLORS[int(c)], label=f"CH{int(c)}")
            xm, ym = _binned_trend(amp[s], np.log10(energy[s]), nb=18, logx=False)
            if xm.size:
                ax.plot(xm, ym, color=CH_COLORS[int(c)], lw=1.2)
    ax.set_xlabel(_axis_label("Amplitude", "dB")); ax.set_ylabel(_axis_label(r"\log_{10}\!\left(\mathrm{Energy}\right)", "aJ"))
    ax.legend(fontsize=8, ncol=2)
    _add_note(ax, _summary_block("hits", f"{int(hit_counts_ch.sum()):,}", hit_counts_ch, lambda v: f"{int(v):,}"))
    fig.tight_layout()
    p = os.path.join(outdir, f"{base}_L_energy_vs_amplitude.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
    saved.append(p)

    # Figure M: show the amplitude histogram for all channels and each channel.
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5.2))
    bins = np.arange(amp.min(), amp.max() + 2) - 0.5
    cnt_tot, edges_tot = np.histogram(amp, bins=bins)
    ctr_tot = 0.5 * (edges_tot[:-1] + edges_tot[1:])
    keep_tot = cnt_tot > 0
    ax.plot(ctr_tot[keep_tot], cnt_tot[keep_tot], color=PLOT_BLACK, lw=1.8, label="total")
    for c in channels:
        ac = amp[ch == c]
        if ac.size:
            cnt, ed = np.histogram(ac, bins=bins)
            ctr = 0.5 * (ed[:-1] + ed[1:])
            keep = cnt > 0
            ax.plot(ctr[keep], cnt[keep], lw=1.0, color=CH_COLORS[int(c)], label=f"CH{int(c)}")
    ax.set_yscale("log"); ax.set_xlabel(_axis_label("Amplitude", "dB"))
    ax.set_ylabel(_axis_label("Count"))
    ax.legend(fontsize=8, ncol=2)
    _add_note(ax, _summary_block("hits", f"{int(hit_counts_ch.sum()):,}", hit_counts_ch, lambda v: f"{int(v):,}"))
    fig.tight_layout()
    p = os.path.join(outdir, f"{base}_M_amplitude_distribution.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
    saved.append(p)

    # Figure N: inspect the relationship between average frequency and amplitude.
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5.2))
    af = data.hit_afreq[m]
    for c in channels:
        s = ch == c
        if np.any(s):
            ax.scatter(af[s], amp[s], s=6, alpha=0.5, marker=CH_MARKERS[int(c)], color=CH_COLORS[int(c)], label=f"CH{int(c)}")
            xm, ym = _binned_trend(af[s], amp[s], nb=20, logx=False)
            if xm.size:
                ax.plot(xm, ym, color=CH_COLORS[int(c)], lw=1.2)
    ax.set_xlabel(_axis_label(r"Average\ frequency", "kHz")); ax.set_ylabel(_axis_label("Amplitude", "dB"))
    ax.legend(fontsize=8, ncol=2)
    _add_note(ax, _summary_block("hits", f"{int(hit_counts_ch.sum()):,}", hit_counts_ch, lambda v: f"{int(v):,}"))
    fig.tight_layout()
    p = os.path.join(outdir, f"{base}_N_amplitude_vs_avg_frequency.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
    saved.append(p)

    # Figure O: display the strongest retained waveforms and their FFT spectra.
    if data.waves:
        ws = sorted(data.waves, key=lambda w: -w["peak"])[:4]
        fig, ax = plt.subplots(len(ws), 2, figsize=(12, 2.4 * len(ws)))
        if len(ws) == 1:
            ax = ax[None, :]
        k_uv = data.meta.get("k_uv_per_count", 305.0)
        for i, w in enumerate(ws):
            s = np.asarray(w["samples"], np.float64)
            nz = np.flatnonzero(s != 0)
            if nz.size:
                s = s[: nz[-1] + 1]
            tv = np.arange(s.size) / FS_WAVEFORM * 1e3  # ms
            ax[i, 0].plot(tv, s * k_uv * 1e-3, lw=0.5, color=CH_COLORS.get(w["ch"], PLOT_BLACK))
            ax[i, 0].set_ylabel(_axis_label(r"Voltage", "mV"))
            ax[i, 0].set_xlabel(_axis_label("Time", "ms"))
            # spectrum
            if s.size > 8:
                sp = np.abs(np.fft.rfft(s * np.hanning(s.size)))
                fr = np.fft.rfftfreq(s.size, 1.0 / FS_WAVEFORM) / 1e3  # kHz
                ax[i, 1].semilogy(fr, sp + 1e-9, lw=0.6, color=PLOT_BLACK)
                ax[i, 1].set_xlim(0, 1000)
                ax[i, 1].set_xlabel(_axis_label("Frequency", "kHz")); ax[i, 1].set_ylabel(_axis_label(r"|FFT|"))
        fig.tight_layout()
        p = os.path.join(outdir, f"{base}_O_waveforms.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
        saved.append(p)

    # Figure P: save one amplitude timeline per physical channel.
    for c in channels:
        fig, ax = plt.subplots(1, 1, figsize=(10.5, 3.8))
        s = ch == c
        mean_amp = np.nan
        if np.any(s):
            ax.scatter(t[s] / 3600.0, amp[s], s=8, alpha=0.65, marker=CH_MARKERS.get(int(c), "o"), color=CH_COLORS.get(int(c), PLOT_BLACK))
            mean_amp = float(np.mean(amp[s]))
            ax.axhline(mean_amp, color=PLOT_BLACK, ls="--", lw=1.1, alpha=0.9, label=f"mean={mean_amp:.2f} dB")
        ax.set_ylabel(_axis_label("Amplitude", "dB"))
        ax.set_xlabel(_axis_label("Elapsed time", "h"))
        _add_note(ax, _summary_block("hits", f"{int(hit_counts_ch.sum()):,}", hit_counts_ch, lambda v: f"{int(v):,}"))
        if np.isfinite(mean_amp):
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0),
                      borderaxespad=0.0, fontsize=8)
        ax.grid(alpha=0.2)
        fig.tight_layout(rect=[0.0, 0.0, 0.80, 1.0])
        p = os.path.join(outdir, f"{base}_P_ch{int(c)}_amplitude_vs_time.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
        saved.append(p)

    # Figure Q: inspect duration/amplitude correlation with channel trends.
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5.5))
    for c in channels:
        s = ch == c
        if np.any(s):
            ax.scatter(dur[s], amp[s], s=6, alpha=0.5, marker=CH_MARKERS[int(c)], color=CH_COLORS[int(c)], label=f"CH{int(c)}")
            xm, ym = _binned_trend(dur[s], amp[s], nb=20, logx=True)
            if xm.size:
                ax.plot(xm, ym, color=CH_COLORS[int(c)], lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel(_axis_label("Duration", "us"))
    ax.set_ylabel(_axis_label("Amplitude", "dB"))
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    p = os.path.join(outdir, f"{base}_Q_duration_vs_amplitude.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
    saved.append(p)

    # Figure R: convert logarithmic energy bins back to visible hit counts.
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5.5))
    e_centers, e_pdf = log_hist_pdf(energy)
    e_edges = None
    ctr = np.array([])
    if e_centers.size:
        # Convert PDF back to counts/bin-style visualization for requested "hits vs energy".
        e_edges = np.logspace(np.log10(energy.min()), np.log10(energy.max()), min(120, max(20, e_centers.size + 1)))
        counts, _ = np.histogram(energy, bins=e_edges)
        ctr = np.sqrt(e_edges[:-1] * e_edges[1:])
        keep = counts > 0
        ax.loglog(ctr[keep], counts[keep], "o-", ms=3, lw=1.2, color=PLOT_VERMILION, label="total")
        for c in channels:
            ec = energy[ch == c]
            if ec.size:
                ccnt, _ = np.histogram(ec, bins=e_edges)
                k = ccnt > 0
                ax.loglog(ctr[k], ccnt[k], "-", lw=1.0, color=CH_COLORS[int(c)], label=f"CH{int(c)}")
    ax.set_xlabel(_axis_label(r"Absolute\ energy", "aJ"))
    ax.set_ylabel(_axis_label("Hits", "N"))
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    p = os.path.join(outdir, f"{base}_R_hits_vs_absolute_energy.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
    saved.append(p)

    # Figures S, T, U: collect the GIFs rendered in the background since the start.
    for job in gif_jobs:
        saved.append(_collect_bar_gif(job))

    # Figure V: same-day mass trace, plotted on its own instead of overlaid.
    mass_series = load_mass_data_for_day(data.tag.date_key, include_following_day=True)
    if mass_series:
        setup_dt = _experiment_start(data)
        ref_dt = setup_dt if setup_dt is not None else mass_series[0][0]
        mass_x = np.asarray([(stamp - ref_dt).total_seconds() for stamp, _ in mass_series], dtype=float)
        mass_y = np.asarray([mass for _, mass in mass_series], dtype=float)
        keep = np.isfinite(mass_x) & np.isfinite(mass_y)
        mass_x, mass_y = mass_x[keep], mass_y[keep]
        if mass_x.size >= 2:
            fig, ax = plt.subplots(1, 1, figsize=(10.5, 4.2))
            ax.plot(mass_x / 3600.0, mass_y, color=PLOT_GREEN, lw=1.6, alpha=0.9, label="mass")
            ax.set_ylabel(_axis_label("Mass", "g"))
            ax.set_xlabel(_axis_label("Elapsed time", "h"))
            ax.legend(loc="upper right", fontsize=8)
            fig.tight_layout()
            p = os.path.join(outdir, f"{base}_V_mass_vs_time.png"); _save_day_figure(fig, p, dpi, _experiment_start(data) if data.meta.get("clock_aligned", True) else None); plt.close(fig)
            saved.append(p)

    return saved


# ----------------------------------------------------------------------------
# Plotting: multi-file / multi-day comparison
# ----------------------------------------------------------------------------
def _plot_compare_bundle(datasets: list[DTAData], outdir: str, dpi=130, prefix: str = "compare",
                          show_test_number: bool = True):
    # A bundle overlays several datasets using color for day and line style for
    # test number, making differences visible without losing file identity.
    if len(datasets) < 2:
        return []
    os.makedirs(outdir, exist_ok=True)
    saved = []
    # color by day, line style by test within the day
    day_keys = sorted({d.tag.date_key for d in datasets})
    day_palette = [PLOT_BLUE, PLOT_ORANGE, PLOT_GREEN, PLOT_VERMILION, PLOT_PURPLE, PLOT_SKY]
    day_color = {dk: day_palette[i % len(day_palette)] for i, dk in enumerate(day_keys)}
    styles = ["-", "--", ":", "-."]
    styles_markers = ["o", "s", "^", "D", "v", "P"]

    def dataset_label(data):
        if data.meta.get("is_average_day"):
            return "average day"
        return data.tag.label if show_test_number else data.tag.date_str

    def style_for(d, idx_in_day):
        if d.meta.get("is_average_day"):
            return PLOT_BLACK, "-"
        return day_color[d.tag.date_key], styles[idx_in_day % len(styles)]

    # index within day
    within = {}
    idx_in_day = {}
    for d in datasets:
        within.setdefault(d.tag.date_key, []).append(d)
    for dk, lst in within.items():
        for i, d in enumerate(lst):
            idx_in_day[id(d)] = i

    # Compute masks once so every comparison panel uses identical observations.
    compare_masks = {}
    for d in datasets:
        m, mode = select_hit_mask(d, min_hits=5)
        compare_masks[id(d)] = m
        if mode == "raw-fallback":
            print(f"  compare fallback: using raw hits for {os.path.basename(d.tag.path)}")

    # ---- compare A: energy PDFs overlay ----
    fig, ax = plt.subplots(1, 1, figsize=(8.8, 5.2))
    ref_centers = np.array([])
    ref_pdf = np.array([])
    for d in datasets:
        m = compare_masks[id(d)]
        e = d.hit_energy_aj[m]
        centers, pdf = log_hist_pdf(e)
        if centers.size:
            ref_centers = centers
            ref_pdf = pdf
            col, ls = style_for(d, idx_in_day[id(d)])
            ax.loglog(centers, pdf, marker="o", ms=3, lw=0.8, label=dataset_label(d),
                      color=col, linestyle=ls)
    if ref_centers.size:
        cc = ref_centers
        g = ref_pdf[len(ref_pdf)//5] * (cc / cc[len(cc)//5]) ** (-EPS_REFERENCE)
        ax.loglog(cc, g, "k--", lw=1, alpha=0.6, label=f"slope -{EPS_REFERENCE}")
    ax.set_xlabel(_axis_label(r"Absolute\ energy", "aJ")); ax.set_ylabel(_axis_label("g(E)", "1/aJ"))
    ax.legend(fontsize=7)
    fig.tight_layout()
    p = os.path.join(outdir, f"{prefix}_A_energy_pdf.png"); fig.savefig(p, dpi=dpi); plt.close(fig)
    saved.append(p)

    # ---- compare B: duration PDFs overlay -------------------------------
    fig, ax = plt.subplots(1, 1, figsize=(8.8, 5.2))
    for d in datasets:
        m = compare_masks[id(d)]
        centers, pdf = log_hist_pdf(d.hit_dur[m])
        if centers.size:
            col, ls = style_for(d, idx_in_day[id(d)])
            ax.loglog(centers, pdf, marker="o", ms=3, lw=0.9, label=dataset_label(d),
                      color=col, linestyle=ls)
    ax.set_xlabel(_axis_label("Duration", "us")); ax.set_ylabel(_axis_label("g(D)", "1/us"))
    ax.legend(fontsize=7)
    fig.tight_layout()
    p = os.path.join(outdir, f"{prefix}_B_duration_pdf.png"); fig.savefig(p, dpi=dpi); plt.close(fig)
    saved.append(p)

    # ---- compare C: amplitude CCDF overlay ----
    fig, ax = plt.subplots(1, 1, figsize=(8.8, 5.2))
    for d in datasets:
        m = compare_masks[id(d)]
        a = np.sort(d.hit_amp[m])
        if a.size < 2:
            continue
        ccdf = 1.0 - np.arange(a.size) / a.size
        col, ls = style_for(d, idx_in_day[id(d)])
        ax.semilogy(a, ccdf, lw=1.1, label=dataset_label(d), color=col, linestyle=ls)
    ax.set_xlabel(_axis_label("Amplitude", "dB")); ax.set_ylabel(_axis_label(r"P\!\left(A' > A\right)"))
    ax.legend(fontsize=7)
    fig.tight_layout()
    p = os.path.join(outdir, f"{prefix}_C_amplitude_ccdf.png"); fig.savefig(p, dpi=dpi); plt.close(fig)
    saved.append(p)

    # ---- compare D: normalized-time activity ----
    fig, ax = plt.subplots(1, 1, figsize=(10.0, 4.8))
    for d in datasets:
        m = compare_masks[id(d)]
        t = d.hit_t[m]
        if t.size < 3:
            continue
        tmax = max(t.max(), d.td_t.max() if d.n_td else t.max())
        edges = np.arange(0.0, tmax + ACTIVITY_BIN_SECONDS, ACTIVITY_BIN_SECONDS)
        rate, _ = np.histogram(t, bins=edges)
        col, ls = style_for(d, idx_in_day[id(d)])
        ax.plot(0.5 * (edges[:-1] + edges[1:]) / 3600.0, rate, lw=1.0,
            label=dataset_label(d), color=col, linestyle=ls, drawstyle="steps-mid")
    ax.set_ylabel(_axis_label("Hits", "N"))
    ax.set_xlabel(_axis_label("Elapsed time", "h"))
    ax.legend(fontsize=7)
    fig.tight_layout()
    p = os.path.join(outdir, f"{prefix}_D_activity_vs_time.png"); fig.savefig(p, dpi=dpi); plt.close(fig)
    saved.append(p)

    # ---- compare E: parametric vs time ---------------------------------
    fig, ax = plt.subplots(1, 1, figsize=(10.0, 4.8))
    for d in datasets:
        if d.n_td:
            w = max(3, min(401, d.n_td // 50))
            col, ls = style_for(d, idx_in_day[id(d)])
            compare_t, compare_param = _decimate_for_plot(d.td_t, _rolling_mean(d.td_param, w))
            ax.plot(compare_t / 3600.0, compare_param, lw=1.3,
                    color=col, linestyle=ls, label=dataset_label(d))
    ax.set_ylabel(_axis_label(r"Parametric\ input"))
    ax.set_xlabel(_axis_label("Elapsed time", "h"))
    ax.legend(fontsize=7)
    fig.tight_layout()
    p = os.path.join(outdir, f"{prefix}_E_parametric_vs_time.png"); fig.savefig(p, dpi=dpi); plt.close(fig)
    saved.append(p)

    # The day bundle also exposes channel activity, cumulative trends,
    # time-driven levels, distributions, correlations, waveforms, and channel
    # summaries. Keep those views available for cross-file comparisons too.
    channels = np.array([1, 2, 3, 4], dtype=int)
    selected = {}
    for d in datasets:
        m = compare_masks[id(d)]
        selected[id(d)] = (d.hit_t[m], d.hit_ch[m], d.hit_amp[m],
                           d.hit_energy_aj[m], d.hit_dur[m], d.hit_afreq[m])

    def _save_compare_figure(fig, suffix, rect=None):
        path = os.path.join(outdir, f"{prefix}_{suffix}.png")
        fig.tight_layout(rect=rect)
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        saved.append(path)

    # Explicit counterparts of the day-level rate timeline and amplitude scatter.
    fig, ax = plt.subplots(1, 1, figsize=(10.0, 4.8))
    for d in datasets:
        t, ch, _, _, _, _ = selected[id(d)]
        if t.size < 3:
            continue
        tmax = max(t.max(), d.td_t.max() if d.n_td else t.max())
        edges = np.arange(0.0, tmax + ACTIVITY_BIN_SECONDS, ACTIVITY_BIN_SECONDS)
        col, ls = style_for(d, idx_in_day[id(d)])
        for c in channels:
            counts, _ = np.histogram(t[ch == c], bins=edges)
            ax.plot(0.5 * (edges[:-1] + edges[1:]) / 3600.0, counts / (edges[1] - edges[0]),
                    color=CH_COLORS[int(c)], linestyle=ls, alpha=0.8,
                    label=f"{dataset_label(d)} CH{int(c)}")
    ax.set_xlabel(_axis_label("Elapsed time", "h")); ax.set_ylabel(_axis_label(r"Hit\ rate", "1/s"))
    ax.legend(fontsize=6, ncol=2)
    _save_compare_figure(fig, "F_channel_rate_timeline")

    fig, ax = plt.subplots(1, 1, figsize=(10.0, 4.8))
    for d in datasets:
        t, ch, amp, _, _, _ = selected[id(d)]
        if t.size < 2:
            continue
        col, ls = style_for(d, idx_in_day[id(d)])
        ax.scatter(t / 3600.0, amp, s=8, alpha=0.55, marker=styles_markers[idx_in_day[id(d)] % len(styles_markers)],
                   color=col, label=dataset_label(d))
    ax.set_xlabel(_axis_label("Elapsed time", "h")); ax.set_ylabel(_axis_label("Amplitude", "dB"))
    ax.legend(fontsize=7)
    _save_compare_figure(fig, "G_amplitude_scatter")

    # H: stacked channel activity, I: cumulative hits and energy.
    fig, ax = plt.subplots(1, 1, figsize=(10.0, 4.8))
    for d in datasets:
        t, ch, _, _, _, _ = selected[id(d)]
        if t.size < 3:
            continue
        tmax = max(t.max(), d.td_t.max() if d.n_td else t.max())
        edges = np.arange(0.0, tmax + ACTIVITY_BIN_SECONDS, ACTIVITY_BIN_SECONDS)
        counts = [np.histogram(t[ch == c], bins=edges)[0] / (edges[1] - edges[0]) for c in channels]
        col, ls = style_for(d, idx_in_day[id(d)])
        ax.plot(0.5 * (edges[:-1] + edges[1:]) / 3600.0, np.sum(counts, axis=0),
                color=col, linestyle=ls, lw=1.2, label=dataset_label(d))
    ax.set_xlabel(_axis_label("Elapsed time", "h")); ax.set_ylabel(_axis_label(r"Hit\ rate", "1/s"))
    ax.legend(fontsize=7)
    _save_compare_figure(fig, "H_stacked_channel_activity")

    fig, (axb, axc) = plt.subplots(1, 2, figsize=(12.0, 4.8), sharex=True)
    for d in datasets:
        t, _, _, energy, _, _ = selected[id(d)]
        if t.size < 3:
            continue
        order = np.argsort(t)
        col, ls = style_for(d, idx_in_day[id(d)])
        axb.plot(t[order] / 3600.0, np.arange(1, t.size + 1), color=col, linestyle=ls, label=dataset_label(d))
        axc.plot(t[order] / 3600.0, np.cumsum(energy[order]), color=col, linestyle=ls, label=dataset_label(d))
    axb.set_xlabel(_axis_label("Elapsed time", "h")); axb.set_ylabel(_axis_label(r"Cumulative\ hits", "N"))
    axc.set_xlabel(_axis_label("Elapsed time", "h")); axc.set_ylabel(_axis_label(r"Cumulative\ energy", "aJ"))
    axb.legend(fontsize=7); axc.legend(fontsize=7)
    _save_compare_figure(fig, "I_cumulative_hits_energy")

    # J: channel-by-time heatmaps, one compact panel per dataset.
    fig, axes = plt.subplots(len(datasets), 1, figsize=(10.0, max(3.0, 2.4 * len(datasets))), squeeze=False)
    for row, d in enumerate(datasets):
        ax = axes[row, 0]
        t, ch, _, _, _, _ = selected[id(d)]
        if t.size:
            tmax = max(t.max(), d.td_t.max() if d.n_td else t.max())
            edges = np.arange(0.0, tmax + ACTIVITY_BIN_SECONDS, ACTIVITY_BIN_SECONDS)
            hist = np.vstack([np.histogram(t[ch == c], bins=edges)[0] for c in channels])
            ax.imshow(hist, aspect="auto", origin="lower", extent=[0, tmax / 3600.0, 0.5, 4.5],
                      cmap="viridis", interpolation="nearest")
        ax.set_ylabel(dataset_label(d), fontsize=7)
        ax.set_yticks([1, 2, 3, 4])
    axes[-1, 0].set_xlabel(_axis_label("Elapsed time", "h"))
    _save_compare_figure(fig, "J_channel_activity_heatmap")

    # K: time-driven channel levels.
    fig, ax = plt.subplots(1, 1, figsize=(10.0, 4.8))
    for d in datasets:
        if not d.n_td or d.td_level.ndim != 2:
            continue
        w = max(3, min(401, d.n_td // 50))
        col, ls = style_for(d, idx_in_day[id(d)])
        mean_level = _rolling_mean(d.td_level.mean(axis=1), w)
        plot_t, plot_level = _decimate_for_plot(d.td_t, mean_level)
        ax.plot(plot_t / 3600.0, plot_level, color=col, linestyle=ls, lw=1.2, label=dataset_label(d))
    ax.set_xlabel(_axis_label("Elapsed time", "h")); ax.set_ylabel(_axis_label(r"Time\text{-}driven\ signal\ level"))
    ax.set_yscale("log"); ax.legend(fontsize=7)
    _save_compare_figure(fig, "K_channel_time_driven_level")

    # L: amplitude spread and M: exponent scan.
    fig, ax = plt.subplots(1, 1, figsize=(9.0, 4.8))
    box_data, box_labels, box_colors = [], [], []
    for d in datasets:
        amp = selected[id(d)][2]
        if amp.size:
            col, _ = style_for(d, idx_in_day[id(d)])
            box_data.append(amp); box_labels.append(dataset_label(d)); box_colors.append(col)
    if box_data:
        bp = ax.boxplot(box_data, patch_artist=True)
        ax.set_xticks(range(1, len(box_labels) + 1), box_labels)
        for patch, col in zip(bp["boxes"], box_colors):
            patch.set_facecolor(col); patch.set_alpha(0.65)
    ax.set_ylabel(_axis_label("Amplitude", "dB")); ax.tick_params(axis="x", labelrotation=45)
    _save_compare_figure(fig, "L_amplitude_boxplot_by_file")

    fig, ax = plt.subplots(1, 1, figsize=(9.0, 4.8))
    for d in datasets:
        cuts, eps, _ = ml_exponent_scan(selected[id(d)][3])
        if eps.size:
            col, ls = style_for(d, idx_in_day[id(d)])
            ax.semilogx(cuts, eps, color=col, linestyle=ls, lw=1.1, label=dataset_label(d))
    ax.axhline(EPS_REFERENCE, color=PLOT_BLACK, linestyle="--", lw=1.0, label="theory")
    ax.set_xlabel(_axis_label(r"Cutoff\ E_{cut}", "aJ")); ax.set_ylabel(_axis_label(r"ML\ exponent\ \epsilon"))
    ax.legend(fontsize=7)
    _save_compare_figure(fig, "M_ml_exponent")

    # N, O, P, Q: parameter relationships, overlaid by dataset and channel.
    relation_specs = [
        ("N_duration_vs_energy", "Duration", "us", "Energy", "aJ", 4, 3, True, True),
        ("O_energy_vs_amplitude", "Amplitude", "dB", r"log_{10}(Energy)", "aJ", 2, 3, False, False),
        ("P_amplitude_vs_avg_frequency", r"Average\ frequency", "kHz", "Amplitude", "dB", 5, 2, False, False),
        ("Q_duration_vs_amplitude", "Duration", "us", "Amplitude", "dB", 4, 2, True, False),
    ]
    for suffix, xlabel, xunit, ylabel, yunit, xidx, yidx, logx, logy in relation_specs:
        fig, ax = plt.subplots(1, 1, figsize=(9.0, 4.8))
        for d in datasets:
            values = selected[id(d)]
            x = values[xidx]; y = np.log10(values[yidx]) if suffix.startswith("O_") else values[yidx]
            if x.size < 2:
                continue
            col, ls = style_for(d, idx_in_day[id(d)])
            ax.scatter(x, y, s=6, alpha=0.45, marker=styles_markers[idx_in_day[id(d)] % len(styles_markers)],
                       color=col, label=dataset_label(d))
        if logx: ax.set_xscale("log")
        if logy: ax.set_yscale("log")
        ax.set_xlabel(_axis_label(xlabel, xunit)); ax.set_ylabel(_axis_label(ylabel, yunit))
        ax.legend(fontsize=7)
        _save_compare_figure(fig, suffix)

    # R: amplitude distributions; S: hits versus absolute energy.
    fig, ax = plt.subplots(1, 1, figsize=(9.0, 4.8))
    for d in datasets:
        amp = selected[id(d)][2]
        if not amp.size:
            continue
        bins = np.arange(amp.min(), amp.max() + 2) - 0.5
        counts, edges = np.histogram(amp, bins=bins)
        keep = counts > 0
        col, ls = style_for(d, idx_in_day[id(d)])
        ax.plot(0.5 * (edges[:-1] + edges[1:])[keep], counts[keep], color=col, linestyle=ls, label=dataset_label(d))
    ax.set_yscale("log"); ax.set_xlabel(_axis_label("Amplitude", "dB")); ax.set_ylabel(_axis_label("Count"))
    ax.legend(fontsize=7)
    _save_compare_figure(fig, "R_amplitude_distribution")

    fig, ax = plt.subplots(1, 1, figsize=(9.0, 4.8))
    for d in datasets:
        energy = selected[id(d)][3]
        if energy.size < 2:
            continue
        edges = np.logspace(np.log10(energy.min()), np.log10(energy.max()), 40)
        counts, edges = np.histogram(energy, bins=edges)
        keep = counts > 0
        col, ls = style_for(d, idx_in_day[id(d)])
        ax.loglog(np.sqrt(edges[:-1] * edges[1:])[keep], counts[keep], color=col, linestyle=ls, label=dataset_label(d))
    ax.set_xlabel(_axis_label(r"Absolute\ energy", "aJ")); ax.set_ylabel(_axis_label("Hits", "N"))
    ax.legend(fontsize=7)
    _save_compare_figure(fig, "S_hits_vs_absolute_energy")

    # T: strongest waveform and spectrum per dataset; U: per-channel amplitude.
    fig, (axw, axf) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    for d in datasets:
        if not d.waves:
            continue
        wave = max(d.waves, key=lambda item: item["peak"])
        samples = np.asarray(wave["samples"], dtype=float)
        col, ls = style_for(d, idx_in_day[id(d)])
        tv = np.arange(samples.size) / FS_WAVEFORM * 1e3
        axw.plot(tv, samples * d.meta.get("k_uv_per_count", 305.0) * 1e-3, color=col, linestyle=ls, label=dataset_label(d))
        if samples.size > 8:
            spectrum = np.abs(np.fft.rfft(samples * np.hanning(samples.size)))
            freq = np.fft.rfftfreq(samples.size, 1.0 / FS_WAVEFORM) / 1e3
            axf.semilogy(freq, spectrum + 1e-9, color=col, linestyle=ls, label=dataset_label(d))
    axw.set_xlabel(_axis_label("Waveform time", "ms")); axw.set_ylabel(_axis_label("Voltage", "mV"))
    axf.set_xlabel(_axis_label("Frequency", "kHz")); axf.set_ylabel(_axis_label(r"|FFT|")); axf.set_xlim(0, 1000)
    if axw.get_legend_handles_labels()[0]:
        axw.legend(fontsize=7)
    if axf.get_legend_handles_labels()[0]:
        axf.legend(fontsize=7)
    _save_compare_figure(fig, "T_waveforms")

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.5), sharex=False, sharey=True)
    for c, ax in zip(channels, axes.ravel()):
        for d in datasets:
            t, ch, amp, _, _, _ = selected[id(d)]
            mask = ch == c
            if not np.any(mask):
                continue
            col, ls = style_for(d, idx_in_day[id(d)])
            ax.scatter(t[mask] / 3600.0, amp[mask], s=6, alpha=0.4, marker=CH_MARKERS.get(int(c), "o"),
                       color=col, label=dataset_label(d))
        ax.text(0.02, 0.97, f"CH{int(c)}", transform=ax.transAxes, va="top", ha="left",
                fontsize=8, bbox=dict(boxstyle="round", facecolor="white", alpha=0.78, edgecolor="0.7"))
        ax.set_xlabel(_axis_label("Elapsed time", "h")); ax.set_ylabel(_axis_label("Amplitude", "dB"))
    # A single shared legend below the grid keeps every subplot free of overlap.
    handles, labels = [], []
    for ax in axes.ravel():
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)),
                   fontsize=7, bbox_to_anchor=(0.5, 0.0))
    _save_compare_figure(fig, "U_amplitude_vs_time_by_channel", rect=[0.0, 0.08, 1.0, 1.0])

    # Static equivalents of the day GIF summaries.
    metrics = [("V_hits_per_channel", 1, "Hits"), ("W_hit_rate_per_channel", None, "Hits/s"),
               ("X_energy_per_channel", 3, "Energy [aJ]")]
    metric_axis_labels = {
        "Hits": _axis_label("Hits", "N"),
        "Hits/s": _axis_label(r"Hit\ rate", "1/s"),
        "Energy [aJ]": _axis_label("Energy", "aJ"),
    }
    for suffix, value_index, ylabel in metrics:
        fig, ax = plt.subplots(1, 1, figsize=(9.0, 4.8))
        width = 0.8 / max(1, len(datasets))
        for j, d in enumerate(datasets):
            t, ch, _, energy, _, _ = selected[id(d)]
            col, _ = style_for(d, idx_in_day[id(d)])
            if value_index == 3:
                vals = np.array([np.sum(energy[ch == c]) for c in channels], dtype=float)
            elif value_index is None:
                vals = np.array([np.sum(ch == c) for c in channels], dtype=float)
                duration = max(t.max(), d.td_t.max() if d.n_td else t.max()) if t.size else 1.0
                vals /= max(duration, 1e-12)
            else:
                vals = np.array([np.sum(ch == c) for c in channels], dtype=float)
            x = channels + (j - (len(datasets) - 1) / 2.0) * width
            ax.bar(x, vals, width=width, color=col, alpha=0.75, label=dataset_label(d))
        ax.set_xlabel(_axis_label("Channel")); ax.set_ylabel(metric_axis_labels[ylabel]); ax.legend(fontsize=7)
        _save_compare_figure(fig, suffix)

    # ---- compare Y/Z/AA: split summary metrics per file -----------------------
    labels = [dataset_label(d) for d in datasets]
    colors = [style_for(d, idx_in_day[id(d)])[0] for d in datasets]
    nhit = [int(compare_masks[id(d)].sum()) for d in datasets]
    etot = [float(d.hit_energy_aj[compare_masks[id(d)]].sum()) for d in datasets]
    epsv = []
    for d in datasets:
        e = d.hit_energy_aj[compare_masks[id(d)]]
        _, eps, _ = ml_exponent_scan(e)
        epsv.append(np.nanmedian(eps) if eps.size and np.isfinite(eps).any() else np.nan)

    def _save_compare_metric(vals, title, out_name, logy=False, add_theory=False):
        fig, ax = plt.subplots(1, 1, figsize=(9.0, 4.8))
        x = np.arange(len(labels))
        ax.bar(x, vals, color=colors, alpha=0.75)
        ax.plot(x, vals, "ko", ms=4, label="data points")
        finite_vals = np.asarray(vals, dtype=float)
        finite_vals = finite_vals[np.isfinite(finite_vals)]
        if finite_vals.size:
            mean_val = float(np.mean(finite_vals))
            ax.axhline(mean_val, color=PLOT_BLACK, ls="--", lw=1.2, label=f"mean={mean_val:.3g}")
        if add_theory:
            ax.axhline(EPS_REFERENCE, color=PLOT_ORANGE, ls="--", lw=1.2, label=f"theory={EPS_REFERENCE}")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        if logy:
            ax.set_yscale("log")
        ax.legend(fontsize=8)
        fig.tight_layout()
        pth = os.path.join(outdir, out_name)
        fig.savefig(pth, dpi=dpi)
        plt.close(fig)
        saved.append(pth)

    _save_compare_metric(nhit, "# hits (filtered)", f"{prefix}_Y_hits.png", logy=False, add_theory=False)
    _save_compare_metric(etot, "total energy [aJ]", f"{prefix}_Z_total_energy.png", logy=True, add_theory=False)
    _save_compare_metric(epsv, "ML exponent eps", f"{prefix}_AA_ml_exponent.png", logy=False, add_theory=True)
    return saved


def _plot_summed_days_activity(datasets: list[DTAData], outdir: str, dpi=130):
    """Plot mean activity per contributing day across all days."""
    if len(datasets) < 2:
        return []

    selected = []
    max_duration = 0.0
    for data in datasets:
        mask, _ = select_hit_mask(data, min_hits=5)
        times = np.asarray(data.hit_t[mask], dtype=float)
        if times.size < 3:
            continue
        duration = max(times.max(), data.td_t.max() if data.n_td else times.max())
        selected.append(times)
        max_duration = max(max_duration, float(duration))
    if not selected:
        return []

    edges = np.arange(0.0, max_duration + ACTIVITY_BIN_SECONDS, ACTIVITY_BIN_SECONDS)
    mean_counts = np.zeros(len(edges) - 1, dtype=float)
    for times in selected:
        mean_counts += np.histogram(times, bins=edges)[0]
    mean_counts /= len(selected)

    fig, ax = plt.subplots(1, 1, figsize=(10.0, 4.8))
    centers_min = 0.5 * (edges[:-1] + edges[1:]) / 3600.0
    ax.plot(centers_min, mean_counts, drawstyle="steps-mid", color=PLOT_BLACK, lw=1.4,
            label=f"average per day ({len(selected)} days)")
    ax.set_ylabel(_axis_label(r"Average\ hits", "N/20 min"))
    ax.set_xlabel(_axis_label("Elapsed time", "h"))
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(outdir, "compare_A_activity_vs_time_average.png")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return [path]


def _build_average_day(datasets: list[DTAData]) -> DTAData:
    """Build an equal-weight synthetic day for overlaying in comparisons."""
    if not datasets:
        raise ValueError("at least one day is required to build an average day")

    source = datasets[0]
    average = DTAData(tag=copy(source.tag), meta=dict(source.meta))
    average.tag.path = os.path.join(os.path.dirname(source.tag.path), "AVERAGE_DAY.DTA")
    average.meta["is_average_day"] = True
    average.meta["plot_label"] = "average day"

    masks = [select_hit_mask(data, min_hits=5)[0] for data in datasets]
    hit_counts = [int(mask.sum()) for mask in masks if int(mask.sum())]
    if hit_counts:
        target = min(min(hit_counts), 20_000)
        hit_parts = {name: [] for name in (
            "hit_t", "hit_ch", "hit_amp", "hit_dur", "hit_counts", "hit_rise",
            "hit_afreq", "hit_peak_cnt", "hit_sumsq", "hit_param", "hit_e_field",
            "hit_energy_aj", "hit_peak_uv",
        )}
        for data, mask in zip(datasets, masks):
            indices = np.flatnonzero(mask)
            if not indices.size:
                continue
            indices = indices[np.linspace(0, indices.size - 1, target, dtype=int)]
            for name in hit_parts:
                hit_parts[name].append(np.asarray(getattr(data, name))[indices])
        for name, parts in hit_parts.items():
            setattr(average, name, np.concatenate(parts) if parts else np.empty(0))

    # Average time-driven traces on a common normalized timeline.
    td_sources = [data for data in datasets if data.n_td]
    if td_sources:
        duration = max(float(data.td_t.max()) for data in td_sources)
        points = min(10_000, max(2, max(data.n_td for data in td_sources)))
        grid = np.linspace(0.0, duration, points)
        params = []
        levels = []
        aux = []
        for data in td_sources:
            params.append(np.interp(grid, data.td_t, data.td_param))
            levels.append(np.column_stack([
                np.interp(grid, data.td_t, data.td_level[:, col])
                for col in range(min(4, data.td_level.shape[1]))
            ]))
            aux.append(np.column_stack([
                np.interp(grid, data.td_t, data.td_aux[:, col])
                for col in range(min(4, data.td_aux.shape[1]))
            ]))
        average.td_t = grid
        average.td_param = np.mean(params, axis=0)
        average.td_level = np.mean(levels, axis=0)
        average.td_aux = np.mean(aux, axis=0)
    return average


def plot_comparison(
    datasets: list[DTAData],
    outdir: str,
    dpi=130,
    section: tuple[float, float] | None = None,
):
    # Produce one bundle per day, plus one overall bundle when multiple days exist.
    if len(datasets) < 2:
        return []
    os.makedirs(outdir, exist_ok=True)
    saved = []

    section_suffix = ""
    if section is not None:
        datasets = [_slice_data_to_section(data, section) for data in datasets]
        section_suffix = f"_{_section_token(section)}"

    by_day = {}
    for d in datasets:
        by_day.setdefault(d.tag.date_key, []).append(d)

    # One compare bundle per day keeps same-day files together in one plot set.
    for day_key, group in sorted(by_day.items()):
        saved.extend(_plot_compare_bundle(group, outdir, dpi=dpi,
                                          prefix=f"compare_{day_key}{section_suffix}"))

    # Preserve the multi-day compare structure as an overall summary.
    if len(by_day) > 1:
        day_datasets = [combine_day_group(group) for _, group in sorted(by_day.items())]
        average_day = _build_average_day(day_datasets)
        saved.extend(_plot_compare_bundle(
            day_datasets + [average_day], outdir, dpi=dpi,
            prefix=f"compare{section_suffix}",
            show_test_number=False,
        ))
        summed = _plot_summed_days_activity(day_datasets, outdir, dpi=dpi)
        if section_suffix:
            for path in summed:
                section_path = os.path.join(
                    outdir,
                    f"{os.path.splitext(os.path.basename(path))[0]}{section_suffix}.png",
                )
                os.replace(path, section_path)
                saved.append(section_path)
        else:
            saved.extend(summed)
    return saved


def write_waveform_evolution_gif(data: DTAData, outdir: str, max_frames=900, fps=18) -> str | None:
    """Create a GIF of waveform evolution over experiment time.

    Uses all decoded waveforms, compressed to WAVE_EVO_POINTS per hit. If there are
    more waveforms than max_frames, frames are sampled uniformly across the full run
    so the animation still covers the complete time evolution.
    """
    if data.wave_evo_sig.size == 0:
        return None
    os.makedirs(outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(data.tag.path))[0]
    out = os.path.join(outdir, f"{base}_5_waveforms_evolution.gif")

    # Uniformly sample the complete timeline when the file contains more frames
    # than the requested limit; this bounds file size without biasing early data.
    t = data.wave_evo_t
    ch = data.wave_evo_ch.astype(int)
    y = data.wave_evo_sig.astype(np.float64) * data.meta.get("k_uv_per_count", 305.176) * 1e-3  # mV
    n = t.size
    fcount = min(max_frames, n)
    fidx = np.unique(np.linspace(0, n - 1, fcount).astype(int))

    x_ms = np.linspace(0.0, (WAVE_EVO_POINTS - 1) / FS_WAVEFORM * 1e3, WAVE_EVO_POINTS)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.5))
    line, = ax1.plot(x_ms, y[fidx[0]], lw=1.2, color=CH_COLORS.get(int(ch[fidx[0]]), PLOT_BLACK))
    ax1.set_xlabel(_axis_label(r"Waveform\ time", "ms"))
    ax1.set_ylabel(_axis_label("Voltage", "mV at card"))
    ax1.grid(alpha=0.25)

    cumulative = np.arange(1, n + 1)
    ax2.plot(t / 3600.0, cumulative, color=PLOT_GRAY, lw=1.0)
    marker, = ax2.plot([t[fidx[0]] / 3600.0], [fidx[0] + 1], "o", color=PLOT_VERMILION, ms=5)
    cursor = ax2.axvline(t[fidx[0]] / 3600.0, color=PLOT_VERMILION, lw=1.0, alpha=0.8)
    ax2.set_xlabel(_axis_label("Elapsed time", "h"))
    ax2.set_ylabel(_axis_label(r"Cumulative\ waveforms"))
    ax2.grid(alpha=0.25)

    def update(k):
        i = int(fidx[k])
        c = int(ch[i])
        line.set_ydata(y[i])
        line.set_color(CH_COLORS.get(c, "k"))
        marker.set_data([t[i] / 3600.0], [i + 1])
        cursor.set_xdata([t[i] / 3600.0, t[i] / 3600.0])
        return line, marker, cursor

    ani = animation.FuncAnimation(fig, update, frames=fidx.size, interval=1000.0 / max(1, fps), blit=False)
    ani.save(out, writer="pillow", fps=fps)
    plt.close(fig)
    return out


def write_channel_activity_gif(data: DTAData, outdir: str, max_frames=900, fps=18) -> str | None:
    """GIF of AE activity evolution for each channel in separate panels."""
    m = apply_lab_filters(data)
    if m.sum() < 5:
        return None
    os.makedirs(outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(data.tag.path))[0]
    out = os.path.join(outdir, f"{base}_8_channel_activity.gif")

    # Sort selected hits once, then move one cursor through four cumulative
    # channel curves for each animation frame.
    t = data.hit_t[m]
    ch = data.hit_ch[m].astype(int)
    order = np.argsort(t)
    t = t[order]
    ch = ch[order]
    n = t.size
    fcount = min(max_frames, n)
    # Uniform sampling keeps GIF size bounded while preserving full experiment coverage.
    fidx = np.unique(np.linspace(0, n - 1, fcount).astype(int))

    fig, ax = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=False)
    ax = ax.ravel()
    curves = []
    markers = []
    cursors = []
    for i, c in enumerate([1, 2, 3, 4]):
        mask = ch == c
        tc = t[mask]
        yc = np.arange(1, tc.size + 1)
        if tc.size:
            ax[i].plot(tc / 3600.0, yc, color=CH_COLORS.get(c, PLOT_BLACK), lw=1.1)
        cur, = ax[i].plot([0], [0], "o", color=PLOT_VERMILION, ms=5)
        vline = ax[i].axvline(0, color=PLOT_VERMILION, lw=0.8, alpha=0.8)
        ax[i].set_ylabel(_axis_label(r"Cumulative\ hits"))
        ax[i].grid(alpha=0.2)
        curves.append((tc, yc))
        markers.append(cur)
        cursors.append(vline)
    for a in ax[2:]:
        a.set_xlabel(_axis_label("Elapsed time", "h"))

    tmin, tmax = float(t.min() / 3600.0), float(t.max() / 3600.0)
    for a in ax:
        a.set_xlim(tmin, tmax)

    def update(k):
        i = int(fidx[k])
        tk = float(t[i])
        for j, c in enumerate([1, 2, 3, 4]):
            tc, yc = curves[j]
            if tc.size:
                idx = np.searchsorted(tc, tk, side="right")
                yk = float(idx)
            else:
                yk = 0.0
            markers[j].set_data([tk / 3600.0], [yk])
            cursors[j].set_xdata([tk / 3600.0, tk / 3600.0])
        return tuple(markers + cursors)

    ani = animation.FuncAnimation(fig, update, frames=fidx.size, interval=1000.0 / max(1, fps), blit=False)
    ani.save(out, writer="pillow", fps=fps)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------
# Fixed-parameter markdown export
# ----------------------------------------------------------------------------
def write_hit_catalogue_csv(data: DTAData, outdir: str, all_hits: bool = False,
                            progress: bool = False) -> str:
    """Export the per-hit catalogue as CSV using strict AEwin-compatible formatting.

    Strict behavior:
    - if source .TXT exists and row count matches DTA hits, preserve original AEwin
      textual digits by copying TXT rows;
    - if source .TXT exists but row count mismatches, fail fast;
    - otherwise, export from binary using deterministic ROUND_HALF_UP formatting.

    By default, only section-6.1-filtered hits are written. With ``all_hits``
    enabled, every decoded hit record is written, including records rejected by
    the analysis filters.
    """
    os.makedirs(outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(data.tag.path))[0]
    suffix = "_all_hits.csv" if all_hits else "_hits.csv"
    path = os.path.join(outdir, base + suffix)
    if data.n_hits == 0:
        open(path, "w").close()
        return path
    keep = np.ones(data.n_hits, dtype=bool) if all_hits else apply_lab_filters(data)
    if not np.any(keep):
        open(path, "w").close()
        return path

    # Prefer AEwin's matching TXT export when complete, because it preserves its
    # original textual precision; otherwise reconstruct rows from raw hit bytes.
    txt_path = os.path.splitext(data.tag.path)[0] + ".TXT"
    txt_rows = []
    txt_header = [
        "ID", "DDD", "HH:MM:SS.mmmuuun", "PARA1", "CH", "RISE", "COUN",
        "DURATION", "AMP", "A-FRQ", "RMS", "ASL", "PCNTS", "THR", "R-FRQ",
        "I-FRQ", "SIG STRNGTH", "ABS-ENERGY", "C-FRQ", "P-FRQ",
    ]
    txt_row_re = re.compile(
        r"^\s*(\d+)\s+(\d+)\s+(\d\d:\d\d:\d\d\.\d{7})\s+"
        r"(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+"
        r"(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\d+)\s+(\d+)\s*$"
    )
    if os.path.exists(txt_path):
        if progress:
            print(f"  Checking matching TXT rows: {txt_path}", flush=True)
        with open(txt_path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                m = txt_row_re.match(line)
                if m:
                    txt_rows.append(list(m.groups()))
        if len(txt_rows) == data.n_hits:
            with open(path, "w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(txt_header)
                label = f"Exporting {os.path.basename(path)} (rows checked)"
                step = max(1, (data.n_hits + 9) // 10)
                if progress:
                    _show_progress(label, 0, data.n_hits)
                for idx, (row, use_row) in enumerate(zip(txt_rows, keep), start=1):
                    if use_row:
                        writer.writerow(row)
                    if progress and (idx % step == 0 or idx == data.n_hits):
                        _show_progress(label, idx, data.n_hits)
            return path
        if txt_rows:
            raise RuntimeError(
                f"strict export failed for {os.path.basename(data.tag.path)}: "
                f"TXT row count mismatch (txt={len(txt_rows)} vs dta={data.n_hits})"
            )

    # The fallback below reproduces the catalogue fields from documented byte
    # offsets and applies deterministic decimal/scientific formatting.
    raw = data.hit_raw_body[keep] if data.hit_raw_body.size else np.empty((int(np.sum(keep)), HIT_BODY_BYTES), dtype=np.uint8)

    def u16(row, off):
        return int(row[off]) | (int(row[off + 1]) << 8)

    def u32(row, off):
        return (int(row[off]) | (int(row[off + 1]) << 8) |
                (int(row[off + 2]) << 16) | (int(row[off + 3]) << 24))

    def f32(row, off):
        return float(np.frombuffer(bytes(np.asarray(row[off:off + 4], dtype=np.uint8)), dtype="<f4")[0])

    def _q(value: float, ndigits: int) -> str:
        q = Decimal(1).scaleb(-ndigits)
        d = Decimal(str(value)).quantize(q, rounding=ROUND_HALF_UP)
        return f"{d:.{ndigits}f}"

    def eng3(value):
        if not np.isfinite(value) or value == 0:
            return "0.000E+00"
        exponent = int(math.floor(math.log10(abs(value)) / 3.0) * 3)
        mantissa = value / (10 ** exponent)
        mtxt = _q(mantissa, 3)
        return f"{mtxt}E{exponent:+03d}"

    def format_time_ticks(ticks):
        total_ns = int(ticks) * 250
        day_ns = 86_400_000_000_000
        hour_ns = 3_600_000_000_000
        minute_ns = 60_000_000_000
        second_ns = 1_000_000_000

        ddd, rem_ns = divmod(total_ns, day_ns)
        hh, rem_ns = divmod(rem_ns, hour_ns)
        mm, rem_ns = divmod(rem_ns, minute_ns)
        ss, rem_ns = divmod(rem_ns, second_ns)
        frac7 = (rem_ns + 50) // 100
        if frac7 >= 10_000_000:
            frac7 = 0
            ss += 1
        if ss >= 60:
            ss = 0
            mm += 1
        if mm >= 60:
            mm = 0
            hh += 1
        if hh >= 24:
            hh = 0
            ddd += 1
        return int(ddd), f"{hh:02d}:{mm:02d}:{ss:02d}.{frac7:07d}"

    header = txt_header

    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        label = f"Exporting {os.path.basename(path)} (rows written)"
        total = len(raw)
        step = max(1, (total + 9) // 10)
        if progress:
            _show_progress(label, 0, total)
        for idx, row in enumerate(raw, start=1):
            ticks = int.from_bytes(bytes(np.asarray(row[:6], dtype=np.uint8)), byteorder="little", signed=False)
            ddd, time_txt = format_time_ticks(ticks)
            shift = 2 if row.size >= 45 else 0
            para_off = 41 + shift
            para1 = _calibrate_parametric(u16(row, para_off)) if row.size > para_off + 1 else 0.0
            row_id = int(row[40 + shift]) if row.size > 40 + shift else idx
            writer.writerow([
                row_id,
                ddd,
                time_txt,
                _q(para1, 4),
                int(row[6]),
                u16(row, 7),
                u16(row, 9),
                u16(row, 13 + shift),
                int(row[17 + shift]),
                u16(row, 20 + shift),
                _q(u16(row, 22 + shift) / 5000.0, 4),
                int(row[18 + shift]),
                u16(row, 11),
                int(row[19 + shift]),
                u16(row, 24 + shift),
                u16(row, 26 + shift),
                eng3(u16(row, 28 + shift) * 3.05),
                eng3(f32(row, 32 + shift) / DTA_ABS_ENERGY_SCALE),
                u16(row, 36 + shift),
                u16(row, 38 + shift),
            ])
            if progress and (idx % step == 0 or idx == total):
                _show_progress(label, idx, total)
    return path


DECODED_COLUMNS = [
    "File", "Date", "Test", "AEwin ver.", "Acquired", "Size (MB)", "Channels",
    "Hits", "Time-driven", "Duration (s)", "Tick (µs)", "Waveform SPS",
    "counts→µV", "Threshold (dB)"
]


def build_decoded_row(d: DTAData) -> dict:
    # Render one stable, human-readable row from the decoded dataset.
    su = d.meta.get("setup", {})
    chs = [int(c) for c in np.unique(d.hit_ch)] if d.n_hits else []
    dur_total = 0.0
    if d.n_hits:
        dur_total = max(d.hit_t.max(), d.td_t.max() if d.n_td else 0)
    thr = str(int(d.hit_amp.min())) if d.n_hits else "?"
    return {
        "File": os.path.basename(d.tag.path),
        "Date": d.tag.date_str,
        "Test": str(d.tag.test),
        "AEwin ver.": str(su.get("aewin_version", "?")),
        "Acquired": str(su.get("datetime", "?")),
        "Size (MB)": f"{d.meta.get('size_bytes', 0)/1e6:.1f}",
        "Channels": f"{len(chs)} ({','.join(map(str, chs))})",
        "Hits": f"{d.n_hits:,}",
        "Time-driven": f"{d.n_td:,}",
        "Duration (s)": f"{dur_total:.0f}",
        "Tick (µs)": f"{d.meta.get('tick_seconds', TICK_SECONDS)*1e6:.3g}",
        "Waveform SPS": f"{d.meta.get('fs_waveform', FS_WAVEFORM)/1e3:.0f} kSPS",
        "counts→µV": f"{d.meta.get('k_uv_per_count', float('nan')):.2f}",
        "Threshold (dB)": thr,
    }


def parse_stable_decoded_rows(stable_md_path: str) -> dict:
    """Parse the decoded-parameters table from fixed_parameters.md."""
    if not os.path.exists(stable_md_path):
        return {}
    # Read only the decoded-parameters table; other Markdown prose is ignored.
    lines = open(stable_md_path, "r", encoding="utf-8").read().splitlines()
    start = None
    for i, ln in enumerate(lines):
        if ln.strip().startswith("## Decoded parameters per data file"):
            start = i
            break
    if start is None:
        return {}
    # Find table header
    hidx = None
    for i in range(start + 1, len(lines)):
        if lines[i].startswith("| File |"):
            hidx = i
            break
        if lines[i].startswith("## ") and i > start + 1:
            return {}
    if hidx is None or hidx + 2 >= len(lines):
        return {}
    cols = [c.strip() for c in lines[hidx].split("|")[1:-1]]
    out = {}
    for i in range(hidx + 2, len(lines)):
        ln = lines[i].strip()
        if not ln.startswith("|"):
            if ln.startswith("### ") or ln.startswith("## "):
                break
            continue
        vals = [c.strip() for c in ln.split("|")[1:-1]]
        if len(vals) != len(cols):
            continue
        row = dict(zip(cols, vals))
        if row.get("File"):
            out[row["File"]] = row
    return out


def check_decoded_rows_against_file(datasets: list[DTAData], md_path: str) -> dict:
    """Compare decoded-table values in an existing markdown file against current datasets."""
    rows = parse_stable_decoded_rows(md_path)
    report = {
        "path": md_path,
        "exists": os.path.exists(md_path),
        "checked": 0,
        "mismatches": [],
        "missing_in_file": [],
        "ok": False,
    }
    if not rows:
        report["ok"] = False
        return report
    for d in datasets:
        cur = build_decoded_row(d)
        fn = cur["File"]
        if fn not in rows:
            report["missing_in_file"].append(fn)
            continue
        report["checked"] += 1
        old = rows[fn]
        for c in DECODED_COLUMNS[1:]:
            cv = cur.get(c, "")
            ov = old.get(c, "")
            if cv != ov:
                report["mismatches"].append({"file": fn, "field": c, "existing": ov, "current": cv})
    report["ok"] = (report["checked"] > 0 and not report["mismatches"] and not report["missing_in_file"])
    return report


def check_against_stable(datasets: list[DTAData], stable_md_path: str) -> dict:
    """Compare current decoded rows against stable fixed_parameters.md table."""
    stable = parse_stable_decoded_rows(stable_md_path)
    report = {"stable_path": stable_md_path, "exists": os.path.exists(stable_md_path),
              "checked": 0, "mismatches": [], "missing_in_stable": [], "ok": False}
    if not stable:
        report["ok"] = False
        return report
    for d in datasets:
        cur = build_decoded_row(d)
        fn = cur["File"]
        if fn not in stable:
            report["missing_in_stable"].append(fn)
            continue
        report["checked"] += 1
        st = stable[fn]
        # Compare exactly what is rendered in the decoded-parameters table.
        for c in DECODED_COLUMNS[1:]:
            cv = cur.get(c, "")
            sv = st.get(c, "")
            if cv != sv:
                report["mismatches"].append({"file": fn, "field": c, "stable": sv, "current": cv})
    report["ok"] = (report["checked"] > 0 and not report["mismatches"] and not report["missing_in_stable"])
    return report


def _snapshot_name(datasets: list[DTAData]) -> str:
    """Snapshot format requested by user: Fixed_parameters_<date>_from_<n>_to_<m>.md"""
    dates = sorted({d.tag.date_str for d in datasets})
    tests = sorted([d.tag.test for d in datasets])
    date_part = dates[0] if len(dates) == 1 else f"{dates[0]}_to_{dates[-1]}"
    if tests:
        return f"Fixed_parameters_{date_part}_from_{tests[0]}_to_{tests[-1]}.md"
    return f"Fixed_parameters_{date_part}.md"


def write_parameters_md(
    datasets: list[DTAData],
    outdir: str,
    lay_info: dict | None = None,
    consistency: dict | None = None,
    stable_report: dict | None = None,
) -> tuple[str, str, dict]:
    # fixed_parameters.md is initialized once; per-run snapshots are
    # compared and rewritten only when decoded values differ.
    path = os.path.join(outdir, "fixed_parameters.md")
    L = []
    a = L.append
    a("# Fixed acquisition parameters — AE / PCI-2 / AEwin \n")
    a("Values below are the parameters held **fixed** during acquisition. They are "
      "either prescribed by the hardware setup or decoded directly from the `.DTA` binary setup block / data records.\n")

    a("## Prescribed hardware & timing parameters\n")
    a("| Parameter | Value | Notes |")
    a("|---|---|---|")
    a("| Sensors | AE piezoelectric, 200 kHz–3 MHz band | 4 transducers in this experiment (lab default 2) |")
    a("| Pre-amplifier gain | 60 dB (×1000) | single-ended input (P) |")
    a("| Analog band-pass filter | 200 kHz – 3 MHz | AE channel setup (P) |")
    a("| Acquisition card | PCI-2, 40 MHz max digitisation | works as fast oscilloscope (P) |")
    a("| Threshold | FIXED, 23–30 dB | filters electrical noise (P) |")
    a("| PDT (Peak Definition Time) | 100 µs | AE timing parameters (P) |")
    a("| HDT (Hit Definition Time) | 100 µs | AE timing parameters (P) |")
    a(f"| HLT (Hit Lockout Time) | {HLT_US} µs | user-provided override |")
    a("| MAXDUR (max duration) | 2000 ms | AE timing parameters (P) |")
    a("| Time-driven rate | 10 ms (lowest) | RMS/ASL sampling (P) |")
    a("| Amplitude law | A(dB)=20·log₁₀(V_max/1µV) − 60 dB | 1 V→60 dB, 10 V→80 dB sat. (P) |")
    a("| Absolute energy | E=(1/R)∫V(t)²dt, R=10 kΩ | range 0.000931 aJ … 1310.25 nJ (P) |")
    a("| Recorded hit features | time, PAR1(force/temp), PAR2, channel, duration, amplitude, absolute energy | hit catalogue (P) |")
    a(f"| Processing filter | drop E < {ENERGY_MIN_AJ} aJ and duration = 0 | §6.1 undercount/spikes (P) |\n")

    a("## Decoded parameters per data file (source: `.DTA` binary)\n")
    a("| File | Date | Test | AEwin ver. | Acquired | Size (MB) | Channels | Hits | "
      "Time-driven | Duration (s) | Tick (µs) | Waveform SPS | counts→µV | Threshold (dB) |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d in datasets:
        row = build_decoded_row(d)
        a(
            f"| {row['File']} | {row['Date']} | {row['Test']} | {row['AEwin ver.']} | {row['Acquired']} | "
            f"{row['Size (MB)']} | {row['Channels']} | {row['Hits']} | {row['Time-driven']} | "
            f"{row['Duration (s)']} | {row['Tick (µs)']} | {row['Waveform SPS']} | "
            f"{row['counts→µV']} | {row['Threshold (dB)']} |"
        )

    a("")
    a("### Derived / validated constants (common to the setup)\n")
    d0 = datasets[0]
    su = d0.meta.get("setup", {})
    a("- **Record framing**: `[uint16 LE length][msg-id][body]` (validated, walks to EOF).")
    a(
        f"- **Time tick**: {TICK_SECONDS*1e6:.3g} µs (time-driven records spaced exactly "
        f"{int(round(TD_RATE_S/TICK_SECONDS))} ticks = {TD_RATE_S*1e3:.0f} ms)."
    )
    a(f"- **Waveform**: int16 samples, {WAVE_HEADER_BYTES}-byte header, {FS_WAVEFORM/1e6:.0f} MSPS sample rate.")
    a(
        f"- **ADC**: {ADC_BITS}-bit ±{ADC_FULLSCALE_V:.0f} V → "
        f"{ADC_FULLSCALE_V*1e6/2**(ADC_BITS-1):.2f} µV/count nominal (used for energy); "
        f"amplitude cross-check {d0.meta.get('k_uv_per_count_amp_check', float('nan')):.1f} µV/count."
    )
    if su.get("enabled_ddt"):
        a(f"- **Enabled AE feature descriptors (DDT codes)**: {su['enabled_ddt']}.")
    if su.get("streaming"):
        a("- **Waveform streaming (STREAM)**: enabled.")
    if su.get("datetime"):
        a(f"- **Acquisition timestamp** (from setup block): {su['datetime']}.")
    if lay_info:
        a(f"- **LAY file used for verification**: {os.path.basename(lay_info.get('path', ''))}.")
    if consistency and consistency.get("checks"):
        ok = "PASS" if consistency.get("ok") else "WARNING"
        a(f"- **Consistency with `.lay`**: {ok}.")
        for c in consistency["checks"]:
            status = "OK" if c.get("match") else "MISMATCH"
            a(f"  - {c['name']}: {status} (lay={c['lay']} | dta={c['dta']})")
    if stable_report:
        if not stable_report.get("exists"):
            a("- **Agreement with stable file**: no stable file found (will initialize).")
        elif stable_report.get("ok"):
            a("- **Agreement with stable file**: PASS.")
        else:
            a("- **Agreement with stable file**: WARNING.")
            if stable_report.get("missing_in_stable"):
                a(f"  - Missing in stable table: {stable_report['missing_in_stable']}")
            for mm in stable_report.get("mismatches", []):
                a(f"  - {mm['file']} / {mm['field']}: stable={mm['stable']} | current={mm['current']}")

    a("")
    a("> Re-check against the latest AEwin layout if needed before final reporting.")
    if consistency and not consistency.get("ok"):
        a("")
        a("> NOTE: Non-fatal `.lay`/`.DTA` mismatches are reported above for manual review.")

    body = "\n".join(L)
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(body)

    run_path = os.path.join(outdir, _snapshot_name(datasets))
    run_report = {
        "path": run_path,
        "exists": os.path.exists(run_path),
        "updated": False,
        "verified_same": False,
        "comparison": None,
    }

    if os.path.exists(run_path):
        cmp_report = check_decoded_rows_against_file(datasets, run_path)
        run_report["comparison"] = cmp_report
        if cmp_report.get("ok"):
            run_report["verified_same"] = True
            # Keep a single stable snapshot file; do not rewrite when values match.
            return path, run_path, run_report

    with open(run_path, "w", encoding="utf-8") as fh:
        fh.write(body)
    run_report["updated"] = True
    return path, run_path, run_report


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def _expand_directory_tree(pattern):
    # Directory inputs are recursive so dated folders do not need to be listed.
    root = os.path.abspath(pattern)
    if not os.path.isdir(root):
        return []
    matches = []
    for current, _, names in os.walk(root):
        for name in names:
            if name.lower().endswith(".dta"):
                matches.append(os.path.join(current, name))
    return matches


def organize_data_by_day(root_dir: str | None = None) -> list[str]:
    """Move dated .DTA/.AST files from the workspace root into YYYY-MM-DD folders."""
    # This helper is intentionally separate from main because moving source data
    # is a destructive workflow decision and should never happen implicitly.
    base = os.path.abspath(root_dir) if root_dir else os.getcwd()
    organized = []
    for entry in sorted(os.listdir(base)):
        full = os.path.join(base, entry)
        if not os.path.isfile(full):
            continue
        lower = entry.lower()
        if not lower.endswith((".dta", ".ast")):
            continue
        tag = parse_nomenclature(full)
        if not (tag.year and tag.month and tag.day):
            continue
        day_dir = os.path.join(base, _date_dir_name_from_tag(tag))
        os.makedirs(day_dir, exist_ok=True)
        dest = os.path.join(day_dir, entry)
        if os.path.abspath(dest) != os.path.abspath(full):
            if not os.path.exists(dest):
                os.replace(full, dest)
        organized.append(dest)
    return organized


def expand_inputs(patterns):
    # Accept files, wildcard patterns, and directories, then retain only dated
    # DTA files with a valid test number and remove duplicates.
    files = []
    for p in patterns:
        if not p:
            continue
        if os.path.isdir(p):
            files.extend(_expand_directory_tree(p))
            continue
        hits = glob.glob(p, recursive=True)
        if hits:
            for hit in hits:
                if os.path.isdir(hit):
                    files.extend(_expand_directory_tree(hit))
                elif hit.lower().endswith(".dta"):
                    files.append(hit)
        elif os.path.exists(p):
            if os.path.isdir(p):
                files.extend(_expand_directory_tree(p))
            elif p.lower().endswith(".dta"):
                files.append(p)
    # de-dup preserving order
    seen, out = set(), []
    for f in files:
        af = os.path.abspath(f)
        if af in seen:
            continue
        tag = parse_nomenclature(af)
        if af not in seen and af.lower().endswith(".dta") and tag.year and tag.month and tag.day and tag.test:
            seen.add(af)
            out.append(f)
    return out


def main(argv=None):
    # main is the orchestration layer: it does not decode bytes itself; it wires
    # discovery, parsing, exports, plots, validation, and final reporting.
    ap = argparse.ArgumentParser(description="Analyse MISTRAS AEwin .DTA acoustic-emission files.")
    ap.add_argument("files", nargs="*", default=["."],
                    help="`.DTA` files, globs, or a directory containing per-day data folders.")
    ap.add_argument("--outdir", default=None,
                    help="output folder for figures + md. Defaults to a date-based name derived from the files processed.")
    ap.add_argument("--recompute", action="store_true", help="ignore caches and re-parse.")
    ap.add_argument("--no-plots", action="store_true", help="skip figure generation.")
    ap.add_argument("--no-csv", action="store_true", help="skip hit-catalogue CSV export.")
    ap.add_argument("--all-csv", action="store_true",
                    help="also export every decoded hit to <file>_all_hits.csv, without filtering.")
    ap.add_argument("--fractures", help="selected_fractures.json exported by the image analysis.")
    ap.add_argument("--experiment-start", help="Local experiment start as ISO datetime; defaults to first camera filename, then AE setup.")
    ap.add_argument("--range", nargs=2, type=int, metavar=("FROM", "TO"),
                    help="only process files whose test number is in [FROM, TO] inclusive.")
    ap.add_argument(
        "--plot-sections",
        type=_parse_plot_sections,
        default=None,
        metavar="START-END,...",
        help=("split plots into timeline sections in minutes, e.g. "
              "0-200,200-800,800-1000"),
    )
    ap.add_argument("--dpi", type=int, default=130)
    ap.add_argument("--wave-cache", type=int, default=24,
                    help="number of strongest waveforms to cache per file for plots.")
    ap.add_argument("--lay-file", default="Agos_4sensors_01.lay",
                    help="AEwin layout (.lay) used to verify setup consistency.")
    ap.add_argument("--no-gif", action="store_true", help="skip waveform-evolution GIF export.")

    ap.add_argument("--gif-max-frames", type=int, default=900,
                    help="maximum GIF frames; all waveforms are covered over time.")
    ap.add_argument("--gif-fps", type=int, default=18, help="GIF frame rate.")
    ap.add_argument("--gnuplot", action="store_true",
                    help="export the per-hit amplitude/energy line plots as editable gnuplot "
                         "scripts (+ data and parameter files) instead of PNGs.")
    args = ap.parse_args(argv)
    global GNUPLOT_MODE
    GNUPLOT_MODE = args.gnuplot

    # Resolve positional paths/globs before creating any output directories.
    print("Discovering input files ...", flush=True)
    if args.files:
        files = expand_inputs(args.files)
    else:
        files = expand_inputs(["."])
    if args.range:
        from_test, to_test = args.range
        files = [f for f in files if from_test <= parse_nomenclature(f).test <= to_test]
    if not files:
        print("No dated .DTA files matched. Give a file or glob, e.g. AST_15_05_2026_01.DTA")
        return 2
    if args.outdir is None:
        args.outdir = _auto_outdir_name(files)
    cache_dir = os.path.join(os.path.abspath(args.outdir), "cache")
    if args.plot_sections:
        section_tokens = "_".join(_section_token(s) for s in args.plot_sections)
        args.outdir = f"{args.outdir}_{section_tokens}"
    args.outdir = os.path.abspath(args.outdir)
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    print(f"Analysing {len(files)} file(s) -> {args.outdir}\n")

    # Process each file independently so one DTA produces one cache and one CSV.
    datasets = []
    _show_progress("Files completed", 0, len(files))
    for file_index, f in enumerate(files, start=1):
        print(f"\nProcessing file {file_index}/{len(files)}: {os.path.abspath(f)}", flush=True)
        d = get_data(f, recompute=args.recompute, n_wave_cache=args.wave_cache, cache_dir=cache_dir)
        datasets.append(d)
        print(summarize(d)); print()
        if not args.no_csv:
            try:
                print("  Exporting filtered hit catalogue ...", flush=True)
                print(f"  hit catalogue: {write_hit_catalogue_csv(d, args.outdir, progress=True)}")
                print("  Exporting complete hit catalogue ...", flush=True)
                print(f"  complete translation: {write_hit_catalogue_csv(d, args.outdir, all_hits=True, progress=True)}")
            except RuntimeError as exc:
                print(f"  ERROR: {exc}")
                return 1
        else:
            print("  CSV export skipped (--no-csv).")
        _show_progress("Files completed", file_index, len(files))
        print()

    # Group parsed objects only after all files have succeeded, preserving the
    # ability to make day-level and cross-day visualizations.
    by_day = {}
    for d in datasets:
        by_day.setdefault(d.tag.date_key, []).append(d)

    if (args.fractures or args.experiment_start) and len(by_day) != 1:
        ap.error("--fractures and --experiment-start require exactly one experiment day.")
    manifest = None
    if args.fractures:
        with open(args.fractures, encoding="utf-8") as fh:
            manifest = json.load(fh)
    if args.experiment_start:
        try:
            explicit_start = dt.datetime.fromisoformat(args.experiment_start)
        except ValueError:
            ap.error("--experiment-start must be an ISO local datetime, e.g. 2026-10-22T15:23:49.")
        if explicit_start.tzinfo is not None:
            ap.error("--experiment-start must be a local datetime without a timezone.")
    else:
        explicit_start = None

    # Per-day plots use a concatenated time axis; comparison plots are separate.
    if not args.no_plots:
        sections = args.plot_sections or [None]
        plot_total = len(by_day) * (len(sections) + (1 if manifest else 0))
        if len(by_day) > 1:
            plot_total += len(sections)
        plot_completed = 0
        _show_progress("Plot tasks completed", plot_completed, plot_total)
        print("Building per-day plot figures ...", flush=True)
        for day_key, group in sorted(by_day.items()):
            print(f"  Preparing day {day_key}: {len(group)} file(s)", flush=True)
            day_data = combine_day_group(group)
            origin = explicit_start or (dt.datetime.fromisoformat(manifest["experiment_start"]) if manifest else None)
            origin = origin or _camera_start(day_key) or _experiment_start(day_data)
            if origin is not None:
                day_data.meta["experiment_start"] = origin.isoformat()
            else:
                print(f"  WARNING: no camera or AE setup timestamp for {day_key}; clock time unavailable.")
            if manifest:
                print(f"  Building fracture photo figure for {day_key} ...", flush=True)
                with _report_figures():
                    photo_path = plot_fracture_photos(day_data, manifest, args.outdir, dpi=args.dpi)
                print(f"  figure: {photo_path}")
                plot_completed += 1
                _show_progress("Plot tasks completed", plot_completed, plot_total)
            for section in sections:
                section_name = _section_token(section) if section is not None else "full timeline"
                print(f"  Building day {day_key}, section {section_name} ...", flush=True)
                section_data = (
                    _slice_data_to_section(day_data, section)
                    if section is not None else day_data
                )
                with _report_figures():
                    paths = plot_single(section_data, args.outdir, dpi=args.dpi)
                for p in paths:
                    print(f"  figure: {p}")
                plot_completed += 1
                _show_progress("Plot tasks completed", plot_completed, plot_total)
    else:
        print("Plot generation skipped (--no-plots).", flush=True)

    if len(by_day) > 1 and not args.no_plots:
        print("Building multi-file / multi-day comparison figures ...")
        for section in sections:
            section_name = _section_token(section) if section is not None else "full timeline"
            print(f"  Building comparison, section {section_name} ...", flush=True)
            with _report_figures():
                paths = plot_comparison(datasets, args.outdir, dpi=args.dpi, section=section)
            for p in paths:
                print(f"  figure: {p}")
            plot_completed += 1
            _show_progress("Plot tasks completed", plot_completed, plot_total)

    if GNUPLOT_MODE and not args.no_plots:
        for p in gnuplot_export.write_index(args.outdir):
            print(f"  gnuplot index: {p}")

    # GIF export is intentionally disabled for the next run.
    # The generation functions stay below so the implementation is preserved.
    # if not args.no_gif:
    #     print("Building waveform evolution GIF(s) ...")
    #     for d in datasets:
    #         gp = write_waveform_evolution_gif(
    #             d, args.outdir, max_frames=args.gif_max_frames, fps=args.gif_fps
    #         )
    #         if gp:
    #             print(f"  gif: {gp}")
    #     if not args.no_channel_activity_gif:
    #         print("Building channel-activity GIF(s) ...")
    #         for d in datasets:
    #             gp = write_channel_activity_gif(
    #                 d, args.outdir, max_frames=args.gif_max_frames, fps=args.gif_fps
    #             )
    #             if gp:
    #                 print(f"  gif: {gp}")

    # Validation and Markdown reporting happen last, after all derived values are
    # known, so the report describes exactly the run that produced the outputs.
    print("Checking acquisition settings and writing reports ...", flush=True)
    lay_info = parse_lay_setup(args.lay_file)
    consistency = check_lay_consistency(datasets, lay_info)
    if lay_info.get("error"):
        print(f"LAY consistency check skipped: {lay_info['error']}")
    else:
        status = "PASS" if consistency.get("ok") else "WARNING"
        print(f"LAY consistency check: {status}")
        for c in consistency.get("checks", []):
            tag = "OK" if c.get("match") else "MISMATCH"
            print(f"  {tag}: {c['name']} (lay={c['lay']} | dta={c['dta']})")

    stable_path = os.path.join(args.outdir, "fixed_parameters.md")
    stable_report = check_against_stable(datasets, stable_path)
    if not stable_report.get("exists"):
        print("Stable-file check: no fixed_parameters.md found yet; it will be initialized.")
    elif stable_report.get("ok"):
        print(f"Stable-file check: PASS ({stable_report.get('checked', 0)} file(s) matched).")
    else:
        print("Stable-file check: WARNING")
        if stable_report.get("missing_in_stable"):
            print(f"  Missing in stable: {stable_report['missing_in_stable']}")
        for mm in stable_report.get("mismatches", []):
            print(f"  MISMATCH {mm['file']} / {mm['field']}: "
                  f"stable={mm['stable']} | current={mm['current']}")

    md, run_md, run_report = write_parameters_md(
        datasets,
        args.outdir,
        lay_info=lay_info,
        consistency=consistency,
        stable_report=stable_report,
    )
    print(f"\nFixed parameters written to: {md}")
    if run_report.get("exists") and run_report.get("verified_same"):
        print(f"Per-day snapshot check: PASS (values identical) -> {run_md}")
    elif run_report.get("exists") and run_report.get("updated"):
        print(f"Per-day snapshot check: WARNING (differences found; snapshot updated) -> {run_md}")
        cmp_report = run_report.get("comparison") or {}
        if cmp_report.get("missing_in_file"):
            print(f"  Missing in existing snapshot: {cmp_report['missing_in_file']}")
        for mm in cmp_report.get("mismatches", []):
            print(f"  MISMATCH {mm['file']} / {mm['field']}: "
                  f"existing={mm['existing']} | current={mm['current']}")
    else:
        print(f"Per-day snapshot initialized: {run_md}")
    # group-by-day recap
    print("\nGrouped by day:")
    for day_key, group in sorted(by_day.items()):
        tests = sorted(d.tag.test for d in group)
        print(f"  {group[0].tag.date_str}: tests {tests}")
    return 0


if __name__ == "__main__":
    # Convert the integer returned by main into the process exit status.
    raise SystemExit(main())
