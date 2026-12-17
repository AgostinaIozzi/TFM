"""Shared access to saved cumulative-colour plot data."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def frame_lag_label(lag: int) -> str:
    return f"{lag} frame{'s' if lag != 1 else ''}"


def lag_result_keys(lag_settings: list[tuple[int, float]]) -> list[str]:
    """Return stable identifiers, adding the threshold when a lag occurs more than once."""
    lags = [lag for lag, _ in lag_settings]
    counts = {lag: lags.count(lag) for lag in set(lags)}
    return [
        f"lag{lag}" + (f"_threshold{threshold:g}" if counts[lag] > 1 else "")
        for lag, threshold in lag_settings
    ]


def cumulative_colour_derivative(
    elapsed: list[float] | np.ndarray, values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return finite-difference rates at the midpoint of each positive time interval."""
    hours = np.asarray(elapsed, dtype=np.float64) / 3600.0
    values = np.asarray(values, dtype=np.float64)
    if values.shape != hours.shape:
        raise ValueError("Cumulative colour values must have one entry per elapsed time.")
    intervals = np.diff(hours)
    valid = intervals > 0
    midpoints = (hours[:-1] + hours[1:]) / 2.0
    return midpoints[valid], np.diff(values)[valid] / intervals[valid]


def frame_step_series(folder: Path, lag_settings: list[tuple[int, float]], count: int) -> list[tuple[str, np.ndarray]]:
    """Read the per-frame step ΔE of every distinct lag from frame_metrics.csv (empty when unavailable)."""
    path = folder / "frame_metrics.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != count:
        return []
    series, seen = [], set()
    for key, (lag, _) in zip(lag_result_keys(lag_settings), lag_settings):
        column = f"colour_{key}_step_mean_delta_e76"
        if lag in seen or column not in rows[0]:
            continue
        seen.add(lag)
        series.append((frame_lag_label(lag), np.array([float(row[column]) if row[column] else np.nan
                                                       for row in rows])))
    return series


def saved_lag_settings(folder: Path) -> list[tuple[int, float]]:
    """Return the (lag, threshold) pairs stored in plot_data.npz."""
    path = folder / "plot_data.npz"
    if not path.is_file():
        return []
    with np.load(path, allow_pickle=False) as data:
        return [(int(lag), float(value)) for lag, value in zip(data.get("lag_values", []),
                                                               data.get("lag_thresholds", []))]


def load_cumulative_colour_series(folder: Path, frame_count: int) -> list[tuple[str, np.ndarray]]:
    """Read the cumulative series in current and legacy result caches."""
    path = folder / "plot_data.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Cumulative colour plots require {path}.")
    with np.load(path, allow_pickle=False) as data:
        lags = [int(value) for value in data.get("lag_values", [])]
        thresholds = [float(value) for value in data.get("lag_thresholds", [])]
        if len(lags) != len(thresholds):
            raise ValueError(f"Lag values and thresholds do not match in {path}.")
        series = []
        if "ts_cumulative_colour_mean" in data:
            threshold = float(data["min_colour_threshold"]) if "min_colour_threshold" in data else None
            label = f"1 frame (threshold {threshold:g})" if threshold is not None else "1 frame"
            series.append((label, data["ts_cumulative_colour_mean"]))
        settings = list(zip(lags, thresholds))
        seen: dict[int, int] = {}
        for key, (lag, threshold) in zip(lag_result_keys(settings), settings):
            seen[lag] = seen.get(lag, 0) + 1
            name = key + "_mean_by_frame"
            if name not in data and lags.count(lag) > 1:
                name = f"lag{lag}_variant{seen[lag]}_mean_by_frame"
            if name not in data:
                raise ValueError(f"Missing cumulative colour series '{name}' in {path}.")
            series.append((f"{frame_lag_label(lag)} (threshold {threshold:g})", data[name]))
    if not series:
        raise ValueError(f"No cumulative colour time series found in {path}.")
    if any(values.shape != (frame_count,) for _, values in series):
        raise ValueError(f"Cumulative colour series length does not match frame_metrics.csv in {folder}.")
    return series
