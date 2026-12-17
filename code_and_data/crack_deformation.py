#!/usr/bin/env python3
# Tell Unix-like systems to run this file with Python 3 when it is executed directly.
"""Stage 1 of the pipeline: analyse a sequence of specimen photographs and save all measurements.

This script reads the photographs once, registers them, measures cracks, deformation and colour in every
frame, and writes *everything it measured* to the results folder:

  * plot_data.npz: every array that any figure or histogram video needs (maps, time series, histograms,
    real-colour data, frame-lag colour analyses, registration transforms);
  * frame_metrics.csv: one row of numbers per photograph;
  * colour_histograms.csv: the colour histogram counts in tidy form;
  * analysis_settings.json and surroundings_check.json: the settings used and the surroundings verdict;
  * roi_preview.png: the specimen circle that was analysed.

It also encodes the overlay videos, which need the photographs themselves:
  * crack_timelapse.mp4, colour_timelapse.mp4 and cumulative_colour_timelapse.mp4;
  * with --crack-method both or all: crack_methods_timelapse.mp4 (colour | darkness);
  * with --crack-method all: crack_combined_timelapse.mp4 (combined cracks | strain);
  * cumulative_colour_lag<N>_timelapse.mp4: the cumulative colour change measured between frames N apart.
Every heat-map video carries a colour bar with the numerical scale of the magnitude it shows.

Stage 1 detects cracks with colour, darkness, or their intersection. By default all three are measured;
``--crack-method``, ``--crack-sigma``, ``--crack-min-delta-e``, ``--reflection-lstar`` and
``--reflection-margin-px`` control detection. The choice is saved in analysis_settings.json.

Stage 2, ``crack_plots.py``, draws all PNG figures and histogram videos *from the saved data only*.
It runs automatically at the end of this script, and ``--replot FOLDER`` runs it again without touching a
photograph, so changing the format of a plot never repeats the analysis.  The overlay videos and the
cumulative colour settings (--min-colour-step-delta-e, --colour-lags, --colour-lag-thresholds) can also be
changed afterwards: ``python crack_deformation.py PHOTOS --replot FOLDER --videos ...`` rereads the photographs with the saved
registration (``registration_warps`` in plot_data.npz) and rebuilds only what was requested.

Use --start-frame N to start the analysis (and the reference frame) at the
N-th photograph instead of the first one.  Run ``python crack_deformation.py --help`` for every option.

Speed: the frames are independent once registered to the first frame, so they are analysed by
``--workers`` processes at once; accumulation, video encoding and figure drawing keep the original order,
and the results do not depend on the number of workers.

The deformation quantities are *image-based apparent* quantities.  A fixed,
well lit camera and a textured specimen are essential for quantitative digital
image correlation (DIC).  Use a scale value only after calibrating it with a
feature in the specimen plane; crack growth itself can also be interpreted as
motion by optical-flow methods.
"""

from __future__ import annotations
# Allow newer type-annotation syntax to work consistently on supported Python versions.

# Import the library used to define command-line options.
import argparse
# Import the library used to create CSV output files.
import csv
# Import SHA-256 hashing, used to detect source images that changed between two analysis passes.
import hashlib
# Import the library used to write JSON settings files.
import json
# Import access to the number of processors.
import os
# Import the thread-safe queue that hands frames to the video-encoding threads.
import queue
# Import regular-expression support for parsing dates from filenames.
import re
# Import access to standard error output and program exit handling.
import sys
# Import threads, which encode the overlay videos while the main thread keeps accumulating.
import threading
# Import a double-ended queue, used to keep a bounded number of worker tasks in flight.
from collections import deque
from concurrent.futures import ProcessPoolExecutor
# Import the decorator that turns simple classes into data containers.
from dataclasses import dataclass
# Import the date/time type used for image timestamps.
from datetime import datetime, timedelta
# Import the object-oriented path API for files and folders.
from pathlib import Path
# Import types used to describe function arguments and return values.
from typing import Callable, Iterable, Optional

# OpenCV handles image operations and video writing.
import cv2
# NumPy stores images and all per-pixel measurements as arrays.
import numpy as np

import crack_plots
import real_colour
from crack_plots import HISTOGRAM_MAGNITUDES, Circle, format_elapsed, start_label
from progress import Progress, log


# Define the image filename extensions that the program will accept.
# Only these file types are considered photographs by the input scanner.
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
# Define the filename pattern used by many phone cameras for date and time.
# Camera filenames such as WIN_20260515_120000_Pro.jpg provide capture time.
FILENAME_TIME = re.compile(r"(?:WIN_)?(\d{8})_(\d{2})_(\d{2})_(\d{2})", re.I)
# Videos that --replot can regenerate: the first two from the saved data, the others from the photographs.
VIDEO_NAMES = ("histograms", "real", "crack", "colour", "cumulative")
PHOTO_VIDEO_NAMES = {"crack", "colour", "cumulative"}
# Defaults of the cumulative colour analyses (lag 1 and the frame lags).
DEFAULT_MIN_STEP = 1.0
DEFAULT_LAGS = [10, 30, 50, 100]
DEFAULT_LAG_THRESHOLDS = [2.0, 3.0, 4.0, 5.0]
# Crack detection defaults.  "colour" flags pixels whose colour difference to the reference is unusually
# large (lamp reflections excluded); "darkness" is the earlier detector of thin dark lines.
CRACK_METHODS = ("colour", "darkness")
CRACK_METHOD_CHOICES = CRACK_METHODS + ("combined", "both", "all")
DEFAULT_CRACK_METHOD = "all"
DEFAULT_CRACK_SIGMA = 3.0
DEFAULT_CRACK_MIN_DELTA_E = 3.0
DEFAULT_REFLECTION_LSTAR = 85.0
DEFAULT_REFLECTION_MARGIN_PX = 3


@dataclass(frozen=True)
class FrameInfo:
    # Store the path to one input image.
    path: Path
    # Store the capture time, when it could be read from the filename.
    timestamp: Optional[datetime]


def default_output_path(input_folder: Path, frames: list[FrameInfo]) -> Path:
    """Infer a sensible default output name from the dataset date, if possible."""
    # Prefer the date embedded in an image filename because it is usually precise.
    for frame in frames:
        # Ignore images whose names do not contain a usable timestamp.
        if frame.timestamp is not None:
            # Return a folder name such as crack_15-05-2026.
            return Path(f"crack_{frame.timestamp.strftime('%d-%m-%Y')}")

    # If filenames have no timestamp, look for a date in the input folder name.
    match = re.search(r"(\d{1,2})[-_.](\d{1,2})[-_.](\d{2,4})", input_folder.name)
    # Continue only when a date-like folder name was found.
    if match:
        # Extract the three date pieces from the regular-expression match.
        day, month, year = match.groups()
        # Build the output folder name from the extracted date.
        return Path(f"crack_{day}-{month}-{year}")

    # Use a generic name when neither source contains a date.
    return Path("crack_analysis")


def parse_arguments() -> argparse.Namespace:
    """Define and read all command-line options used by the analysis."""
    # Create the command-line parser and describe the program to the user.
    parser = argparse.ArgumentParser(
        description="Create crack-evolution heat maps and a timelapse from photos."
    )
    # Add the required folder containing the input photographs.
    parser.add_argument("input", type=Path, nargs="?",
                        help="Folder containing the photographs (with --replot: optional folder to read the "
                        "photographs from when videos are re-rendered)")
    parser.add_argument("--replot", type=Path, help="Regenerate plots from a previous results folder without re-analysing: the saved data is redrawn, and the cumulative colour results / overlay videos are recomputed only when requested")
    parser.add_argument("--select-frames", type=int, nargs="+", metavar="INDEX",
                        help="Export these 0-based frame indices as selected fracture photographs (requires --replot)")
    # Allow the user to restrict which filenames are scanned.
    parser.add_argument(
        "--glob",
        default="*",
        help="Filename pattern to include (default: all supported image files)",
    )
    # Let the user choose where generated files are written.
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Folder for all output files (defaults to a date-based name such as crack_15-05-2026)",
    )
    # Supply a fallback time interval when image filenames have no timestamps.
    parser.add_argument(
        "--seconds-per-frame",
        type=float,
        default=10.0,
        help="Time interval when timestamps cannot be read from filenames (default: 10)",
    )
    # Control the playback speed of the generated MP4 files.
    parser.add_argument(
        "--fps", type=float, default=12.0, help="Frames per second in the MP4 (default: 12)"
    )
    # Optionally reduce large images to make processing faster and safer.
    parser.add_argument(
        "--max-width",
        type=int,
        default=960,
        help="Resize wider inputs for faster processing; 0 keeps original resolution (default: 960 for memory-safe processing)",
    )
    # Allow the user to provide the specimen circle manually in source pixels.
    parser.add_argument(
        "--roi",
        type=float,
        nargs=3,
        metavar=("X", "Y", "R"),
        help="Specimen circle in ORIGINAL image pixels. Overrides automatic detection.",
    )
    # Allow a smaller test run by limiting the number of images processed.
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Process only the first N images (0 means all images)",
    )
    # Choose which frame acts as the reference and starting point of the analysis.
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="0-based position in the time-sorted sequence of the first frame to analyse; it becomes "
        "the reference for colour, registration and ROI detection (default: 0)",
    )
    # Reject optical-flow jumps that are probably registration artefacts.
    parser.add_argument(
        "--max-step-displacement",
        type=float,
        default=8.0,
        help="Reject optical-flow steps larger than this many working-image pixels",
    )
    # Limit extreme one-frame strain values before accumulating them.
    parser.add_argument(
        "--max-step-strain",
        type=float,
        default=0.25,
        help="Clip one-frame apparent strain above this value to limit artefacts",
    )
    # Optionally convert displacement from pixels into calibrated millimetres.
    parser.add_argument(
        "--mm-per-pixel",
        type=float,
        default=None,
        help="Optional calibrated scale in ORIGINAL-image mm/pixel for the displacement map",
    )
    # Choose how many centre-to-edge bins are used for the colour map.
    parser.add_argument(
        "--colour-radial-bins",
        type=int,
        default=40,
        help="Number of centre-to-edge bins in the colour time-space map (default: 40)",
    )
    # Tolerance used to decide whether the surroundings of the sample stayed unchanged.
    parser.add_argument(
        "--surroundings-tolerance",
        type=float,
        default=1.0,
        help="Mean ΔE*ab above which the surroundings of the sample are flagged as changed (default: 1.0)",
    )
    # Resolution of the per-frame colour histograms.
    parser.add_argument(
        "--histogram-bins",
        type=int,
        default=64,
        help="Number of bins in each colour histogram (default: 64)",
    )
    parser.add_argument(
        "--min-colour-step-delta-e",
        type=float,
        default=None,
        help="Ignore per-pixel frame-to-frame ΔE*ab values below this threshold in the cumulative colour map "
        "(default: 1; with --replot: keep the saved value). With --replot the cumulative colour results are "
        "recomputed from the photographs",
    )
    # Frame-lag versions of the cumulative colour change.
    parser.add_argument(
        "--colour-lags",
        type=int,
        nargs="*",
        default=None,
        metavar="N",
        help="Extra cumulative colour analyses comparing each frame with the frame N steps earlier (overlapping). "
        "Supply any number of lags, with one threshold per lag. Repeat a lag to compare thresholds; "
        "output names then include the threshold. "
        "Give no values to disable (default: 10 30 50 100; with --replot: keep the saved ones)",
    )
    parser.add_argument(
        "--colour-lag-thresholds",
        type=float,
        nargs="*",
        default=None,
        metavar="DELTA_E",
        help="Minimum per-pixel ΔE*ab for a step to count in each --colour-lags analysis, in the same order "
        "(default: 2 3 4 5; with --replot: keep the saved ones)",
    )
    parser.add_argument(
        "--crack-method", choices=CRACK_METHOD_CHOICES, default=None,
        help="Crack detector: 'colour' = pixels whose ΔE*ab to the reference frame is far above the typical "
        "change, ignoring lamp reflections; 'darkness' = thin dark lines against the local background; "
        "'combined' = intersection of colour and darkness; 'both' = colour and darkness; "
        "'all' = all three (colour is the main method). "
        "(default: all; not available with --replot)")
    parser.add_argument(
        "--crack-sigma", type=float, default=None, metavar="K",
        help="Colour method: a pixel is a crack candidate when its ΔE exceeds the median by K robust standard "
        f"deviations (default: {DEFAULT_CRACK_SIGMA:g})")
    parser.add_argument(
        "--crack-min-delta-e", type=float, default=None, metavar="DELTA_E",
        help="Colour method: ... and by at least this many ΔE*ab units, so a uniform surface gives no cracks "
        f"(default: {DEFAULT_CRACK_MIN_DELTA_E:g})")
    parser.add_argument(
        "--reflection-lstar", type=float, default=None, metavar="L",
        help="Pixels with lightness L* at or above this value (in the reference or the current frame) are lamp "
        f"reflections and are excluded from crack detection (default: {DEFAULT_REFLECTION_LSTAR:g})")
    parser.add_argument(
        "--reflection-margin-px", type=int, default=None, metavar="PX",
        help="Widen the reflection mask by this many working pixels to cover its halo "
        f"(default: {DEFAULT_REFLECTION_MARGIN_PX})")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min((os.cpu_count() or 2) - 2, 12)),
        help="Processes used for frame analysis, histogram pass and figure drawing; 1 = single process. "
        "Results do not depend on this value (default: CPU count - 2, at most 12)",
    )
    parser.add_argument(
        "--videos",
        nargs="*",
        choices=VIDEO_NAMES,
        default=None,
        metavar="NAME",
        help="With --replot: re-render these videos (none given = all). histograms and real come from the saved "
        "data; crack, colour and cumulative (including every lag) re-read the photographs, which are looked "
        "up in the saved input folder or in the folder given as 'input'. Choices: " + ", ".join(VIDEO_NAMES),
    )
    parser.add_argument("--video-colour-max", type=float, default=None, metavar="DELTA_E",
                        help="Fixed upper colour scale for the reference-difference video (default: automatic)")
    parser.add_argument("--video-cumulative-max", type=float, default=None, metavar="DELTA_E",
                        help="Fixed upper colour scale for all cumulative-colour videos (default: automatic per video)")
    parser.add_argument("--video-strain-max", type=float, default=None, metavar="STRAIN",
                        help="Fixed upper colour scale for crack strain videos (default: automatic)")
    # Parse the actual command-line values and return them as an object.
    return parser.parse_args()


def timestamp_from_name(path: Path) -> Optional[datetime]:
    """Extract a datetime from a supported camera filename, if present."""
    # Search only the filename without its extension.
    match = FILENAME_TIME.search(path.stem)
    # Return no timestamp when the filename does not match the camera pattern.
    if not match:
        return None
    # Separate the date, hour, minute, and second captured by the pattern.
    date, hour, minute, second = match.groups()
    try:
        # Convert the text pieces into a real datetime object.
        return datetime.strptime(f"{date}{hour}{minute}{second}", "%Y%m%d%H%M%S")
    except ValueError:
        # Treat impossible dates or times as missing timestamps.
        return None


def frame_sort_key(info: FrameInfo) -> tuple:
    # Put timestamped images first and order them chronologically.
    # Named camera images are ordered by their captured date. For other names,
    # falling back to the name makes the sequence reproducible across systems.
    return (info.timestamp is None, info.timestamp or datetime.min, info.path.name.lower())


def find_images(folder: Path, pattern: str, maximum: int, start: int = 0) -> list[FrameInfo]:
    """Find, timestamp-sort, and optionally trim the input image sequence."""
    # Fail early when the requested input folder is not available.
    if not folder.is_dir():
        raise FileNotFoundError(f"Input folder does not exist: {folder}")
    # Keep only files matching the pattern and one of the supported image types.
    paths = [p for p in folder.glob(pattern) if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    # Convert paths into metadata objects and sort them reproducibly.
    frames = sorted((FrameInfo(p, timestamp_from_name(p)) for p in paths), key=frame_sort_key)
    # Drop the frames before the requested start; the first kept frame becomes the reference.
    frames = frames[start:]
    # Keep only the requested prefix when a positive maximum was supplied.
    if maximum > 0:
        frames = frames[:maximum]
    # Optical flow needs at least a previous and a current frame.
    if len(frames) < 2:
        raise ValueError("At least two supported image files are required.")
    # Return the ordered image metadata.
    return frames


def read_bgr(path: Path) -> np.ndarray:
    """Read one image in OpenCV's BGR channel order and reject unreadable files."""
    # Ask OpenCV to load the image as a normal three-channel colour image.
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    # OpenCV returns None when the file cannot be decoded.
    if image is None:
        raise ValueError(f"OpenCV could not read image: {path}")
    # Return the decoded BGR pixel array.
    return image


def resize_to_working(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Make an image match the common processing resolution."""
    # Unpack the target height and width from the shape tuple.
    height, width = shape
    # Avoid resampling when the image already has the desired dimensions.
    if image.shape[:2] == shape:
        return image
    # Resize using area averaging, which is appropriate when reducing photos.
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def make_circle_mask(shape: tuple[int, int], circle: Circle, multiplier: float = 1.0) -> np.ndarray:
    """Create a filled, 8-bit mask for a circle, optionally expanded or shrunk."""
    # Start with a black mask representing pixels outside the circle.
    mask = np.zeros(shape, dtype=np.uint8)
    # Fill the requested circle with 255, the conventional OpenCV mask value.
    cv2.circle(
        mask,
        (round(circle.x), round(circle.y)),
        max(1, round(circle.radius * multiplier)),
        255,
        thickness=-1,
    )
    # Return the binary mask.
    return mask


def detect_specimen_circle(image: np.ndarray) -> Circle:
    """Find the large, near-central circular specimen; use a safe central fallback."""
    # Read the image dimensions so circle limits can be scaled to this image.
    # HoughCircles looks for circular edges, so it works on a blurred grayscale image.
    height, width = image.shape[:2]
    # Convert colour pixels to one brightness channel for edge detection.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Suppress small texture and sensor noise before searching for circles.
    blurred = cv2.medianBlur(gray, 7)
    # Use the shorter image dimension as the reference scale.
    min_side = min(height, width)
    # Search for circular edges using OpenCV's Hough transform.
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(50, int(min_side * 0.35)),
        param1=120,
        param2=35,
        minRadius=max(20, int(min_side * 0.25)),
        maxRadius=int(min_side * 0.55),
    )
    # Process the candidates only when HoughCircles found at least one.
    if circles is not None:
        # Remove the extra leading dimension returned by OpenCV.
        candidates = circles[0]
        # Define the geometric centre of the whole image.
        image_centre = np.array([width / 2.0, height / 2.0])

        def score(candidate: np.ndarray) -> float:
            # Measure how far this candidate is from the image centre.
            distance = np.linalg.norm(candidate[:2] - image_centre)
            # Prefer large circles, while mildly penalising off-centre circles.
            # The specimen is normally the largest circle near the image centre.
            return float(candidate[2] - 0.35 * distance)

        # Select the candidate with the best size-and-centre score.
        x, y, radius = max(candidates, key=score)
        # Move just inside the detected edge to avoid including the mounting ring.
        # Hough often locks on to the outside edge of the white mounting ring;
        # move slightly inside it to stay on the specimen.
        return Circle(float(x), float(y), float(radius * 0.96))

    # Fall back to a centred circle when automatic detection fails.
    # This conservative fallback keeps edge fixtures out in the common centred setup.
    return Circle(width / 2.0, height / 2.0, min_side * 0.42)


def flow_gray(image: np.ndarray) -> np.ndarray:
    """Prepare a contrast-normalised grayscale image for optical flow."""
    # Optical flow works on brightness rather than colour, so discard colour here.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Create a local contrast enhancer to make texture easier to track.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    # Blur the enhanced image slightly to reduce high-frequency noise.
    return cv2.GaussianBlur(clahe.apply(gray), (0, 0), 1.1)


def bgr_to_cielab(image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image to CIE L*, a*, b* values in float form."""
    # Convert BGR pixels to OpenCV's 8-bit Lab representation.
    # OpenCV stores Lab in scaled 8-bit form; convert to conventional L*, a*, b* ranges.
    lab_8bit = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Convert the lightness channel from 0-255 to the standard 0-100 range.
    lab_8bit[:, :, 0] *= 100.0 / 255.0
    # Convert the two signed colour channels from 128-offset values to zero-centred values.
    lab_8bit[:, :, 1:] -= 128.0
    # Return floating-point Lab values for accurate arithmetic.
    return lab_8bit


def delta_e76(lab_a: np.ndarray, lab_b: np.ndarray) -> np.ndarray:
    """CIE 1976 colour difference (Delta E*ab) between two CIE Lab images."""
    # Subtract corresponding Lab channels and calculate their Euclidean distance.
    # Euclidean distance in Lab gives one colour-change value per pixel.
    return np.linalg.norm(lab_a - lab_b, axis=2).astype(np.float32)


def radial_profile(
    values: np.ndarray,
    specimen_mask: np.ndarray,
    radial_bin: np.ndarray,
    bin_count: int,
) -> np.ndarray:
    """Mean values in concentric centre-to-edge bins within the specimen."""
    # Select only pixels inside the specimen mask.
    # bincount is faster than looping over every radial bin and handles empty bins.
    valid = specimen_mask > 0
    # Read the radial-bin index for those selected pixels.
    bins = radial_bin[valid]
    # Add all values belonging to each radial bin.
    totals = np.bincount(bins, weights=values[valid], minlength=bin_count)
    # Count how many pixels belong to each radial bin.
    counts = np.bincount(bins, minlength=bin_count)
    # Start with NaN so bins without pixels remain visibly invalid.
    profile = np.full(bin_count, np.nan, dtype=np.float32)
    # Divide totals by counts only where a bin contains at least one pixel.
    np.divide(totals, counts, out=profile, where=counts > 0)
    return profile


def registration_gray(image: np.ndarray) -> np.ndarray:
    # Convert to grayscale because registration needs intensity patterns.
    # Mild blur makes ECC registration less sensitive to newly formed thin cracks.
    return cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (0, 0), 2.0)


def align_to_reference(
    reference_gray: np.ndarray,
    current: np.ndarray,
    current_gray: np.ndarray,
    registration_mask: np.ndarray,
    transforms: Optional[list[Optional[np.ndarray]]] = None,
) -> tuple[np.ndarray, float]:
    """Remove small camera motion using the stable ring around the specimen."""
    # Start with an identity affine transform: no translation and no rotation.
    # Start with no movement and let ECC estimate a small rotation/translation.
    warp = np.eye(2, 3, dtype=np.float32)
    # Stop ECC when it converges or reaches the maximum number of iterations.
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-6)
    try:
        # Estimate the transform that best aligns the current image to the reference.
        correlation, warp = cv2.findTransformECC(
            reference_gray,
            current_gray,
            warp,
            cv2.MOTION_EUCLIDEAN,
            criteria,
            registration_mask,
        )
        # Warp the current colour image back into the reference coordinate system.
        # WARP_INVERSE_MAP remaps the current frame back onto the reference frame.
        aligned = cv2.warpAffine(
            current,
            warp,
            (current.shape[1], current.shape[0]),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if transforms is not None:
            transforms.append(warp.copy())
        # Return both the aligned image and ECC's quality score.
        return aligned, float(correlation)
    except cv2.error:
        # Keep the unaligned frame when ECC cannot converge.
        # A failed registration should not discard a frame.  The correlation is
        # recorded as blank in the CSV so the frame can be reviewed later.
        if transforms is not None:
            transforms.append(None)
        return current.copy(), float("nan")


def detect_cracks(image: np.ndarray, specimen_mask: np.ndarray) -> np.ndarray:
    """Detect dark, thin, locally contrasted features as crack candidates.

    This is deliberately a conservative visual indicator rather than a claim of
    metrologically exact crack segmentation.  It can be tuned for a new lighting
    setup by changing the percentile and local-background Gaussian scale below.
    """
    # Convert the image to brightness because cracks are detected as dark features.
    # A dark crack is identified as darker than its locally blurred surroundings.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Estimate the slowly changing local background brightness.
    local_background = cv2.GaussianBlur(gray, (0, 0), 13.0)
    # Positive values indicate pixels darker than their local neighbourhood.
    dark_line_response = local_background - gray
    # Analyse only pixels belonging to the specimen.
    values = dark_line_response[specimen_mask > 0]
    # Return an empty mask when the specimen mask contains no pixels.
    if values.size == 0:
        return np.zeros_like(specimen_mask)
    # Combine a percentile threshold with a robust MAD threshold to resist outliers.
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median))) + 1e-6
    # Use the stricter of the percentile and robust-statistics thresholds.
    threshold = max(float(np.percentile(values, 97.5)), median + 3.0 * 1.4826 * mad)
    # Convert the threshold result into an OpenCV-compatible binary image.
    binary = ((dark_line_response > threshold) & (specimen_mask > 0)).astype(np.uint8) * 255
    return clean_crack_binary(binary, specimen_mask)


def clean_crack_binary(binary: np.ndarray, specimen_mask: np.ndarray) -> np.ndarray:
    """Remove isolated noise (< 8 px) from a binary candidate image and close 1-px gaps inside the specimen."""
    # Remove isolated sensor/noise pixels, then join small interruptions without
    # erasing the fine one-pixel crack traces.
    # Label connected regions so tiny isolated noise can be removed.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 8
    keep[0] = False
    binary = keep[labels].astype(np.uint8) * 255
    # Close small gaps so broken crack lines become continuous candidates.
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # Apply the specimen mask one final time and return the crack candidates.
    return cv2.bitwise_and(binary, specimen_mask)


def reflection_mask(lstar: np.ndarray, threshold: float, margin_px: int) -> np.ndarray:
    """Boolean mask of lamp reflections: lightness L* >= ``threshold``, widened by ``margin_px`` pixels."""
    bright = (lstar >= threshold).astype(np.uint8)
    if margin_px > 0 and bright.any():
        size = 2 * margin_px + 1
        bright = cv2.dilate(bright, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    return bright > 0


def detect_cracks_colour(
    delta_e: np.ndarray, specimen_mask: np.ndarray, excluded: np.ndarray, sigma: float, min_excess: float,
) -> np.ndarray:
    """Crack candidates = pixels with an unusually large colour difference to the reference frame.

    ``excluded`` marks lamp reflections: they are ignored when the typical change is estimated and can never
    be candidates, because a reflection that fades produces a huge ΔE that is not a crack.  The threshold is
    the median ΔE of the remaining specimen pixels plus the larger of ``sigma`` robust standard deviations
    (1.4826 x MAD) and ``min_excess``; the uniform drift of the whole surface is therefore not flagged.
    """
    valid = (specimen_mask > 0) & ~excluded
    values = delta_e[valid]
    if values.size == 0:
        return np.zeros_like(specimen_mask)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    threshold = median + max(sigma * 1.4826 * mad, min_excess)
    binary = ((delta_e > threshold) & valid).astype(np.uint8) * 255
    return cv2.bitwise_and(clean_crack_binary(binary, specimen_mask), valid.astype(np.uint8) * 255)


def new_crack_config(method: str, sigma: float, min_excess: float, lstar: float, margin_px: int,
                     reference_lab: np.ndarray) -> dict:
    """Configure outputs, computing the reference reflection mask once when colour is needed."""
    if method not in CRACK_METHOD_CHOICES:
        raise ValueError(f"Unknown crack method: {method}")
    methods = {"both": ["colour", "darkness"],
               "all": ["colour", "darkness", "combined"]}.get(method, [method])
    return {"method": method, "methods": methods, "sigma": sigma, "min_excess": min_excess, "lstar": lstar,
            "margin_px": margin_px,
            "reference_excluded": reflection_mask(reference_lab[:, :, 0], lstar, margin_px)
            if "colour" in methods or "combined" in methods else None}


def crack_config_from_settings(settings: dict, reference_lab: np.ndarray) -> dict:
    """The crack settings saved by the analysis; folders without them were made with the darkness method."""
    saved = settings.get("crack_detection", {})
    return new_crack_config(
        saved.get("method", "darkness"), float(saved.get("sigma", DEFAULT_CRACK_SIGMA)),
        float(saved.get("min_excess_delta_e", DEFAULT_CRACK_MIN_DELTA_E)),
        float(saved.get("reflection_lstar", DEFAULT_REFLECTION_LSTAR)),
        int(saved.get("reflection_margin_px", DEFAULT_REFLECTION_MARGIN_PX)), reference_lab)


def crack_masks_for_frame(
    config: dict, aligned: np.ndarray, lab: np.ndarray, delta_e: np.ndarray, specimen_mask: np.ndarray,
) -> dict:
    """Binary (0/255) crack candidates of one frame, one entry per configured detector (main one first)."""
    methods = config["methods"]
    sources: dict[str, np.ndarray] = {}
    if "colour" in methods or "combined" in methods:
        excluded = config["reference_excluded"] | reflection_mask(
            lab[:, :, 0], config["lstar"], config["margin_px"])
        sources["colour"] = detect_cracks_colour(delta_e, specimen_mask, excluded, config["sigma"],
                                                  config["min_excess"])
    if "darkness" in methods or "combined" in methods:
        sources["darkness"] = detect_cracks(aligned, specimen_mask)
    masks = {}
    for name in methods:
        if name == "combined":
            masks[name] = cv2.bitwise_and(sources["colour"], sources["darkness"])
        else:
            masks[name] = sources[name]
    return masks


def crack_geometry(crack_mask: np.ndarray, specimen_mask: np.ndarray, in_roi: np.ndarray) -> dict:
    """Area, topology and fractal dimension of one crack mask."""
    components, peds, euler = crack_topology_metrics(crack_mask, specimen_mask)
    return {"mask": crack_mask, "area_percent": 100 * float(np.mean((crack_mask > 0)[in_roi])),
            "components": components, "peds": peds, "euler": euler,
            "fractal": box_count_fractal_dimension(crack_mask)}


def box_count_fractal_dimension(binary_mask: np.ndarray) -> float:
    """Estimate a 2D box-counting fractal dimension for a crack map."""
    # Convert every nonzero pixel into a binary crack pixel.
    # At each box size, count boxes containing at least one crack pixel.
    binary = binary_mask > 0
    # Very small masks cannot support a meaningful box-counting fit.
    if binary.size == 0 or np.count_nonzero(binary) < 4:
        return 0.0
    # Read the mask dimensions for the box traversal.
    height, width = binary.shape
    # Use the largest dimension as the upper limit for box sizes.
    max_scale = max(2, min(height, width))
    scales: list[int] = []
    counts: list[int] = []
    scale = 2
    # Repeated 2x2 reductions preserve the original grid, including partial edge boxes.
    while scale <= max_scale:
        binary = np.logical_or.reduceat(binary, np.arange(0, binary.shape[0], 2), axis=0)
        binary = np.logical_or.reduceat(binary, np.arange(0, binary.shape[1], 2), axis=1)
        count = int(np.count_nonzero(binary))
        if count > 0:
            # Keep this scale because it contributes to the logarithmic fit.
            scales.append(scale)
            counts.append(count)
        scale *= 2
    # A line fit needs at least three distinct scales.
    if len(scales) < 3:
        return 0.0
    # Transform scales and counts into logarithmic coordinates.
    # The negative slope of log(box count) versus log(box size) is the estimate.
    x = np.log(np.asarray(scales, dtype=np.float32))
    y = np.log(np.asarray(counts, dtype=np.float32))
    # Fit a straight line and use the negative slope as the dimension estimate.
    slope, _ = np.polyfit(x, y, 1)
    return float(max(0.0, -slope))


def crack_topology_metrics(crack_mask: np.ndarray, specimen_mask: np.ndarray) -> tuple[int, int, float]:
    """Return isolated crack count, ped count, and Euler number N - H for a crack map.

    In this implementation, N is the number of connected crack components and H is
    the number of interior solid blocks (peds) enclosed by cracks.  Border-touching
    regions are excluded from the ped count, because they are not fully bounded by
    cracks within the ROI.
    """
    # Convert crack pixels to one-valued pixels for connected-component analysis.
    # First count connected crack regions; label 0 is the background.
    crack_binary = (crack_mask > 0).astype(np.uint8)
    crack_count = 0
    if np.any(crack_binary):
        # Label every disconnected crack region.
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(crack_binary, connectivity=8)
        # Exclude label zero because it represents the background.
        crack_count = max(0, num_labels - 1)

    # Keep specimen pixels that are not part of the crack mask.
    # Then find solid regions enclosed by cracks, ignoring regions touching the image border.
    specimen_binary = (specimen_mask > 0).astype(np.uint8)
    background = (specimen_binary > 0) & (crack_binary == 0)
    ped_count = 0
    if np.any(background):
        # Label the solid regions between cracks.
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(background.astype(np.uint8), connectivity=8)
        # Prepare a Boolean image representing the outer image border.
        border_mask = np.zeros_like(background, dtype=bool)
        border_mask[0, :] = True
        border_mask[-1, :] = True
        border_mask[:, 0] = True
        border_mask[:, -1] = True
        border_labels = set(np.unique(labels[border_mask & background]))
        # Inspect each solid region and exclude regions touching the border.
        for label in range(1, num_labels):
            if label in border_labels:
                continue
            if stats[label, cv2.CC_STAT_AREA] > 0:
                ped_count += 1

    # Calculate the requested crack-components-minus-peds value.
    euler_number = crack_count - ped_count
    return crack_count, ped_count, float(euler_number)


def equivalent_strain(flow: np.ndarray, max_step: float) -> tuple[np.ndarray, np.ndarray]:
    """Return a small-strain-like scalar and a validity mask for a flow field."""
    # Smooth the displacement vectors before differentiating them to reduce noise.
    u = cv2.GaussianBlur(flow[:, :, 0], (0, 0), 1.2)
    # Smooth the vertical displacement field.
    v = cv2.GaussianBlur(flow[:, :, 1], (0, 0), 1.2)
    # Differentiate horizontal displacement along the horizontal direction.
    exx = cv2.Sobel(u, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    # Differentiate vertical displacement along the vertical direction.
    eyy = cv2.Sobel(v, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    # Combine the two cross-direction derivatives into shear strain.
    exy = 0.5 * (
        cv2.Sobel(u, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        + cv2.Sobel(v, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    )
    # Combine normal and shear components into one non-negative indicator.
    strain = np.sqrt(exx * exx + eyy * eyy + 2.0 * exy * exy)
    # Measure the total displacement represented by each flow vector.
    magnitude = np.hypot(flow[:, :, 0], flow[:, :, 1])
    # Reject non-finite strain and implausibly large motion steps.
    valid = np.isfinite(strain) & (magnitude <= max_step)
    return strain.astype(np.float32), valid


def robust_ceiling(values: np.ndarray, mask: np.ndarray) -> Optional[float]:
    """99th-percentile display ceiling of the positive map inside the mask; None when there is nothing to show."""
    valid_values = values[mask > 0]
    if valid_values.size == 0 or float(np.max(valid_values)) <= 0:
        return None
    return max(float(np.percentile(valid_values, 99.0)), 1e-8)


def heat_overlay(
    base: np.ndarray, values: np.ndarray, mask: np.ndarray, alpha: float = 0.52,
    ceiling: Optional[float] = None, return_ceiling: bool = False,
    palette: Optional[np.ndarray] = None,
):
    """Overlay a robustly normalised turbo heatmap on a BGR image.

    ``ceiling`` may be supplied to keep the same colour scale across a video. With ``return_ceiling`` the
    colour-scale ceiling is returned too, so a scale bar can show what the brightest colour stands for.
    """
    # Percentile scaling prevents a few extreme pixels from hiding the rest of the map.
    result = base.copy()
    if ceiling is None:
        ceiling = robust_ceiling(values, mask)
    if ceiling is None:
        return (result, None) if return_ceiling else result
    # Map scalar values to the 0-1 interval used by the colour map.
    normalized = np.clip(values / ceiling, 0, 1)
    # Convert the normalised scalar array into Turbo BGR colours.
    colours = cv2.applyColorMap((normalized * 255).astype(np.uint8),
                                cv2.COLORMAP_TURBO if palette is None else palette)
    # Display positive values only inside the selected mask.
    active = (mask > 0) & (values > 0)
    if np.any(active):
        result[active] = cv2.addWeighted(result[active], 1.0 - alpha, colours[active], alpha, 0)
    return (result, ceiling) if return_ceiling else result


def add_scale_bar(panel: np.ndarray, ceiling: Optional[float], unit: str,
                  palette: Optional[np.ndarray] = None) -> np.ndarray:
    """Append a vertical turbo colour bar in a separate band beside the heat map.

    The bar spans 0 (bottom) to the display ceiling (top); everything at or above the ceiling has the top
    colour, which is why the top tick is written with ">=".
    """
    height, width = panel.shape[:2]
    bar_height = max(1, min(int(height * 0.55), height - 1))
    bar_width = 16
    labels = [f"{'>=' if step == 4 else ''}{ceiling * step / 4:.3g}" for step in range(5)] if ceiling is not None else ["no change"]
    text_width = max(cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0] for text in [unit, *labels])
    box_width = max(92, text_width + 40)
    panel = cv2.copyMakeBorder(panel, 0, 0, 0, box_width, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    left = width
    top = (height - bar_height) // 2
    cv2.putText(panel, unit, (left + 6, max(10, top - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    if ceiling is None:
        cv2.putText(panel, "no change", (left + 6, top + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1,
                    cv2.LINE_AA)
        return panel
    gradient = np.linspace(255, 0, bar_height).astype(np.uint8).reshape(-1, 1)
    colours = cv2.applyColorMap(np.repeat(gradient, bar_width, axis=1),
                                cv2.COLORMAP_TURBO if palette is None else palette)
    panel[top:top + bar_height, left + 6:left + 6 + bar_width] = colours
    for step in range(5):
        fraction = step / 4
        y = top + bar_height - 1 - round(fraction * (bar_height - 1))
        cv2.line(panel, (left + 6 + bar_width, y), (left + 12 + bar_width, y), (255, 255, 255), 1)
        text = labels[step]
        cv2.putText(panel, text, (left + 16 + bar_width, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def fit_pair(left: np.ndarray, right: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Fit panels side by side without changing their aspect ratios."""
    width, height = size
    half = width // 2
    common_width = max(left.shape[1], right.shape[1])
    common_height = max(left.shape[0], right.shape[0])
    scale = min(half / common_width, height / common_height)
    fitted_width = max(1, min(half, int(round(common_width * scale))))
    fitted_height = max(1, min(height, int(round(common_height * scale))))
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for index, panel in enumerate((left, right)):
        padded = cv2.copyMakeBorder(panel, 0, common_height - panel.shape[0], 0,
                                    common_width - panel.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0))
        resized = cv2.resize(padded, (fitted_width, fitted_height), interpolation=cv2.INTER_AREA)
        x = index * half + (half - fitted_width) // 2
        y = (height - fitted_height) // 2
        frame[y:y + fitted_height, x:x + fitted_width] = resized
    return frame


@dataclass(frozen=True)
class VideoPresentation:
    crop: Optional[tuple[int, int, int, int]] = None
    left_caption: str = ""
    right_caption: str = ""
    crack_colour: tuple[int, int, int] = (255, 255, 0)


def crop_video_image(image: np.ndarray, presentation: Optional[VideoPresentation]) -> np.ndarray:
    if presentation is None or presentation.crop is None:
        return image
    x0, x1, y0, y1 = presentation.crop
    height, width = image.shape[:2]
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"Video crop must lie within the working image ({width} x {height}).")
    return image[y0:y1, x0:x1]


def compose_crack_frame(
    size: tuple[int, int], aligned: np.ndarray, crack_mask: np.ndarray, strain: np.ndarray,
    specimen_mask: np.ndarray, title: str, subtitle: str, ceiling: Optional[float] = None,
    palette: Optional[np.ndarray] = None, scale_label: Optional[str] = None,
    presentation: Optional[VideoPresentation] = None,
) -> np.ndarray:
    """One frame of crack_timelapse.mp4: crack candidates (left) and cumulative strain with scale bar (right)."""
    aligned, crack_mask, strain, specimen_mask = (
        crop_video_image(value, presentation) for value in (aligned, crack_mask, strain, specimen_mask))
    mark = presentation.crack_colour if presentation else (255, 255, 0)
    if presentation and presentation.left_caption:
        title = f"{presentation.left_caption} | {title}"
    if mark != (255, 255, 0):
        subtitle = subtitle.replace("cyan = crack candidates", "marked colour = crack candidates")
    observation = label_panel(add_crack_colour(aligned, crack_mask, mark), title, subtitle)
    overlay, ceiling = heat_overlay(aligned, strain, specimen_mask, ceiling=ceiling, return_ceiling=True,
                                    palette=palette)
    strain_title = "Relative cumulative apparent strain"
    if presentation and presentation.right_caption:
        strain_title = f"{presentation.right_caption} | {strain_title}"
    strain_panel = label_panel(overlay, strain_title,
                               "Fixed colour scale for the entire video")
    bar_args = (strain_panel, ceiling, scale_label or "strain [-]")
    return fit_pair(observation, add_scale_bar(*bar_args, palette) if palette is not None
                    else add_scale_bar(*bar_args), size)


def compose_crack_methods_frame(
    size: tuple[int, int], aligned: np.ndarray, colour_mask: np.ndarray, darkness_mask: np.ndarray,
    title: str, subtitle: str,
    presentation: Optional[VideoPresentation] = None,
) -> np.ndarray:
    """One frame of crack_methods_timelapse.mp4: the colour method (left) beside the darkness method (right)."""
    aligned, colour_mask, darkness_mask = (
        crop_video_image(value, presentation) for value in (aligned, colour_mask, darkness_mask))
    mark = presentation.crack_colour if presentation else (255, 255, 0)
    if mark != (255, 255, 0):
        subtitle = subtitle.replace("cyan = crack candidates", "marked colour = crack candidates")
    left_caption = (f"{presentation.left_caption} | Colour method" if presentation and presentation.left_caption
                    else "Colour method")
    right_caption = (f"{presentation.right_caption} | Darkness method" if presentation and presentation.right_caption
                     else "Darkness method")
    left = label_panel(add_crack_colour(aligned, colour_mask, mark), left_caption + ": " + title, subtitle)
    right = label_panel(add_crack_colour(aligned, darkness_mask, mark), right_caption + ": " + title, subtitle)
    return fit_pair(left, right, size)


def compose_colour_frame(
    size: tuple[int, int], aligned: np.ndarray, title: str, start_text: str, values: np.ndarray,
    specimen_mask: np.ndarray, right_title: str, right_subtitle: str, unit: str,
    ceiling: Optional[float] = None,
    palette: Optional[np.ndarray] = None, scale_label: Optional[str] = None,
    presentation: Optional[VideoPresentation] = None,
) -> np.ndarray:
    """One frame of a colour video: the photograph (left) and a heat map of ``values`` with scale bar (right)."""
    aligned, values, specimen_mask = (
        crop_video_image(value, presentation) for value in (aligned, values, specimen_mask))
    if presentation and presentation.left_caption:
        title = f"{presentation.left_caption} | {title}"
    if presentation and presentation.right_caption:
        right_title = f"{presentation.right_caption} | {right_title}"
    left = label_panel(aligned, title, start_text)
    overlay, ceiling = heat_overlay(aligned, values, specimen_mask, ceiling=ceiling, return_ceiling=True,
                                    palette=palette)
    right = label_panel(overlay, right_title, right_subtitle)
    bar_args = (right, ceiling, scale_label or unit)
    return fit_pair(left, add_scale_bar(*bar_args, palette) if palette is not None
                    else add_scale_bar(*bar_args), size)


class VideoSink:
    """MP4 writer fed by a background thread, so composing and encoding frames overlap the analysis.

    ``submit(compose, *arguments)`` queues one frame; the thread calls ``compose(*arguments)`` (which must
    return a BGR frame of the video size) and writes it.  Frames are written in submission order.  Arguments
    must not be modified afterwards (the caller passes copies).  A failure in the thread is re-raised by the
    next ``submit`` or by ``close``.
    """

    def __init__(self, path: Path, fps: float, size: tuple[int, int]) -> None:
        self.size = size
        self._writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self._writer.isOpened():
            raise RuntimeError(f"Could not create MP4 {path}. Try a different OpenCV/FFmpeg installation.")
        self._queue: queue.Queue = queue.Queue(maxsize=4)
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            if self._error is not None:
                continue
            try:
                compose, arguments = item
                self._writer.write(compose(*arguments))
            except BaseException as error:  # reported to the producer
                self._error = error

    def submit(self, compose: Callable[..., np.ndarray], *arguments) -> None:
        if self._error is not None:
            raise self._error
        self._queue.put((compose, arguments))

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()
        self._writer.release()
        if self._error is not None:
            raise self._error


def label_panel(image: np.ndarray, line1: str, line2: str) -> np.ndarray:
    """Add a readable black title strip to one video panel."""
    panel = cv2.copyMakeBorder(image, 64, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    for text, y, preferred in ((line1, 25, 0.62), (line2, 50, 0.52)):
        text_width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, preferred, 1)[0][0]
        scale = preferred * min(1.0, max(1, panel.shape[1] - 8) / max(1, text_width))
        cv2.putText(panel, text, (4, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def limit_working_shape(width: int, height: int, max_pixels: int = 900_000) -> tuple[int, int]:
    """Keep the analysis framebuffer within a safe memory budget for large photo sequences."""
    if width <= 0 or height <= 0:
        return max(2, width), max(2, height)
    if width * height <= max_pixels:
        return width, height
    scale = (max_pixels / (width * height)) ** 0.5
    return max(2, int(round(width * scale))), max(2, int(round(height * scale)))


def limit_video_shape(width: int, height: int, max_pixels: int = 1_000_000) -> tuple[int, int]:
    """Keep MP4 frames within a safe memory footprint for long photo sequences."""
    if width <= 0 or height <= 0:
        return max(2, width), max(2, height)
    if width * height <= max_pixels:
        return width, height
    scale = (max_pixels / (width * height)) ** 0.5
    return max(2, int(round(width * scale))), max(2, int(round(height * scale)))


def add_crack_colour(image: np.ndarray, crack_mask: np.ndarray,
                     colour: tuple[int, int, int] = (255, 255, 0)) -> np.ndarray:
    """Copy an image and mark detected crack pixels in cyan."""
    result = image.copy()
    # Convert the 8-bit crack mask into a Boolean index array.
    crack_pixels = crack_mask > 0
    # Mark crack candidates cyan; OpenCV stores colours as BGR.
    result[crack_pixels] = colour
    return result


def colour_magnitudes(
    aligned: np.ndarray, lab: np.ndarray, delta_e: np.ndarray, in_roi: np.ndarray
) -> dict[str, np.ndarray]:
    """Return the specimen-pixel values of every colour magnitude as 1-D arrays."""
    hsv = cv2.cvtColor(aligned, cv2.COLOR_BGR2HSV)
    return {
        "L_star": lab[:, :, 0][in_roi],
        "a_star": lab[:, :, 1][in_roi],
        "b_star": lab[:, :, 2][in_roi],
        "delta_E76": delta_e[in_roi],
        "red": aligned[:, :, 2][in_roi],
        "green": aligned[:, :, 1][in_roi],
        "blue": aligned[:, :, 0][in_roi],
        "hue": hsv[:, :, 0][in_roi],
        "saturation": hsv[:, :, 1][in_roi],
        "value": hsv[:, :, 2][in_roi],
    }


def accumulate_colour_step(
    cumulative: np.ndarray, step: np.ndarray, in_roi: np.ndarray, minimum: float
) -> int:
    """Accumulate qualifying specimen-pixel changes and return the number below the threshold."""
    accepted = in_roi & (step >= minimum)
    if (cumulative.dtype == np.float32 and step.dtype == np.float32 and cumulative.ndim == 2
            and cumulative.shape == step.shape == accepted.shape and cumulative.flags.c_contiguous):
        cv2.add(cumulative, step, dst=cumulative, mask=accepted.view(np.uint8))
    else:
        cumulative[accepted] += step[accepted]
    return int(np.count_nonzero(in_roi & (step < minimum)))


def distribution_moments(values: np.ndarray) -> tuple[float, float, float, float]:
    """Mean, standard deviation, skewness and excess kurtosis of a sample."""
    values = values.astype(np.float64)
    mean = float(values.mean())
    std = float(values.std())
    if std < 1e-12:
        return mean, std, 0.0, 0.0
    standardised = (values - mean) / std
    return mean, std, float(np.mean(standardised**3)), float(np.mean(standardised**4) - 3.0)


def _evolution_row(index: int, ctx: dict) -> dict[str, np.ndarray]:
    """Histogram counts of one frame on the fixed observed ranges (second histogram pass)."""
    frame_path, reference = ctx["paths"][index], ctx["reference"]
    transforms, digests = ctx["transforms"], ctx["digests"]
    if index == 0:
        aligned = reference
    else:
        current = resize_to_working(read_bgr(Path(frame_path)), reference.shape[:2])
        if transforms is None or digests is None:
            aligned, _ = align_to_reference(
                ctx["reference_registration"], current, registration_gray(current), ctx["registration_mask"]
            )
        else:
            if hashlib.sha256(current).digest() != digests[index]:
                raise RuntimeError(f"Source image changed between analysis passes: {frame_path}")
            warp = transforms[index]
            aligned = current.copy() if warp is None else cv2.warpAffine(
                current, warp, (current.shape[1], current.shape[0]),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
    lab = bgr_to_cielab(aligned)
    delta_e = delta_e76(lab, ctx["reference_lab"])
    row = {}
    for key, values in colour_magnitudes(aligned, lab, delta_e, ctx["in_roi"]).items():
        row[key] = np.histogram(values, bins=ctx["edges"][key])[0]
        if row[key].sum() != values.size:
            raise RuntimeError(
                f"Histogram values for {key} in frame {index} fell outside the observed range; "
                "the source images or registration may have changed between passes."
            )
    return row


# Context of the worker processes of the second histogram pass (set once per process by the initializer).
_EVOLUTION_CONTEXT: dict = {}


def _init_evolution_worker(ctx: dict) -> None:
    _EVOLUTION_CONTEXT.clear()
    _EVOLUTION_CONTEXT.update(ctx)
    cv2.setNumThreads(1)


def _evolution_chunk(start: int, stop: int) -> list[dict[str, np.ndarray]]:
    return [_evolution_row(index, _EVOLUTION_CONTEXT) for index in range(start, stop)]


def ordered_chunks(count: int, workers: int, worker: Callable, initializer: Callable, context: dict,
                   chunk: int):
    """Yield ``worker(start, stop)`` results for consecutive index chunks in order.

    With ``workers`` > 1 the chunks are computed by that many processes (bounded window of chunks in flight,
    so memory stays small); with 1 they are computed in this process.  Order and values are identical.
    """
    ranges = [(start, min(start + chunk, count)) for start in range(0, count, chunk)]
    if workers <= 1:
        initializer(context)
        for start, stop in ranges:
            yield worker(start, stop)
        return
    with ProcessPoolExecutor(max_workers=workers, initializer=initializer, initargs=(context,)) as pool:
        pending: deque = deque()
        queued = iter(ranges)
        try:
            for _ in range(workers + 2):
                item = next(queued, None)
                if item is not None:
                    pending.append(pool.submit(worker, *item))
            while pending:
                result = pending.popleft().result()
                item = next(queued, None)
                if item is not None:
                    pending.append(pool.submit(worker, *item))
                yield result
        finally:
            for future in pending:
                future.cancel()


def histogram_evolution_counts(
    frames: list[FrameInfo], reference: np.ndarray, reference_registration: np.ndarray,
    registration_mask: np.ndarray, reference_lab: np.ndarray, in_roi: np.ndarray,
    ranges: dict[str, tuple[float, float]], bins: int,
    transforms: Optional[list[Optional[np.ndarray]]] = None,
    frame_digests: Optional[list[bytes]] = None,
    show_progress: bool = False,
    workers: int = 1,
) -> dict[str, np.ndarray]:
    """Recalculate histogram counts on fixed, observed per-magnitude ranges.

    The frames are independent, so ``workers`` processes can each handle a share of them; the counts do not
    depend on the number of workers.
    """
    if (transforms is None) != (frame_digests is None):
        raise ValueError("Both registration transforms and frame digests are required.")
    if transforms is not None and frame_digests is not None:
        if len(transforms) != len(frames) or len(frame_digests) != len(frames):
            raise ValueError("Registration cache must contain one entry per frame.")
    counts = {key: np.zeros((len(frames), bins), dtype=np.int64) for key, _, _, _ in HISTOGRAM_MAGNITUDES}
    edges = {}
    for key, (low, high) in ranges.items():
        if low == high:
            low, high = low - 0.5, high + 0.5
        edges[key] = np.linspace(low, high, bins + 1)
    context = {
        "paths": [str(frame.path) for frame in frames], "reference": reference,
        "reference_registration": reference_registration, "registration_mask": registration_mask,
        "reference_lab": reference_lab, "in_roi": in_roi, "edges": edges,
        "transforms": transforms, "digests": frame_digests,
    }
    bar = Progress("Histogram pass", len(frames)) if show_progress else None
    index = 0
    for rows in ordered_chunks(len(frames), workers, _evolution_chunk, _init_evolution_worker, context, 8):
        for row in rows:
            for key, values in row.items():
                counts[key][index] = values
            index += 1
            if bar:
                bar.update(detail=frames[index - 1].path.name)
    if bar:
        bar.close()
    return counts


def _aligned_frame(index: int, ctx: dict) -> tuple[np.ndarray, float, Optional[np.ndarray], bytes]:
    """Load one frame and register it to the reference: (aligned image, ECC score, warp, SHA-256 of the source)."""
    reference = ctx["reference"]
    if index == 0:
        return reference.copy(), 1.0, None, hashlib.sha256(reference).digest()
    current = resize_to_working(read_bgr(Path(ctx["paths"][index])), reference.shape[:2])
    transforms: list[Optional[np.ndarray]] = []
    aligned, ecc = align_to_reference(
        ctx["reference_registration"], current, registration_gray(current), ctx["registration_mask"], transforms
    )
    return aligned, ecc, transforms[0], hashlib.sha256(current).digest()


def optical_flow_step(
    previous_gray: np.ndarray, current_gray: np.ndarray, specimen_mask: np.ndarray, max_step: float,
    max_strain: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Farnebäck flow between two frames -> (clipped step strain, valid-pixel mask, flow u and v of valid pixels)."""
    flow = cv2.calcOpticalFlowFarneback(
        previous_gray, current_gray, None,
        pyr_scale=0.5, levels=4, winsize=31, iterations=4, poly_n=7, poly_sigma=1.5, flags=0,
    )
    # Convert motion gradients to strain, reject implausible jumps and clip extreme values.
    step_strain, valid_flow = equivalent_strain(flow, max_step)
    valid_flow &= specimen_mask > 0
    step_strain[~valid_flow] = 0
    np.minimum(step_strain, max_strain, out=step_strain)
    return step_strain, valid_flow, flow[:, :, 0][valid_flow], flow[:, :, 1][valid_flow]


def new_lag_states(
    lag_settings: list[tuple[int, float]], base_lab: np.ndarray, count: int, histogram_bins: int = 64,
) -> list[dict]:
    """Fresh state of every frame-lag analysis, including cumulative maps and per-frame records."""
    keys = crack_plots.lag_result_keys(lag_settings)
    history = deque(maxlen=max((lag for lag, _ in lag_settings), default=0))
    return [
        {"lag": lag, "key": key, "threshold": threshold, "base": base_lab, "history": history,
         "cumulative": np.zeros(base_lab.shape[:2], np.float32),
         "mean": np.zeros(count), "step_mean": [""] * count, "rejected": [""] * count,
         "delta_e_histogram": np.zeros((count, histogram_bins), dtype=np.int64),
         "histogram_source_frame": np.full(count, -1, dtype=np.int32), "current_mean": 0.0}
        for key, (lag, threshold) in zip(keys, lag_settings)
    ]


def advance_lag_states(states: list[dict], index: int, lab: Optional[np.ndarray], in_roi: np.ndarray,
                       specimen_mask: np.ndarray) -> None:
    """Compare each frame with the frame ``lag`` positions earlier, using shared ROI history."""
    if not states:
        return
    if lab is None:
        if index != 0:
            raise ValueError(f"Missing Lab image for lag analysis at frame {index}.")
        lab = states[0]["base"]
    current = lab[in_roi]
    history = states[0]["history"]
    steps = {}
    step_data = {}
    histograms = {}
    for state in states:
        if index >= state["lag"]:
            lag = state["lag"]
            if lag not in steps:
                lag_step = np.zeros(in_roi.shape, dtype=np.float32)
                roi_step = np.asarray(np.linalg.norm(current - history[-lag], axis=1), dtype=np.float32)
                lag_step[in_roi] = roi_step
                steps[lag] = lag_step
                step_data[lag] = (float(np.mean(roi_step)), roi_step)
            lag_step = steps[lag]
            state["rejected"][index] = accumulate_colour_step(state["cumulative"], lag_step, in_roi, state["threshold"])
            step_mean, roi_step = step_data[lag]
            bins = state["delta_e_histogram"].shape[1]
            histogram_key = (lag, bins)
            if histogram_key not in histograms:
                histograms[histogram_key] = crack_plots.delta_e_histogram_counts(roi_step, bins)
            state["step_mean"][index] = step_mean
            state["delta_e_histogram"][index] = histograms[histogram_key]
            state["histogram_source_frame"][index] = index
            state["current_mean"] = float(np.mean(state["cumulative"][in_roi]))
        state["mean"][index] = state["current_mean"]
    history.append(current)


def overlay_title(label: str, elapsed: list[float], index: int, count: int) -> str:
    return f"{label} | {format_elapsed(elapsed[index])} elapsed | frame {index + 1}/{count}"


def queue_colour_videos(
    sinks: dict[str, "VideoSink"], size: tuple[int, int], aligned: np.ndarray, title: str, start_text: str,
    final_delta_e: Optional[np.ndarray], cumulative: np.ndarray, threshold: float, lag_states: list[dict],
    specimen_mask: np.ndarray, ceilings: dict[str, float],
    palette: Optional[np.ndarray] = None, scale_label: Optional[str] = None,
    presentation: Optional[VideoPresentation] = None,
) -> None:
    """Queue this frame in every colour video present in ``sinks`` (maps are copied: accumulation continues)."""
    in_roi = specimen_mask > 0
    left = (aligned, title, start_text)
    style = ((palette, scale_label, presentation) if presentation is not None
             else (palette, scale_label) if palette is not None or scale_label is not None else ())
    if "colour_timelapse" in sinks:
        if final_delta_e is None:
            raise ValueError("The colour-difference video requires per-frame colour differences.")
        mean_delta_e = float(np.mean(final_delta_e[in_roi]))
        sinks["colour_timelapse"].submit(
            compose_colour_frame, size, *left, final_delta_e, specimen_mask,
            "Colour difference from the first frame", f"mean ΔE*ab (CIE76) = {mean_delta_e:.2f}", "dE*ab",
            ceilings["colour_timelapse"], *style)
    if "cumulative_colour_timelapse" in sinks:
        cumulative_mean = float(np.mean(cumulative[in_roi]))
        sinks["cumulative_colour_timelapse"].submit(
            compose_colour_frame, size, *left, cumulative.copy(), specimen_mask,
            "Cumulative frame-to-frame colour change",
            f"mean = {cumulative_mean:.2f} | steps >= {threshold:g} | fixed scale", "dE*ab",
            ceilings["cumulative_colour_timelapse"], *style)
    for state in lag_states:
        name = f"cumulative_colour_{state['key']}_timelapse"
        if name in sinks:
            sinks[name].submit(
                compose_colour_frame, size, *left, state["cumulative"].copy(), specimen_mask,
                f"Cumulative colour change, lag {state['lag']} frame{'s' if state['lag'] != 1 else ''}",
                f"mean = {state['current_mean']:.2f} | steps >= {state['threshold']:g} | overlapping",
                "dE*ab", ceilings[name], *style)


def _measure_frame(
    index: int, ctx: dict, aligned: np.ndarray, ecc: float, warp: Optional[np.ndarray], digest: bytes,
    previous_flow_gray: np.ndarray, previous_lab: np.ndarray,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Every measurement of one frame that does not depend on the accumulated history.

    Returns the measurements, this frame's flow-grey image and its Lab image (inputs of the next frame).
    The accumulation over time (strain, displacement, colour steps, emergence) is done by the caller in
    frame order, so the final numbers do not depend on how frames are shared between processes.
    """
    specimen_mask, in_roi = ctx["specimen_mask"], ctx["in_roi"]
    height, width = specimen_mask.shape
    current_flow_gray = flow_gray(aligned)
    step_strain = np.zeros((height, width), dtype=np.float32)
    valid_flow = np.zeros((height, width), dtype=bool)
    flow_u = flow_v = None
    if index > 0:
        step_strain, valid_flow, flow_u, flow_v = optical_flow_step(
            previous_flow_gray, current_flow_gray, specimen_mask, ctx["max_step_displacement"],
            ctx["max_step_strain"])

    current_lab = bgr_to_cielab(aligned)
    colour_difference = current_lab - ctx["reference_lab"]
    final_delta_e = delta_e76(current_lab, ctx["reference_lab"])
    # The colour detector needs the colour difference, so cracks are detected after it is computed.
    masks = crack_masks_for_frame(ctx["crack"], aligned, current_lab, final_delta_e, specimen_mask)
    geometries = {name: crack_geometry(mask, specimen_mask, in_roi) for name, mask in masks.items()}
    main_crack = next(iter(geometries.values()))
    crack_mask = main_crack["mask"]
    crack_components, ped_components = main_crack["components"], main_crack["peds"]
    euler_number, fractal_dimension = main_crack["euler"], main_crack["fractal"]
    frame_to_frame = delta_e76(current_lab, previous_lab) if index > 0 else None
    mean_lab = np.mean(current_lab[in_roi], axis=0)
    surroundings_values = final_delta_e[ctx["surroundings"]]
    surroundings_mask = ctx["surroundings"]

    histograms, ranges, moments = {}, {}, {}
    for key, values in colour_magnitudes(aligned, current_lab, final_delta_e, in_roi).items():
        _, _, low, high = next(m for m in HISTOGRAM_MAGNITUDES if m[0] == key)
        ranges[key] = (float(values.min()), float(values.max()))
        histograms[key] = np.histogram(
            np.clip(values, low, np.nextafter(high, low)), bins=ctx["histogram_bins"], range=(low, high)
        )[0]
        mean_v, std_v, skew_v, kurt_v = distribution_moments(values)
        moments.update({f"{key}_mean": mean_v, f"{key}_std": std_v,
                        f"{key}_skewness": skew_v, f"{key}_excess_kurtosis": kurt_v})

    result = {
        "index": index, "digest": digest, "warp": warp, "ecc": ecc, "aligned": aligned,
        "step_strain": step_strain, "valid_flow": valid_flow, "flow_u": flow_u, "flow_v": flow_v,
        "crack_mask": crack_mask, "crack_area_percent": main_crack["area_percent"],
        "crack_geometries": geometries,
        "crack_components": crack_components, "ped_components": ped_components,
        "euler_number": euler_number, "fractal_dimension": fractal_dimension,
        "final_delta_e": final_delta_e,
        "final_delta_lstar": colour_difference[:, :, 0] if index == ctx["last_index"] else None,
        "frame_to_frame": frame_to_frame,
        "lab": current_lab if index in ctx["checkpoints"] else None,
        "mean_lab": mean_lab,
        "mean_delta_e": float(np.mean(final_delta_e[in_roi])),
        "median_delta_e": float(np.median(final_delta_e[in_roi])),
        "p95_delta_e": float(np.percentile(final_delta_e[in_roi], 95)),
        "mean_dl": float(np.mean(colour_difference[:, :, 0][in_roi])),
        "mean_da": float(np.mean(colour_difference[:, :, 1][in_roi])),
        "mean_db": float(np.mean(colour_difference[:, :, 2][in_roi])),
        "mean_step_strain": float(np.mean(step_strain[in_roi])),
        "valid_flow_percent": 100 * float(np.mean(valid_flow[in_roi])),
        "radial": radial_profile(final_delta_e, specimen_mask, ctx["radial_bin"], ctx["radial_bins"]),
        "real": real_colour.frame_real_colour(
            aligned, current_lab, in_roi, ctx["radial_bin"], ctx["radial_bins"], ctx["sector_bin"],
            ctx["sector_count"]),
        "surroundings": (
            float(np.mean(surroundings_values)), float(np.percentile(surroundings_values, 99)),
            float(np.mean(colour_difference[:, :, 0][surroundings_mask])),
            float(np.mean(colour_difference[:, :, 1][surroundings_mask])),
            float(np.mean(colour_difference[:, :, 2][surroundings_mask])),
        ),
        "histograms": histograms, "ranges": ranges, "moments": moments,
    }
    return result, current_flow_gray, current_lab


# Context of the frame-analysis worker processes (set once per process by the initializer).
_FRAME_CONTEXT: dict = {}


def _init_frame_worker(ctx: dict) -> None:
    _FRAME_CONTEXT.clear()
    _FRAME_CONTEXT.update(ctx)
    # One OpenCV thread per worker: the parallelism is across frames, and oversubscribed threads only slow it.
    if ctx["workers"] > 1:
        cv2.setNumThreads(1)


def _frame_chunk(start: int, stop: int) -> list[dict]:
    """Measure frames ``start`` .. ``stop - 1``; the frame before ``start`` is re-registered for the flow."""
    ctx = _FRAME_CONTEXT
    if start == 0:
        previous_flow_gray, previous_lab = flow_gray(ctx["reference"]), ctx["reference_lab"]
    else:
        previous, _, _, _ = _aligned_frame(start - 1, ctx)
        previous_flow_gray, previous_lab = flow_gray(previous), bgr_to_cielab(previous)
    results = []
    for index in range(start, stop):
        aligned, ecc, warp, digest = _aligned_frame(index, ctx)
        result, previous_flow_gray, previous_lab = _measure_frame(
            index, ctx, aligned, ecc, warp, digest, previous_flow_gray, previous_lab)
        results.append(result)
    return results


# Frames per worker task; each task re-registers the frame before its first one for the optical flow.
FRAME_CHUNK = 3


def measured_frames(count: int, workers: int, context: dict):
    """Yield the per-frame measurements of ``_measure_frame`` in frame order (see ``ordered_chunks``)."""
    for chunk in ordered_chunks(count, workers, _frame_chunk, _init_frame_worker, context, FRAME_CHUNK):
        yield from chunk


# Context of the overlay re-rendering workers (set once per process by the initializer).
_OVERLAY_CONTEXT: dict = {}


def _init_overlay_worker(ctx: dict) -> None:
    _OVERLAY_CONTEXT.clear()
    _OVERLAY_CONTEXT.update(ctx)
    if ctx["workers"] > 1:
        cv2.setNumThreads(1)


def _overlay_aligned(index: int, ctx: dict) -> np.ndarray:
    """The registered frame ``index``, using the registration saved by the analysis (no ECC) when available."""
    reference = ctx["reference"]
    if index == 0:
        return reference.copy()
    current = resize_to_working(read_bgr(Path(ctx["paths"][index])), reference.shape[:2])
    warps = ctx["warps"]
    if warps is None:
        # Old results without saved registration: repeat the ECC registration.
        return align_to_reference(
            ctx["reference_registration"], current, registration_gray(current), ctx["registration_mask"])[0]
    if np.isnan(warps[index]).any():
        # Registration had failed in the original analysis; that run kept the unaligned frame.
        return current.copy()
    return cv2.warpAffine(
        current, warps[index], (current.shape[1], current.shape[0]),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def _overlay_chunk(start: int, stop: int) -> list[dict]:
    """What the overlay videos need for frames ``start`` .. ``stop - 1``: the registered photo, colour
    differences (always) and the crack mask and step strain (only when the crack video is wanted)."""
    ctx = _OVERLAY_CONTEXT
    previous = _overlay_aligned(start - 1, ctx) if start > 0 else ctx["reference"]
    previous_lab = bgr_to_cielab(previous)
    previous_gray = flow_gray(previous) if ctx["want_crack"] else None
    results = []
    for index in range(start, stop):
        aligned = _overlay_aligned(index, ctx)
        lab = bgr_to_cielab(aligned)
        item = {
            "aligned": aligned,
            "lab": lab if index in ctx["checkpoints"] else None,
        }
        if ctx["need_final_delta_e"]:
            item["final_delta_e"] = delta_e76(lab, ctx["reference_lab"])
        if ctx["need_frame_to_frame"] and index > 0:
            item["frame_to_frame"] = delta_e76(lab, previous_lab)
        previous_lab = lab
        if ctx["want_crack"]:
            final_delta_e = item["final_delta_e"]
            gray = flow_gray(aligned)
            item["step_strain"] = (
                optical_flow_step(previous_gray, gray, ctx["specimen_mask"], ctx["max_step_displacement"],
                                  ctx["max_step_strain"])[0] if index > 0 else None)
            masks = crack_masks_for_frame(ctx["crack"], aligned, lab, final_delta_e, ctx["specimen_mask"])
            item["crack_mask"] = next(iter(masks.values()))
            item["crack_masks"] = masks
            previous_gray = gray
        results.append(item)
    return results


def video_ceilings(
    data: dict, computed: dict, colour_max: Optional[float], cumulative_max: Optional[float],
    strain_max: Optional[float],
) -> dict[str, float]:
    """Choose one fixed ceiling per video from the full-sequence maps or explicit overrides."""
    mask = data["mask"]
    def ceiling(values: np.ndarray, override: Optional[float]) -> float:
        if override is not None:
            return override
        automatic = robust_ceiling(values, mask)
        return automatic if automatic is not None else 1.0
    result = {
        "crack_timelapse": ceiling(data["strain"], strain_max),
        "colour_timelapse": ceiling(data["max_frame_delta_e"], colour_max),
        "cumulative_colour_timelapse": ceiling(computed["cumulative"], cumulative_max),
    }
    for state in computed["lag_states"]:
        result[f"cumulative_colour_{state['key']}_timelapse"] = ceiling(state["cumulative"], cumulative_max)
    return result


def rerender_from_photos(
    folder: Path, data: dict, rows: list[dict], settings: dict, photos: Path, min_step: float,
    lag_settings: list[tuple[int, float]], video_names: set, workers: int, fps: float,
    elapsed: list[float], start: Optional[datetime], ceilings: Optional[dict[str, float]] = None,
    palette: Optional[np.ndarray] = None, scale_label: Optional[str] = None,
    selected_video: Optional[str] = None,
    presentation: Optional[VideoPresentation] = None,
    display_count: Optional[int] = None,
    lag_key_filter: Optional[str] = None,
    selected_frame: Optional[int] = None,
    compute_cumulative: bool = False,
) -> dict:
    """Recompute the cumulative colour analyses (and re-render the selected overlay videos) from the photos.

    Uses the registration saved in ``data`` so ECC is not repeated, and skips everything that does not feed
    the selected outputs (optical flow and crack detection only run for the crack video).  The cumulative
    maps are accumulated in frame order exactly as in the full analysis. Set ``compute_cumulative`` when
    the frame-to-frame results are needed without rendering their video. Returns the new cumulative data.
    """
    reference, specimen_mask = data["reference"], data["mask"]
    in_roi = specimen_mask > 0
    count, shape = len(rows), reference.shape[:2]
    if display_count is not None and display_count < count:
        raise ValueError("The displayed frame count cannot be smaller than the rendered frame count.")
    if selected_frame is not None and (not 0 <= selected_frame < count or selected_video is None):
        raise ValueError("A selected preview frame requires a valid frame index and selected video.")
    total_count = display_count if display_count is not None else count
    paths = [photos / row["filename"] for row in rows]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} photographs are missing, e.g. {missing[0]}. "
                                "Pass the folder that contains them as the 'input' argument.")
    circle = Circle(*[float(value) for value in data["circle"]])
    registration_mask = cv2.subtract(make_circle_mask(shape, circle, 1.12), make_circle_mask(shape, circle, 1.01))
    if cv2.countNonZero(registration_mask) < 100:
        registration_mask = specimen_mask.copy()
    reference_lab = bgr_to_cielab(reference)
    want_crack = "crack" in video_names
    need_frame_cumulative = (compute_cumulative or
                             ("cumulative" in video_names and
                              (selected_video is None or selected_video == "cumulative_colour_timelapse")))
    need_final_delta_e = want_crack or "colour" in video_names
    histogram_bins = int(settings.get("histogram_bins", 64))
    if lag_key_filter is None:
        lag_states = new_lag_states(lag_settings, reference_lab, count, histogram_bins)
    else:
        keys = crack_plots.lag_result_keys(lag_settings)
        if lag_key_filter not in keys:
            raise ValueError(f"No matching lag settings for {lag_key_filter}.")
        selected = keys.index(lag_key_filter)
        lag_states = new_lag_states([lag_settings[selected]], reference_lab, count, histogram_bins)
        lag_states[0]["key"] = lag_key_filter
    checkpoints = set(range(count)) if lag_states else set()
    context = {
        "paths": [str(path) for path in paths], "reference": reference, "reference_lab": reference_lab,
        "reference_registration": registration_gray(reference), "registration_mask": registration_mask,
        "warps": data.get("registration_warps"), "specimen_mask": specimen_mask, "want_crack": want_crack,
        "need_final_delta_e": need_final_delta_e, "need_frame_to_frame": need_frame_cumulative,
        "checkpoints": checkpoints, "workers": workers,
        "crack": crack_config_from_settings(settings, reference_lab),
        "max_step_displacement": float(settings.get("optical_flow", {}).get("max_step_displacement_px", 8.0)),
        "max_step_strain": float(settings.get("optical_flow", {}).get("max_step_strain", 0.25)),
    }
    names = []
    if want_crack:
        names.append("crack_timelapse")
        if len(context["crack"]["methods"]) > 1:
            names.append("crack_methods_timelapse")
        if context["crack"]["method"] == "all":
            names.append("crack_combined_timelapse")
    if "colour" in video_names:
        names.append("colour_timelapse")
    if "cumulative" in video_names:
        names += ["cumulative_colour_timelapse",
                  *[f"cumulative_colour_{state['key']}_timelapse" for state in lag_states]]
    if selected_video is not None:
        if selected_video not in names:
            raise ValueError(f"The saved analysis cannot generate {selected_video}.mp4.")
        names = [selected_video]
    if names and ceilings is None:
        raise ValueError("Fixed video scale ceilings are required to render overlay videos.")
    video_size = limit_video_shape(shape[1] * 2, shape[0])
    sinks: dict[str, VideoSink] = {}
    cumulative = np.zeros(shape, dtype=np.float32)
    cumulative_strain = np.zeros(shape, dtype=np.float32)
    cumulative_mean, rejected = [], []
    frame_to_frame_histograms = np.zeros((count, histogram_bins), dtype=np.int64)
    frame_to_frame_histogram_source = np.full(count, -1, dtype=np.int32)
    start_text = start_label(start)
    bar = Progress("Re-rendering", count)
    log(f"Re-reading {count} photos ({workers} workers); videos: {', '.join(names) if names else 'none'}")
    try:
        for name in names:
            sinks[name] = VideoSink(folder / f"{name}.mp4", fps, video_size)
        index = 0
        for chunk in ordered_chunks(count, workers, _overlay_chunk, _init_overlay_worker, context, FRAME_CHUNK):
            for item in chunk:
                if need_frame_cumulative:
                    rejected.append(0 if index == 0 else accumulate_colour_step(
                        cumulative, item["frame_to_frame"], in_roi, min_step))
                if need_frame_cumulative and index > 0:
                    frame_to_frame_histograms[index] = crack_plots.delta_e_histogram_counts(
                        item["frame_to_frame"][in_roi], histogram_bins)
                    frame_to_frame_histogram_source[index] = index
                if lag_states:
                    advance_lag_states(lag_states, index, item["lab"], in_roi, specimen_mask)
                if need_frame_cumulative:
                    cumulative_mean.append(float(np.mean(cumulative[in_roi])))
                aligned = item["aligned"]
                if want_crack:
                    if item["step_strain"] is not None:
                        cumulative_strain += item["step_strain"]
                    if (selected_frame is None or index == selected_frame) and "crack_timelapse" in sinks:
                        sinks["crack_timelapse"].submit(
                            compose_crack_frame, video_size, aligned, item["crack_mask"], cumulative_strain.copy(),
                            specimen_mask, overlay_title("Cracks", elapsed, index, total_count),
                            f"{start_text} | cyan = crack candidates", ceilings["crack_timelapse"], palette, scale_label,
                            presentation)
                    if (selected_frame is None or index == selected_frame) and "crack_methods_timelapse" in sinks:
                        sinks["crack_methods_timelapse"].submit(
                            compose_crack_methods_frame, video_size, aligned, item["crack_mask"],
                            item["crack_masks"]["darkness"], overlay_title("Cracks", elapsed, index, total_count),
                            f"{start_text} | cyan = crack candidates", *([presentation] if presentation else []))
                    if (selected_frame is None or index == selected_frame) and "crack_combined_timelapse" in sinks:
                        sinks["crack_combined_timelapse"].submit(
                            compose_crack_frame, video_size, aligned, item["crack_masks"]["combined"],
                            cumulative_strain.copy(), specimen_mask,
                            overlay_title("Combined cracks", elapsed, index, total_count),
                            f"{start_text} | cyan = crack candidates", ceilings["crack_timelapse"], palette, scale_label,
                            presentation)
                if selected_frame is None or index == selected_frame:
                    queue_colour_videos(sinks, video_size, aligned, overlay_title("Colour", elapsed, index, total_count),
                                        start_text, item.get("final_delta_e"), cumulative, min_step, lag_states,
                                        specimen_mask, ceilings or {}, palette, scale_label, presentation)
                bar.update(detail=Path(paths[index]).name)
                index += 1
    finally:
        bar.close()
        if lag_states:
            lag_states[0]["history"].clear()
        errors = []
        for sink in sinks.values():
            try:
                sink.close()
            except BaseException as error:
                errors.append(error)
        if errors and sys.exc_info()[0] is None:
            raise errors[0]
    return {
        "cumulative": cumulative, "mean": cumulative_mean, "rejected": rejected, "lag_states": lag_states,
        "min_step": min_step, "frame_to_frame_delta_e_histogram": frame_to_frame_histograms,
        "frame_to_frame_histogram_source_frame": frame_to_frame_histogram_source,
    }


def elapsed_times(frames: Iterable[FrameInfo], interval: float) -> list[float]:
    """Return elapsed seconds from timestamps, falling back to a fixed interval."""
    # Materialise the iterable because the sequence is accessed more than once.
    sequence = list(frames)
    # Use the first timestamp as time zero when one is available.
    first_time = sequence[0].timestamp
    # Prepare the output list of elapsed times.
    elapsed: list[float] = []
    # Calculate a time value for every frame in order.
    for index, frame in enumerate(sequence):
        # Use filename timestamps only when both endpoints have timestamps.
        if first_time is not None and frame.timestamp is not None:
            # Measure this frame's elapsed time from the first frame.
            seconds = (frame.timestamp - first_time).total_seconds()
            # Replace negative times with the predictable fixed-interval fallback.
            elapsed.append(seconds if seconds >= 0 else index * interval)
        else:
            # Use the configured interval when timestamps are unavailable.
            elapsed.append(index * interval)
    # Return one elapsed time for each input frame.
    return elapsed


def replot_results(folder: Path, selected: Optional[list[int]], workers: int = 1, videos=None,
                   fps: float = 12.0, photos: Optional[Path] = None, min_step: Optional[float] = None,
                   lags: Optional[list[int]] = None, lag_thresholds: Optional[list[float]] = None,
                   colour_max: Optional[float] = None, cumulative_max: Optional[float] = None,
                   strain_max: Optional[float] = None) -> None:
    """Stage 2: redraw every figure from the saved data, optionally recomputing parts from the photographs.

    ``videos`` is None/False (no video), True or an empty list (all) or a list of names from ``VIDEO_NAMES``.
    Reads frame_metrics.csv, analysis_settings.json and plot_data.npz.  Nothing is rewritten unless the
    cumulative colour settings (``min_step``, ``lags``, ``lag_thresholds``) are given: then those results are
    recomputed from the photographs in ``photos`` (default: the saved input folder) and stored again.
    Overlay videos (crack, colour, cumulative) also need the photographs.  ``selected`` additionally exports
    selected_fractures.json.
    """
    if videos is None or videos is False:
        names: set = set()
    elif videos is True or len(videos) == 0:
        names = set(VIDEO_NAMES)
    else:
        names = set(videos)
    with (folder / "frame_metrics.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("frame_metrics.csv contains no frames.")
    settings = json.loads((folder / "analysis_settings.json").read_text(encoding="utf-8"))
    elapsed = [float(row["elapsed_seconds"]) for row in rows]
    stamp = rows[0].get("timestamp", "")
    configured_start = settings.get("experiment_start")
    if configured_start:
        start = datetime.fromisoformat(configured_start)
    elif settings.get("start_frame", 0):
        source_frames = find_images(Path(settings["input"]), settings.get("image_glob", "*"), 0)
        start = source_frames[0].timestamp
        if start is None or any(not row.get("timestamp") for row in rows):
            raise ValueError("Cannot recover the experiment start for this older start-frame analysis.")
        elapsed = [(datetime.fromisoformat(row["timestamp"]) - start).total_seconds() for row in rows]
    else:
        start = datetime.fromisoformat(stamp) - timedelta(seconds=elapsed[0]) if stamp else None
    if selected:
        if start is None:
            raise ValueError("Frame selection requires camera timestamps.")
        if len(set(selected)) != len(selected) or any(i < 0 or i >= len(rows) for i in selected):
            raise ValueError("Selected frame indices must be distinct and within frame_metrics.csv.")
        images = Path(settings["input"])
        frames = []
        for index in selected:
            row = rows[index]
            if not row.get("timestamp"):
                raise ValueError(f"Frame {index} has no camera timestamp.")
            image = images / row["filename"]
            if not image.is_file():
                raise FileNotFoundError(f"Selected original photograph is missing: {image}")
            frames.append({"frame_index": index, "timestamp": row["timestamp"],
                           "path": str(image.resolve()),
                           "new_crack_candidate_pixels": int(row["new_crack_candidate_pixels"])})
        manifest = {"experiment_start": start.isoformat(), "frames": frames}
        (folder / "selected_fractures.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Selected photos: {folder / 'selected_fractures.json'}")

    def column(name: str) -> list[float]:
        return [float(row[name]) for row in rows]

    # Cumulative colour results (re)computed from the photographs, and/or overlay videos re-rendered from them.
    cumulative_requested = min_step is not None or lags is not None or lag_thresholds is not None
    photo_names = names & PHOTO_VIDEO_NAMES
    old_lags = settings.get("colour_analysis", {}).get("frame_lag_analyses", [])
    legacy_lags = bool(old_lags) and any(
        not str(item.get("mode", "")).startswith("overlapping:") for item in old_lags
    )
    if not old_lags and not cumulative_requested and (folder / "plot_data.npz").is_file():
        with np.load(folder / "plot_data.npz", allow_pickle=False) as cache:
            legacy_lags = "lag_values" in cache and len(cache["lag_values"]) > 0
    if legacy_lags and not cumulative_requested:
        if "cumulative" in photo_names:
            cumulative_requested = True
            log("Recomputing legacy non-overlapping lag results for overlapping cumulative videos.")
        else:
            log("Cached lag results use non-overlapping comparisons. To update them, replot with "
                "--colour-lags and --colour-lag-thresholds (the original photographs are required).")
    computed = None
    if cumulative_requested or photo_names:
        if not (folder / "plot_data.npz").is_file():
            raise ValueError("Re-rendering from the photographs needs plot_data.npz; run the full analysis once.")
        with np.load(folder / "plot_data.npz", allow_pickle=False) as stored_file:
            stored = {key: stored_file[key] for key in stored_file.files}
        saved_lags = [(int(lag), float(threshold))
                      for lag, threshold in zip(stored.get("lag_values", []), stored.get("lag_thresholds", []))]
        analysis_settings = settings.get("colour_analysis", {})
        saved_step = float(stored.get(
            "min_colour_threshold", analysis_settings.get("min_frame_to_frame_delta_e_for_cumulative", DEFAULT_MIN_STEP)))
        step = saved_step if min_step is None else min_step
        lag_values = list(lags) if lags is not None else [lag for lag, _ in saved_lags]
        if lag_thresholds is not None:
            thresholds = list(lag_thresholds)
        elif not lag_values:
            thresholds = []
        elif lags is None or lag_values == [lag for lag, _ in saved_lags]:
            thresholds = [threshold for _, threshold in saved_lags]
        else:
            raise ValueError("--colour-lags changes the lags, so --colour-lag-thresholds is also required.")
        check_colour_settings(step, lag_values, thresholds)
        lag_settings = [(lag, float(threshold)) for lag, threshold in zip(lag_values, thresholds)]
        if lag_settings != saved_lags:
            log("Lag settings changed: old lag plots and videos may remain in the output folder.")
        skipped = [lag for lag, _ in lag_settings if len(rows) <= lag]
        if skipped:
            log(f"Skipping colour lag(s) {skipped}: they need more than that many frames ({len(rows)} available).")
        lag_settings = [(lag, threshold) for lag, threshold in lag_settings if len(rows) > lag]
        histogram_bins = int(settings.get(
            "histogram_bins", stored.get("hist_delta_E76", np.empty((0, 64))).shape[1]))
        settings.setdefault("histogram_bins", histogram_bins)
        videos_to_render = photo_names | ({"cumulative"} if cumulative_requested else set())
        computed = rerender_from_photos(
            folder, stored, rows, settings, photos or Path(settings["input"]), step, lag_settings, set(),
            workers, float(settings.get("fps", fps)), elapsed, start,
            compute_cumulative=cumulative_requested or "cumulative" in photo_names)
        if cumulative_requested:
            store_cumulative_colour(folder, stored, rows, settings, computed)
            log("Updated the cumulative colour results in plot_data.npz, frame_metrics.csv and analysis_settings.json.")
        if videos_to_render:
            ceilings = video_ceilings(stored, computed, colour_max, cumulative_max, strain_max)
            log(f"Fixed timelapse colour scales: {ceilings}")
            rerender_from_photos(
                folder, stored, rows, settings, photos or Path(settings["input"]), step, lag_settings,
                videos_to_render, workers, float(settings.get("fps", fps)), elapsed, start, ceilings)

    results = crack_plots.load_results(folder, elapsed, start, column)
    if computed is not None and cumulative_requested:
        results["frame_to_frame_delta_e_histogram"] = computed["frame_to_frame_delta_e_histogram"]
        results["frame_to_frame_histogram_source_frame"] = computed["frame_to_frame_histogram_source_frame"]
        results["lag_values"] = np.array([state["lag"] for state in computed["lag_states"]])
        results["lag_thresholds"] = np.array([state["threshold"] for state in computed["lag_states"]])
        for state in computed["lag_states"]:
            results[f"{state['key']}_delta_e_histogram"] = state["delta_e_histogram"]
            results[f"{state['key']}_histogram_source_frame"] = state["histogram_source_frame"]
    if not results["cache"]:
        log("No plot_data.npz: redrawing the CSV-based time series only. A full analysis is required once to "
            "save the spatial and histogram data.")
    data_videos = names - PHOTO_VIDEO_NAMES
    if cumulative_requested:
        data_videos.add("histograms")
    crack_plots.render_all(folder, results, workers=workers, videos=bool(data_videos),
                           fps=float(settings.get("fps", fps)), video_names=data_videos)
    log(f"Done: plots redrawn in {folder}"
        + ("" if cumulative_requested else " (CSV files unchanged)"))


def check_colour_settings(min_step: float, lags: list[int], thresholds: list[float]) -> None:
    """Reject cumulative colour settings that would make the analysis meaningless."""
    if not np.isfinite(min_step) or min_step < 0:
        raise ValueError("--min-colour-step-delta-e must be finite and non-negative.")
    if len(lags) != len(thresholds):
        raise ValueError("--colour-lags and --colour-lag-thresholds must have the same number of values.")
    if any(lag < 1 for lag in lags):
        raise ValueError("--colour-lags must be positive integers.")
    if any(not np.isfinite(value) or value < 0 for value in thresholds):
        raise ValueError("--colour-lag-thresholds must be finite and non-negative.")
    if len(set(zip(lags, thresholds))) != len(lags):
        raise ValueError("Each --colour-lags and --colour-lag-thresholds pair must be unique.")


def store_cumulative_colour(folder: Path, stored: dict, rows: list[dict], settings: dict, computed: dict) -> None:
    """Write recomputed cumulative colour results back to plot_data.npz, frame_metrics.csv and the settings."""
    lag_states, step = computed["lag_states"], computed["min_step"]
    count = len(rows)
    series = {
        "cumulative mean": computed["mean"],
        "rejected pixel counts": computed["rejected"],
        "frame-to-frame histograms": computed["frame_to_frame_delta_e_histogram"],
        "frame-to-frame histogram source frames": computed["frame_to_frame_histogram_source_frame"],
    }
    for state in lag_states:
        for key in ("mean", "step_mean", "rejected", "delta_e_histogram", "histogram_source_frame"):
            series[f"{state['key']} {key}"] = state[key]
    for name, values in series.items():
        if len(values) != count:
            raise ValueError(f"Cannot save cumulative colour results: {name} has {len(values)} entries "
                             f"for {count} frames.")
    for key in [key for key in stored if key in ("lag_values", "lag_thresholds") or
                (key.startswith("lag") and key.endswith((
                    "_cumulative", "_mean_by_frame", "_delta_e_histogram", "_histogram_source_frame"
                ))) or key in ("frame_to_frame_delta_e_histogram", "frame_to_frame_histogram_source_frame")]:
        del stored[key]
    stored["cumulative_colour"] = computed["cumulative"]
    stored["min_colour_threshold"] = np.array(step)
    stored["ts_cumulative_colour_mean"] = np.array(computed["mean"], dtype=np.float64)
    stored["frame_to_frame_delta_e_histogram"] = computed["frame_to_frame_delta_e_histogram"]
    stored["frame_to_frame_histogram_source_frame"] = computed["frame_to_frame_histogram_source_frame"]
    if lag_states:
        stored["lag_values"] = np.array([state["lag"] for state in lag_states])
        stored["lag_thresholds"] = np.array([state["threshold"] for state in lag_states])
        for state in lag_states:
            stored[f"{state['key']}_cumulative"] = state["cumulative"]
            stored[f"{state['key']}_mean_by_frame"] = state["mean"]
            stored[f"{state['key']}_delta_e_histogram"] = state["delta_e_histogram"]
            stored[f"{state['key']}_histogram_source_frame"] = state["histogram_source_frame"]
    np.savez_compressed(folder / "plot_data.npz", **stored)

    kept = [name for name in rows[0] if not name.startswith("colour_lag")
            and name != "cumulative_colour_mean_delta_e76"]
    for index, row in enumerate(rows):
        row["frame_to_frame_colour_pixels_rejected"] = computed["rejected"][index]
        row["cumulative_colour_mean_delta_e76"] = f"{computed['mean'][index]:.6f}"
        for state in lag_states:
            row[f"colour_{state['key']}_step_mean_delta_e76"] = (
                "" if state["step_mean"][index] == "" else f"{state['step_mean'][index]:.6f}")
            row[f"colour_{state['key']}_pixels_rejected"] = state["rejected"][index]
            row[f"colour_{state['key']}_cumulative_mean_delta_e76"] = f"{state['mean'][index]:.6f}"
    fieldnames = kept + ["cumulative_colour_mean_delta_e76"] + [
        f"colour_{state['key']}_{part}" for state in lag_states
        for part in ("step_mean_delta_e76", "pixels_rejected", "cumulative_mean_delta_e76")]
    with (folder / "frame_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    analysis = settings.setdefault("colour_analysis", {})
    analysis["min_frame_to_frame_delta_e_for_cumulative"] = step
    analysis["frame_lag_analyses"] = [
        {"lag_frames": state["lag"], "min_delta_e": state["threshold"],
         "mode": f"overlapping: every frame from {state['lag']} is compared with the frame {state['lag']} earlier"}
        for state in lag_states]
    (folder / "analysis_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")


def append_run_log(folder: Path, mode: str, args: argparse.Namespace, effective: dict) -> None:
    """Append one entry to ``run_parameters_log.txt`` (never overwritten, so the history of runs and rereruns is kept).

    ``effective`` holds the resolved values; the raw command line and every argument as parsed are also written.
    """
    given = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}
    lines = [
        "=" * 78,
        f"{datetime.now().isoformat(timespec='seconds')}  {mode}",
        f"command: {' '.join(sys.argv)}",
        "arguments as parsed (None = not given on the command line):",
        *[f"  {key} = {value}" for key, value in given.items()],
        "effective settings used:",
        *[f"  {key} = {value}" for key, value in effective.items()],
        "",
    ]
    with (folder / "run_parameters_log.txt").open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main() -> int:
    """Run the complete analysis pipeline and write all requested output files."""
    # Read all user options from the command line.
    # Parse options and reject values that would make calculations meaningless.
    args = parse_arguments()
    for option in ("video_colour_max", "video_cumulative_max", "video_strain_max"):
        value = getattr(args, option)
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError(f"--{option.replace('_', '-')} must be finite and positive.")
    if args.replot is not None:
        if args.output is not None:
            raise ValueError("--replot cannot be combined with --output.")
        if (any(getattr(args, name) is not None for name in
                ("video_colour_max", "video_cumulative_max", "video_strain_max"))
                and args.videos is None
                and args.min_colour_step_delta_e is None
                and args.colour_lags is None and args.colour_lag_thresholds is None):
            raise ValueError("Video scale options with --replot require --videos or cumulative colour settings.")
        if any(value is not None for value in (
                args.crack_method, args.crack_sigma, args.crack_min_delta_e, args.reflection_lstar,
                args.reflection_margin_px)):
            raise ValueError("Crack-detection options change the crack metrics, maps and CSV, so they need a "
                             "full run; --replot uses the settings saved in analysis_settings.json.")
        replot_results(args.replot, args.select_frames, args.workers,
                       None if args.videos is None else (args.videos or True), args.fps, photos=args.input,
                       min_step=args.min_colour_step_delta_e, lags=args.colour_lags,
                       lag_thresholds=args.colour_lag_thresholds, colour_max=args.video_colour_max,
                       cumulative_max=args.video_cumulative_max, strain_max=args.video_strain_max)
        saved = json.loads((args.replot / "analysis_settings.json").read_text(encoding="utf-8"))
        colour = saved.get("colour_analysis", {})
        append_run_log(args.replot, "REPLOT", args, {
            "start_frame": saved.get("start_frame"),
            "frame_count": saved.get("frame_count"),
            "min_colour_step_delta_e": colour.get("min_frame_to_frame_delta_e_for_cumulative"),
            "colour_lags": [item["lag_frames"] for item in colour.get("frame_lag_analyses", [])],
            "colour_lag_thresholds": [item["min_delta_e"] for item in colour.get("frame_lag_analyses", [])],
            "videos": "none" if args.videos is None else (args.videos or "all"),
        })
        return 0
    if args.input is None:
        raise ValueError("An input image folder is required unless --replot is used.")
    if args.select_frames or args.videos is not None:
        raise ValueError("--select-frames and --videos require --replot.")
    if args.min_colour_step_delta_e is None:
        args.min_colour_step_delta_e = DEFAULT_MIN_STEP
    for name, default in (("crack_method", DEFAULT_CRACK_METHOD), ("crack_sigma", DEFAULT_CRACK_SIGMA),
                          ("crack_min_delta_e", DEFAULT_CRACK_MIN_DELTA_E),
                          ("reflection_lstar", DEFAULT_REFLECTION_LSTAR),
                          ("reflection_margin_px", DEFAULT_REFLECTION_MARGIN_PX)):
        if getattr(args, name) is None:
            setattr(args, name, default)
    if (args.crack_sigma <= 0 or args.crack_min_delta_e < 0 or args.reflection_margin_px < 0
            or not 0 < args.reflection_lstar <= 100):
        raise ValueError("--crack-sigma must be positive, --crack-min-delta-e and --reflection-margin-px "
                         "non-negative, and --reflection-lstar in (0, 100].")
    if args.colour_lags is None:
        args.colour_lags = list(DEFAULT_LAGS)
        if args.colour_lag_thresholds is None:
            args.colour_lag_thresholds = list(DEFAULT_LAG_THRESHOLDS)
    elif args.colour_lag_thresholds is None:
        if args.colour_lags:
            raise ValueError("--colour-lags needs --colour-lag-thresholds with the same number of values.")
        args.colour_lag_thresholds = []
    if args.workers < 1:
        raise ValueError("--workers must be at least 1.")
    check_colour_settings(args.min_colour_step_delta_e, args.colour_lags, args.colour_lag_thresholds)
    # Reject timing and playback settings that would make output invalid.
    if args.fps <= 0 or args.seconds_per_frame <= 0:
        raise ValueError("--fps and --seconds-per-frame must be positive.")
    if (
        args.max_width < 0
        or args.max_step_displacement <= 0
        or args.max_step_strain <= 0
        or args.colour_radial_bins < 2
    ):
        raise ValueError("Maximum width, clipping values, and colour radial bins must be positive.")
    if args.histogram_bins < 2 or args.surroundings_tolerance < 0:
        raise ValueError("--histogram-bins must be at least 2 and --surroundings-tolerance non-negative.")
    if not np.isfinite(args.min_colour_step_delta_e) or args.min_colour_step_delta_e < 0:
        raise ValueError("--min-colour-step-delta-e must be finite and non-negative.")
    if args.start_frame < 0:
        raise ValueError("--start-frame must be zero or positive.")

    # Find and chronologically order the input image sequence.
    # Discover the ordered sequence before creating outputs, so bad input fails early.
    all_frames = find_images(args.input, args.glob, 0)
    frames = all_frames[args.start_frame:]
    if args.max_frames > 0:
        frames = frames[:args.max_frames]
    if len(frames) < 2:
        raise ValueError("At least two supported image files are required after --start-frame.")
    experiment_start = all_frames[0].timestamp
    if args.output is None:
        # Choose a date-based output folder when the user did not specify one.
        args.output = default_output_path(args.input, frames)
    # Create the output folder and any missing parent folders.
    args.output.mkdir(parents=True, exist_ok=True)
    log(f"Input {args.input} ({len(frames)} of {len(all_frames)} photos) -> {args.output}")
    # A lag needs at least one comparison, i.e. more frames than the lag itself.
    lag_settings = [(lag, float(threshold)) for lag, threshold in zip(args.colour_lags, args.colour_lag_thresholds)]
    skipped = [lag for lag, _ in lag_settings if len(frames) <= lag]
    if skipped:
        log(f"Skipping colour lag(s) {skipped}: they need more than that many frames ({len(frames)} available).")
    lag_settings = [(lag, threshold) for lag, threshold in lag_settings if len(frames) > lag]
    # All frames share the first frame's dimensions and use it as the visual/colour baseline.
    source_first = read_bgr(frames[0].path)
    # Store the original source dimensions before any resizing.
    original_height, original_width = source_first.shape[:2]
    scale = 1.0
    # Reduce the working width when the user selected a maximum width.
    if args.max_width and original_width > args.max_width:
        scale = args.max_width / original_width
    working_width = max(2, round(original_width * scale))
    # Apply the same scale to the source height.
    working_height = max(2, round(original_height * scale))
    # Apply the memory safety limit unless the user explicitly requested original size.
    if args.max_width != 0:
        working_width, working_height = limit_working_shape(working_width, working_height)
    working_shape = (working_height, working_width)
    # Resize the first frame; it becomes the common reference image.
    reference = resize_to_working(source_first, working_shape)

    # Manual ROI coordinates are in source pixels; automatic detection runs at working size.
    if args.roi:
        # Convert manually supplied source-pixel coordinates to working pixels.
        circle = Circle(args.roi[0] * scale, args.roi[1] * scale, args.roi[2] * scale)
        roi_mode = "manual"
    else:
        # Detect the specimen circle automatically in the working image.
        circle = detect_specimen_circle(reference)
        roi_mode = "automatic"
    # Keep the main specimen mask just inside the detected boundary.
    specimen_mask = make_circle_mask(working_shape, circle, 0.985)
    # Build an outer ring around the specimen for camera-motion registration.
    # The annulus is expected to be rigid and so is more appropriate for camera-motion correction.
    outer_ring = make_circle_mask(working_shape, circle, 1.12)
    inner_ring = make_circle_mask(working_shape, circle, 1.01)
    registration_mask = cv2.subtract(outer_ring, inner_ring)
    # Surroundings = everything outside the specimen plus a safety margin (the ring edge).
    surroundings = outer_ring == 0
    # Use the specimen itself if the ring is too small to be useful.
    if cv2.countNonZero(registration_mask) < 100:
        registration_mask = specimen_mask.copy()

    # Save a diagnostic image so the user can verify the ROI before trusting results.
    roi_preview = reference.copy()
    # Draw the chosen ROI boundary on a copy of the reference image.
    cv2.circle(
        roi_preview,
        (round(circle.x), round(circle.y)),
        round(circle.radius * 0.985),
        (0, 255, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        roi_preview,
        f"Specimen ROI ({roi_mode})",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(args.output / "roi_preview.png"), roi_preview)
    # Save the diagnostic ROI image for manual inspection.

    # Persist every important input and processing choice for reproducibility.
    settings = {
        # Record the source and all processing choices for reproducibility.
        "input": str(args.input.resolve()),
        "image_glob": args.glob,
        "frame_count": len(frames),
        "start_frame": args.start_frame,
        "reference_frame": frames[0].path.name,
        "experiment_start": experiment_start.isoformat() if experiment_start else None,
        "working_size_px": {"width": working_width, "height": working_height},
        "source_size_px": {"width": original_width, "height": original_height},
        "working_scale": scale,
        "roi_mode": roi_mode,
        "specimen_circle_working_px": {"x": circle.x, "y": circle.y, "radius": circle.radius},
        "specimen_circle_source_px": {"x": circle.x / scale, "y": circle.y / scale, "radius": circle.radius / scale},
        "seconds_per_frame_fallback": args.seconds_per_frame,
        "histogram_bins": args.histogram_bins,
        "millimetres_per_source_pixel": args.mm_per_pixel,
        "millimetres_per_working_pixel": (args.mm_per_pixel / scale) if args.mm_per_pixel else None,
        "colour_analysis": {
            "space": "CIE L*a*b* image coordinates inside the specimen ROI",
            "difference_metric": "CIE 1976 Delta E*ab relative to the first frame",
            "radial_bins": args.colour_radial_bins,
            "min_frame_to_frame_delta_e_for_cumulative": args.min_colour_step_delta_e,
            "frame_lag_analyses": [
                {"lag_frames": lag, "min_delta_e": threshold,
                 "mode": f"overlapping: every frame from {lag} is compared with the frame {lag} earlier"}
                for lag, threshold in lag_settings
            ],
        },
        "fps": args.fps,
        "crack_detection": {
            "method": args.crack_method,
            "sigma": args.crack_sigma,
            "min_excess_delta_e": args.crack_min_delta_e,
            "reflection_lstar": args.reflection_lstar,
            "reflection_margin_px": args.reflection_margin_px,
            "description": "colour: pixels whose DeltaE*ab to the reference exceeds the median by max(sigma x 1.4826 x MAD, "
                           "min_excess) after excluding lamp reflections (L* >= reflection_lstar in the reference or "
                           "current frame, widened by the margin); darkness: dark thin lines against the local background; "
                           "combined: intersection of the cleaned colour and darkness masks.",
        },
        "optical_flow": {"max_step_displacement_px": args.max_step_displacement,
                         "max_step_strain": args.max_step_strain},
        "fracture_geometry": {            "fractal_dimension": "Box-counting estimate of the crack network's fractal dimension within the specimen ROI.",
            "euler_number": "Euler number N - H, where N is the number of isolated crack components and H is the number of enclosed peds (solid blocks bounded by cracks).",
        },
        "notes": "Deformation maps are optical-flow based apparent image strain/displacement, not a calibrated DIC result.",
    }
    (args.output / "analysis_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    # Write the settings as human-readable JSON.
    append_run_log(args.output, "FULL RUN", args, {
        "frame_count": len(frames),
        "start_frame": args.start_frame,
        "reference_frame": frames[0].path.name,
        "roi_mode": roi_mode,
        "specimen_circle_working_px": f"x={circle.x} y={circle.y} r={circle.radius}",
        "working_scale": scale,
        "min_colour_step_delta_e": args.min_colour_step_delta_e,
        "colour_lags": [lag for lag, _ in lag_settings],
        "colour_lag_thresholds": [threshold for _, threshold in lag_settings],
        "workers": args.workers,
    })

    # Prepare the reference image for ECC registration.
    reference_registration = registration_gray(reference)
    elapsed = elapsed_times(frames, args.seconds_per_frame)
    if experiment_start is not None and frames[0].timestamp is not None:
        offset = (frames[0].timestamp - experiment_start).total_seconds()
    else:
        offset = args.start_frame * args.seconds_per_frame
    elapsed = [value + offset for value in elapsed]
    # Unpack the working image dimensions for array allocation.
    height, width = working_shape
    cumulative_strain = np.zeros((height, width), dtype=np.float32)
    # Accumulate the per-pixel strain over all frame transitions.
    net_u = np.zeros((height, width), dtype=np.float32)
    # Accumulate horizontal optical-flow displacement.
    net_v = np.zeros((height, width), dtype=np.float32)
    # Accumulate vertical optical-flow displacement.
    emergence = np.full((height, width), np.nan, dtype=np.float32)
    # Store the first elapsed time at which each crack candidate appears.
    previous_ever_crack = np.zeros((height, width), dtype=bool)
    # Track pixels that have ever been detected as cracks.
    extra_methods = {"both": ("darkness",), "all": ("darkness", "combined")}.get(args.crack_method, ())
    extra_emergence = {name: np.full((height, width), np.nan, dtype=np.float32) for name in extra_methods}
    extra_ever = {name: np.zeros((height, width), dtype=bool) for name in extra_methods}
    compare_series: dict[str, list[float]] = {
        f"{method}_{name}": [] for method in (("colour",) + extra_methods if extra_methods else ())
        for name in ("area_percent", "components", "fractal_dimension", "euler_number")}
    reference_lab = bgr_to_cielab(reference)
    # Convert the reference frame to Lab for colour comparison.
    final_delta_e = np.zeros((height, width), dtype=np.float32)
    final_delta_lstar = np.zeros((height, width), dtype=np.float32)
    cumulative_colour_change = np.zeros((height, width), dtype=np.float32)
    # State of every frame-lag analysis: comparison image, cumulative map and per-frame records.
    lag_state = new_lag_states(lag_settings, reference_lab, len(frames), args.histogram_bins)
    # Frames whose Lab image the main process needs to compute lag steps.
    checkpoints = set(range(len(frames))) if lag_settings else set()
    cumulative_colour_mean: list[float] = []
    mean_delta_e_by_frame: list[float] = []
    mean_lstar_by_frame: list[float] = []
    mean_astar_by_frame: list[float] = []
    mean_bstar_by_frame: list[float] = []
    fractal_dimension_by_frame: list[float] = []
    euler_number_by_frame: list[float] = []
    # Convert each pixel's distance from the circle centre into a radial bin.
    grid_y, grid_x = np.indices(working_shape, dtype=np.float32)
    radial_distance = np.hypot(grid_x - circle.x, grid_y - circle.y) / max(circle.radius * 0.985, 1e-6)
    radial_bin = np.minimum(
        (radial_distance * args.colour_radial_bins).astype(np.int32), args.colour_radial_bins - 1
    )
    radial_delta_e = np.full((len(frames), args.colour_radial_bins), np.nan, dtype=np.float32)
    # Allocate the time-by-radius colour-change table.
    metrics: list[dict[str, object]] = []
    # Prepare one CSV record per processed frame.
    surroundings_delta_e: list[float] = []
    surroundings_p99: list[float] = []
    surroundings_dl: list[float] = []
    surroundings_da: list[float] = []
    surroundings_db: list[float] = []
    max_frame_delta_e = np.zeros((height, width), dtype=np.float32)
    histogram_counts = {
        key: np.zeros((len(frames), args.histogram_bins), dtype=np.int64)
        for key, _, _, _ in HISTOGRAM_MAGNITUDES
    }
    frame_to_frame_delta_e_histogram = np.zeros((len(frames), args.histogram_bins), dtype=np.int64)
    frame_to_frame_histogram_source_frame = np.full(len(frames), -1, dtype=np.int32)
    histogram_ranges = {key: (float("inf"), float("-inf")) for key, _, _, _ in HISTOGRAM_MAGNITUDES}
    sector_count = 36
    sector_bin = real_colour.sector_index(working_shape, circle.x, circle.y, sector_count)
    real_frames: list[dict[str, np.ndarray]] = []
    registration_transforms: list[Optional[np.ndarray]] = [None]
    frame_digests: list[bytes] = []
    in_roi = specimen_mask > 0
    # Everything the (possibly parallel) per-frame measurements need.
    frame_context = {
        "paths": [str(frame.path) for frame in frames], "reference": reference,
        "reference_registration": reference_registration, "registration_mask": registration_mask,
        "reference_lab": reference_lab, "specimen_mask": specimen_mask, "in_roi": in_roi,
        "surroundings": surroundings, "radial_bin": radial_bin, "radial_bins": args.colour_radial_bins,
        "sector_bin": sector_bin, "sector_count": sector_count, "histogram_bins": args.histogram_bins,
        "max_step_displacement": args.max_step_displacement, "max_step_strain": args.max_step_strain,
        "crack": new_crack_config(args.crack_method, args.crack_sigma, args.crack_min_delta_e,
                                  args.reflection_lstar, args.reflection_margin_px, reference_lab),
        "checkpoints": checkpoints, "last_index": len(frames) - 1, "workers": args.workers,
    }
    frame_bar = Progress("Analysing frames", len(frames))
    log(f"Analysing {len(frames)} frames ({args.workers} workers, {roi_mode} ROI, {working_width}x{working_height})")
    try:
        index = 0
        # Per-frame measurements arrive in frame order; the history-dependent accumulation happens here.
        for measured in measured_frames(len(frames), args.workers, frame_context):
            frame_info = frames[index]
            aligned, ecc_correlation = measured["aligned"], measured["ecc"]
            frame_digests.append(measured["digest"])
            if index > 0:
                registration_transforms.append(measured["warp"])
            step_strain, valid_flow = measured["step_strain"], measured["valid_flow"]
            if index > 0:
                cumulative_strain += step_strain
                net_u[valid_flow] += measured["flow_u"]
                net_v[valid_flow] += measured["flow_v"]

            # Record when each pixel first became a crack candidate.
            crack_mask = measured["crack_mask"]
            crack_now = crack_mask > 0
            new_cracks = crack_now & ~previous_ever_crack
            emergence[new_cracks] = elapsed[index]
            previous_ever_crack |= crack_now
            fractal_dimension_by_frame.append(measured["fractal_dimension"])
            euler_number_by_frame.append(measured["euler_number"])
            second_columns: dict[str, object] = {}
            for method in extra_methods:
                second = measured["crack_geometries"][method]
                second_now = second["mask"] > 0
                second_new = second_now & ~extra_ever[method]
                extra_emergence[method][second_new] = elapsed[index]
                extra_ever[method] |= second_now
                second_columns.update({
                    f"{method}_crack_area_percent": f"{second['area_percent']:.5f}",
                    f"{method}_new_crack_pixels": int(np.count_nonzero(second_new)),
                    f"{method}_crack_components": second["components"],
                    f"{method}_ped_components": second["peds"],
                    f"{method}_euler_number_n_minus_h": f"{second['euler']:.6f}",
                    f"{method}_fractal_dimension_box_count": f"{second['fractal']:.6f}",
                })
                for name, key in (("area_percent", "area_percent"), ("components", "components"),
                                  ("fractal_dimension", "fractal"), ("euler_number", "euler")):
                    compare_series[method + "_" + name].append(second[key])
            if extra_methods:
                compare_series["colour_area_percent"].append(measured["crack_area_percent"])
                compare_series["colour_components"].append(measured["crack_components"])
                compare_series["colour_fractal_dimension"].append(measured["fractal_dimension"])
                compare_series["colour_euler_number"].append(measured["euler_number"])

            final_delta_e = measured["final_delta_e"]
            if measured["final_delta_lstar"] is not None:
                final_delta_lstar = measured["final_delta_lstar"]
            rejected_colour_step_pixels = 0
            if index > 0:
                rejected_colour_step_pixels = accumulate_colour_step(
                    cumulative_colour_change, measured["frame_to_frame"], in_roi, args.min_colour_step_delta_e
                )
            # Compare every frame with the frame `lag` positions earlier.
            advance_lag_states(lag_state, index, measured["lab"], in_roi, specimen_mask)
            mean_lab = measured["mean_lab"]
            mean_delta_e = measured["mean_delta_e"]
            mean_delta_e_by_frame.append(mean_delta_e)
            mean_lstar_by_frame.append(float(mean_lab[0]))
            mean_astar_by_frame.append(float(mean_lab[1]))
            mean_bstar_by_frame.append(float(mean_lab[2]))
            radial_delta_e[index] = measured["radial"]
            real_frames.append(measured["real"])

            # Entire-frame check: the surroundings of the sample should not change colour.
            np.maximum(max_frame_delta_e, final_delta_e, out=max_frame_delta_e)
            surroundings_stats = measured["surroundings"]
            surroundings_delta_e.append(surroundings_stats[0])
            surroundings_p99.append(surroundings_stats[1])
            surroundings_dl.append(surroundings_stats[2])
            surroundings_da.append(surroundings_stats[3])
            surroundings_db.append(surroundings_stats[4])

            # Histograms of every colour magnitude inside the specimen for this frame.
            for key, (value_min, value_max) in measured["ranges"].items():
                previous_min, previous_max = histogram_ranges[key]
                histogram_ranges[key] = (min(previous_min, value_min), max(previous_max, value_max))
                histogram_counts[key][index] = measured["histograms"][key]
            if index > 0:
                frame_to_frame_delta_e_histogram[index] = crack_plots.delta_e_histogram_counts(
                    measured["frame_to_frame"][in_roi], args.histogram_bins)
                frame_to_frame_histogram_source_frame[index] = index
            frame_moments = measured["moments"]

            cumulative_mean = float(np.mean(cumulative_colour_change[in_roi]))
            cumulative_colour_mean.append(cumulative_mean)
            # Summarise the current cumulative maps in one CSV row.
            net_displacement = np.hypot(net_u, net_v)
            metrics.append(
                {
                    "frame_index": index,
                    "filename": frame_info.path.name,
                    "timestamp": frame_info.timestamp.isoformat() if frame_info.timestamp else "",
                    "elapsed_seconds": f"{elapsed[index]:.3f}",
                    "elapsed_hours": f"{elapsed[index] / 3600:.9f}",
                    "ecc_correlation": "" if np.isnan(ecc_correlation) else f"{ecc_correlation:.7f}",
                    "crack_candidate_area_percent": f"{measured['crack_area_percent']:.5f}",
                    "new_crack_candidate_pixels": int(np.count_nonzero(new_cracks)),
                    "isolated_crack_components": measured["crack_components"],
                    "ped_components": measured["ped_components"],
                    "euler_number_n_minus_h": f"{measured['euler_number']:.6f}",
                    "fractal_dimension_box_count": f"{measured['fractal_dimension']:.6f}",
                    **second_columns,
                    "mean_step_apparent_strain": f"{measured['mean_step_strain']:.8f}",
                    "mean_cumulative_apparent_strain": f"{np.mean(cumulative_strain[in_roi]):.8f}",
                    "mean_net_displacement_px": f"{np.mean(net_displacement[in_roi]):.6f}",
                    "max_net_displacement_px": f"{np.max(net_displacement[in_roi]):.6f}",
                    "valid_flow_percent": f"{measured['valid_flow_percent']:.3f}",
                    "mean_colour_delta_e76": f"{mean_delta_e:.6f}",
                    "median_colour_delta_e76": f"{measured['median_delta_e']:.6f}",
                    "p95_colour_delta_e76": f"{measured['p95_delta_e']:.6f}",
                    "mean_delta_lstar": f"{measured['mean_dl']:.6f}",
                    "mean_delta_astar": f"{measured['mean_da']:.6f}",
                    "mean_delta_bstar": f"{measured['mean_db']:.6f}",
                    "mean_lstar": f"{mean_lab[0]:.6f}",
                    "mean_astar": f"{mean_lab[1]:.6f}",
                    "mean_bstar": f"{mean_lab[2]:.6f}",
                    "frame_to_frame_colour_pixels_rejected": rejected_colour_step_pixels,
                    "surroundings_mean_delta_e76": f"{surroundings_delta_e[-1]:.6f}",
                    "surroundings_p99_delta_e76": f"{surroundings_p99[-1]:.6f}",
                    "surroundings_mean_delta_lstar": f"{surroundings_dl[-1]:.6f}",
                    "surroundings_mean_delta_astar": f"{surroundings_da[-1]:.6f}",
                    "surroundings_mean_delta_bstar": f"{surroundings_db[-1]:.6f}",
                    **{name: f"{value:.6f}" for name, value in frame_moments.items()},
                    "cumulative_colour_mean_delta_e76": f"{cumulative_mean:.6f}",
                    **{
                        column: value
                        for state in lag_state
                        for column, value in (
                            (f"colour_{state['key']}_step_mean_delta_e76",
                             "" if state["step_mean"][index] == "" else f"{state['step_mean'][index]:.6f}"),
                            (f"colour_{state['key']}_pixels_rejected", state["rejected"][index]),
                            (f"colour_{state['key']}_cumulative_mean_delta_e76",
                             f"{state['mean'][index]:.6f}"),
                        )
                    },
                }
            )
            frame_bar.update(detail=f"{frame_info.path.name} ECC={ecc_correlation:.3f}")
            index += 1
    finally:
        frame_bar.close()
        if lag_state:
            lag_state[0]["history"].clear()
    # Release the video resources, then convert displacement to the requested display unit.
    net_displacement = np.hypot(net_u, net_v)
    # Convert the accumulated horizontal and vertical motion to a magnitude.
    unit = "mm" if args.mm_per_pixel is not None else "px"
    # Select the requested display unit.
    # One working pixel represents 1 / scale pixels in the original source image.
    display_displacement = net_displacement * ((args.mm_per_pixel / scale) if args.mm_per_pixel else 1.0)
    # Account for working-image scaling when converting source calibration units.
    # Stage 1 ends here: all figures are drawn from the saved data by crack_plots (see the end of main).
    log("Histogram ranges (second pass)")
    evolution_counts = histogram_evolution_counts(
        frames, reference, reference_registration, registration_mask, reference_lab,
        specimen_mask > 0, histogram_ranges, args.histogram_bins, registration_transforms, frame_digests,
        show_progress=True, workers=args.workers,
    )
    real = {key: np.stack([frame[key] for frame in real_frames]) for key in real_colour.REAL_COLOUR_KEYS}
    log("Writing data files")
    with (args.output / "colour_histograms.csv").open("w", newline="", encoding="utf-8") as handle:
        histogram_writer = csv.writer(handle)
        histogram_writer.writerow(
            ["frame_index", "elapsed_seconds", "magnitude", "bin_low", "bin_high", "pixel_count"]
        )
        for key, _, low, high in HISTOGRAM_MAGNITUDES:
            edges = np.linspace(low, high, args.histogram_bins + 1)
            # Edge text is the same for every frame, so format it once per bin.
            bin_text = [(f"{edges[b]:.4f}", f"{edges[b + 1]:.4f}") for b in range(args.histogram_bins)]
            for frame_index in range(len(frames)):
                frame_text = f"{elapsed[frame_index]:.3f}"
                row_counts = histogram_counts[key][frame_index].tolist()
                histogram_writer.writerows(
                    [frame_index, frame_text, key, low_text, high_text, count]
                    for (low_text, high_text), count in zip(bin_text, row_counts)
                )
    worst_surroundings = max(surroundings_delta_e)
    surroundings_unchanged = worst_surroundings <= args.surroundings_tolerance
    (args.output / "surroundings_check.json").write_text(
        json.dumps(
            {
                "region": "all pixels outside 1.12 x specimen radius",
                "metric": "CIE76 Delta E*ab vs first frame (after registration)",
                "tolerance": args.surroundings_tolerance,
                "max_of_frame_mean_delta_e": worst_surroundings,
                "mean_of_frame_mean_delta_e": float(np.mean(surroundings_delta_e)),
                "unchanged_within_tolerance": surroundings_unchanged,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"Surroundings dE*ab max {worst_surroundings:.2f}: "
        + ("OK" if surroundings_unchanged else
           f"above tolerance {args.surroundings_tolerance:g} (lighting/exposure may have changed)"))
    # Write one machine-readable record per input frame.
    with (args.output / "frame_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        # Create a CSV writer whose columns match the first metric record.
        writer_csv = csv.DictWriter(handle, fieldnames=list(metrics[0]))
        # Write the header row.
        writer_csv.writeheader()
        # Write one row for every processed image.
        writer_csv.writerows(metrics)

    lag_data = {}
    if lag_state:
        lag_data["lag_values"] = np.array([state["lag"] for state in lag_state])
        lag_data["lag_thresholds"] = np.array([state["threshold"] for state in lag_state])
        for state in lag_state:
            lag_data[f"{state['key']}_cumulative"] = state["cumulative"]
            lag_data[f"{state['key']}_mean_by_frame"] = state["mean"]
            lag_data[f"{state['key']}_delta_e_histogram"] = state["delta_e_histogram"]
            lag_data[f"{state['key']}_histogram_source_frame"] = state["histogram_source_frame"]
    series = {
        "mean_delta_e": mean_delta_e_by_frame, "mean_lstar": mean_lstar_by_frame,
        "mean_astar": mean_astar_by_frame, "mean_bstar": mean_bstar_by_frame,
        "fractal_dimension": fractal_dimension_by_frame, "euler_number": euler_number_by_frame,
        "surroundings_mean_delta_e": surroundings_delta_e, "surroundings_p99_delta_e": surroundings_p99,
        "surroundings_mean_dl": surroundings_dl, "surroundings_mean_da": surroundings_da,
        "surroundings_mean_db": surroundings_db, "cumulative_colour_mean": cumulative_colour_mean,
    }
    # Everything that any figure or histogram video needs, at full precision: re-plotting never re-analyses.
    np.savez_compressed(
        args.output / "plot_data.npz",
        **{"emergence_" + name: values for name, values in extra_emergence.items()},
        **{"ts_cmp_" + key: np.array(values, dtype=np.float64) for key, values in compare_series.items()},
        reference=reference, mask=specimen_mask, strain=cumulative_strain,
        registration_warps=np.stack([
            np.eye(2, 3, dtype=np.float32) if position == 0 else
            (np.full((2, 3), np.nan, np.float32) if warp is None else np.asarray(warp, np.float32))
            for position, warp in enumerate(registration_transforms)]),
        displacement=display_displacement, displacement_unit=unit, emergence=emergence,
        final_delta_e=final_delta_e, final_delta_lstar=final_delta_lstar,
        cumulative_colour=cumulative_colour_change, min_colour_threshold=args.min_colour_step_delta_e,
        radial_delta_e=radial_delta_e, tolerance=args.surroundings_tolerance,
        max_frame_delta_e=max_frame_delta_e, circle=np.array([circle.x, circle.y, circle.radius]),
        elapsed=np.array(elapsed, dtype=np.float64), fps=args.fps,
        **{"ts_" + key: np.array(values, dtype=np.float64) for key, values in series.items()},
        **lag_data,
        frame_to_frame_delta_e_histogram=frame_to_frame_delta_e_histogram,
        frame_to_frame_histogram_source_frame=frame_to_frame_histogram_source_frame,
        **{"hist_" + key: values for key, values in histogram_counts.items()},
        **{"evolution_hist_" + key: values for key, values in evolution_counts.items()},
        **{"evolution_range_" + key: np.array(values) for key, values in histogram_ranges.items()},
        **{"real_" + key: values for key, values in real.items()},
    )

    # Stage 2: draw every figure and the histogram videos from the files just written.
    results = crack_plots.load_results(
        args.output, elapsed, experiment_start, lambda name: [float(row[name]) for row in metrics])
    computed_scales = {"cumulative": cumulative_colour_change, "lag_states": lag_state}
    ceilings = video_ceilings(results, computed_scales, args.video_colour_max, args.video_cumulative_max,
                              args.video_strain_max)
    log(f"Fixed timelapse colour scales: {ceilings}")
    rerender_from_photos(args.output, results, metrics, settings, args.input, args.min_colour_step_delta_e,
                         lag_settings, PHOTO_VIDEO_NAMES, args.workers, args.fps, elapsed, experiment_start, ceilings)
    crack_plots.render_all(args.output, results, workers=args.workers, videos=True, fps=args.fps)

    # Report successful completion and the absolute output location.
    log(f"Done: {len(frames)} frames -> {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2)
