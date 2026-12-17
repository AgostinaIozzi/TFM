# `crack_deformation.py` — image analysis of the drying clay

Analyses the time-lapse photographs of a drying clay layer: it aligns them, detects crack candidates, describes the crack network, estimates apparent deformation, and follows the colour changes of the clay as it dries. It needs the modules `crack_plots.py`, `real_colour.py` and `progress.py` in the same folder.

The analysis runs in two stages. **Stage 1** (`crack_deformation.py`) reads the photographs once and saves every measurement. **Stage 2** (`crack_plots.py`) draws the figures from the saved data only. It runs automatically after stage 1 and again with `--replot`, so changing a figure never repeats the analysis.

## Input

A folder of photographs (`.jpg`, `.png`, `.tif`, `.bmp`). The capture time is read from file names such as `WIN_20260728_15_23_49_Pro.jpg`; if there is none, `--seconds-per-frame` is used. The first analysed photograph is the reference frame.

## Usage

```bash
python crack_deformation.py 2026-07-28 --output results_images
python crack_deformation.py --replot results_images            # redraw the figures only
```

| Option | Default | Effect |
|---|---|---|
| `input` | — | Folder with the photographs |
| `--output` | date-based name | Output folder |
| `--start-frame`, `--max-frames` | 0, 0 (all) | First photograph to analyse, and how many |
| `--roi X Y R` | automatic | Specimen circle in original-image pixels |
| `--max-width` | 960 | Working width in pixels; `0` keeps the original resolution |
| `--crack-method` | `all` | `colour`, `darkness`, `combined` (pixels found by both), `both` (colour and darkness separately) or `all` (the three) |
| `--crack-sigma`, `--crack-min-delta-e` | 3, 3 | Colour method: threshold above the median ΔE\*ab, in robust standard deviations and in ΔE\*ab units |
| `--reflection-lstar` | 85 | Pixels this light are treated as lamp reflections |
| `--min-colour-step-delta-e` | 1 | Smallest frame-to-frame ΔE\*ab added to the cumulative colour map |
| `--colour-lags`, `--colour-lag-thresholds` | 10 30 50 100; 2 3 4 5 | Extra cumulative colour maps comparing frames N apart |
| `--mm-per-pixel` | none | Calibration for the displacement map |
| `--workers` | CPU count − 2 (max 12) | Parallel processes; results do not depend on it |
| `--replot DIR` (+ `--videos`, `--select-frames`) | — | Redraw figures and, if asked, videos; export chosen frames and `selected_fractures.json` |

## What it does

1. **Specimen and alignment:** finds the specimen circle (Hough transform) and removes camera motion by aligning each photograph to the reference with ECC registration (rotation and translation), using the rigid ring around the specimen.
2. **Cracks:** marks crack candidates by colour change (ΔE\*ab to the reference, excluding lamp reflections), by darkness (thin lines darker than their surroundings), or both. For each frame it records the crack area, the number of fragments, the enclosed blocks (peds), the Euler number and the box-counting fractal dimension, plus the time at which each pixel first cracked.
3. **Deformation:** dense optical flow (Farnebäck) between consecutive photographs, accumulated into apparent strain and displacement maps.
4. **Colour:** CIELAB colour difference (ΔE\*ab, CIE76) to the reference, cumulative frame-to-frame changes above a threshold, colour versus radius and time (drying front), and histograms of ten colour quantities.
5. **Control:** checks that the area outside the specimen does not change colour (lighting, exposure and white balance stable).

## Output

| File | Content |
|---|---|
| `roi_preview.png` | The specimen circle used. **Check it first.** |
| `frame_metrics.csv` | One row per photograph with all the measurements |
| `colour_histograms.csv` | Colour histograms of every photograph |
| `plot_data.npz` | All the data needed to redraw the figures |
| `analysis_settings.json`, `run_parameters_log.txt` | Settings of the run, and a log of every run |
| `surroundings_check.json` | Result of the lighting check |
| `*.png` | Maps of crack emergence, strain, displacement and colour change; time series of colour, crack geometry and the surroundings |
| `crack_timelapse.mp4`, `colour_timelapse.mp4`, `cumulative_colour_timelapse.mp4`, … | Photographs beside the evolving maps |

## Limitations

- **Strain and displacement are apparent, not calibrated DIC.** They come from optical flow on an unspeckled surface seen by one camera. Curling and shrinkage of the layer out of the image plane are read as in-plane motion. Running sums also accumulate noise.
- **Crack detection is heuristic.** It has not been validated against hand-marked cracks; shadows, reflections or debris can be marked as cracks.
- Colours are as recorded by the camera, so they depend on lighting, exposure and white balance.
