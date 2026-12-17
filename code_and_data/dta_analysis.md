# `dta_analysis.py` — acoustic-emission analysis

Reads the raw binary `.DTA` files written by AEwin (Physical Acoustics/MISTRAS, PCI-2 card) during a drying run, extracts every acoustic-emission (AE) hit and the continuous signals, and produces hit catalogues, figures and a record of the acquisition settings.

## Input

- **AE files** named `TEST_dd_mm_yy_N.DTA` (`N` = test number). Files from the same day are joined into one continuous timeline. Files whose names do not follow this pattern are ignored.
- **Optional:**
  - a `mass/` folder, in the working directory or next to the script, with the balance logs (`mass_dd_mm_yyyy`, optionally followed by `_N`), used for the mass-versus-time figure;
  - the AEwin layout file (`.lay`), used to check that the acquisition settings match;
  - `selected_fractures.json`, exported by `crack_deformation.py --replot ... --select-frames ...`, to mark the photographed fractures on the AE timelines.

## Usage

```bash
python dta_analysis.py 2026-07-28 --outdir results_ae
```

| Option | Default | Effect |
|---|---|---|
| `files` | `.` | `.DTA` files, glob patterns or folders |
| `--outdir` | date-based name | Output folder |
| `--recompute` | off | Ignore the cache and decode the files again |
| `--no-plots` / `--no-csv` | off | Skip the figures / the CSV catalogues |
| `--range FROM TO` | all | Keep only test numbers in this range |
| `--plot-sections` | none | Also plot time windows, in minutes, e.g. `0-200,200-800` |
| `--fractures` | none | `selected_fractures.json` from the image analysis (one day only) |
| `--experiment-start` | from photos or AE setup | Start time of the experiment, e.g. `2026-07-28T15:23:49` |
| `--lay-file` | `Agos_4sensors_01.lay` | Layout file for the settings check |
| `--gnuplot` | off | Write the per-hit plots as editable gnuplot scripts instead of PNGs |

## What it does

1. **Decodes** each `.DTA` file record by record: hit features (amplitude, duration, counts, rise time, average frequency, absolute energy), waveforms, the time-driven signal level of each channel and the temperature channel. The result is cached (`cache/`), so later runs are fast.
2. **Filters** the hits: zero-duration hits (electrical spikes) are removed.
3. **Computes** activity per 20-minute bin, cumulative counts and energy, log-binned probability densities, and the maximum-likelihood exponent of the energy distribution, ε̂ = 1 + n / Σ ln(E/E_min), for about 60 lower cutoffs E_min (Clauset, Shalizi & Newman, *SIAM Rev.* 51, 661, 2009). A pure power law gives a plateau of ε̂ versus E_min.
4. **Plots** all of this per day and per channel and, if there are several days, compares them.

## Output

| File | Content |
|---|---|
| `<file>_hits.csv`, `<file>_all_hits.csv` | Hit catalogue after filtering, and complete |
| `*.png` | Activity, amplitude, energy and duration distributions, ML-exponent scan, waveforms and spectra, temperature and mass versus time |
| `fixed_parameters.md` | Acquisition settings of the first run; later runs are checked against it |
| `Fixed_parameters_<dates>_from_<test>_to_<test>.md` | The same table for this run |

## Limitations

- The `.DTA` format is not documented. The record layout and two calibration constants (absolute energy and temperature) were found by comparing the decoded values with AEwin's own text export.
- The four channels are compared, but hits are not located in space.
- `--all-csv` currently has no effect: the complete catalogue is always written. `--no-gif`, `--gif-max-frames` and `--gif-fps` have no effect either, because GIF export is disabled.
