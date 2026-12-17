# Listening to drying clay: acoustic emission for monitoring desiccation cracking

[![DOI](https://zenodo.org/badge/github/1244000849.svg)](https://doi.org/10.5281/zenodo.25336282)

Master's thesis (provisional title), MSc in Physics of Complex Systems and Biophysics, Universitat de Barcelona. **Work in progress.**

- **Author:** Agostina Iozzi Acosta
- **Supervisor:** Prof. Eduard Vives
- **Group:** Functional Materials and Phase Transitions Group, Department of Condensed Matter Physics, Universitat de Barcelona
- **Defence:** expected on 4 February 2027

## Research question

When and where does drying clay crack? Clay is a porous medium: as it dries, capillary suction, shrinkage and, eventually, evaporation-driven drainage act together. This project combines acoustic emission (AE) with time-lapse photography to follow desiccation cracking in thin clay layers.

## Experimental set-up

- **Samples:** earthenware clay, oven-dried and milled in a planetary ball mill (Retsch PM 100). Particle-size distribution of all samples measured by laser diffraction (Beckman Coulter LS 13 320).
- **Base:** circular aluminium base, 16 cm outer and 14 cm inner diameter; the 1 cm annulus is covered by a white plastic cover.
- **Heating:** Philips IR-175C-PAR infrared lamp, 37 cm above the aluminium base, aimed left to illuminate the clay.
- **Acoustic emission:** four Physical Acoustics (PAC) Micro80 sensors, equally spaced by 90° around the clay opening and mounted through 1 cm holes in the cover (each sensor is 1.3 cm high). 60 dB preamplifiers, 23 dB acquisition threshold, 100 µs hit-definition time; PCI-2 acquisition card with AEwin.
- **Imaging:** TOMLOV camera fixed 1 m above the sample; 1920 × 1080 px photographs every 10 s.
- **Mass:** Sartorius CPA1003S balance (10⁻³ g resolution, read every 10 s), integrated into the LabVIEW acquisition.
- **Temperature:** Pt-100 sensor in a 0.5 cm hole, halfway between two neighbouring AE sensors.
- **Runs:** six drying runs (three in July and three in October 2026), with synchronous acquisition of AE, photographs, temperature and mass.

## Analysis

All analysis is done in Python, with two scripts in [`code_and_data/`](code_and_data):

- **`dta_analysis.py`** reads the raw binary `.DTA` files written by AEwin, extracts every AE hit (amplitude, duration, counts, rise time, frequency, absolute energy) and the temperature channel, and produces hit catalogues (CSV), activity timelines, energy distributions and maximum-likelihood fits of the power-law exponent of the energy distribution as a function of the lower cutoff.
- **`crack_deformation.py`** aligns the photographs (ECC registration), detects crack candidates, tracks the topology (Euler number) and fractal dimension of the crack network, estimates apparent (uncalibrated, optical-flow) strain and displacement fields, and maps CIELAB colour differences, including cumulative frame-to-frame colour changes that trace the crack network and the drying front.

## Preliminary results

- In three July runs, AE energies spanned three decades in the aJ regime, but the maximum-likelihood exponent drifted from 1.33 to 1.95 as the lower cutoff rose to 1 aJ (no plateau): the distribution is not a pure power law.
- AE timing was reproducible across the July runs, but bursty in the wetter, thinner October layers.
- CIELAB colour differences showed that each layer darkened, then lightened as it dried, and colour steps summed above noise mapped the crack network.
- I interpret the drying front, which I track through the clay's lightening, as air invading the pores.

## Ongoing work

- Comparing AE with the crack maps
- Fractal and network properties of the crack networks (fractal dimension, Euler number)
- Deformation and strain fields
- The centre-to-rim drying front
- Crack detection and prediction

## Repository contents

| Path | Description |
|---|---|
| `code_and_data/dta_analysis.py` | Acoustic-emission analysis of the raw AEwin `.DTA` files |
| `code_and_data/crack_deformation.py` | Image analysis of the time-lapse photographs |
| `code_and_data/crack_plots.py`, `real_colour.py`, `progress.py` | Modules used by `crack_deformation.py` (figures, real-colour views, progress bars) |
| `code_and_data/gnuplot_export.py` | Module used by `dta_analysis.py --gnuplot` |
| `code_and_data/dta_analysis.md`, `crack_deformation.md` | Short documentation of each script |
| `code_and_data/2026-07-28.tar.gz` | Example of real data: the drying run of 28 July 2026 (stored with Git LFS) |
| `presentations/poster.pdf` | Poster for the UBICS Day 2026 poster session (session postponed due to a weather alert; new date to be confirmed) |
| `presentations/ae_presentation.pdf` | Group seminar, 9 October 2026: *Listening to drying clay: acoustic emission for monitoring desiccation cracking* |
| `presentations/image_presentation.pdf` | Group seminar, 14 December 2026: *Following fractures: a visual approach to drying clay* |

## Example data

The file `code_and_data/2026-07-28.tar.gz` contains the real data of the whole drying run of 28 July 2026:

1. **Acoustic emission:** one raw AEwin `.DTA` file with the whole day, read by `dta_analysis.py`.
2. **Photographs:** the photographs of the whole day, one every 10 s, named by the camera with the capture time (`WIN_YYYYMMDD_HH_MM_SS*.jpg`), read by `crack_deformation.py`.

The set-up and acquisition settings are described above under *Experimental set-up*.

## Running the code

Requirements: Python 3.10 or later, with NumPy, Matplotlib, Pillow and OpenCV (`pip install numpy matplotlib pillow opencv-python`).

The example data is stored with [Git LFS](https://git-lfs.com/): install Git LFS before cloning, or download the file from the GitHub web page. Then extract it:

```bash
tar -xzf code_and_data/2026-07-28.tar.gz
```

Acoustic emission (AE files are named `TEST_dd_mm_yy_N.DTA`):

```bash
python code_and_data/dta_analysis.py 2026-07-28 --outdir results_ae
```

Photographs (files named by the camera as `WIN_YYYYMMDD_HH_MM_SS*.jpg`):

```bash
python code_and_data/crack_deformation.py 2026-07-28 --output results_images
```

(`crack_deformation.py` reads only the image files in the folder, so the `.DTA` file can stay next to the photographs.)

Both scripts print a full list of options with `--help`. A short description of each script, its options, outputs and limitations is in [`code_and_data/dta_analysis.md`](code_and_data/dta_analysis.md) and [`code_and_data/crack_deformation.md`](code_and_data/crack_deformation.md).

## Acknowledgements

This project builds on previous work by D. E. Soto Parra and A. Planes. I thank A. Planes for discussions on results and problems.

## Licensing

Licensing is described in the LICENSE files:

* Python code in the folder `code_and_data` (`*.py`): MIT License ([`LICENSE`](LICENSE))
* Example dataset `code_and_data/2026-07-28.tar.gz`: Creative Commons Attribution 4.0 International ([`DATA LICENSE`](DATA%20LICENSE))
* Poster and presentations in the folder `presentations`: © the authors, all rights reserved

## Authorship, publication and DOI

* Master's thesis, Universitat de Barcelona; not yet published. The results are preliminary.
* DOI (all versions): [10.5281/zenodo.25336282](https://doi.org/10.5281/zenodo.25336282); version 1.0.0: [10.5281/zenodo.25336283](https://doi.org/10.5281/zenodo.25336283)
* Author: Agostina Iozzi Acosta
   * ORCID: [0009-0004-6370-8601](https://orcid.org/0009-0004-6370-8601)
   * GitHub: [@AgostinaIozzi](https://github.com/AgostinaIozzi)
* Supervisor: Eduard Vives, Functional Materials and Phase Transitions Group, Universitat de Barcelona

If you use the code or the data, please cite it with its DOI. I would be glad to hear from you.
