# Listening to drying clay: acoustic emission for monitoring desiccation cracking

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
- **Acoustic emission:** four Physical Acoustics (PAC) Micro80 sensors, equally spaced by 90° around the clay opening and mounted through 1 cm holes in the cover (each sensor is 1.3 cm high). 60 dB preamplifiers, 23 dB acquisition threshold, 100 µs hit-definition time.
- **Imaging:** TOMLOV camera fixed 1 m above the sample; 1920 × 1080 px photographs every 10 s.
- **Mass:** Sartorius CPA1003S balance (10⁻³ g resolution, read every 10 s), integrated into the LabVIEW acquisition.
- **Temperature:** Pt-100 sensor in a 0.5 cm hole, halfway between two neighbouring AE sensors.
- **Runs:** six drying runs of 15–19 h, with synchronous acquisition of AE, photographs, temperature and mass.

## Analysis

All analysis is done in Python: AE catalogues, maximum-likelihood fits of the AE energy distributions, photograph alignment and CIELAB colour-difference maps of the cracks.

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

## Files

| File | Description |
|---|---|
| `poster.pdf` | Poster accepted for the UBICS Day 2026 poster session (session postponed due to a weather alert; new date to be confirmed) |
| `ae_presentation.pdf` | Group seminar, 9 October 2026: *Listening to drying clay: acoustic emission for monitoring desiccation cracking* |
| `image_presentation.pdf` | Group seminar, 14 December 2026: *Following fractures: a visual approach to drying clay* |

## Acknowledgements

This project builds on previous work by D. E. Soto Parra and A. Planes. I thank A. Planes for discussions on results and problems.

## Status and reuse

The results are preliminary and unpublished. Please contact me before reusing any data or figures.

ORCID: [0009-0004-6370-8601](https://orcid.org/0009-0004-6370-8601)
