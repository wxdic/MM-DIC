# MM-DIC

**Macro–micro digital image correlation for high-spatial-frequency deformation measurement with full-resolution subpixel refinement**

## Overview

MM-DIC is a deep learning-based digital image correlation (DIC) framework designed to improve the measurement of rapidly varying displacement fields by separating global correspondence estimation from fine-scale displacement localization.

The framework combines three complementary stages:

- **Global matching:** Transformer-based correspondence estimation for coarse displacement initialization.
- **Half-resolution refinement:** Recurrent refinement of the initial displacement field.
- **Full-resolution subpixel refinement:** Local correlation on the original image grid using the proposed SubpixelCorr module to refine fine-scale displacement estimates.

## Framework
![Overall architecture of MM-DIC](figures/MM-DIC.png)
The overall framework consists of global correspondence estimation, half-resolution recurrent refinement, and full-resolution subpixel refinement.

## Repository Status

This repository provides the core implementation framework of MM-DIC during manuscript peer review. The complete source code, trained model weights, detailed training configurations, data generation scripts, and evaluation scripts will be released upon acceptance of the manuscript.

## Acknowledgements

We acknowledge the contributions of the open-source DIC and optical flow research communities, including DICTr, and the publicly available [DIC Challenge](https://idics.org/challenge/) benchmark datasets used in our study.

## Citation

The associated manuscript is currently under review. Citation information will be updated upon publication.
