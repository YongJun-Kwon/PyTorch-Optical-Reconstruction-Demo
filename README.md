# Synthetic Optical Image Reconstruction in PyTorch

How much of an image can be recovered from two blurry measurements when the optical aberrations are known? This CPU-only example uses phase-diverse observations and a differentiable imaging model to reconstruct a synthetic test pattern.

This independent portfolio demo illustrates a method related to my earlier work on optical imaging and reconstruction. It was written from scratch for public sharing. It uses no original research code, measurements, trained weights, or results, and does not reproduce the original experiment.

![Four-panel synthetic example: target, defocus A, defocus B, and reconstruction](docs/synthetic-comparison.png)

*Left to right: synthetic target, noisy observation A, noisy observation B, and reconstruction from both observations. These are generated demo outputs, not experimental data.*

## Run

Use Python 3.10+ with a supported PyTorch build.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reconstruct.py
python -m unittest -v
```

The demo generates a test pattern, two noisy observations, and the reconstruction plus a side-by-side comparison as grayscale PNGs under `output/`. It also writes `metrics.json`, separating agreement with the noisy observations from accuracy against the known synthetic target. Run `python reconstruct.py --help` for controls. No external datasets, GPU, or credentials are needed.

## Model

- **Forward model:** For each observation, build a circular pupil with defocus, spherical aberration, and astigmatism. The normalized Fourier intensity of the pupil is its point-spread function (PSF). Convolve the test pattern with each PSF and add Gaussian noise. The defocus differs between the two captures.
- **Inverse problem:** Hold both PSFs fixed and recover one shared image. Adam minimizes the average squared residual against the two observations, plus a total-variation penalty that discourages pixel-scale noise. The estimate is constrained to the interval `[0, 1]`; the original image is used only for evaluation.
- **Scope:** This is non-blind, shift-invariant deconvolution with periodic boundaries, not blind aberration recovery or a trained neural network. The checks concern only the default synthetic example and do not establish performance on real optics.
