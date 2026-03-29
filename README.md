# Simulation-Based Inference for 2D Brain Tumor Growth Prediction

A likelihood-free Bayesian inference framework for estimating patient-specific glioma growth parameters from 2D MRI tumour masks, using the Fisher-KPP reaction-diffusion model and Neural Posterior Estimation (NPE).

---

## Overview

Glioma growth is governed by two biophysical parameters: the diffusion coefficient **D** (cell motility) and the proliferation rate **ρ**. Estimating these from a single MRI snapshot is an ill-posed inverse problem — multiple (D, ρ) pairs can produce visually identical tumour masks (wave-speed degeneracy: v ≈ 2√(Dρ)).

This project addresses the problem with a full SBI pipeline:

1. **Forward simulator** — solves the Fisher-KPP PDE on a 64×64 grid
2. **DDPM quality filter** — rejects physically implausible simulated masks
3. **NPE posterior estimator** — Neural Spline Flow trained on (mask, θ) pairs
4. **Deep ensemble** — 4 independent NPE models to quantify D–ρ degeneracy
5. **Calibration check** — Simulation-Based Calibration (SBC) rank histograms

---

## Project Structure

```
.
├── benchmark_train.py              # GPU speed & memory benchmark for diffusion training
├── src/
│   ├── simulation/
│   │   └── simulator.py            # Fisher-KPP PDE solver (finite difference)
│   ├── data_processing/
│   │   └── extract_masks.py        # BraTS2021 → 64×64 binary tumour masks
│   ├── diffusion/
│   │   ├── train_diffusion.py      # DDPM training (UNet2D, cosine schedule)
│   │   └── evaluate_diffusion.py   # DDPM evaluation & mask quality filtering
│   └── sbi/
│       ├── train_sbi.py            # NPE training (TumorSummaryNet + Neural Spline Flow)
│       ├── inference.py            # Posterior sampling for a single patient
│       ├── evaluate_sbi.py         # MAE evaluation over the test set
│       ├── validate_posterior.py   # Corner plots & posterior diagnostics
│       ├── validate_pairs.py       # Simulator output sanity checks
│       ├── filter-samples.py       # DDPM-based simulation filter
│       ├── extra_plots.py          # Degeneracy grid + SBC rank histograms
│       └── generate_heatmap.py     # Probabilistic future-growth heatmap
```

---

## Methods

### Forward Model

The Fisher-KPP PDE:

$$\frac{\partial u}{\partial t} = D \nabla^2 u + \rho u (1 - u)$$

is solved with explicit finite differences on a 64×64 spatial grid, dt = 0.1, for 200 time steps. Parameters are sampled from uniform priors: D ∈ [0.01, 0.50], ρ ∈ [0.05, 0.30].

### DDPM Quality Filter

A Denoising Diffusion Probabilistic Model (DDPM) is trained on real BraTS2021 masks. The per-sample ELBO is used to score simulated masks and discard outliers before NPE training.

### Neural Posterior Estimation

A CNN summary network (**TumorSummaryNet**: 3 conv blocks → 32-dim embedding) compresses each mask into a fixed-length feature vector. A Neural Spline Flow is then trained via NPE to approximate the posterior p(θ | x).

A **deep ensemble of M = 4** independently trained posteriors is used to mitigate overconfident D–ρ estimates arising from the wave-speed degeneracy.

### Calibration

Posterior calibration is verified with **Simulation-Based Calibration (SBC)**: rank statistics across 100 held-out ground-truth parameters should follow a uniform distribution.

---

## Data

[BraTS2021](https://www.synapse.org/#!Synapse:syn27046444/wiki/616571) — Brain Tumour Segmentation Challenge 2021.

Place the raw dataset under `data/raw/` and run `extract_masks.py` to produce `data/processed/tumor_masks.pt`.

---

## Requirements

```
torch
torchvision
sbi
diffusers
numpy
matplotlib
tqdm
nibabel
```

Install with:

```bash
pip install torch torchvision sbi diffusers numpy matplotlib tqdm nibabel
```

---

## Usage

```bash
# 1. Extract masks from BraTS2021
python src/data_processing/extract_masks.py

# 2. Train the DDPM quality filter
python src/diffusion/train_diffusion.py

# 3. Filter simulated samples
python src/sbi/filter-samples.py

# 4. Train the NPE posterior
python src/sbi/train_sbi.py

# 5. Run inference on a patient
python src/sbi/inference.py

# 6. Evaluate (MAE)
python src/sbi/evaluate_sbi.py

# 7. Posterior diagnostics
python src/sbi/validate_posterior.py

# 8. Advanced plots (degeneracy grid, SBC)
python src/sbi/extra_plots.py

# 9. Probabilistic growth heatmap
python src/sbi/generate_heatmap.py
```

---

## Results

| Metric | Value |
|--------|-------|
| MAE — D | 0.0412 |
| MAE — ρ | 0.0251 |
| Median IoU | 0.71 |

Posterior calibration: rank histograms for all four parameters (D, ρ, x₀, y₀) are approximately uniform, confirming well-calibrated uncertainty estimates.
