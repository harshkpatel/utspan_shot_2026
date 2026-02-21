# 🏀 SPL × UTSPAN 2026 Data Challenge

**Predicting basketball free-throw landing outcomes from 3D motion capture data**

[Kaggle Competition](https://kaggle.com/competitions/spl-utspan-data-challenge-2026) | [Methodology (PDF)](methodology.pdf)

## Overview

This repository contains our solution for the 2026 SPL × UTSPAN Data Challenge, where the goal is to predict three shot landing outcomes — **Angle**, **Depth**, and **Left/Right** — from markerless 3D motion capture data of basketball free throws.

Our best submission (**v24b**, Public LB: **0.007828**) combines:

- **106 handcrafted biomechanical features** from H36M skeleton sequences
- **MotionBERT DSTformer embeddings** (PCA-compressed to 150 dims)
- **Per-participant XGBoost models** with optimal shrinkage

## Repository Structure

```
├── pipelines/              # All pipeline versions (v3 → v30)
│   ├── 29_v24b_motionbert_biomech.py   # ← Best pipeline
│   ├── 07_v6_stacking_pipeline.py      # Foundational feature engineering
│   ├── 11_v10_physics_features.py      # Physics-informed features
│   └── ...
├── notebooks/              # Colab notebooks
│   ├── v24b_motionbert_full_complete.ipynb  # ← Best notebook (run on Colab)
│   ├── v25_ultimate.ipynb                  # Kitchen-sink experiment
│   └── generate_*.py                      # Notebook generators
├── docs/                   # Analysis reports
├── methodology.tex/.pdf    # Competition methodology writeup
└── analysis/               # EDA and forensic analysis scripts
```

## Approach

### Feature Engineering

| Category           | Features | Description                                               |
| ------------------ | -------- | --------------------------------------------------------- |
| Release Mechanics  | 15       | Joint angles, trunk lean, release height, guide hand      |
| Release Velocities | 12       | Wrist/elbow/shoulder speeds, launch angles                |
| Kinetic Chain      | 6        | Proximal-to-distal timing (Hip→Knee→Shoulder→Elbow→Wrist) |
| Phase Segmentation | 8        | Prep/ascent/follow-through durations and ratios           |
| Follow-Through     | 6        | Trajectory straightness, deceleration, elbow stability    |
| Trajectory Stats   | 59       | Per-joint mean/std/range across full shot                 |
| **MotionBERT**     | **150**  | DSTformer embeddings → PCA(150)                           |

### Modeling

- **Per-target regression**: Independent XGBoost models for each of the 3 targets
- **Per-participant LOOCV**: Separate models per participant (5 PIDs × 3 targets)
- **Shrinkage**: Optimal α toward LOO-corrected PID mean, swept per target
- **Ensemble**: 5-seed averaging for variance reduction
- **Regularization**: Conservative XGBoost params (depth=3, λ=5.0, α=1.5)

### Pipeline Evolution

We iterated through **30+ pipeline versions**, exploring:

- Statistical features → biomechanical features → physics-informed features
- CNN, ST-GCN, and transformer architectures
- Various validation strategies (k-fold, LOO, per-PID LOO)
- MotionBERT embedding extraction and PCA compression
- Feature selection via SHAP, correlation, and ablation studies

## Running

The main notebook (`v24b_motionbert_full_complete.ipynb`) runs end-to-end on **Google Colab with GPU**:

1. Upload `train.csv` and `test.csv` to Colab
2. Open and run the notebook (GPU runtime recommended for MotionBERT)
3. Download the generated submission CSV

## Citation

```
Rob Mackowiak. SPLxUTSPAN 2026 Data Challenge.
https://kaggle.com/competitions/spl-utspan-data-challenge-2026, 2026. Kaggle.
```
