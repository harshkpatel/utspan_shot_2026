# Methodology

**GitHub:** [LINK_HERE]

## Overview

Our approach predicts basketball free-throw landing outcomes (Angle, Depth, Left/Right) by combining exhaustive biomechanical feature engineering with participant-specialized gradient boosted tree models. Rather than training a single model across all shooters, we train **15 independent models** — one per participant × target combination — each with a custom-selected subset of feature blocks chosen through cross-validated forward selection. This participant-specific modeling philosophy reflects the biomechanical reality that different shooters exhibit fundamentally different movement patterns, and the features most predictive of shot outcomes vary across individuals.

## Data Representation

The raw data consists of 3D keypoint trajectories for 69 body landmarks tracked across approximately 240 frames per shot via markerless motion capture. We parse all available joints including core skeletal landmarks (shoulders, elbows, wrists, hips, knees), individual finger joints (40 total across both hands), eye and ear positions, and toe landmarks. Each coordinate time series is stored as a NumPy array, enabling efficient vectorized computation across the full temporal extent of each shot.

A critical preprocessing step is **release frame detection**, which identifies the moment of ball release. We combine two signals — peak wrist speed and peak wrist height — using a weighted average (60% speed, 40% height), constrained to a plausible temporal window (30%–85% of the shot duration). This anchors all phase-relative features to a biomechanically meaningful reference point.

## Feature Engineering

Our feature pipeline extracts **1,700+ handcrafted features** organized into 18 modular blocks, each grounded in sports biomechanics literature:

**Statistical Features (~756):** For each of 21 essential joints × 3 axes, we compute 12 summary statistics (mean, std, min, max, median, range, quartiles, IQR, skewness, kurtosis, final value), capturing the overall trajectory shape.

**Biomechanical Features (~300):** Joint angles at release and start (elbow, shoulder, knee, hip, trunk) with temporal changes; full kinematic profiles (velocity, acceleration, jerk) for 10 key joints; kinetic chain timing analysis measuring the proximal-to-distal sequential activation pattern from knee → hip → shoulder → elbow → wrist; and phase-specific statistics computed separately for preparation, ascent, and follow-through phases.

**Physics-Informed Features (~41):** Derived from projectile mechanics, including estimated launch angle and speed, predicted ball trajectory depth and lateral position at the rim based on Newtonian projectile equations, wrist angular velocity as a spin proxy, shooting plane deviation from the rim direction, and coordination timing lags between proximal and distal joints.

**Spatial and Alignment Features (~50):** Release point geometry relative to the rim, body-rim alignment angles, shooting plane consistency, trunk lean and rotation, center-of-mass position and velocity, guide hand separation mechanics (critical for left/right deviation per the literature), and body midline alignment.

**Disjoint Features (~118):** Head/gaze orientation (25 features including gaze elevation, head stability, and head-to-rim angles), finger mechanics (77 features covering curl angles, tip speeds, grip width, and inter-finger spread for both shooting and guide hands), and foot balance (16 features including stance width, heel lift, and weight distribution).

**Temporal Consistency Features (~86):** Functional Data Analysis spline derivatives capturing smooth velocity/acceleration at release, Dynamic Time Warping deviation measuring each shot's trajectory similarity to the participant's mean template, and post-release follow-through kinematics at 3, 5, and 10 frames after release.

**Time-Series Complexity Features (~270):** Research-backed features including catch22 canonical time-series features (22 per signal), sample entropy measuring movement regularity, wavelet decomposition energy at 4 frequency bands capturing multi-scale dynamics, and Detrended Fluctuation Analysis quantifying fractal scaling properties of joint trajectories. These are applied to the three primary shooting arm joints (wrist, elbow, shoulder) across all three spatial axes.

**MotionBERT Embeddings (~100):** We leverage a pretrained MotionBERT DSTformer model to extract deep motion representations. Raw 17-joint H36M-format skeleton sequences are fed through the transformer encoder, mean-pooled across time, and reduced to 100 components via PCA (capturing >95% variance). These embeddings encode holistic motion patterns that complement handcrafted features.

## Modeling Strategy

Our modeling strategy rests on three key design decisions:

**Per-target regression:** We train completely independent models for Angle, Depth, and Left/Right. These targets respond to different biomechanical mechanisms — release angle and wrist snap drive depth, while guide hand forces and shooting plane alignment drive lateral deviation. Separate models allow each to learn its relevant feature interactions without interference.

**Per-participant specialization:** We train separate models per participant ID, reflecting the well-documented finding that individual shooting styles produce distinct biomechanical signatures. Each participant has unique anthropometry, shooting mechanics, and consistency profiles. Within each PID, we use Leave-One-Out Cross-Validation (LOOCV) for evaluation, as the small per-participant sample size (~50–100 shots) makes k-fold splitting unreliable.

**Per-PID × per-target feature block selection:** The core innovation of our approach. For each of the 15 PID × target combinations, we perform a greedy forward selection over our 18 feature blocks. Starting with the individually strongest block (scored via LOOCV), we iteratively add blocks that improve the LOOCV score. This yields customized feature sets — for example, one participant's angle prediction may rely on kinematics and FDA splines, while another's depth prediction benefits from physics features and finger mechanics.

The base learner is XGBoost with conservative regularization (max_depth=3, min_child_weight=10, reg_alpha=1.5, reg_lambda=5.0, learning_rate=0.02, 500 estimators) to prevent overfitting on small per-PID datasets. We use base_margin to inject participant-level means as a prior, allowing the gradient boosting to learn residual corrections.

## Submission Generation

Final predictions use a **10-seed ensemble**: for each PID × target, we train 10 XGBoost models with different random seeds and average their predictions, reducing variance. Predictions are MinMax-scaled to [0, 1] using the provided scaler parameters before submission.

## Validation

Our validation relies on per-PID LOOCV with shrinkage analysis. We observed that optimal shrinkage parameters vary dramatically across targets: Angle benefits from strong shrinkage toward the PID mean (α ≈ 0.6), while Depth and Left/Right prefer slight anti-shrinkage (α ≈ -0.1), confirming that these targets have fundamentally different signal structures relative to individual baselines.
