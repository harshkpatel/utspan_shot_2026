#!/usr/bin/env python3
"""
24_v21_first_principles.py — SPL × UTSPAN 2026 Data Challenge
===============================================================
v21: First-Principles Blueprint Pipeline

Implements 5 paradigm shifts from first_principles_blueprint.md:
  Shift 1: Within-Subject Z-Transform (pool physics across PIDs)
  Shift 2: FDA Spline Kinematics (noise-free derivatives)
  Shift 3: Target Cascading (Angle → Depth → Left/Right)
  Shift 4: Continuous-Prior Regressors (BayesianRidge, GPR)
  Shift 5: Repeated Stratified Group K-Fold CV

Goal: Break the 0.0080 sMSE barrier.

Best previous: v17_multiseed LB = 0.008039
Competition leader: Tavi3340 LB = 0.006619

Usage:
  cd pipelines/
  python3 24_v21_first_principles.py
"""

import json as json_lib
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# ════════════════════════════════════════════════════════════════════════════
#  1. CONFIG & CONSTANTS
# ════════════════════════════════════════════════════════════════════════════

TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}

# Known rim center from v6 pipeline
RIM_CENTER = np.array([5.25, -25.0, 10.0])

# Keypoints relevant for shooting mechanics
ESSENTIAL_PARTS = [
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_thumb", "left_pinky",
    "right_thumb", "right_pinky", "mid_hip", "neck", "nose",
]
KEYPOINT_COLS = [f"{p}_{a}" for p in ESSENTIAL_PARTS for a in ["x", "y", "z"]]

# FDA spline smoothing factor (controls noise absorption)
SPLINE_SMOOTHING = 0.5

# CV config
N_SPLITS = 5
N_REPEATS = 10

# Submission output directory
SUB_DIR = os.path.join(os.path.dirname(__file__), "..", "submissions", "v21")


# ════════════════════════════════════════════════════════════════════════════
#  2. DATA LOADING
# ════════════════════════════════════════════════════════════════════════════

def load_and_parse(csv_path):
    """Load CSV and parse stringified time-series columns."""
    print(f"  Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    ts = {}
    for col in KEYPOINT_COLS:
        if col in df.columns:
            ts[col] = df[col].apply(
                lambda v: np.array(json_lib.loads(v.replace("nan", "null")), dtype=float)
            )
    return df, ts


# ════════════════════════════════════════════════════════════════════════════
#  3. RELEASE FRAME DETECTION (from v6)
# ════════════════════════════════════════════════════════════════════════════

def _get_3d(ts_dict, joint, i, frame):
    """Get 3D position of a joint at a specific frame."""
    n = len(ts_dict[f"{joint}_x"].iloc[i])
    f = min(frame, n - 1)
    return np.array([
        ts_dict[f"{joint}_x"].iloc[i][f],
        ts_dict[f"{joint}_y"].iloc[i][f],
        ts_dict[f"{joint}_z"].iloc[i][f],
    ])


def _release_frame(ts_dict, i):
    """Find release frame using wrist speed peak + y-peak hybrid (from v6)."""
    wx = ts_dict["right_wrist_x"].iloc[i]
    wy = ts_dict["right_wrist_y"].iloc[i]
    wz = ts_dict["right_wrist_z"].iloc[i]
    nf = len(wy)

    vx = np.gradient(wx); vy = np.gradient(wy); vz = np.gradient(wz)
    speed = np.sqrt(vx**2 + vy**2 + vz**2)
    kernel = np.ones(5) / 5
    speed_smooth = np.convolve(speed, kernel, mode='same')

    search_start = int(nf * 0.15)
    search_end = int(nf * 0.95)

    rf_speed = search_start + int(np.nanargmax(speed_smooth[search_start:search_end]))
    rf_y = search_start + int(np.nanargmax(wy[search_start:search_end]))

    y_range = np.nanmax(wy) - np.nanmin(wy)
    if y_range > 2.0:
        rf = int(0.4 * rf_speed + 0.6 * rf_y)
    elif y_range > 1.0:
        rf = int(0.5 * rf_speed + 0.5 * rf_y)
    else:
        rf = rf_speed

    return max(5, min(rf, nf - 6))


def joint_angle_3d(a, b, c):
    """Angle at vertex b formed by rays b→a and b→c, in degrees."""
    ba = a - b; bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-10)
    return np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))


# ════════════════════════════════════════════════════════════════════════════
#  4. SHIFT 2: FDA SPLINE FEATURE EXTRACTION
# ════════════════════════════════════════════════════════════════════════════

def _fit_spline_and_derivatives(coords, t_release, window=15):
    """
    Fit a cubic smoothing spline to coordinate data around the release frame.
    Returns: (position, velocity, acceleration) at t_release.
    """
    nf = len(coords)
    # Extract window around release
    start = max(0, t_release - window)
    end = min(nf, t_release + 5)  # include a few frames after release

    segment = coords[start:end]

    # Clean NaN values
    valid_mask = ~np.isnan(segment)
    if valid_mask.sum() < 4:
        return np.nan, np.nan, np.nan

    t = np.arange(len(segment))
    t_valid = t[valid_mask]
    s_valid = segment[valid_mask]

    try:
        # UnivariateSpline with smoothing
        spline = UnivariateSpline(t_valid, s_valid, k=3, s=SPLINE_SMOOTHING * len(t_valid))
        t_eval = t_release - start  # local coordinate of release frame

        pos = float(spline(t_eval))
        vel = float(spline.derivative(n=1)(t_eval))
        acc = float(spline.derivative(n=2)(t_eval))
        return pos, vel, acc
    except Exception:
        return np.nan, np.nan, np.nan


def compute_fda_features(ts_dict, n_samples):
    """
    Shift 2: Functional Data Analysis features.

    For each shot, fit cubic smoothing splines to the shooting hand, wrist,
    and elbow trajectories near the release frame. Extract smooth velocity
    and acceleration at the exact release point.

    Returns ~35 carefully curated features.
    """
    feature_names = []
    feature_data = []

    # Joints to model with splines
    spline_joints = ["right_wrist", "right_elbow", "right_shoulder"]
    axes = ["x", "y", "z"]

    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        row = {}

        # ── A: Spline-derived position, velocity, acceleration ──
        for joint in spline_joints:
            for ax in axes:
                col = f"{joint}_{ax}"
                coords = ts_dict[col].iloc[i]
                pos, vel, acc = _fit_spline_and_derivatives(coords, rf)

                jname = joint.replace("right_", "r_")
                row[f"fda_{jname}_{ax}_pos"] = pos
                row[f"fda_{jname}_{ax}_vel"] = vel
                row[f"fda_{jname}_{ax}_acc"] = acc

        # ── B: Composite kinematics from spline velocities ──
        vx = row.get("fda_r_wrist_x_vel", 0) or 0
        vy = row.get("fda_r_wrist_y_vel", 0) or 0
        vz = row.get("fda_r_wrist_z_vel", 0) or 0

        speed = np.sqrt(vx**2 + vy**2 + vz**2)
        row["fda_wrist_speed"] = speed

        # Release elevation angle: arctan2(vy, horizontal_speed)
        horiz_speed = np.sqrt(vx**2 + vz**2)
        row["fda_release_elevation_angle"] = (
            np.degrees(np.arctan2(vy, horiz_speed)) if horiz_speed > 1e-6 else 0
        )

        # Lateral deviation angle: arctan2(vz, vx)
        row["fda_release_lateral_angle"] = (
            np.degrees(np.arctan2(vz, vx)) if abs(vx) > 1e-6 or abs(vz) > 1e-6 else 0
        )

        # Kinetic energy proxy (v² terms)
        row["fda_wrist_v_squared"] = speed ** 2
        row["fda_wrist_vy_squared"] = vy ** 2

        # ── C: Joint angles at release (from spline positions) ──
        wrist_pos = np.array([
            row.get("fda_r_wrist_x_pos", 0) or 0,
            row.get("fda_r_wrist_y_pos", 0) or 0,
            row.get("fda_r_wrist_z_pos", 0) or 0,
        ])
        elbow_pos = np.array([
            row.get("fda_r_elbow_x_pos", 0) or 0,
            row.get("fda_r_elbow_y_pos", 0) or 0,
            row.get("fda_r_elbow_z_pos", 0) or 0,
        ])
        shoulder_pos = np.array([
            row.get("fda_r_shoulder_x_pos", 0) or 0,
            row.get("fda_r_shoulder_y_pos", 0) or 0,
            row.get("fda_r_shoulder_z_pos", 0) or 0,
        ])

        row["fda_elbow_angle"] = joint_angle_3d(wrist_pos, elbow_pos, shoulder_pos)
        row["fda_shoulder_angle"] = joint_angle_3d(
            elbow_pos, shoulder_pos,
            _get_3d(ts_dict, "right_hip", i, rf)
        )

        # ── D: Rim geometry at release ──
        diff_to_rim = wrist_pos - RIM_CENTER
        row["fda_rim_dist"] = np.linalg.norm(diff_to_rim)
        row["fda_rim_lateral_offset"] = diff_to_rim[2]  # z-axis = lateral
        row["fda_rim_height_deficit"] = diff_to_rim[1]  # y-axis = vertical

        horiz_dist = np.sqrt(diff_to_rim[0]**2 + diff_to_rim[2]**2)
        row["fda_rim_angle_horiz"] = (
            np.degrees(np.arctan2(diff_to_rim[2], diff_to_rim[0]))
            if horiz_dist > 0.01 else 0
        )
        row["fda_rim_angle_vert"] = (
            np.degrees(np.arctan2(-diff_to_rim[1], horiz_dist))
            if horiz_dist > 0.01 else 0
        )

        # ── E: Shooting plane alignment ──
        v1 = elbow_pos - wrist_pos
        v2 = shoulder_pos - wrist_pos
        plane_normal = np.cross(v1, v2)
        rim_vec = RIM_CENTER - wrist_pos
        if np.linalg.norm(plane_normal) > 1e-10 and np.linalg.norm(rim_vec) > 1e-10:
            cos_align = abs(np.dot(plane_normal, rim_vec)) / (
                np.linalg.norm(plane_normal) * np.linalg.norm(rim_vec))
            row["fda_shooting_plane_align"] = cos_align
        else:
            row["fda_shooting_plane_align"] = np.nan

        # ── F: Guide hand features ──
        lw = _get_3d(ts_dict, "left_wrist", i, rf)
        rw = wrist_pos
        row["fda_guide_hand_separation"] = np.linalg.norm(lw - rw)
        row["fda_guide_hand_lateral_offset"] = lw[2] - rw[2]
        row["fda_guide_hand_height_diff"] = lw[1] - rw[1]

        # ── G: Trunk lean ──
        mid_hip = _get_3d(ts_dict, "mid_hip", i, rf)
        neck = _get_3d(ts_dict, "neck", i, rf)
        trunk = neck - mid_hip
        trunk_len = np.linalg.norm(trunk)
        if trunk_len > 1e-6:
            row["fda_trunk_forward_lean"] = np.degrees(np.arctan2(trunk[0], trunk[1]))
            row["fda_trunk_lateral_lean"] = np.degrees(np.arctan2(trunk[2], trunk[1]))
        else:
            row["fda_trunk_forward_lean"] = 0
            row["fda_trunk_lateral_lean"] = 0

        # ── H: Release height ──
        row["fda_release_height"] = wrist_pos[1]
        row["fda_release_height_above_hip"] = wrist_pos[1] - mid_hip[1]

        feature_data.append(row)

    df = pd.DataFrame(feature_data)
    print(f"    FDA features: {df.shape[1]} features")
    return df


# ════════════════════════════════════════════════════════════════════════════
#  5. SHIFT 1: WITHIN-SUBJECT Z-TRANSFORM
# ════════════════════════════════════════════════════════════════════════════

def z_transform_features(X, pids, fit_stats=None):
    """
    Shift 1: Within-Subject Z-Transform for features.

    For each PID, subtract the PID's training mean and divide by PID's
    training std. This normalises out anatomical baselines.

    Args:
        X: feature matrix (n_samples, n_features)
        pids: participant IDs array
        fit_stats: if None, compute and return stats. If provided, use them.

    Returns:
        Z: z-transformed features
        stats: dict of {pid: (mean_vector, std_vector)}
    """
    Z = np.zeros_like(X, dtype=np.float64)
    stats = {} if fit_stats is None else fit_stats

    for pid in sorted(np.unique(pids)):
        mask = pids == pid
        if fit_stats is None:
            mu = np.nanmean(X[mask], axis=0)
            sigma = np.nanstd(X[mask], axis=0)
            sigma = np.where(sigma < 1e-8, 1.0, sigma)  # floor to avoid /0
            stats[pid] = (mu, sigma)
        else:
            mu, sigma = stats[pid]

        Z[mask] = (X[mask] - mu) / sigma

    return Z, stats


def z_transform_targets(y, pids, fit_stats=None):
    """
    Shift 1: Within-Subject Z-Transform for targets.

    Returns:
        z_y: z-transformed targets
        stats: dict of {pid: (mean_scalar, std_scalar)}
    """
    z_y = np.zeros_like(y, dtype=np.float64)
    stats = {} if fit_stats is None else fit_stats

    for pid in sorted(np.unique(pids)):
        mask = pids == pid
        if fit_stats is None:
            mu = np.mean(y[mask])
            sigma = np.std(y[mask])
            if sigma < 1e-8:
                sigma = 1.0
            stats[pid] = (mu, sigma)
        else:
            mu, sigma = stats[pid]

        z_y[mask] = (y[mask] - mu) / sigma

    return z_y, stats


def unscale_predictions(z_pred, pids, target_stats):
    """Un-scale z-transformed predictions back to original target space."""
    y_pred = np.zeros_like(z_pred)
    for pid in sorted(np.unique(pids)):
        mask = pids == pid
        mu, sigma = target_stats[pid]
        y_pred[mask] = z_pred[mask] * sigma + mu
    return y_pred


# ════════════════════════════════════════════════════════════════════════════
#  6. COMPETITION METRIC
# ════════════════════════════════════════════════════════════════════════════

def compute_lb_metric(y_true, y_pred, target):
    """Compute leaderboard metric: MSE on min-max scaled values."""
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


def compute_combined_smse(y_true_dict, y_pred_dict):
    """Compute average sMSE across all 3 targets."""
    return np.mean([
        compute_lb_metric(y_true_dict[t], y_pred_dict[t], t)
        for t in TARGET_COLS
    ])


# ════════════════════════════════════════════════════════════════════════════
#  7. SHIFT 5: REPEATED STRATIFIED K-FOLD CV ENGINE
# ════════════════════════════════════════════════════════════════════════════

def _pid_to_stratify_bins(pids, y):
    """Create stratification labels combining PID + target quartile."""
    bins = pd.qcut(y, q=4, labels=False, duplicates="drop")
    return np.array([f"{p}_{b}" for p, b in zip(pids, bins)])


def repeated_kfold_cv(X, y, pids, model_factory, n_splits=N_SPLITS,
                      n_repeats=N_REPEATS, label="", use_z_transform=True):
    """
    Shift 5: Repeated Stratified Group K-Fold CV.

    Stratifies by PID to ensure balanced validation. Repeats the splitting
    to get robust estimates.

    Args:
        X: raw features (n_samples, n_features)
        y: raw targets (n_samples,)
        pids: participant IDs
        model_factory: callable that returns a fresh model instance
        use_z_transform: whether to apply within-subject z-transform

    Returns:
        mean_smse: average sMSE across all repeats
        oof_preds: out-of-fold predictions in original scale (averaged across repeats)
    """
    # Use PID as stratification label (ensures each fold has all PIDs)
    strat_labels = pids.astype(str)

    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                    random_state=SEED)

    oof_accum = np.zeros(len(y))
    oof_count = np.zeros(len(y))

    fold_smses = []

    for fold_idx, (train_idx, val_idx) in enumerate(rskf.split(X, strat_labels)):
        X_tr_fold = X[train_idx]
        y_tr_fold = y[train_idx]
        X_val_fold = X[val_idx]
        y_val_fold = y[val_idx]
        pids_tr_fold = pids[train_idx]
        pids_val_fold = pids[val_idx]

        if use_z_transform:
            # Z-transform features
            X_tr_z, feat_stats = z_transform_features(X_tr_fold, pids_tr_fold)
            X_val_z, _ = z_transform_features(X_val_fold, pids_val_fold, fit_stats=feat_stats)

            # Z-transform targets
            y_tr_z, target_stats = z_transform_targets(y_tr_fold, pids_tr_fold)

            # Clean NaN/inf
            X_tr_z = np.nan_to_num(X_tr_z, nan=0, posinf=0, neginf=0)
            X_val_z = np.nan_to_num(X_val_z, nan=0, posinf=0, neginf=0)

            # Train
            model = model_factory()
            model.fit(X_tr_z, y_tr_z)

            # Predict and un-scale
            z_pred = model.predict(X_val_z)
            y_pred = unscale_predictions(z_pred, pids_val_fold, target_stats)
        else:
            # No Z-transform — train on raw
            X_tr_clean = np.nan_to_num(X_tr_fold, nan=0, posinf=0, neginf=0)
            X_val_clean = np.nan_to_num(X_val_fold, nan=0, posinf=0, neginf=0)

            model = model_factory()
            model.fit(X_tr_clean, y_tr_fold)
            y_pred = model.predict(X_val_clean)

        oof_accum[val_idx] += y_pred
        oof_count[val_idx] += 1

    # Average OOF predictions across repeats
    oof_preds = oof_accum / np.maximum(oof_count, 1)

    return oof_preds


# ════════════════════════════════════════════════════════════════════════════
#  8. SHIFT 3: TARGET CASCADING WITH OOF PREDICTIONS
# ════════════════════════════════════════════════════════════════════════════

def run_cascading_pipeline(X_raw, y_dict, pids, model_factory, label="",
                           use_z_transform=True):
    """
    Shift 3: Target Cascading.

    1. Train Angle model → get OOF predictions
    2. Add predicted_angle to features → Train Depth model → OOF
    3. Add predicted_angle + predicted_depth → Train LR model → OOF

    Returns dict of OOF predictions per target.
    """
    oof_dict = {}
    X_cascaded = X_raw.copy()

    for target in TARGET_COLS:
        print(f"    Cascading: {target} ({X_cascaded.shape[1]} features)...")
        oof_preds = repeated_kfold_cv(
            X_cascaded, y_dict[target], pids, model_factory,
            label=f"{label}_{target}", use_z_transform=use_z_transform,
        )
        oof_dict[target] = oof_preds

        smse = compute_lb_metric(y_dict[target], oof_preds, target)
        print(f"      {target:12s}: sMSE = {smse:.6f}")

        # Add this target's OOF predictions as a feature for next targets
        X_cascaded = np.column_stack([X_cascaded, oof_preds])

    avg_smse = np.mean([compute_lb_metric(y_dict[t], oof_dict[t], t) for t in TARGET_COLS])
    print(f"      {'AVERAGE':12s}: sMSE = {avg_smse:.6f}")

    return oof_dict, avg_smse


# ════════════════════════════════════════════════════════════════════════════
#  9. SUBMISSION GENERATION
# ════════════════════════════════════════════════════════════════════════════

def generate_submission(X_train, y_dict, pids_train, X_test, pids_test,
                        model_factory, template_ids, filename,
                        use_z_transform=True, use_cascading=True):
    """
    Train on full training set and generate test predictions.

    If use_cascading=True, trains Angle first, then feeds predicted Angle
    as a feature for Depth, etc.
    """
    test_preds = {}
    X_tr_current = X_train.copy()
    X_te_current = X_test.copy()

    for target in TARGET_COLS:
        if use_z_transform:
            # Z-transform features using training stats
            X_tr_z, feat_stats = z_transform_features(X_tr_current, pids_train)
            X_te_z, _ = z_transform_features(X_te_current, pids_test, fit_stats=feat_stats)

            # Z-transform targets
            y_tr_z, target_stats = z_transform_targets(y_dict[target], pids_train)

            # Clean
            X_tr_z = np.nan_to_num(X_tr_z, nan=0, posinf=0, neginf=0)
            X_te_z = np.nan_to_num(X_te_z, nan=0, posinf=0, neginf=0)

            model = model_factory()
            model.fit(X_tr_z, y_tr_z)

            z_pred_test = model.predict(X_te_z)
            y_pred_test = unscale_predictions(z_pred_test, pids_test, target_stats)
        else:
            X_tr_clean = np.nan_to_num(X_tr_current, nan=0, posinf=0, neginf=0)
            X_te_clean = np.nan_to_num(X_te_current, nan=0, posinf=0, neginf=0)

            model = model_factory()
            model.fit(X_tr_clean, y_dict[target])
            y_pred_test = model.predict(X_te_clean)

        test_preds[target] = y_pred_test

        # Cascade: add predictions as features for the next target
        if use_cascading:
            # For training, use *actual* training targets (not OOF) to be consistent
            # Actually: use OOF predictions for training, actual for test
            # But for full-train submission, we use the model's own predictions on train
            y_pred_train = model.predict(
                np.nan_to_num(
                    z_transform_features(X_tr_current, pids_train)[0]
                    if use_z_transform else X_tr_current,
                    nan=0, posinf=0, neginf=0
                )
            )
            if use_z_transform:
                y_pred_train = unscale_predictions(y_pred_train, pids_train, target_stats)

            X_tr_current = np.column_stack([X_tr_current, y_pred_train])
            X_te_current = np.column_stack([X_te_current, y_pred_test])

    # Scale to [0, 1] for submission
    sub = pd.DataFrame({"id": template_ids})
    for target in TARGET_COLS:
        lo, hi = SCALER_INFO[target]
        scaled = np.clip((test_preds[target] - lo) / (hi - lo), 0, 1)
        sub[f"scaled_{target}"] = scaled

    os.makedirs(os.path.dirname(filename), exist_ok=True)
    sub.to_csv(filename, index=False)
    print(f"  ✓ {filename}")
    print(f"    Rows: {len(sub)}, Columns: {list(sub.columns)}")
    print(sub.head(3).to_string(index=False))

    # Sanity check: prediction spread
    for target in TARGET_COLS:
        lo, hi = SCALER_INFO[target]
        pred_std = np.std(test_preds[target])
        print(f"    {target} pred std: {pred_std:.4f} (range: [{lo}, {hi}])")

    return sub


# ════════════════════════════════════════════════════════════════════════════
#  10. MODEL FACTORIES
# ════════════════════════════════════════════════════════════════════════════

def make_bayesian_ridge():
    return BayesianRidge(
        max_iter=500,
        tol=1e-6,
        alpha_init=1.0,
        lambda_init=1.0,
    )


def make_ridge():
    return Ridge(alpha=10.0)


def make_gpr():
    kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)
    return GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=3,
        alpha=1e-6,
        random_state=SEED,
    )


# ════════════════════════════════════════════════════════════════════════════
#  11. MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    t_start = time.time()
    print("=" * 70)
    print("  v21: FIRST-PRINCIPLES BLUEPRINT PIPELINE")
    print("  Breaking the 0.0080 barrier")
    print("=" * 70)

    # ── Load data ──
    print("\n[1/6] Loading data...")
    train_df, ts_tr = load_and_parse("train.csv")
    test_df, ts_te = load_and_parse("test.csv")

    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}

    print(f"  Train: {len(train_df)} shots, Test: {len(test_df)} shots")
    print(f"  PIDs: {sorted(np.unique(pids_tr))}")

    # ── Extract FDA features (Shift 2) ──
    print("\n[2/6] Extracting FDA spline features (Shift 2)...")
    t0 = time.time()
    fda_train_df = compute_fda_features(ts_tr, len(train_df))
    fda_test_df = compute_fda_features(ts_te, len(test_df))
    print(f"  FDA features built in {time.time()-t0:.1f}s")

    X_train = fda_train_df.values.astype(np.float64)
    X_test = fda_test_df.values.astype(np.float64)
    feat_names = list(fda_train_df.columns)
    n_feat = len(feat_names)
    print(f"  Total features: {n_feat}")

    # ════════════════════════════════════════════════════════════════════════
    #  EXPERIMENTS (Shift 5: Repeated K-Fold CV)
    # ════════════════════════════════════════════════════════════════════════
    print(f"\n[3/6] Running Experiments (Shift 5: {N_SPLITS}-fold × {N_REPEATS} repeats)")
    print("=" * 70)

    results = {}

    # ── Experiment A: Ridge (baseline) + Z-Transform + Cascading ──
    print("\n  ── A: Ridge + Z-Transform + Cascading ──")
    oof_a, smse_a = run_cascading_pipeline(
        X_train, y_dict, pids_tr, make_ridge,
        label="Ridge_Z_Cascade", use_z_transform=True,
    )
    results["A: Ridge+Z+Cascade"] = smse_a

    # ── Experiment B: BayesianRidge + Z-Transform + Cascading ──
    print("\n  ── B: BayesianRidge + Z-Transform + Cascading ──")
    oof_b, smse_b = run_cascading_pipeline(
        X_train, y_dict, pids_tr, make_bayesian_ridge,
        label="BayesRidge_Z_Cascade", use_z_transform=True,
    )
    results["B: BayesRidge+Z+Cascade"] = smse_b

    # ── Experiment C: BayesianRidge + Z-Transform (no cascading) ──
    print("\n  ── C: BayesianRidge + Z-Transform (no cascading) ──")
    oof_c = {}
    smses_c = {}
    for target in TARGET_COLS:
        oof = repeated_kfold_cv(
            X_train, y_dict[target], pids_tr, make_bayesian_ridge,
            label=f"BayesRidge_Z_{target}", use_z_transform=True,
        )
        oof_c[target] = oof
        smses_c[target] = compute_lb_metric(y_dict[target], oof, target)
        print(f"    {target:12s}: sMSE = {smses_c[target]:.6f}")
    avg_c = np.mean(list(smses_c.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_c:.6f}")
    results["C: BayesRidge+Z (no cascade)"] = avg_c

    # ── Experiment D: BayesianRidge NO Z-Transform + Cascading ──
    print("\n  ── D: BayesianRidge + Cascading (no Z-transform) ──")
    oof_d, smse_d = run_cascading_pipeline(
        X_train, y_dict, pids_tr, make_bayesian_ridge,
        label="BayesRidge_Raw_Cascade", use_z_transform=False,
    )
    results["D: BayesRidge+Cascade (no Z)"] = smse_d

    # ── Experiment E: GPR + Z-Transform (no cascading) ──
    # GPR is slow, so run without cascading and only if dataset is small enough
    print("\n  ── E: GPR + Z-Transform (no cascading) ──")
    oof_e = {}
    smses_e = {}
    for target in TARGET_COLS:
        oof = repeated_kfold_cv(
            X_train, y_dict[target], pids_tr, make_gpr,
            label=f"GPR_Z_{target}", use_z_transform=True,
        )
        oof_e[target] = oof
        smses_e[target] = compute_lb_metric(y_dict[target], oof, target)
        print(f"    {target:12s}: sMSE = {smses_e[target]:.6f}")
    avg_e = np.mean(list(smses_e.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_e:.6f}")
    results["E: GPR+Z (no cascade)"] = avg_e

    # ── Experiment F: Ridge + Z-Transform (no cascading) ──
    print("\n  ── F: Ridge + Z-Transform (no cascading) ──")
    oof_f = {}
    smses_f = {}
    for target in TARGET_COLS:
        oof = repeated_kfold_cv(
            X_train, y_dict[target], pids_tr, make_ridge,
            label=f"Ridge_Z_{target}", use_z_transform=True,
        )
        oof_f[target] = oof
        smses_f[target] = compute_lb_metric(y_dict[target], oof, target)
        print(f"    {target:12s}: sMSE = {smses_f[target]:.6f}")
    avg_f = np.mean(list(smses_f.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_f:.6f}")
    results["F: Ridge+Z (no cascade)"] = avg_f

    # ════════════════════════════════════════════════════════════════════════
    #  RESULTS TABLE
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [4/6] RESULTS SUMMARY")
    print("=" * 70)

    ref_v13 = 0.008043  # v13 LB
    ref_v17 = 0.008039  # v17 LB (best ever)
    ref_leader = 0.006619  # Competition leader

    print(f"\n  {'Experiment':<35s}  {'sMSE':>10s}  {'vs v17':>10s}  {'vs Leader':>10s}")
    print(f"  {'-'*35}  {'-'*10}  {'-'*10}  {'-'*10}")
    print(f"  {'v13 LB (ref)':<35s}  {ref_v13:10.6f}  {(ref_v13/ref_v17-1)*100:+9.2f}%  {(ref_v13/ref_leader-1)*100:+9.2f}%")
    print(f"  {'v17 LB (best, ref)':<35s}  {ref_v17:10.6f}  {0:+9.2f}%  {(ref_v17/ref_leader-1)*100:+9.2f}%")
    print(f"  {'Competition leader':<35s}  {ref_leader:10.6f}  {(ref_leader/ref_v17-1)*100:+9.2f}%  {0:+9.2f}%")
    print()

    for name, avg in sorted(results.items(), key=lambda x: x[1]):
        delta_v17 = (avg / ref_v17 - 1) * 100
        delta_leader = (avg / ref_leader - 1) * 100
        marker = "  ★" if avg < ref_v17 else "   "
        print(f"{marker} {name:<35s}  {avg:10.6f}  {delta_v17:+9.2f}%  {delta_leader:+9.2f}%")

    # ════════════════════════════════════════════════════════════════════════
    #  GENERATE SUBMISSIONS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [5/6] GENERATING SUBMISSIONS")
    print("=" * 70)

    template = pd.read_csv("submission.csv") if os.path.exists("submission.csv") else None
    if template is None:
        # Build template from test IDs
        template_ids = test_df["id"].values
    else:
        template_ids = template["id"].values

    # Find the best experiment
    best_key = min(results, key=results.get)
    best_smse = results[best_key]
    print(f"\n  Best approach: {best_key} (CV sMSE = {best_smse:.6f})")

    # Determine best config
    if "BayesRidge" in best_key and "Cascade" in best_key and "no Z" not in best_key:
        factory = make_bayesian_ridge
        use_z = True
        use_cascade = True
        sub_label = "bayesridge_z_cascade"
    elif "GPR" in best_key:
        factory = make_gpr
        use_z = True
        use_cascade = False
        sub_label = "gpr_z"
    elif "Ridge" in best_key and "Bayes" not in best_key and "Cascade" in best_key:
        factory = make_ridge
        use_z = True
        use_cascade = True
        sub_label = "ridge_z_cascade"
    elif "no Z" in best_key:
        factory = make_bayesian_ridge
        use_z = False
        use_cascade = True
        sub_label = "bayesridge_raw_cascade"
    else:
        factory = make_bayesian_ridge
        use_z = "Z" in best_key
        use_cascade = "Cascade" in best_key or "cascade" in best_key
        sub_label = "bayesridge_best"

    # Generate submission from best config
    sub_path = os.path.join(SUB_DIR, f"submission_v21_{sub_label}.csv")
    print(f"\n  Generating: {sub_path}")
    generate_submission(
        X_train, y_dict, pids_tr, X_test, pids_te,
        factory, template_ids, sub_path,
        use_z_transform=use_z, use_cascading=use_cascade,
    )

    # Also generate submissions for all experiments for comparison
    configs = [
        ("bayesridge_z_cascade", make_bayesian_ridge, True, True),
        ("bayesridge_z_nocascade", make_bayesian_ridge, True, False),
        ("ridge_z_cascade", make_ridge, True, True),
        ("gpr_z_nocascade", make_gpr, True, False),
    ]
    for sub_label, factory, use_z, use_cascade in configs:
        sub_path = os.path.join(SUB_DIR, f"submission_v21_{sub_label}.csv")
        if not os.path.exists(sub_path):
            print(f"\n  Generating: {sub_path}")
            generate_submission(
                X_train, y_dict, pids_tr, X_test, pids_te,
                factory, template_ids, sub_path,
                use_z_transform=use_z, use_cascading=use_cascade,
            )

    # ════════════════════════════════════════════════════════════════════════
    #  FEATURE IMPORTANCE ANALYSIS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [6/6] FEATURE IMPORTANCE (BayesianRidge coefficients)")
    print("=" * 70)

    # Train a single BayesianRidge on full data to see feature importance
    X_z, _ = z_transform_features(X_train, pids_tr)
    X_z = np.nan_to_num(X_z, nan=0, posinf=0, neginf=0)

    for target in TARGET_COLS:
        y_z, _ = z_transform_targets(y_dict[target], pids_tr)
        model = make_bayesian_ridge()
        model.fit(X_z, y_z)

        coef_importance = np.abs(model.coef_)
        ranked = sorted(zip(feat_names, coef_importance), key=lambda x: -x[1])

        print(f"\n  Top 10 features for {target}:")
        for j, (fname, imp) in enumerate(ranked[:10]):
            print(f"    {j+1:3d}. {fname:>40s}: {imp:.4f}")

    # ── Done ──
    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  v21 COMPLETED in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
