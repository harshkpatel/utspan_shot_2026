#!/usr/bin/env python3
"""
25_v21b_physics_xgboost.py — SPL × UTSPAN 2026 Data Challenge
================================================================
v21b: Physics-Informed XGBoost Pipeline

Grey-Box approach: Newton is Tree 0, XGBoost learns the residuals.

4 Physics Hacks:
  Hack 1: base_margin injection (Newtonian physics prior)
  Hack 2: monotone_constraints (lock physical directions)
  Hack 3: interaction_constraints (biomechanical chain isolation)
  Hack 4: Target cascading (Angle → Depth → Left/Right)

Combined with:
  - FDA spline kinematics from v21
  - Within-Subject Z-Transform
  - Repeated Stratified K-Fold CV (5-fold × 10 repeats)
  - Multi-seed ensembling

Best previous: v17_multiseed LB = 0.008039
Competition leader: Tavi3340 LB = 0.006619

Usage:
  cd pipelines/
  python3 25_v21b_physics_xgboost.py
"""

import json as json_lib
import os
import time
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.interpolate import UnivariateSpline
from sklearn.model_selection import RepeatedStratifiedKFold

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# ════════════════════════════════════════════════════════════════════════════
#  1. CONFIG & CONSTANTS
# ════════════════════════════════════════════════════════════════════════════

TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}
RIM_CENTER = np.array([5.25, -25.0, 10.0])
G = 9.81  # gravity m/s²

ESSENTIAL_PARTS = [
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_thumb", "left_pinky",
    "right_thumb", "right_pinky", "mid_hip", "neck", "nose",
]
KEYPOINT_COLS = [f"{p}_{a}" for p in ESSENTIAL_PARTS for a in ["x", "y", "z"]]

SPLINE_SMOOTHING = 0.5
N_SPLITS = 5
N_REPEATS = 10
ENSEMBLE_SEEDS = [42, 7, 2025, 123, 999, 314, 2718, 1618, 8675, 309]

SUB_DIR = os.path.join(os.path.dirname(__file__), "..", "submissions", "v21b")

# XGBoost hyperparams — battle-tested from v13
XGB_BASE_PARAMS = {
    "max_depth": 3,
    "learning_rate": 0.02,
    "n_estimators": 500,
    "subsample": 0.7,
    "colsample_bytree": 0.6,
    "min_child_weight": 10,
    "reg_alpha": 1.5,
    "reg_lambda": 5.0,
    "random_state": SEED,
    "n_jobs": -1,
    "verbosity": 0,
}


# ════════════════════════════════════════════════════════════════════════════
#  2. DATA LOADING & TRAJECTORY PARSING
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
#  3. RELEASE FRAME DETECTION & HELPERS (from v6)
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
    """Find release frame using wrist speed peak + y-peak hybrid."""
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
#  4. FDA SPLINE FEATURE EXTRACTION (from v21)
# ════════════════════════════════════════════════════════════════════════════

def _fit_spline_and_derivatives(coords, t_release, window=15):
    """Fit cubic smoothing spline and return (pos, vel, acc) at release."""
    nf = len(coords)
    start = max(0, t_release - window)
    end = min(nf, t_release + 5)
    segment = coords[start:end]

    valid_mask = ~np.isnan(segment)
    if valid_mask.sum() < 4:
        return np.nan, np.nan, np.nan

    t = np.arange(len(segment))
    t_valid = t[valid_mask]
    s_valid = segment[valid_mask]

    try:
        spline = UnivariateSpline(t_valid, s_valid, k=3, s=SPLINE_SMOOTHING * len(t_valid))
        t_eval = t_release - start
        return float(spline(t_eval)), float(spline.derivative(n=1)(t_eval)), \
               float(spline.derivative(n=2)(t_eval))
    except Exception:
        return np.nan, np.nan, np.nan


def compute_fda_features(ts_dict, n_samples):
    """Extract FDA spline features — returns DataFrame with ~47 features."""
    spline_joints = ["right_wrist", "right_elbow", "right_shoulder"]
    axes = ["x", "y", "z"]
    feature_data = []

    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        row = {}

        # A: Spline-derived position, velocity, acceleration
        for joint in spline_joints:
            for ax in axes:
                coords = ts_dict[f"{joint}_{ax}"].iloc[i]
                pos, vel, acc = _fit_spline_and_derivatives(coords, rf)
                jname = joint.replace("right_", "r_")
                row[f"fda_{jname}_{ax}_pos"] = pos
                row[f"fda_{jname}_{ax}_vel"] = vel
                row[f"fda_{jname}_{ax}_acc"] = acc

        # B: Composite kinematics
        vx = row.get("fda_r_wrist_x_vel", 0) or 0
        vy = row.get("fda_r_wrist_y_vel", 0) or 0
        vz = row.get("fda_r_wrist_z_vel", 0) or 0
        speed = np.sqrt(vx**2 + vy**2 + vz**2)
        horiz_speed = np.sqrt(vx**2 + vz**2)

        row["fda_wrist_speed"] = speed
        row["fda_release_elevation_angle"] = (
            np.degrees(np.arctan2(vy, horiz_speed)) if horiz_speed > 1e-6 else 0
        )
        row["fda_release_lateral_angle"] = (
            np.degrees(np.arctan2(vz, vx)) if abs(vx) > 1e-6 or abs(vz) > 1e-6 else 0
        )
        row["fda_wrist_v_squared"] = speed ** 2
        row["fda_wrist_vy_squared"] = vy ** 2

        # C: Joint angles at release
        wrist_pos = np.array([row.get(f"fda_r_wrist_{a}_pos", 0) or 0 for a in axes])
        elbow_pos = np.array([row.get(f"fda_r_elbow_{a}_pos", 0) or 0 for a in axes])
        shoulder_pos = np.array([row.get(f"fda_r_shoulder_{a}_pos", 0) or 0 for a in axes])

        row["fda_elbow_angle"] = joint_angle_3d(wrist_pos, elbow_pos, shoulder_pos)
        row["fda_shoulder_angle"] = joint_angle_3d(
            elbow_pos, shoulder_pos, _get_3d(ts_dict, "right_hip", i, rf)
        )

        # D: Rim geometry
        diff_to_rim = wrist_pos - RIM_CENTER
        row["fda_rim_dist"] = np.linalg.norm(diff_to_rim)
        row["fda_rim_lateral_offset"] = diff_to_rim[2]
        row["fda_rim_height_deficit"] = diff_to_rim[1]
        horiz_dist = np.sqrt(diff_to_rim[0]**2 + diff_to_rim[2]**2)
        row["fda_rim_angle_horiz"] = (
            np.degrees(np.arctan2(diff_to_rim[2], diff_to_rim[0]))
            if horiz_dist > 0.01 else 0
        )
        row["fda_rim_angle_vert"] = (
            np.degrees(np.arctan2(-diff_to_rim[1], horiz_dist))
            if horiz_dist > 0.01 else 0
        )

        # E: Shooting plane alignment
        v1 = elbow_pos - wrist_pos
        v2 = shoulder_pos - wrist_pos
        plane_normal = np.cross(v1, v2)
        rim_vec = RIM_CENTER - wrist_pos
        if np.linalg.norm(plane_normal) > 1e-10 and np.linalg.norm(rim_vec) > 1e-10:
            row["fda_shooting_plane_align"] = abs(np.dot(plane_normal, rim_vec)) / (
                np.linalg.norm(plane_normal) * np.linalg.norm(rim_vec))
        else:
            row["fda_shooting_plane_align"] = np.nan

        # F: Guide hand
        lw = _get_3d(ts_dict, "left_wrist", i, rf)
        row["fda_guide_hand_separation"] = np.linalg.norm(lw - wrist_pos)
        row["fda_guide_hand_lateral_offset"] = lw[2] - wrist_pos[2]
        row["fda_guide_hand_height_diff"] = lw[1] - wrist_pos[1]

        # G: Trunk lean
        mid_hip = _get_3d(ts_dict, "mid_hip", i, rf)
        neck = _get_3d(ts_dict, "neck", i, rf)
        trunk = neck - mid_hip
        trunk_len = np.linalg.norm(trunk)
        row["fda_trunk_forward_lean"] = (
            np.degrees(np.arctan2(trunk[0], trunk[1])) if trunk_len > 1e-6 else 0
        )
        row["fda_trunk_lateral_lean"] = (
            np.degrees(np.arctan2(trunk[2], trunk[1])) if trunk_len > 1e-6 else 0
        )

        # H: Release height
        row["fda_release_height"] = wrist_pos[1]
        row["fda_release_height_above_hip"] = wrist_pos[1] - mid_hip[1]

        feature_data.append(row)

    df = pd.DataFrame(feature_data)
    print(f"    FDA features: {df.shape[1]}")
    return df


# ════════════════════════════════════════════════════════════════════════════
#  5. HACK 1: NEWTONIAN PHYSICS PRIOR (base_margin)
# ════════════════════════════════════════════════════════════════════════════

def compute_physics_prior(fda_df, y_target, pids, target):
    """
    Compute physics-informed base_margin for each target.

    Strategy: Per-PID mean is the dominant signal (~80% of variance).
    The physics prior captures 'who shot it' via PID means, so that
    XGBoost only needs to learn the *shot-to-shot deviations*.

    This is mathematically equivalent to what the Z-transform does,
    but operates inside XGBoost's internal residual computation.
    """
    n = len(fda_df)
    prior = np.zeros(n)

    # Per-PID mean is the strongest prior we have
    for pid in np.unique(pids):
        mask = pids == pid
        prior[mask] = np.mean(y_target[mask])

    prior = np.nan_to_num(prior, nan=np.mean(y_target))
    return prior


def compute_physics_prior_test(fda_df, y_train, pids_train, pids_test, target):
    """
    Compute base_margin for test set using training PID means.
    """
    # Build PID mean map from training data
    pid_means = {}
    for pid in np.unique(pids_train):
        mask = pids_train == pid
        pid_means[pid] = np.mean(y_train[mask])
    global_mean = np.mean(y_train)

    prior = np.array([pid_means.get(p, global_mean) for p in pids_test])
    return prior


# ════════════════════════════════════════════════════════════════════════════
#  6. HACK 2: MONOTONIC CONSTRAINTS
# ════════════════════════════════════════════════════════════════════════════

def get_monotone_constraints(feat_names, target):
    """
    Build monotone_constraints tuple for XGBoost.

    +1 = feature increase → target increase (locked)
    -1 = feature increase → target decrease (locked)
     0 = unconstrained

    Based on first-principles physics.
    """
    constraints = [0] * len(feat_names)

    # Physics-locked directions per target
    rules = {
        "angle": {
            "fda_release_elevation_angle": 1,  # Higher elevation → higher angle
            "fda_release_height": 1,            # Higher release → higher angle
            "fda_release_height_above_hip": 1,  # Higher relative release → higher angle
        },
        "depth": {
            "fda_wrist_speed": 1,               # Faster release → deeper shot
            "fda_wrist_v_squared": 1,            # More kinetic energy → deeper
            "fda_release_height": 1,             # Higher release → more range → deeper
        },
        "left_right": {
            "fda_trunk_lateral_lean": 1,          # Lean right → ball goes right
            "fda_guide_hand_lateral_offset": 1,   # Guide hand pushes laterally → lateral miss
            "fda_release_lateral_angle": 1,       # Lateral velocity → lateral deviation
            "fda_rim_lateral_offset": 1,          # Lateral rim offset → lateral miss
        },
    }

    target_rules = rules.get(target, {})
    for i, fname in enumerate(feat_names):
        if fname in target_rules:
            constraints[i] = target_rules[fname]

    return tuple(constraints)


# ════════════════════════════════════════════════════════════════════════════
#  7. HACK 3: INTERACTION CONSTRAINTS
# ════════════════════════════════════════════════════════════════════════════

def get_interaction_constraints(feat_names):
    """
    Build interaction_constraints for XGBoost.

    Groups features into biomechanical chains that are allowed to interact
    within the same tree branch. Returns a list of lists of indices.

    Note: For sklearn API with numpy arrays, we use integer indices.
    XGBoost processes these correctly when feature names aren't set.
    """
    groups = {
        "shooting_arm": ["fda_r_wrist_", "fda_r_elbow_"],
        "shoulder": ["fda_r_shoulder_"],
        "trunk_body": ["fda_trunk_", "fda_release_height"],
        "guide_hand": ["fda_guide_hand_"],
        "rim_geometry": ["fda_rim_"],
        "composite": ["fda_wrist_speed", "fda_release_elevation_angle",
                       "fda_release_lateral_angle", "fda_wrist_v_squared",
                       "fda_wrist_vy_squared", "fda_elbow_angle",
                       "fda_shoulder_angle", "fda_shooting_plane_align"],
    }

    interaction = []
    for group_name, prefixes in groups.items():
        indices = []
        for i, fname in enumerate(feat_names):
            if any(fname.startswith(p) or fname == p for p in prefixes):
                indices.append(i)
        if indices:
            interaction.append(indices)

    # Any features not in any group get their own singleton group
    assigned = set()
    for group in interaction:
        assigned.update(group)
    for i in range(len(feat_names)):
        if i not in assigned:
            interaction.append([i])

    return interaction


# ════════════════════════════════════════════════════════════════════════════
#  8. WITHIN-SUBJECT Z-TRANSFORM
# ════════════════════════════════════════════════════════════════════════════

def z_transform_features(X, pids, fit_stats=None):
    """Per-PID z-standardisation of features."""
    Z = np.zeros_like(X, dtype=np.float64)
    stats = {} if fit_stats is None else fit_stats
    for pid in sorted(np.unique(pids)):
        mask = pids == pid
        if fit_stats is None:
            mu = np.nanmean(X[mask], axis=0)
            sigma = np.nanstd(X[mask], axis=0)
            sigma = np.where(sigma < 1e-8, 1.0, sigma)
            stats[pid] = (mu, sigma)
        else:
            mu, sigma = stats[pid]
        Z[mask] = (X[mask] - mu) / sigma
    return Z, stats


def z_transform_targets(y, pids, fit_stats=None):
    """Per-PID z-standardisation of targets."""
    z_y = np.zeros_like(y, dtype=np.float64)
    stats = {} if fit_stats is None else fit_stats
    for pid in sorted(np.unique(pids)):
        mask = pids == pid
        if fit_stats is None:
            mu = np.mean(y[mask])
            sigma = max(np.std(y[mask]), 1e-8)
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


def z_transform_base_margin(physics_prior, pids, target_stats):
    """Z-transform the physics prior using the SAME target stats."""
    z_prior = np.zeros_like(physics_prior)
    for pid in sorted(np.unique(pids)):
        mask = pids == pid
        mu, sigma = target_stats[pid]
        z_prior[mask] = (physics_prior[mask] - mu) / sigma
    return z_prior


# ════════════════════════════════════════════════════════════════════════════
#  9. COMPETITION METRIC
# ════════════════════════════════════════════════════════════════════════════

def compute_lb_metric(y_true, y_pred, target):
    """Compute leaderboard metric: MSE on min-max scaled values."""
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


# ════════════════════════════════════════════════════════════════════════════
#  10. CV ENGINE: PHYSICS-INFORMED XGBOOST
# ════════════════════════════════════════════════════════════════════════════

def physics_xgb_cv(X_raw, y, pids, feat_names, target,
                    use_base_margin=True, use_monotone=True,
                    use_interaction=True, use_z_transform=True,
                    seed=SEED):
    """
    Repeated K-Fold CV with physics-informed XGBoost.

    Returns OOF predictions in original scale.
    """
    strat_labels = pids.astype(str)
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                    random_state=seed)

    oof_accum = np.zeros(len(y))
    oof_count = np.zeros(len(y))

    for train_idx, val_idx in rskf.split(X_raw, strat_labels):
        X_tr = X_raw[train_idx].copy()
        y_tr = y[train_idx].copy()
        X_val = X_raw[val_idx].copy()
        y_val = y[val_idx].copy()
        pids_tr = pids[train_idx]
        pids_val = pids[val_idx]

        # Compute base_margin from TRAIN fold PID means only (no data leakage)
        if use_base_margin:
            prior_tr = np.zeros(len(y_tr))
            pid_means = {}
            for pid in np.unique(pids_tr):
                mask = pids_tr == pid
                pid_means[pid] = np.mean(y_tr[mask])
            for pid in np.unique(pids_tr):
                prior_tr[pids_tr == pid] = pid_means[pid]
            global_mean = np.mean(y_tr)
            prior_val = np.array([pid_means.get(p, global_mean) for p in pids_val])

        if use_z_transform:
            X_tr, feat_stats = z_transform_features(X_tr, pids_tr)
            X_val, _ = z_transform_features(X_val, pids_val, fit_stats=feat_stats)
            y_tr_z, target_stats = z_transform_targets(y_tr, pids_tr)
            if use_base_margin:
                prior_tr = z_transform_base_margin(prior_tr, pids_tr, target_stats)
                prior_val = z_transform_base_margin(prior_val, pids_val, target_stats)
        else:
            y_tr_z = y_tr
            target_stats = None

        # Clean
        X_tr = np.nan_to_num(X_tr, nan=0, posinf=0, neginf=0)
        X_val = np.nan_to_num(X_val, nan=0, posinf=0, neginf=0)

        # Build XGBoost params
        params = XGB_BASE_PARAMS.copy()
        params["random_state"] = seed

        if use_monotone:
            params["monotone_constraints"] = get_monotone_constraints(feat_names, target)

        if use_interaction:
            ic = get_interaction_constraints(feat_names)
            # Convert to JSON string for XGBoost's internal C++ parser
            params["interaction_constraints"] = str(ic)

        model = xgb.XGBRegressor(**params)

        if use_base_margin:
            model.fit(X_tr, y_tr_z, base_margin=prior_tr)
            z_pred = model.predict(X_val, base_margin=prior_val)
        else:
            model.fit(X_tr, y_tr_z)
            z_pred = model.predict(X_val)

        if use_z_transform:
            y_pred = unscale_predictions(z_pred, pids_val, target_stats)
        else:
            y_pred = z_pred

        oof_accum[val_idx] += y_pred
        oof_count[val_idx] += 1

    return oof_accum / np.maximum(oof_count, 1)


def multi_seed_physics_xgb_cv(X_raw, y, pids, feat_names, target,
                                use_base_margin=True, use_monotone=True,
                                use_interaction=True, use_z_transform=True,
                                seeds=None):
    """Multi-seed ensemble: average OOF across different seeds."""
    if seeds is None:
        seeds = ENSEMBLE_SEEDS
    all_oof = []
    for s in seeds:
        oof = physics_xgb_cv(
            X_raw, y, pids, feat_names, target,
            use_base_margin=use_base_margin, use_monotone=use_monotone,
            use_interaction=use_interaction, use_z_transform=use_z_transform,
            seed=s,
        )
        all_oof.append(oof)
    return np.mean(all_oof, axis=0)


# ════════════════════════════════════════════════════════════════════════════
#  11. SUBMISSION GENERATION
# ════════════════════════════════════════════════════════════════════════════

def generate_physics_submission(X_train, y_dict, pids_train, X_test, pids_test,
                                 feat_names, template_ids, filename,
                                 use_base_margin=True, use_monotone=True,
                                 use_interaction=True, use_z_transform=True,
                                 use_cascading=True, seeds=None):
    """Train on full data and generate test predictions."""
    if seeds is None:
        seeds = ENSEMBLE_SEEDS

    test_preds = {}
    X_tr_current = X_train.copy()
    X_te_current = X_test.copy()
    current_feat_names = list(feat_names)

    for target in TARGET_COLS:
        # Compute base_margin from full training PID means
        if use_base_margin:
            pid_means = {}
            for pid in np.unique(pids_train):
                mask = pids_train == pid
                pid_means[pid] = np.mean(y_dict[target][mask])
            global_mean = np.mean(y_dict[target])
            physics_prior_tr = np.array([pid_means[p] for p in pids_train])
            physics_prior_te = np.array([pid_means.get(p, global_mean) for p in pids_test])

        seed_preds = []
        for seed in seeds:
            if use_z_transform:
                X_tr_z, feat_stats = z_transform_features(X_tr_current, pids_train)
                X_te_z, _ = z_transform_features(X_te_current, pids_test, fit_stats=feat_stats)
                y_tr_z, target_stats = z_transform_targets(y_dict[target], pids_train)
                if use_base_margin:
                    prior_tr_z = z_transform_base_margin(physics_prior_tr, pids_train, target_stats)
                    prior_te_z = z_transform_base_margin(physics_prior_te, pids_test, target_stats)
                else:
                    prior_tr_z, prior_te_z = None, None
            else:
                X_tr_z, X_te_z = X_tr_current.copy(), X_te_current.copy()
                y_tr_z = y_dict[target]
                if use_base_margin:
                    prior_tr_z = physics_prior_tr
                    prior_te_z = physics_prior_te
                else:
                    prior_tr_z, prior_te_z = None, None
                target_stats = None

            X_tr_z = np.nan_to_num(X_tr_z, nan=0, posinf=0, neginf=0)
            X_te_z = np.nan_to_num(X_te_z, nan=0, posinf=0, neginf=0)

            params = XGB_BASE_PARAMS.copy()
            params["random_state"] = seed
            if use_monotone:
                params["monotone_constraints"] = get_monotone_constraints(current_feat_names, target)
            if use_interaction:
                params["interaction_constraints"] = str(get_interaction_constraints(current_feat_names))

            model = xgb.XGBRegressor(**params)
            if use_base_margin:
                model.fit(X_tr_z, y_tr_z, base_margin=prior_tr_z)
                z_pred = model.predict(X_te_z, base_margin=prior_te_z)
            else:
                model.fit(X_tr_z, y_tr_z)
                z_pred = model.predict(X_te_z)

            if use_z_transform:
                y_pred = unscale_predictions(z_pred, pids_test, target_stats)
            else:
                y_pred = z_pred

            seed_preds.append(y_pred)

        y_pred_test = np.mean(seed_preds, axis=0)
        test_preds[target] = y_pred_test

        # Cascade: add predictions as features
        if use_cascading and target != TARGET_COLS[-1]:
            # For training: retrain on full data and predict train
            y_pred_train_seeds = []
            for seed in seeds:
                if use_z_transform:
                    X_tr_z, feat_stats = z_transform_features(X_tr_current, pids_train)
                    y_tr_z, target_stats = z_transform_targets(y_dict[target], pids_train)
                    if use_base_margin:
                        prior_tr_z = z_transform_base_margin(physics_prior_tr, pids_train, target_stats)
                    else:
                        prior_tr_z = None
                else:
                    X_tr_z = X_tr_current.copy()
                    y_tr_z = y_dict[target]
                    if use_base_margin:
                        prior_tr_z = physics_prior_tr
                    else:
                        prior_tr_z = None
                    target_stats = None

                X_tr_z = np.nan_to_num(X_tr_z, nan=0, posinf=0, neginf=0)

                params = XGB_BASE_PARAMS.copy()
                params["random_state"] = seed
                if use_monotone:
                    params["monotone_constraints"] = get_monotone_constraints(current_feat_names, target)
                if use_interaction:
                    params["interaction_constraints"] = str(get_interaction_constraints(current_feat_names))

                model = xgb.XGBRegressor(**params)
                if use_base_margin:
                    model.fit(X_tr_z, y_tr_z, base_margin=prior_tr_z)
                    z_pred_tr = model.predict(X_tr_z, base_margin=prior_tr_z)
                else:
                    model.fit(X_tr_z, y_tr_z)
                    z_pred_tr = model.predict(X_tr_z)

                if use_z_transform:
                    y_pred_tr = unscale_predictions(z_pred_tr, pids_train, target_stats)
                else:
                    y_pred_tr = z_pred_tr
                y_pred_train_seeds.append(y_pred_tr)

            y_pred_train = np.mean(y_pred_train_seeds, axis=0)
            X_tr_current = np.column_stack([X_tr_current, y_pred_train])
            X_te_current = np.column_stack([X_te_current, y_pred_test])
            current_feat_names = current_feat_names + [f"cascaded_{target}"]

    # Scale to [0, 1] for submission
    sub = pd.DataFrame({"id": template_ids})
    for target in TARGET_COLS:
        lo, hi = SCALER_INFO[target]
        sub[f"scaled_{target}"] = np.clip((test_preds[target] - lo) / (hi - lo), 0, 1)

    os.makedirs(os.path.dirname(filename), exist_ok=True)
    sub.to_csv(filename, index=False)
    print(f"  ✓ {filename}")
    print(sub.head(3).to_string(index=False))

    for target in TARGET_COLS:
        pred_std = np.std(test_preds[target])
        print(f"    {target} pred std: {pred_std:.4f}")

    return sub


# ════════════════════════════════════════════════════════════════════════════
#  12. MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    t_start = time.time()
    print("=" * 70)
    print("  v21b: PHYSICS-INFORMED XGBOOST PIPELINE")
    print("  Newton is Tree 0. XGBoost learns the residuals.")
    print("=" * 70)

    # ── Load data ──
    print("\n[1/7] Loading data...")
    train_df, ts_tr = load_and_parse("train.csv")
    test_df, ts_te = load_and_parse("test.csv")
    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}
    print(f"  Train: {len(train_df)} shots, Test: {len(test_df)} shots")

    # ── Extract FDA features ──
    print("\n[2/7] Extracting FDA spline features...")
    t0 = time.time()
    fda_train_df = compute_fda_features(ts_tr, len(train_df))
    fda_test_df = compute_fda_features(ts_te, len(test_df))
    print(f"  Built in {time.time()-t0:.1f}s")

    X_train = fda_train_df.values.astype(np.float64)
    X_test = fda_test_df.values.astype(np.float64)
    feat_names = list(fda_train_df.columns)
    print(f"  Features: {len(feat_names)}")

    # ── Physics priors diagnostic ──
    print("\n[3/7] Physics prior diagnostic (PID means)...")
    for target in TARGET_COLS:
        prior = compute_physics_prior(fda_train_df, y_dict[target], pids_tr, target)
        corr = np.corrcoef(y_dict[target], prior)[0, 1]
        prior_smse = compute_lb_metric(y_dict[target], prior, target)
        print(f"  {target:12s}: PID-mean ↔ truth corr = {corr:+.4f}, "
              f"PID-mean sMSE = {prior_smse:.6f}")

    # ── Show constraint config ──
    print("\n[4/7] Physics constraints:")
    for target in TARGET_COLS:
        mc = get_monotone_constraints(feat_names, target)
        n_constrained = sum(1 for c in mc if c != 0)
        print(f"  {target}: {n_constrained} monotonic constraints")
    ic = get_interaction_constraints(feat_names)
    print(f"  Interaction groups: {len(ic)}")
    for j, group in enumerate(ic):
        group_names = [feat_names[i] for i in group[:3]]
        suffix = f"... +{len(group)-3} more" if len(group) > 3 else ""
        print(f"    Group {j+1}: {group_names}{suffix}")

    # ════════════════════════════════════════════════════════════════════════
    #  EXPERIMENTS
    # ════════════════════════════════════════════════════════════════════════
    print(f"\n[5/7] Running Experiments ({N_SPLITS}-fold × {N_REPEATS} repeats)")
    print("=" * 70)

    results = {}

    # ── Experiment A: Vanilla XGB + Z-Transform (no physics) ──
    print("\n  ── A: Vanilla XGB + Z-Transform (baseline) ──")
    oof_a = {}
    smses_a = {}
    for target in TARGET_COLS:
        oof = physics_xgb_cv(
            X_train, y_dict[target], pids_tr, feat_names, target,
            use_base_margin=False, use_monotone=False, use_interaction=False,
            use_z_transform=True,
        )
        oof_a[target] = oof
        smses_a[target] = compute_lb_metric(y_dict[target], oof, target)
        print(f"    {target:12s}: sMSE = {smses_a[target]:.6f}")
    avg_a = np.mean(list(smses_a.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_a:.6f}")
    results["A: XGB+Z (baseline)"] = avg_a

    # ── Experiment B: XGB + base_margin + Z (Hack 1 only) ──
    print("\n  ── B: XGB + base_margin + Z (Hack 1) ──")
    oof_b = {}
    smses_b = {}
    for target in TARGET_COLS:
        oof = physics_xgb_cv(
            X_train, y_dict[target], pids_tr, feat_names, target,
            use_base_margin=True, use_monotone=False, use_interaction=False,
            use_z_transform=True,
        )
        oof_b[target] = oof
        smses_b[target] = compute_lb_metric(y_dict[target], oof, target)
        print(f"    {target:12s}: sMSE = {smses_b[target]:.6f}")
    avg_b = np.mean(list(smses_b.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_b:.6f}")
    results["B: XGB+margin+Z (H1)"] = avg_b

    # ── Experiment C: XGB + base_margin + monotone + Z (Hacks 1+2) ──
    print("\n  ── C: XGB + base_margin + monotone + Z (Hacks 1+2) ──")
    oof_c = {}
    smses_c = {}
    for target in TARGET_COLS:
        oof = physics_xgb_cv(
            X_train, y_dict[target], pids_tr, feat_names, target,
            use_base_margin=True, use_monotone=True, use_interaction=False,
            use_z_transform=True,
        )
        oof_c[target] = oof
        smses_c[target] = compute_lb_metric(y_dict[target], oof, target)
        print(f"    {target:12s}: sMSE = {smses_c[target]:.6f}")
    avg_c = np.mean(list(smses_c.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_c:.6f}")
    results["C: XGB+margin+mono+Z (H1+2)"] = avg_c

    # ── Experiment D: Full stack — all hacks + Z (Hacks 1+2+3) ──
    print("\n  ── D: Full stack: XGB + margin + mono + interact + Z (H1+2+3) ──")
    oof_d = {}
    smses_d = {}
    for target in TARGET_COLS:
        oof = physics_xgb_cv(
            X_train, y_dict[target], pids_tr, feat_names, target,
            use_base_margin=True, use_monotone=True, use_interaction=True,
            use_z_transform=True,
        )
        oof_d[target] = oof
        smses_d[target] = compute_lb_metric(y_dict[target], oof, target)
        print(f"    {target:12s}: sMSE = {smses_d[target]:.6f}")
    avg_d = np.mean(list(smses_d.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_d:.6f}")
    results["D: Full stack (H1+2+3)"] = avg_d

    # ── Experiment E: Full stack + multi-seed ensemble ──
    print("\n  ── E: Full stack + 10-seed ensemble ──")
    oof_e = {}
    smses_e = {}
    for target in TARGET_COLS:
        oof = multi_seed_physics_xgb_cv(
            X_train, y_dict[target], pids_tr, feat_names, target,
            use_base_margin=True, use_monotone=True, use_interaction=True,
            use_z_transform=True, seeds=ENSEMBLE_SEEDS,
        )
        oof_e[target] = oof
        smses_e[target] = compute_lb_metric(y_dict[target], oof, target)
        print(f"    {target:12s}: sMSE = {smses_e[target]:.6f}")
    avg_e = np.mean(list(smses_e.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_e:.6f}")
    results["E: Full+10seed ensemble"] = avg_e

    # ── Experiment F: No Z-Transform (ablation) ──
    print("\n  ── F: Full stack, NO Z-Transform (ablation) ──")
    oof_f = {}
    smses_f = {}
    for target in TARGET_COLS:
        oof = physics_xgb_cv(
            X_train, y_dict[target], pids_tr, feat_names, target,
            use_base_margin=True, use_monotone=True, use_interaction=True,
            use_z_transform=False,
        )
        oof_f[target] = oof
        smses_f[target] = compute_lb_metric(y_dict[target], oof, target)
        print(f"    {target:12s}: sMSE = {smses_f[target]:.6f}")
    avg_f = np.mean(list(smses_f.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_f:.6f}")
    results["F: Full stack, no Z"] = avg_f

    # ════════════════════════════════════════════════════════════════════════
    #  RESULTS TABLE
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [6/7] RESULTS SUMMARY")
    print("=" * 70)

    ref_v17 = 0.008039
    ref_leader = 0.006619

    print(f"\n  {'Experiment':<35s}  {'sMSE':>10s}  {'vs v17':>10s}")
    print(f"  {'-'*35}  {'-'*10}  {'-'*10}")
    print(f"  {'v17 LB (best ever)':<35s}  {ref_v17:10.6f}  {0:+9.2f}%")
    print(f"  {'Competition leader':<35s}  {ref_leader:10.6f}  {(ref_leader/ref_v17-1)*100:+9.2f}%")
    print()

    for name, avg in sorted(results.items(), key=lambda x: x[1]):
        delta = (avg / ref_v17 - 1) * 100
        marker = "  ★" if avg < ref_v17 else "   "
        print(f"{marker} {name:<35s}  {avg:10.6f}  {delta:+9.2f}%")

    # ════════════════════════════════════════════════════════════════════════
    #  GENERATE SUBMISSIONS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [7/7] GENERATING SUBMISSIONS")
    print("=" * 70)

    template_ids = test_df["id"].values

    # Best config: Full stack + multiseed
    print("\n  Generating: Full stack + 10-seed ensemble + cascading")
    generate_physics_submission(
        X_train, y_dict, pids_tr, X_test, pids_te,
        feat_names,
        template_ids, os.path.join(SUB_DIR, "submission_v21b_full_cascade.csv"),
        use_base_margin=True, use_monotone=True, use_interaction=True,
        use_z_transform=True, use_cascading=True, seeds=ENSEMBLE_SEEDS,
    )

    # Also: Full stack without cascading
    print("\n  Generating: Full stack + 10-seed (no cascade)")
    generate_physics_submission(
        X_train, y_dict, pids_tr, X_test, pids_te,
        feat_names,
        template_ids, os.path.join(SUB_DIR, "submission_v21b_full_nocascade.csv"),
        use_base_margin=True, use_monotone=True, use_interaction=True,
        use_z_transform=True, use_cascading=False, seeds=ENSEMBLE_SEEDS,
    )

    # Margin only (Hack 1 only)
    print("\n  Generating: base_margin only + 10-seed")
    generate_physics_submission(
        X_train, y_dict, pids_tr, X_test, pids_te,
        feat_names,
        template_ids, os.path.join(SUB_DIR, "submission_v21b_margin_only.csv"),
        use_base_margin=True, use_monotone=False, use_interaction=False,
        use_z_transform=True, use_cascading=False, seeds=ENSEMBLE_SEEDS,
    )

    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  v21b COMPLETED in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
