#!/usr/bin/env python3
"""
27_v22b_paradigm_xgboost.py — SPL × UTSPAN 2026 Data Challenge
=================================================================
v22b: Full Feature Stack + Physics-Informed XGBoost

Combines EVERYTHING:
  - v21b's physics-informed XGBoost (base_margin, monotone/interaction constraints)
  - v21's 47 FDA spline features
  - v22's MiniRocket convolutional features (PCA → 100)
  - v22's DTW consistency features (~18)
  - v22's temporal post-release features (~25)
  - Multi-seed ensembling (10 seeds)
  - Target cascading

5 Experiments:
  A: FDA only + XGBoost (v21b baseline)
  B: FDA + MiniRocket + XGBoost
  C: FDA + MiniRocket + DTW + XGBoost
  D: FDA + MiniRocket + DTW + Temporal + XGBoost (ALL)
  E: ALL + No physics constraints (ablation)

Best previous: v17_multiseed LB = 0.008039
Competition leader: Tavi3340 LB = 0.006619

Usage:
  cd pipelines/
  python3 27_v22b_paradigm_xgboost.py
"""

import json as json_lib
import os
import time
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.interpolate import UnivariateSpline
from sklearn.decomposition import PCA
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# ════════════════════════════════════════════════════════════════════════════
#  1. CONFIG & CONSTANTS
# ════════════════════════════════════════════════════════════════════════════

TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}
RIM_CENTER = np.array([5.25, -25.0, 10.0])

ESSENTIAL_PARTS = [
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_thumb", "left_pinky",
    "right_thumb", "right_pinky", "mid_hip", "neck", "nose",
]
KEYPOINT_COLS = [f"{p}_{a}" for p in ESSENTIAL_PARTS for a in ["x", "y", "z"]]

ROCKET_JOINTS = [
    "right_wrist", "right_elbow", "right_shoulder",
    "left_wrist", "left_shoulder",
    "right_hip", "left_hip", "mid_hip",
    "right_knee", "left_knee", "neck", "nose",
]
ROCKET_COLS = [f"{p}_{a}" for p in ROCKET_JOINTS for a in ["x", "y", "z"]]
DTW_JOINTS = ["right_wrist", "right_elbow", "right_shoulder", "right_knee"]

SPLINE_SMOOTHING = 0.5
N_SPLITS = 5
N_REPEATS = 10
ENSEMBLE_SEEDS = [42, 7, 2025, 123, 999, 314, 2718, 1618, 8675, 309]

SUB_DIR = os.path.join(os.path.dirname(__file__), "..", "submissions", "v22b")

# XGBoost hyperparams — battle-tested from v13/v21b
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


def build_3d_arrays(ts_dict, n_samples, joint_cols=None):
    """Build (n_samples, T, C) array from time-series dict."""
    if joint_cols is None:
        joint_cols = ROCKET_COLS
    first_col = joint_cols[0]
    lengths = [len(ts_dict[first_col].iloc[i]) for i in range(n_samples)]
    max_len = max(lengths)
    n_channels = len(joint_cols)
    arr = np.zeros((n_samples, max_len, n_channels), dtype=np.float64)
    for i in range(n_samples):
        for j, col in enumerate(joint_cols):
            series = ts_dict[col].iloc[i]
            arr[i, :len(series), j] = np.nan_to_num(series, nan=0.0)
    return arr


# ════════════════════════════════════════════════════════════════════════════
#  3. RELEASE FRAME & HELPERS
# ════════════════════════════════════════════════════════════════════════════

def _get_3d(ts_dict, joint, i, frame):
    n = len(ts_dict[f"{joint}_x"].iloc[i])
    f = min(frame, n - 1)
    return np.array([
        ts_dict[f"{joint}_x"].iloc[i][f],
        ts_dict[f"{joint}_y"].iloc[i][f],
        ts_dict[f"{joint}_z"].iloc[i][f],
    ])


def _release_frame(ts_dict, i):
    wx = ts_dict["right_wrist_x"].iloc[i]
    wy = ts_dict["right_wrist_y"].iloc[i]
    wz = ts_dict["right_wrist_z"].iloc[i]
    nf = len(wy)
    vx = np.gradient(wx); vy = np.gradient(wy); vz = np.gradient(wz)
    speed = np.sqrt(vx**2 + vy**2 + vz**2)
    speed_smooth = np.convolve(speed, np.ones(5)/5, mode='same')
    ss, se = int(nf * 0.15), int(nf * 0.95)
    rf_speed = ss + int(np.nanargmax(speed_smooth[ss:se]))
    rf_y = ss + int(np.nanargmax(wy[ss:se]))
    y_range = np.nanmax(wy) - np.nanmin(wy)
    if y_range > 2.0:    rf = int(0.4 * rf_speed + 0.6 * rf_y)
    elif y_range > 1.0:  rf = int(0.5 * rf_speed + 0.5 * rf_y)
    else:                rf = rf_speed
    return max(5, min(rf, nf - 6))


def joint_angle_3d(a, b, c):
    ba = a - b; bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-10)
    return np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))


# ════════════════════════════════════════════════════════════════════════════
#  4. FDA SPLINE FEATURES (47 features — from v21/v21b)
# ════════════════════════════════════════════════════════════════════════════

def _fit_spline_and_derivatives(coords, t_release, window=15):
    nf = len(coords)
    start = max(0, t_release - window)
    end = min(nf, t_release + 5)
    segment = coords[start:end]
    valid_mask = ~np.isnan(segment)
    if valid_mask.sum() < 4:
        return np.nan, np.nan, np.nan
    t = np.arange(len(segment))
    t_valid, s_valid = t[valid_mask], segment[valid_mask]
    try:
        spline = UnivariateSpline(t_valid, s_valid, k=3, s=SPLINE_SMOOTHING * len(t_valid))
        t_eval = t_release - start
        return float(spline(t_eval)), float(spline.derivative(1)(t_eval)), float(spline.derivative(2)(t_eval))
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

        for joint in spline_joints:
            for ax in axes:
                coords = ts_dict[f"{joint}_{ax}"].iloc[i]
                pos, vel, acc = _fit_spline_and_derivatives(coords, rf)
                jname = joint.replace("right_", "r_")
                row[f"fda_{jname}_{ax}_pos"] = pos
                row[f"fda_{jname}_{ax}_vel"] = vel
                row[f"fda_{jname}_{ax}_acc"] = acc

        vx = row.get("fda_r_wrist_x_vel", 0) or 0
        vy = row.get("fda_r_wrist_y_vel", 0) or 0
        vz = row.get("fda_r_wrist_z_vel", 0) or 0
        speed = np.sqrt(vx**2 + vy**2 + vz**2)
        horiz_speed = np.sqrt(vx**2 + vz**2)

        row["fda_wrist_speed"] = speed
        row["fda_release_elevation_angle"] = np.degrees(np.arctan2(vy, horiz_speed)) if horiz_speed > 1e-6 else 0
        row["fda_release_lateral_angle"] = np.degrees(np.arctan2(vz, vx)) if abs(vx) > 1e-6 or abs(vz) > 1e-6 else 0
        row["fda_wrist_v_squared"] = speed ** 2
        row["fda_wrist_vy_squared"] = vy ** 2

        wrist_pos = np.array([row.get(f"fda_r_wrist_{a}_pos", 0) or 0 for a in axes])
        elbow_pos = np.array([row.get(f"fda_r_elbow_{a}_pos", 0) or 0 for a in axes])
        shoulder_pos = np.array([row.get(f"fda_r_shoulder_{a}_pos", 0) or 0 for a in axes])

        row["fda_elbow_angle"] = joint_angle_3d(wrist_pos, elbow_pos, shoulder_pos)
        row["fda_shoulder_angle"] = joint_angle_3d(elbow_pos, shoulder_pos, _get_3d(ts_dict, "right_hip", i, rf))

        diff_to_rim = wrist_pos - RIM_CENTER
        row["fda_rim_dist"] = np.linalg.norm(diff_to_rim)
        row["fda_rim_lateral_offset"] = diff_to_rim[2]
        row["fda_rim_height_deficit"] = diff_to_rim[1]
        horiz_dist = np.sqrt(diff_to_rim[0]**2 + diff_to_rim[2]**2)
        row["fda_rim_angle_horiz"] = np.degrees(np.arctan2(diff_to_rim[2], diff_to_rim[0])) if horiz_dist > 0.01 else 0
        row["fda_rim_angle_vert"] = np.degrees(np.arctan2(-diff_to_rim[1], horiz_dist)) if horiz_dist > 0.01 else 0

        v1 = elbow_pos - wrist_pos; v2 = shoulder_pos - wrist_pos
        plane_normal = np.cross(v1, v2); rim_vec = RIM_CENTER - wrist_pos
        if np.linalg.norm(plane_normal) > 1e-10 and np.linalg.norm(rim_vec) > 1e-10:
            row["fda_shooting_plane_align"] = abs(np.dot(plane_normal, rim_vec)) / (np.linalg.norm(plane_normal) * np.linalg.norm(rim_vec))
        else:
            row["fda_shooting_plane_align"] = np.nan

        lw = _get_3d(ts_dict, "left_wrist", i, rf)
        row["fda_guide_hand_separation"] = np.linalg.norm(lw - wrist_pos)
        row["fda_guide_hand_lateral_offset"] = lw[2] - wrist_pos[2]
        row["fda_guide_hand_height_diff"] = lw[1] - wrist_pos[1]

        mid_hip = _get_3d(ts_dict, "mid_hip", i, rf)
        neck = _get_3d(ts_dict, "neck", i, rf)
        trunk = neck - mid_hip; trunk_len = np.linalg.norm(trunk)
        row["fda_trunk_forward_lean"] = np.degrees(np.arctan2(trunk[0], trunk[1])) if trunk_len > 1e-6 else 0
        row["fda_trunk_lateral_lean"] = np.degrees(np.arctan2(trunk[2], trunk[1])) if trunk_len > 1e-6 else 0

        row["fda_release_height"] = wrist_pos[1]
        row["fda_release_height_above_hip"] = wrist_pos[1] - mid_hip[1]

        feature_data.append(row)

    return pd.DataFrame(feature_data)


# ════════════════════════════════════════════════════════════════════════════
#  5. MiniRocket FEATURES (100 PCA from 9,996)
# ════════════════════════════════════════════════════════════════════════════

def compute_minirocket_features(arr_train, arr_test, n_components=100):
    from sktime.transformations.panel.rocket import MiniRocket
    n_train = arr_train.shape[0]
    X_train_3d = np.transpose(arr_train, (0, 2, 1))
    X_test_3d = np.transpose(arr_test, (0, 2, 1))
    rocket = MiniRocket(num_kernels=10000, random_state=SEED)
    rocket.fit(X_train_3d)
    X_tr_raw = rocket.transform(X_train_3d).values.astype(np.float64)
    X_te_raw = rocket.transform(X_test_3d).values.astype(np.float64)
    scaler = StandardScaler()
    X_tr_s = np.nan_to_num(scaler.fit_transform(X_tr_raw), nan=0, posinf=0, neginf=0)
    X_te_s = np.nan_to_num(scaler.transform(X_te_raw), nan=0, posinf=0, neginf=0)
    n_comp = min(n_components, X_tr_raw.shape[1], n_train - 1)
    pca = PCA(n_components=n_comp, random_state=SEED)
    X_tr_pca = pca.fit_transform(X_tr_s)
    X_te_pca = pca.transform(X_te_s)
    print(f"    MiniRocket PCA: {n_comp} components, {pca.explained_variance_ratio_.sum():.1%} variance")
    return X_tr_pca, X_te_pca, [f"rocket_pc{j}" for j in range(n_comp)]


# ════════════════════════════════════════════════════════════════════════════
#  6. DTW CONSISTENCY FEATURES (~18)
# ════════════════════════════════════════════════════════════════════════════

def compute_dtw_features(ts_dict, n_samples, pids):
    from dtaidistance import dtw
    unique_pids = sorted(np.unique(pids))

    # Build per-PID templates
    templates = {}
    for pid in unique_pids:
        idx = np.where(pids == pid)[0]
        templates[pid] = {}
        for joint in DTW_JOINTS:
            for ax in ["x", "y", "z"]:
                col = f"{joint}_{ax}"
                if col not in ts_dict: continue
                seqs = [ts_dict[col].iloc[k] for k in idx]
                ml = max(len(s) for s in seqs)
                padded = np.zeros((len(seqs), ml))
                for q, s in enumerate(seqs):
                    padded[q, :len(s)] = np.nan_to_num(s, nan=0.0)
                templates[pid][col] = np.mean(padded, axis=0)

    feature_data = []
    for i in range(n_samples):
        pid = pids[i]; row = {}; rf = _release_frame(ts_dict, i)
        total_dtw = 0; n_dtw = 0
        for joint in DTW_JOINTS:
            for ax in ["x", "y", "z"]:
                col = f"{joint}_{ax}"
                if col not in ts_dict or col not in templates[pid]: continue
                s1 = np.nan_to_num(ts_dict[col].iloc[i], nan=0.0).astype(np.double)
                s2 = templates[pid][col].astype(np.double)
                ml = min(len(s1), len(s2))
                if ml < 5: continue
                try: d = dtw.distance_fast(s1[:ml], s2[:ml])
                except Exception:
                    try: d = dtw.distance(s1[:ml], s2[:ml])
                    except Exception: d = np.sqrt(np.sum((s1[:ml] - s2[:ml])**2))
                jn = joint.replace("right_", "r_").replace("left_", "l_")
                row[f"dtw_{jn}_{ax}"] = d
                total_dtw += d; n_dtw += 1
        row["dtw_total"] = total_dtw
        row["dtw_mean"] = total_dtw / max(n_dtw, 1)

        for ax in ["x", "y", "z"]:
            col = f"right_wrist_{ax}"
            if col not in ts_dict or col not in templates[pid]:
                row[f"dtw_wrist_{ax}_pre"] = 0; continue
            s1 = np.nan_to_num(ts_dict[col].iloc[i][:rf], nan=0.0).astype(np.double)
            s2 = templates[pid][col][:rf].astype(np.double)
            ml = min(len(s1), len(s2))
            if ml < 5: row[f"dtw_wrist_{ax}_pre"] = 0; continue
            try: d = dtw.distance_fast(s1[:ml], s2[:ml])
            except Exception: d = np.sqrt(np.sum((s1[:ml] - s2[:ml])**2))
            row[f"dtw_wrist_{ax}_pre"] = d
        feature_data.append(row)

    df = pd.DataFrame(feature_data).fillna(0)
    print(f"    DTW features: {df.shape[1]}")
    return df


# ════════════════════════════════════════════════════════════════════════════
#  7. TEMPORAL POST-RELEASE FEATURES (~25)
# ════════════════════════════════════════════════════════════════════════════

def compute_temporal_features(ts_dict, n_samples):
    feature_data = []
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i); row = {}
        wy = ts_dict["right_wrist_y"].iloc[i]
        wx = ts_dict["right_wrist_x"].iloc[i]
        wz = ts_dict["right_wrist_z"].iloc[i]
        nf = len(wy)

        # Gooseneck hold
        post = wy[rf:]
        if len(post) > 5:
            rh = wy[rf]; thresh = rh - 0.5
            hold = sum(1 for v in post if not np.isnan(v) and v >= thresh)
            row["tmp_hold_frames"] = hold
            row["tmp_hold_ratio"] = hold / len(post)
            pvy = np.gradient(np.nan_to_num(post, nan=post[0]))
            row["tmp_drop_speed_mean"] = np.mean(pvy[:20]) if len(pvy) >= 20 else np.mean(pvy)
            row["tmp_drop_speed_min"] = np.min(pvy[:30]) if len(pvy) >= 30 else np.min(pvy)
            for cp in [10, 20, 40, 60]:
                row[f"tmp_wy_at_{cp}f"] = wy[rf+cp] if rf+cp < nf else np.nan
                row[f"tmp_wy_drop_{cp}f"] = rh - wy[rf+cp] if rf+cp < nf else np.nan
        else:
            row["tmp_hold_frames"] = 0; row["tmp_hold_ratio"] = 0
            row["tmp_drop_speed_mean"] = 0; row["tmp_drop_speed_min"] = 0
            for cp in [10, 20, 40, 60]:
                row[f"tmp_wy_at_{cp}f"] = np.nan; row[f"tmp_wy_drop_{cp}f"] = np.nan

        # Head tracking
        nz = ts_dict["nose_z"].iloc[i]; nx = ts_dict["nose_x"].iloc[i]; ny = ts_dict["nose_y"].iloc[i]
        if rf + 20 < nf:
            row["tmp_head_lat"] = nz[rf+20] - nz[rf]
            row["tmp_head_fwd"] = nx[rf+20] - nx[rf]
            row["tmp_head_vert"] = ny[rf+20] - ny[rf]
        else:
            row["tmp_head_lat"] = 0; row["tmp_head_fwd"] = 0; row["tmp_head_vert"] = 0

        # Shoulder asymmetry
        rsy = ts_dict["right_shoulder_y"].iloc[i]; lsy = ts_dict["left_shoulder_y"].iloc[i]
        asym_r = rsy[rf] - lsy[rf] if rf < min(len(rsy), len(lsy)) else 0
        row["tmp_shoulder_asym"] = asym_r
        if rf + 20 < min(len(rsy), len(lsy)):
            row["tmp_shoulder_asym_change"] = (rsy[rf+20] - lsy[rf+20]) - asym_r
        else:
            row["tmp_shoulder_asym_change"] = 0

        # Hip shift
        hx = ts_dict["mid_hip_x"].iloc[i]; hz = ts_dict["mid_hip_z"].iloc[i]
        if rf + 30 < min(len(hx), len(hz)):
            row["tmp_hip_fwd"] = hx[rf+30] - hx[rf]
            row["tmp_hip_lat"] = hz[rf+30] - hz[rf]
        else:
            row["tmp_hip_fwd"] = 0; row["tmp_hip_lat"] = 0

        # Full-sequence wrist speed stats
        spd = np.sqrt(np.gradient(np.nan_to_num(wx,nan=0))**2 + np.gradient(np.nan_to_num(wy,nan=0))**2 + np.gradient(np.nan_to_num(wz,nan=0))**2)
        row["tmp_speed_mean"] = np.mean(spd)
        row["tmp_speed_std"] = np.std(spd)
        row["tmp_speed_post_mean"] = np.mean(spd[rf:]) if rf < nf else 0

        feature_data.append(row)
    df = pd.DataFrame(feature_data).fillna(0)
    print(f"    Temporal features: {df.shape[1]}")
    return df


# ════════════════════════════════════════════════════════════════════════════
#  8. Z-TRANSFORM
# ════════════════════════════════════════════════════════════════════════════

def z_transform_features(X, pids, fit_stats=None):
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
    z_y = np.zeros_like(y, dtype=np.float64)
    stats = {} if fit_stats is None else fit_stats
    for pid in sorted(np.unique(pids)):
        mask = pids == pid
        if fit_stats is None:
            mu = np.mean(y[mask]); sigma = max(np.std(y[mask]), 1e-8)
            stats[pid] = (mu, sigma)
        else:
            mu, sigma = stats[pid]
        z_y[mask] = (y[mask] - mu) / sigma
    return z_y, stats

def unscale_predictions(z_pred, pids, target_stats):
    y_pred = np.zeros_like(z_pred)
    for pid in sorted(np.unique(pids)):
        mask = pids == pid
        mu, sigma = target_stats[pid]
        y_pred[mask] = z_pred[mask] * sigma + mu
    return y_pred

def z_transform_base_margin(prior, pids, target_stats):
    z = np.zeros_like(prior)
    for pid in sorted(np.unique(pids)):
        mask = pids == pid
        mu, sigma = target_stats[pid]
        z[mask] = (prior[mask] - mu) / sigma
    return z


# ════════════════════════════════════════════════════════════════════════════
#  9. PHYSICS HACKS (from v21b)
# ════════════════════════════════════════════════════════════════════════════

def get_monotone_constraints(feat_names, target):
    """Monotonic constraints based on first-principles physics."""
    constraints = [0] * len(feat_names)
    rules = {
        "angle": {"fda_release_elevation_angle": 1, "fda_release_height": 1, "fda_release_height_above_hip": 1},
        "depth": {"fda_wrist_speed": 1, "fda_wrist_v_squared": 1, "fda_release_height": 1},
        "left_right": {"fda_trunk_lateral_lean": 1, "fda_guide_hand_lateral_offset": 1,
                       "fda_release_lateral_angle": 1, "fda_rim_lateral_offset": 1},
    }
    for i, fn in enumerate(feat_names):
        if fn in rules.get(target, {}):
            constraints[i] = rules[target][fn]
    return tuple(constraints)


def get_interaction_constraints(feat_names):
    """Biomechanical chain isolation for XGBoost."""
    groups = {
        "shooting_arm": ["fda_r_wrist_", "fda_r_elbow_"],
        "shoulder": ["fda_r_shoulder_"],
        "trunk_body": ["fda_trunk_", "fda_release_height"],
        "guide_hand": ["fda_guide_hand_"],
        "rim_geometry": ["fda_rim_"],
        "composite": ["fda_wrist_speed", "fda_release_elevation_angle", "fda_release_lateral_angle",
                       "fda_wrist_v_squared", "fda_wrist_vy_squared", "fda_elbow_angle",
                       "fda_shoulder_angle", "fda_shooting_plane_align"],
        # New feature groups — allow MiniRocket PCs to interact freely
        "rocket": ["rocket_pc"],
        # DTW and temporal get their own groups
        "dtw": ["dtw_"],
        "temporal": ["tmp_"],
    }
    interaction = []
    assigned = set()
    for gn, prefixes in groups.items():
        indices = [i for i, fn in enumerate(feat_names)
                   if any(fn.startswith(p) or fn == p for p in prefixes)]
        if indices:
            interaction.append(indices)
            assigned.update(indices)
    for i in range(len(feat_names)):
        if i not in assigned:
            interaction.append([i])
    return interaction


# ════════════════════════════════════════════════════════════════════════════
#  10. COMPETITION METRIC
# ════════════════════════════════════════════════════════════════════════════

def compute_lb_metric(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


# ════════════════════════════════════════════════════════════════════════════
#  11. PHYSICS-INFORMED XGBOOST CV (with multi-seed)
# ════════════════════════════════════════════════════════════════════════════

def physics_xgb_cv(X_raw, y, pids, feat_names, target,
                    use_base_margin=True, use_monotone=True,
                    use_interaction=True, use_z_transform=True,
                    seed=SEED):
    """Single-seed physics XGBoost CV."""
    strat_labels = pids.astype(str)
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed)
    oof_accum = np.zeros(len(y))
    oof_count = np.zeros(len(y))

    for train_idx, val_idx in rskf.split(X_raw, strat_labels):
        X_tr, X_val = X_raw[train_idx].copy(), X_raw[val_idx].copy()
        y_tr, y_val = y[train_idx].copy(), y[val_idx].copy()
        pids_tr, pids_val = pids[train_idx], pids[val_idx]

        if use_base_margin:
            pid_means = {}
            for pid in np.unique(pids_tr):
                pid_means[pid] = np.mean(y_tr[pids_tr == pid])
            gm = np.mean(y_tr)
            prior_tr = np.array([pid_means[p] for p in pids_tr])
            prior_val = np.array([pid_means.get(p, gm) for p in pids_val])

        if use_z_transform:
            X_tr, fs = z_transform_features(X_tr, pids_tr)
            X_val, _ = z_transform_features(X_val, pids_val, fit_stats=fs)
            y_tr_z, ts = z_transform_targets(y_tr, pids_tr)
            if use_base_margin:
                prior_tr = z_transform_base_margin(prior_tr, pids_tr, ts)
                prior_val = z_transform_base_margin(prior_val, pids_val, ts)
        else:
            y_tr_z = y_tr; ts = None

        X_tr = np.nan_to_num(X_tr, nan=0, posinf=0, neginf=0)
        X_val = np.nan_to_num(X_val, nan=0, posinf=0, neginf=0)

        params = XGB_BASE_PARAMS.copy()
        params["random_state"] = seed
        if use_monotone:
            params["monotone_constraints"] = get_monotone_constraints(feat_names, target)
        if use_interaction:
            params["interaction_constraints"] = str(get_interaction_constraints(feat_names))

        model = xgb.XGBRegressor(**params)
        if use_base_margin:
            model.fit(X_tr, y_tr_z, base_margin=prior_tr)
            z_pred = model.predict(X_val, base_margin=prior_val)
        else:
            model.fit(X_tr, y_tr_z)
            z_pred = model.predict(X_val)

        y_pred = unscale_predictions(z_pred, pids_val, ts) if use_z_transform else z_pred
        oof_accum[val_idx] += y_pred
        oof_count[val_idx] += 1

    return oof_accum / np.maximum(oof_count, 1)


def multi_seed_cv(X, y, pids, feat_names, target, use_bm=True, use_mono=True,
                  use_inter=True, use_z=True, seeds=None):
    """Multi-seed ensemble CV."""
    if seeds is None: seeds = ENSEMBLE_SEEDS
    all_oof = [physics_xgb_cv(X, y, pids, feat_names, target,
                               use_bm, use_mono, use_inter, use_z, s) for s in seeds]
    return np.mean(all_oof, axis=0)


def run_cascading_xgb(X_raw, y_dict, pids, feat_names, label="",
                       use_bm=True, use_mono=True, use_inter=True, use_z=True):
    """Target cascading with multi-seed physics XGBoost."""
    oof_dict = {}
    X_cascaded = X_raw.copy()
    cur_names = list(feat_names)

    for target in TARGET_COLS:
        print(f"    Cascading: {target} ({X_cascaded.shape[1]} feats)...")
        oof = multi_seed_cv(X_cascaded, y_dict[target], pids, cur_names, target,
                             use_bm, use_mono, use_inter, use_z)
        oof_dict[target] = oof
        smse = compute_lb_metric(y_dict[target], oof, target)
        print(f"      {target:12s}: sMSE = {smse:.6f}")
        X_cascaded = np.column_stack([X_cascaded, oof])
        cur_names = cur_names + [f"cascaded_{target}"]

    avg = np.mean([compute_lb_metric(y_dict[t], oof_dict[t], t) for t in TARGET_COLS])
    print(f"      {'AVERAGE':12s}: sMSE = {avg:.6f}")
    return oof_dict, avg


# ════════════════════════════════════════════════════════════════════════════
#  12. SUBMISSION GENERATION
# ════════════════════════════════════════════════════════════════════════════

def generate_submission(X_train, y_dict, pids_train, X_test, pids_test,
                        feat_names, template_ids, filename,
                        use_bm=True, use_mono=True, use_inter=True,
                        use_z=True, use_cascade=True, seeds=None):
    if seeds is None: seeds = ENSEMBLE_SEEDS
    test_preds = {}
    X_tr_c, X_te_c = X_train.copy(), X_test.copy()
    cur_names = list(feat_names)

    for target in TARGET_COLS:
        if use_bm:
            pm = {}
            for pid in np.unique(pids_train):
                pm[pid] = np.mean(y_dict[target][pids_train == pid])
            gm = np.mean(y_dict[target])
            prior_tr = np.array([pm[p] for p in pids_train])
            prior_te = np.array([pm.get(p, gm) for p in pids_test])

        seed_preds = []
        for seed in seeds:
            if use_z:
                Xz_tr, fs = z_transform_features(X_tr_c, pids_train)
                Xz_te, _ = z_transform_features(X_te_c, pids_test, fit_stats=fs)
                yz_tr, ts = z_transform_targets(y_dict[target], pids_train)
                pz_tr = z_transform_base_margin(prior_tr, pids_train, ts) if use_bm else None
                pz_te = z_transform_base_margin(prior_te, pids_test, ts) if use_bm else None
            else:
                Xz_tr, Xz_te = X_tr_c.copy(), X_te_c.copy()
                yz_tr = y_dict[target]; ts = None
                pz_tr = prior_tr if use_bm else None
                pz_te = prior_te if use_bm else None

            Xz_tr = np.nan_to_num(Xz_tr, nan=0, posinf=0, neginf=0)
            Xz_te = np.nan_to_num(Xz_te, nan=0, posinf=0, neginf=0)

            params = XGB_BASE_PARAMS.copy(); params["random_state"] = seed
            if use_mono: params["monotone_constraints"] = get_monotone_constraints(cur_names, target)
            if use_inter: params["interaction_constraints"] = str(get_interaction_constraints(cur_names))

            mdl = xgb.XGBRegressor(**params)
            if use_bm:
                mdl.fit(Xz_tr, yz_tr, base_margin=pz_tr)
                zp = mdl.predict(Xz_te, base_margin=pz_te)
            else:
                mdl.fit(Xz_tr, yz_tr); zp = mdl.predict(Xz_te)
            seed_preds.append(unscale_predictions(zp, pids_test, ts) if use_z else zp)

        y_pred_test = np.mean(seed_preds, axis=0)
        test_preds[target] = y_pred_test

        if use_cascade and target != TARGET_COLS[-1]:
            # Predict on train for cascading
            train_preds_seeds = []
            for seed in seeds:
                if use_z:
                    Xz, fs = z_transform_features(X_tr_c, pids_train)
                    yz, ts = z_transform_targets(y_dict[target], pids_train)
                    pz = z_transform_base_margin(prior_tr, pids_train, ts) if use_bm else None
                else:
                    Xz = X_tr_c.copy(); yz = y_dict[target]; ts = None
                    pz = prior_tr if use_bm else None
                Xz = np.nan_to_num(Xz, nan=0, posinf=0, neginf=0)
                p2 = XGB_BASE_PARAMS.copy(); p2["random_state"] = seed
                if use_mono: p2["monotone_constraints"] = get_monotone_constraints(cur_names, target)
                if use_inter: p2["interaction_constraints"] = str(get_interaction_constraints(cur_names))
                m2 = xgb.XGBRegressor(**p2)
                if use_bm: m2.fit(Xz, yz, base_margin=pz); ztr = m2.predict(Xz, base_margin=pz)
                else: m2.fit(Xz, yz); ztr = m2.predict(Xz)
                train_preds_seeds.append(unscale_predictions(ztr, pids_train, ts) if use_z else ztr)
            y_pred_train = np.mean(train_preds_seeds, axis=0)
            X_tr_c = np.column_stack([X_tr_c, y_pred_train])
            X_te_c = np.column_stack([X_te_c, y_pred_test])
            cur_names = cur_names + [f"cascaded_{target}"]

    sub = pd.DataFrame({"id": template_ids})
    for t in TARGET_COLS:
        lo, hi = SCALER_INFO[t]
        sub[f"scaled_{t}"] = np.clip((test_preds[t] - lo) / (hi - lo), 0, 1)
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    sub.to_csv(filename, index=False)
    print(f"  ✓ {filename}")
    for t in TARGET_COLS:
        print(f"    {t} pred std: {np.std(test_preds[t]):.4f}")
    return sub


# ════════════════════════════════════════════════════════════════════════════
#  13. MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    t_start = time.time()
    print("=" * 70)
    print("  v22b: FULL FEATURE STACK + PHYSICS XGBOOST")
    print("  Everything from v21b + MiniRocket + DTW + Temporal")
    print("=" * 70)

    # ── Load ──
    print("\n[1/6] Loading data...")
    train_df, ts_tr = load_and_parse("train.csv")
    test_df, ts_te = load_and_parse("test.csv")
    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}
    n_tr, n_te = len(train_df), len(test_df)
    print(f"  Train: {n_tr}, Test: {n_te}")

    # ── Feature extraction ──
    print("\n[2/6] Feature Extraction (4 modules)...")

    print("\n  Module 0: FDA Splines")
    t0 = time.time()
    fda_tr_df = compute_fda_features(ts_tr, n_tr)
    fda_te_df = compute_fda_features(ts_te, n_te)
    X_fda_tr = fda_tr_df.values.astype(np.float64)
    X_fda_te = fda_te_df.values.astype(np.float64)
    fda_names = list(fda_tr_df.columns)
    print(f"    {len(fda_names)} features in {time.time()-t0:.1f}s")

    print("\n  Module 1: MiniRocket")
    t0 = time.time()
    arr_tr = build_3d_arrays(ts_tr, n_tr, ROCKET_COLS)
    arr_te = build_3d_arrays(ts_te, n_te, ROCKET_COLS)
    X_rk_tr, X_rk_te, rk_names = compute_minirocket_features(arr_tr, arr_te, 100)
    print(f"    {len(rk_names)} features in {time.time()-t0:.1f}s")

    print("\n  Module 2: DTW")
    t0 = time.time()
    dtw_tr_df = compute_dtw_features(ts_tr, n_tr, pids_tr)
    dtw_te_df = compute_dtw_features(ts_te, n_te, pids_te)
    X_dtw_tr = dtw_tr_df.values.astype(np.float64)
    X_dtw_te = dtw_te_df.values.astype(np.float64)
    dtw_names = list(dtw_tr_df.columns)
    print(f"    {len(dtw_names)} features in {time.time()-t0:.1f}s")

    print("\n  Module 3: Temporal")
    t0 = time.time()
    tmp_tr_df = compute_temporal_features(ts_tr, n_tr)
    tmp_te_df = compute_temporal_features(ts_te, n_te)
    X_tmp_tr = tmp_tr_df.values.astype(np.float64)
    X_tmp_te = tmp_te_df.values.astype(np.float64)
    tmp_names = list(tmp_tr_df.columns)
    print(f"    {len(tmp_names)} features in {time.time()-t0:.1f}s")

    # ════════════════════════════════════════════════════════════════════════
    #  EXPERIMENTS
    # ════════════════════════════════════════════════════════════════════════
    print(f"\n[3/6] Experiments ({N_SPLITS}-fold × {N_REPEATS} reps × {len(ENSEMBLE_SEEDS)} seeds)")
    print("=" * 70)

    results = {}

    # ── A: FDA only + Physics XGB (v21b baseline) ──
    print("\n  ═══ A: FDA ONLY + Physics XGB (v21b baseline) ═══")
    oof_a, smse_a = run_cascading_xgb(X_fda_tr, y_dict, pids_tr, fda_names, "A")
    results["A: FDA + XGB (v21b)"] = smse_a

    # ── B: FDA + MiniRocket ──
    print("\n  ═══ B: FDA + MINIROCKET + Physics XGB ═══")
    X_b_tr = np.hstack([X_fda_tr, X_rk_tr])
    X_b_te = np.hstack([X_fda_te, X_rk_te])
    b_names = fda_names + rk_names
    print(f"  Features: {len(b_names)}")
    oof_b, smse_b = run_cascading_xgb(X_b_tr, y_dict, pids_tr, b_names, "B")
    results["B: FDA + Rocket + XGB"] = smse_b

    # ── C: FDA + MiniRocket + DTW ──
    print("\n  ═══ C: FDA + MINIROCKET + DTW + Physics XGB ═══")
    X_c_tr = np.hstack([X_fda_tr, X_rk_tr, X_dtw_tr])
    X_c_te = np.hstack([X_fda_te, X_rk_te, X_dtw_te])
    c_names = fda_names + rk_names + dtw_names
    print(f"  Features: {len(c_names)}")
    oof_c, smse_c = run_cascading_xgb(X_c_tr, y_dict, pids_tr, c_names, "C")
    results["C: FDA + Rocket + DTW + XGB"] = smse_c

    # ── D: ALL features ──
    print("\n  ═══ D: ALL FEATURES + Physics XGB ═══")
    X_d_tr = np.hstack([X_fda_tr, X_rk_tr, X_dtw_tr, X_tmp_tr])
    X_d_te = np.hstack([X_fda_te, X_rk_te, X_dtw_te, X_tmp_te])
    d_names = fda_names + rk_names + dtw_names + tmp_names
    print(f"  Features: {len(d_names)}")
    oof_d, smse_d = run_cascading_xgb(X_d_tr, y_dict, pids_tr, d_names, "D")
    results["D: ALL + XGB"] = smse_d

    # ── E: ALL features, no physics constraints (ablation) ──
    print("\n  ═══ E: ALL FEATURES, NO PHYSICS CONSTRAINTS ═══")
    oof_e, smse_e = run_cascading_xgb(X_d_tr, y_dict, pids_tr, d_names, "E",
                                        use_bm=True, use_mono=False, use_inter=False)
    results["E: ALL + XGB (no constraints)"] = smse_e

    # ════════════════════════════════════════════════════════════════════════
    #  RESULTS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [4/6] RESULTS")
    print("=" * 70)

    ref_v17 = 0.008039
    ref_leader = 0.006619
    print(f"\n  {'Experiment':<40s}  {'sMSE':>10s}  {'vs v17':>10s}")
    print(f"  {'-'*40}  {'-'*10}  {'-'*10}")
    print(f"  {'v17 LB ref':<40s}  {ref_v17:10.6f}  {'baseline':>10s}")
    print(f"  {'Leader':<40s}  {ref_leader:10.6f}  {(ref_leader/ref_v17-1)*100:+9.2f}%")
    print()
    for name, avg in sorted(results.items(), key=lambda x: x[1]):
        delta = (avg / ref_v17 - 1) * 100
        m = " ★" if avg < ref_v17 else "  "
        print(f"{m} {name:<40s}  {avg:10.6f}  {delta:+9.2f}%")

    # ════════════════════════════════════════════════════════════════════════
    #  SUBMISSIONS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [5/6] SUBMISSIONS")
    print("=" * 70)

    tmpl = pd.read_csv("submission.csv") if os.path.exists("submission.csv") else None
    tmpl_ids = tmpl["id"].values if tmpl is not None else test_df["id"].values

    configs = [
        ("A_fda_xgb", X_fda_tr, X_fda_te, fda_names, True, True, True),
        ("B_fda_rocket_xgb", X_b_tr, X_b_te, b_names, True, True, True),
        ("C_fda_rocket_dtw_xgb", X_c_tr, X_c_te, c_names, True, True, True),
        ("D_all_xgb", X_d_tr, X_d_te, d_names, True, True, True),
        ("E_all_xgb_noconstraint", X_d_tr, X_d_te, d_names, True, False, False),
    ]

    for lbl, Xtr, Xte, fn, bm, mono, inter in configs:
        sp = os.path.join(SUB_DIR, f"submission_v22b_{lbl}.csv")
        print(f"\n  {lbl}:")
        generate_submission(Xtr, y_dict, pids_tr, Xte, pids_te, fn, tmpl_ids, sp,
                            use_bm=bm, use_mono=mono, use_inter=inter)

    print(f"\n{'='*70}")
    print(f"  v22b DONE in {time.time()-t_start:.0f}s ({(time.time()-t_start)/60:.1f} min)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
