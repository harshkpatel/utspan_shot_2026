#!/usr/bin/env python3
"""
07_v6_stacking_pipeline.py — SPL × UTSPAN 2026 Data Challenge
=============================================================
v6 Multi-Model Stacking Ensemble Pipeline

Architecture:
  Layer 0 (Base Models):
    - XGBoost
    - LightGBM
    - CatBoost
    - Ridge Regression
  Layer 1 (Meta-Learner):
    - Ridge on OOF predictions → final prediction

Built on top of v3 features with fixed release detection.
Multi-seed ensembling for variance reduction.

Usage:
  python3 07_v6_stacking_pipeline.py
"""

import json as json_lib
import warnings
import time

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import shap
from scipy import stats as sp_stats
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# ════════════════════════════════════════════════════════════════════════════
#  1. CONFIG
# ════════════════════════════════════════════════════════════════════════════
TARGET_COLS = ["angle", "depth", "left_right"]
META_COLS = ["id", "shot_id", "participant_id"]
RIM_CENTER = np.array([5.25, -25.0, 10.0])

ESSENTIAL_PARTS = [
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_thumb", "left_pinky",
    "right_thumb", "right_pinky",
    "mid_hip", "neck", "nose",
]

KEYPOINT_COLS = [f"{part}_{axis}" for part in ESSENTIAL_PARTS for axis in ["x", "y", "z"]]

# ── Base model hyperparameters ──
XGB_PARAMS = {
    "n_estimators": 500, "max_depth": 3, "learning_rate": 0.02,
    "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 10,
    "reg_alpha": 1.5, "reg_lambda": 5.0,
    "random_state": SEED, "n_jobs": -1, "verbosity": 0,
    "early_stopping_rounds": 50,
}

LGB_PARAMS = {
    "n_estimators": 500, "max_depth": 4, "learning_rate": 0.02,
    "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 10,
    "reg_alpha": 1.5, "reg_lambda": 5.0, "num_leaves": 15,
    "random_state": SEED, "n_jobs": -1, "verbose": -1,
}

CB_PARAMS = {
    "iterations": 500, "depth": 4, "learning_rate": 0.03,
    "l2_leaf_reg": 5.0, "subsample": 0.7,
    "random_seed": SEED, "verbose": 0,
    "early_stopping_rounds": 50,
}

RIDGE_ALPHA = 10.0
TOP_K_FEATURES = 30
ENSEMBLE_SEEDS = [42, 7, 2025, 123, 999]

# ════════════════════════════════════════════════════════════════════════════
#  2. DATA LOADING & PARSING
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
        else:
            print(f"    ⚠ Column {col} not found, skipping")
    return df, ts


# ════════════════════════════════════════════════════════════════════════════
#  3. FEATURE ENGINEERING (from v3 + fixed release detection)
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

def _speed_3d(ts_dict, joint, i):
    """Compute 3D speed time-series for a joint."""
    x = ts_dict[f"{joint}_x"].iloc[i]
    y = ts_dict[f"{joint}_y"].iloc[i]
    z = ts_dict[f"{joint}_z"].iloc[i]
    dx = np.diff(x); dy = np.diff(y); dz = np.diff(z)
    return np.sqrt(dx**2 + dy**2 + dz**2)

def _release_frame(ts_dict, i):
    """Find release frame using wrist speed peak + y-peak hybrid.

    The naive argmax(wrist_y) is WRONG for ~34% of shots because
    wrist Y barely moves (range ~0.5 units), placing the "release"
    at frame 0 or 239.  This speed-based approach finds the moment
    of maximum energy transfer, which is the true release point.
    """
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


# ── Statistical features ──
def compute_stat_features(ts_dict, n_samples):
    """Statistical aggregations for each keypoint (v2 baseline)."""
    features = {}
    for col in ts_dict:
        vals = []
        for i in range(n_samples):
            arr = ts_dict[col].iloc[i]
            valid = arr[~np.isnan(arr)]
            if len(valid) == 0:
                vals.append([np.nan] * 12)
                continue
            vals.append([
                np.nanmean(arr), np.nanstd(arr), np.nanmin(arr), np.nanmax(arr),
                np.nanmax(arr) - np.nanmin(arr), np.nanmedian(arr),
                sp_stats.skew(valid), sp_stats.kurtosis(valid),
                arr[0] if not np.isnan(arr[0]) else np.nan,
                arr[-1] if not np.isnan(arr[-1]) else np.nan,
                (arr[-1] - arr[0]) if not (np.isnan(arr[0]) or np.isnan(arr[-1])) else np.nan,
                len(valid),
            ])
        stat_names = ["mean", "std", "min", "max", "range", "median",
                      "skew", "kurtosis", "first", "last", "delta", "n_valid"]
        arr_vals = np.array(vals)
        for j, stat in enumerate(stat_names):
            features[f"{col}_{stat}"] = arr_vals[:, j]
    return pd.DataFrame(features)


def joint_angle_3d(a, b, c):
    """Angle at vertex b formed by rays b→a and b→c, in degrees."""
    ba = a - b; bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-10)
    return np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))


def compute_angle_features(ts_dict, n_samples):
    """Joint angle features at release frame."""
    angle_defs = {
        "r_elbow_angle":     ("right_shoulder", "right_elbow", "right_wrist"),
        "l_elbow_angle":     ("left_shoulder", "left_elbow", "left_wrist"),
        "r_shoulder_angle":  ("neck", "right_shoulder", "right_elbow"),
        "l_shoulder_angle":  ("neck", "left_shoulder", "left_elbow"),
        "r_knee_angle":      ("right_hip", "right_knee", "right_ankle"),
        "l_knee_angle":      ("left_hip", "left_knee", "left_ankle"),
        "r_hip_angle":       ("right_shoulder", "right_hip", "right_knee"),
        "l_hip_angle":       ("left_shoulder", "left_hip", "left_knee"),
        "trunk_angle":       ("neck", "mid_hip", "right_knee"),
    }
    features = {f"{name}_release": [] for name in angle_defs}
    features.update({f"{name}_min": [] for name in angle_defs})
    features.update({f"{name}_range": [] for name in angle_defs})

    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        n_frames = len(ts_dict["right_wrist_y"].iloc[i])
        for name, (j1, j2, j3) in angle_defs.items():
            a = _get_3d(ts_dict, j1, i, rf)
            b = _get_3d(ts_dict, j2, i, rf)
            c = _get_3d(ts_dict, j3, i, rf)
            features[f"{name}_release"].append(joint_angle_3d(a, b, c))
            angles_over_time = []
            step = max(1, n_frames // 30)
            for t in range(0, n_frames, step):
                a_t = _get_3d(ts_dict, j1, i, t)
                b_t = _get_3d(ts_dict, j2, i, t)
                c_t = _get_3d(ts_dict, j3, i, t)
                if not (np.any(np.isnan(a_t)) or np.any(np.isnan(b_t)) or np.any(np.isnan(c_t))):
                    angles_over_time.append(joint_angle_3d(a_t, b_t, c_t))
            if angles_over_time:
                features[f"{name}_min"].append(np.min(angles_over_time))
                features[f"{name}_range"].append(np.max(angles_over_time) - np.min(angles_over_time))
            else:
                features[f"{name}_min"].append(np.nan)
                features[f"{name}_range"].append(np.nan)
    return pd.DataFrame(features)


def compute_kinematic_features(ts_dict, n_samples):
    """Velocity, acceleration, jerk for key joints."""
    key_joints = ["right_wrist", "right_elbow", "right_shoulder",
                  "left_wrist", "right_knee", "right_hip", "mid_hip"]
    features = {}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        for joint in key_joints:
            speed = _speed_3d(ts_dict, joint, i)
            accel = np.diff(speed); jerk = np.diff(accel)
            valid_speed = speed[~np.isnan(speed)]
            prefix = f"{joint}"
            if i == 0:
                for k in ["speed_mean", "speed_max", "speed_std", "speed_at_release",
                           "speed_argmax_pct", "accel_mean", "accel_max", "jerk_mean",
                           "jerk_max", "vy_at_release"]:
                    features[f"{prefix}_{k}"] = []
            features[f"{prefix}_speed_mean"].append(np.nanmean(speed))
            features[f"{prefix}_speed_max"].append(np.nanmax(valid_speed) if len(valid_speed) > 0 else np.nan)
            features[f"{prefix}_speed_std"].append(np.nanstd(speed))
            rf_idx = min(rf, len(speed) - 1)
            features[f"{prefix}_speed_at_release"].append(speed[rf_idx] if rf_idx < len(speed) else np.nan)
            n_frames = len(ts_dict[f"{joint}_x"].iloc[i])
            features[f"{prefix}_speed_argmax_pct"].append(
                np.nanargmax(speed) / n_frames if len(valid_speed) > 0 else np.nan)
            features[f"{prefix}_accel_mean"].append(np.nanmean(accel))
            valid_accel = accel[~np.isnan(accel)]
            features[f"{prefix}_accel_max"].append(np.nanmax(valid_accel) if len(valid_accel) > 0 else np.nan)
            features[f"{prefix}_jerk_mean"].append(np.nanmean(jerk) if len(jerk) > 0 else np.nan)
            valid_jerk = jerk[~np.isnan(jerk)]
            features[f"{prefix}_jerk_max"].append(np.nanmax(valid_jerk) if len(valid_jerk) > 0 else np.nan)
            vy = np.diff(ts_dict[f"{joint}_y"].iloc[i])
            vy_idx = min(rf, len(vy) - 1)
            features[f"{prefix}_vy_at_release"].append(vy[vy_idx] if vy_idx < len(vy) else np.nan)
    return pd.DataFrame(features)


def compute_spatial_phase_features(ts_dict, n_samples):
    """Segment lengths, release height, phase durations, wrist-neck offset."""
    features = {}
    cols_init = [
        "release_height", "release_frame", "release_frame_pct",
        "upper_arm_len", "forearm_len", "arm_ratio",
        "torso_len", "shoulder_width", "r_leg_len", "hand_span",
        "shoulder_y_diff_at_release",
        "setup_duration", "cocking_duration", "release_duration", "followthrough_duration",
        "wrist_neck_x_release", "wrist_neck_y_release", "wrist_neck_z_release",
    ]
    for c in cols_init:
        features[c] = []

    for i in range(n_samples):
        wy = ts_dict["right_wrist_y"].iloc[i]
        rf = _release_frame(ts_dict, i)
        n_frames = len(wy)
        features["release_height"].append(np.nanmax(wy))
        features["release_frame"].append(rf)
        features["release_frame_pct"].append(rf / n_frames)

        def avg_dist(p1, p2, frames=range(30)):
            dists = []
            for t in frames:
                a = _get_3d(ts_dict, p1, i, t)
                b = _get_3d(ts_dict, p2, i, t)
                if not (np.any(np.isnan(a)) or np.any(np.isnan(b))):
                    dists.append(np.linalg.norm(a - b))
            return np.mean(dists) if dists else np.nan

        ua = avg_dist("right_shoulder", "right_elbow")
        fa = avg_dist("right_elbow", "right_wrist")
        features["upper_arm_len"].append(ua)
        features["forearm_len"].append(fa)
        features["arm_ratio"].append(fa / (ua + 1e-8))
        features["torso_len"].append(avg_dist("mid_hip", "neck"))
        features["shoulder_width"].append(avg_dist("left_shoulder", "right_shoulder"))
        features["r_leg_len"].append(avg_dist("right_hip", "right_ankle"))
        features["hand_span"].append(avg_dist("right_thumb", "right_pinky"))

        ls_y = ts_dict["left_shoulder_y"].iloc[i][min(rf, n_frames - 1)]
        rs_y = ts_dict["right_shoulder_y"].iloc[i][min(rf, n_frames - 1)]
        features["shoulder_y_diff_at_release"].append(ls_y - rs_y)

        setup_end = rf // 3
        features["setup_duration"].append(setup_end)
        features["cocking_duration"].append(rf - setup_end)
        features["release_duration"].append(min(10, n_frames - rf))
        features["followthrough_duration"].append(max(0, n_frames - rf - 5))

        for axis in ["x", "y", "z"]:
            w = ts_dict[f"right_wrist_{axis}"].iloc[i][min(rf, n_frames - 1)]
            n = ts_dict[f"neck_{axis}"].iloc[i][min(rf, n_frames - 1)]
            features[f"wrist_neck_{axis}_release"].append(w - n)
    return pd.DataFrame(features)


def compute_rim_geometry_features(ts_dict, n_samples):
    """Physics-augmented features using known rim centre [5.25, -25, 10]."""
    keys = [
        "rim_dist_at_release", "rim_lateral_offset", "rim_height_deficit",
        "rim_aiming_angle_horiz", "rim_aiming_angle_vert",
        "rim_dist_min", "rim_dist_at_setup", "shooting_plane_alignment",
    ]
    features = {k: [] for k in keys}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        wrist_release = _get_3d(ts_dict, "right_wrist", i, rf)
        wrist_setup = _get_3d(ts_dict, "right_wrist", i, 10)
        diff = wrist_release - RIM_CENTER
        features["rim_dist_at_release"].append(np.linalg.norm(diff))
        features["rim_lateral_offset"].append(diff[2])
        features["rim_height_deficit"].append(diff[1])
        horiz_dist = np.sqrt(diff[0]**2 + diff[2]**2)
        features["rim_aiming_angle_horiz"].append(
            np.degrees(np.arctan2(diff[2], diff[0])) if horiz_dist > 0.01 else 0)
        features["rim_aiming_angle_vert"].append(
            np.degrees(np.arctan2(-diff[1], horiz_dist)) if horiz_dist > 0.01 else 0)
        n_frames = len(ts_dict["right_wrist_x"].iloc[i])
        min_dist = np.inf
        step = max(1, n_frames // 30)
        for t in range(0, n_frames, step):
            wt = _get_3d(ts_dict, "right_wrist", i, t)
            if not np.any(np.isnan(wt)):
                d = np.linalg.norm(wt - RIM_CENTER)
                if d < min_dist: min_dist = d
        features["rim_dist_min"].append(min_dist if min_dist < np.inf else np.nan)
        features["rim_dist_at_setup"].append(
            np.linalg.norm(wrist_setup - RIM_CENTER) if not np.any(np.isnan(wrist_setup)) else np.nan)
        elbow_release = _get_3d(ts_dict, "right_elbow", i, rf)
        shoulder_release = _get_3d(ts_dict, "right_shoulder", i, rf)
        v1 = elbow_release - wrist_release; v2 = shoulder_release - wrist_release
        plane_normal = np.cross(v1, v2); rim_vec = RIM_CENTER - wrist_release
        if np.linalg.norm(plane_normal) > 1e-10 and np.linalg.norm(rim_vec) > 1e-10:
            cos_align = abs(np.dot(plane_normal, rim_vec)) / (
                np.linalg.norm(plane_normal) * np.linalg.norm(rim_vec))
            features["shooting_plane_alignment"].append(cos_align)
        else:
            features["shooting_plane_alignment"].append(np.nan)
    return pd.DataFrame(features)


def compute_kinematic_chain_timing(ts_dict, n_samples):
    """Proximal-to-distal timing."""
    chain_joints = ["right_knee", "right_hip", "right_shoulder", "right_elbow", "right_wrist"]
    keys = []
    for j in range(len(chain_joints) - 1):
        keys.append(f"timing_lag_{chain_joints[j].replace('right_', '')}_{chain_joints[j+1].replace('right_', '')}")
    keys += ["chain_total_lag", "chain_sequence_correct",
             "wrist_peak_speed_frame_pct", "elbow_peak_speed_frame_pct"]
    features = {k: [] for k in keys}
    for i in range(n_samples):
        n_frames = len(ts_dict["right_wrist_x"].iloc[i])
        peak_frames = {}
        for joint in chain_joints:
            speed = _speed_3d(ts_dict, joint, i)
            valid = speed[~np.isnan(speed)]
            peak_frames[joint] = int(np.nanargmax(speed)) if len(valid) > 0 else n_frames // 2
        for j in range(len(chain_joints) - 1):
            lag = peak_frames[chain_joints[j + 1]] - peak_frames[chain_joints[j]]
            features[keys[j]].append(lag)
        features["chain_total_lag"].append(peak_frames["right_wrist"] - peak_frames["right_knee"])
        correct = all(peak_frames[chain_joints[j]] <= peak_frames[chain_joints[j + 1]]
                      for j in range(len(chain_joints) - 1))
        features["chain_sequence_correct"].append(int(correct))
        features["wrist_peak_speed_frame_pct"].append(peak_frames["right_wrist"] / n_frames)
        features["elbow_peak_speed_frame_pct"].append(peak_frames["right_elbow"] / n_frames)
    return pd.DataFrame(features)


def compute_phase_specific_stats(ts_dict, n_samples):
    """Separate statistics for cocking, release, and follow-through phases."""
    phase_joints = ["right_wrist", "right_elbow", "right_shoulder", "mid_hip"]
    features = {}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        n_frames = len(ts_dict["right_wrist_x"].iloc[i])
        cocking_start = rf // 3
        release_end = min(rf + 10, n_frames)
        phases = {
            "cocking": (cocking_start, rf),
            "release_window": (max(0, rf - 5), min(rf + 5, n_frames)),
            "followthrough": (release_end, n_frames),
        }
        for joint in phase_joints:
            for phase_name, (start, end) in phases.items():
                if start >= end: end = start + 1
                for axis in ["x", "y", "z"]:
                    col = f"{joint}_{axis}"
                    if col not in ts_dict: continue
                    arr = ts_dict[col].iloc[i][start:end]
                    valid = arr[~np.isnan(arr)]
                    prefix = f"{joint}_{axis}_{phase_name}"
                    if i == 0:
                        features[f"{prefix}_mean"] = []
                        features[f"{prefix}_std"] = []
                        features[f"{prefix}_range"] = []
                    if len(valid) > 1:
                        features[f"{prefix}_mean"].append(np.mean(valid))
                        features[f"{prefix}_std"].append(np.std(valid))
                        features[f"{prefix}_range"].append(np.max(valid) - np.min(valid))
                    else:
                        features[f"{prefix}_mean"].append(np.nan)
                        features[f"{prefix}_std"].append(np.nan)
                        features[f"{prefix}_range"].append(np.nan)
    return pd.DataFrame(features)


def compute_stability_features(ts_dict, n_samples):
    """Head variance, shoulder symmetry, hip lateral sway, foot placement."""
    keys = ["head_displacement_var", "head_total_displacement",
            "shoulder_symmetry_mean", "shoulder_symmetry_std",
            "hip_z_sway", "hip_z_range", "foot_z_distance_setup",
            "nose_x_range", "nose_z_range"]
    features = {k: [] for k in keys}
    for i in range(n_samples):
        if "nose_x" in ts_dict:
            nose_x = ts_dict["nose_x"].iloc[i]
            nose_y = ts_dict["nose_y"].iloc[i]
            nose_z = ts_dict["nose_z"].iloc[i]
            displacements = np.sqrt(np.diff(nose_x)**2 + np.diff(nose_y)**2 + np.diff(nose_z)**2)
            valid_disp = displacements[~np.isnan(displacements)]
            features["head_displacement_var"].append(np.var(valid_disp) if len(valid_disp) > 0 else np.nan)
            features["head_total_displacement"].append(np.sum(valid_disp) if len(valid_disp) > 0 else np.nan)
            valid_nx = nose_x[~np.isnan(nose_x)]
            valid_nz = nose_z[~np.isnan(nose_z)]
            features["nose_x_range"].append(np.ptp(valid_nx) if len(valid_nx) > 0 else np.nan)
            features["nose_z_range"].append(np.ptp(valid_nz) if len(valid_nz) > 0 else np.nan)
        else:
            for k in ["head_displacement_var", "head_total_displacement", "nose_x_range", "nose_z_range"]:
                features[k].append(np.nan)
        ls_y = ts_dict["left_shoulder_y"].iloc[i]
        rs_y = ts_dict["right_shoulder_y"].iloc[i]
        ratio = ls_y / (rs_y + 1e-10)
        valid_ratio = ratio[~np.isnan(ratio)]
        features["shoulder_symmetry_mean"].append(np.mean(valid_ratio) if len(valid_ratio) > 0 else np.nan)
        features["shoulder_symmetry_std"].append(np.std(valid_ratio) if len(valid_ratio) > 0 else np.nan)
        hip_z = ts_dict["mid_hip_z"].iloc[i]
        valid_hz = hip_z[~np.isnan(hip_z)]
        features["hip_z_sway"].append(np.var(valid_hz) if len(valid_hz) > 0 else np.nan)
        features["hip_z_range"].append(np.ptp(valid_hz) if len(valid_hz) > 0 else np.nan)
        la_z = ts_dict["left_ankle_z"].iloc[i][:30]
        ra_z = ts_dict["right_ankle_z"].iloc[i][:30]
        valid_la = la_z[~np.isnan(la_z)]; valid_ra = ra_z[~np.isnan(ra_z)]
        if len(valid_la) > 0 and len(valid_ra) > 0:
            features["foot_z_distance_setup"].append(abs(np.mean(valid_la) - np.mean(valid_ra)))
        else:
            features["foot_z_distance_setup"].append(np.nan)
    return pd.DataFrame(features)


# ── NEW: Shot consistency features (Tier 2A) ──
def compute_consistency_features(ts_dict, n_samples, participant_ids):
    """Deviation of each shot from the participant's mean trajectory template."""
    features = {
        "wrist_path_deviation": [],
        "release_angle_deviation": [],
        "release_height_deviation": [],
        "speed_profile_deviation": [],
    }

    # Build per-PID templates
    pid_trajectories = {}
    for i in range(n_samples):
        pid = participant_ids.iloc[i]
        if pid not in pid_trajectories:
            pid_trajectories[pid] = {"wrist_y": [], "speed": [], "rf": [], "rh": []}
        wy = ts_dict["right_wrist_y"].iloc[i]
        speed = _speed_3d(ts_dict, "right_wrist", i)
        rf = _release_frame(ts_dict, i)
        # Normalize trajectory to 50 points for comparison
        indices = np.linspace(0, len(wy) - 1, 50).astype(int)
        pid_trajectories[pid]["wrist_y"].append(wy[indices])
        s_indices = np.linspace(0, len(speed) - 1, 49).astype(int)
        pid_trajectories[pid]["speed"].append(speed[s_indices])
        pid_trajectories[pid]["rf"].append(rf / len(wy))
        pid_trajectories[pid]["rh"].append(np.nanmax(wy))

    # Compute templates (mean)
    pid_templates = {}
    for pid, data in pid_trajectories.items():
        pid_templates[pid] = {
            "wrist_y_mean": np.nanmean(data["wrist_y"], axis=0),
            "speed_mean": np.nanmean(data["speed"], axis=0),
            "rf_mean": np.nanmean(data["rf"]),
            "rh_mean": np.nanmean(data["rh"]),
        }

    # Compute deviations
    for i in range(n_samples):
        pid = participant_ids.iloc[i]
        tmpl = pid_templates[pid]
        wy = ts_dict["right_wrist_y"].iloc[i]
        speed = _speed_3d(ts_dict, "right_wrist", i)
        rf = _release_frame(ts_dict, i)

        indices = np.linspace(0, len(wy) - 1, 50).astype(int)
        shot_traj = wy[indices]
        features["wrist_path_deviation"].append(
            np.nanmean((shot_traj - tmpl["wrist_y_mean"])**2)**0.5)

        s_indices = np.linspace(0, len(speed) - 1, 49).astype(int)
        shot_speed = speed[s_indices]
        features["speed_profile_deviation"].append(
            np.nanmean((shot_speed - tmpl["speed_mean"])**2)**0.5)

        features["release_angle_deviation"].append(abs(rf / len(wy) - tmpl["rf_mean"]))
        features["release_height_deviation"].append(abs(np.nanmax(wy) - tmpl["rh_mean"]))

    return pd.DataFrame(features)


# ── NEW: Release window kinematics (Tier 2D) ──
def compute_release_window_features(ts_dict, n_samples):
    """Detailed kinematics in the ±5 frame window around release."""
    keys = [
        "rw_wrist_speed", "rw_wrist_accel", "rw_elbow_ext_rate",
        "rw_wrist_vx", "rw_wrist_vy", "rw_wrist_vz",
        "rw_elbow_angle_at_release", "rw_knee_ext_velocity",
        "rw_hip_vertical_accel",
    ]
    features = {k: [] for k in keys}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(ts_dict["right_wrist_x"].iloc[i])
        # Wrist velocity components at release
        for axis, key in zip(["x", "y", "z"], ["rw_wrist_vx", "rw_wrist_vy", "rw_wrist_vz"]):
            v = np.gradient(ts_dict[f"right_wrist_{axis}"].iloc[i])
            features[key].append(v[min(rf, nf-1)])
        # Wrist speed at release
        speed = _speed_3d(ts_dict, "right_wrist", i)
        rf_s = min(rf, len(speed) - 1)
        features["rw_wrist_speed"].append(speed[rf_s])
        # Wrist acceleration at release
        accel = np.diff(speed)
        rf_a = min(rf, len(accel) - 1)
        features["rw_wrist_accel"].append(accel[rf_a] if len(accel) > 0 else np.nan)
        # Elbow extension rate (angle change per frame near release)
        angles = []
        for t in range(max(0, rf-3), min(nf, rf+4)):
            a = _get_3d(ts_dict, "right_shoulder", i, t)
            b = _get_3d(ts_dict, "right_elbow", i, t)
            c = _get_3d(ts_dict, "right_wrist", i, t)
            if not (np.any(np.isnan(a)) or np.any(np.isnan(b)) or np.any(np.isnan(c))):
                angles.append(joint_angle_3d(a, b, c))
        features["rw_elbow_ext_rate"].append(
            (angles[-1] - angles[0]) / max(len(angles), 1) if len(angles) > 1 else np.nan)
        features["rw_elbow_angle_at_release"].append(angles[min(3, len(angles)-1)] if angles else np.nan)
        # Knee extension velocity
        knee_speed = _speed_3d(ts_dict, "right_knee", i)
        rf_k = min(rf, len(knee_speed) - 1)
        features["rw_knee_ext_velocity"].append(knee_speed[rf_k])
        # Hip vertical acceleration
        hip_vy = np.gradient(ts_dict["mid_hip_y"].iloc[i])
        hip_ay = np.gradient(hip_vy)
        features["rw_hip_vertical_accel"].append(hip_ay[min(rf, nf-1)])
    return pd.DataFrame(features)


# ════════════════════════════════════════════════════════════════════════════
#  BIOMECHANICS-DRIVEN FEATURES (v13) — Based on literature review
# ════════════════════════════════════════════════════════════════════════════

def compute_guide_hand_features(ts_dict, n_samples):
    """Guide hand (left wrist) analysis — targets left_right.

    Literature: Guide hand lateral force ("thumb flick") is the #1 cause of
    left/right deviation in free throws. The guide hand should separate and
    NOT push the ball laterally.
    """
    keys = [
        "guide_x_at_release", "guide_y_at_release", "guide_z_at_release",
        "guide_separation_at_release", "guide_separation_rate",
        "guide_x_velocity_at_release", "guide_z_velocity_at_release",
        "guide_departure_frame_offset",
    ]
    features = {k: [] for k in keys}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(ts_dict["right_wrist_x"].iloc[i])
        rf_c = min(rf, nf - 1)

        # Left (guide) hand position at release
        lw = _get_3d(ts_dict, "left_wrist", i, rf_c)
        rw = _get_3d(ts_dict, "right_wrist", i, rf_c)
        features["guide_x_at_release"].append(lw[0])
        features["guide_y_at_release"].append(lw[1])
        features["guide_z_at_release"].append(lw[2])

        # Hand separation distance at release
        sep = np.linalg.norm(lw - rw) if not (np.any(np.isnan(lw)) or np.any(np.isnan(rw))) else np.nan
        features["guide_separation_at_release"].append(sep)

        # Separation rate (how fast hands are moving apart)
        if rf > 2:
            lw_prev = _get_3d(ts_dict, "left_wrist", i, rf_c - 2)
            rw_prev = _get_3d(ts_dict, "right_wrist", i, rf_c - 2)
            if not (np.any(np.isnan(lw_prev)) or np.any(np.isnan(rw_prev))):
                sep_prev = np.linalg.norm(lw_prev - rw_prev)
                features["guide_separation_rate"].append((sep - sep_prev) / 2.0 if not np.isnan(sep) else np.nan)
            else:
                features["guide_separation_rate"].append(np.nan)
        else:
            features["guide_separation_rate"].append(np.nan)

        # Guide hand lateral velocity (X and Z) — proxy for lateral push
        lw_vx = np.gradient(ts_dict["left_wrist_x"].iloc[i])
        lw_vz = np.gradient(ts_dict["left_wrist_z"].iloc[i])
        features["guide_x_velocity_at_release"].append(lw_vx[rf_c])
        features["guide_z_velocity_at_release"].append(lw_vz[rf_c])

        # When does guide hand depart (separation > threshold)?
        # Look for frame when separation exceeds 2x initial separation
        dists = []
        for t in range(max(0, rf - 20), min(nf, rf + 10)):
            a = _get_3d(ts_dict, "left_wrist", i, t)
            b = _get_3d(ts_dict, "right_wrist", i, t)
            if not (np.any(np.isnan(a)) or np.any(np.isnan(b))):
                dists.append((t, np.linalg.norm(a - b)))
        if len(dists) > 3:
            init_sep = dists[0][1]
            dep_frame = None
            for t_val, d in dists:
                if d > init_sep * 1.5:
                    dep_frame = t_val
                    break
            features["guide_departure_frame_offset"].append(
                (dep_frame - rf) if dep_frame is not None else 15)
        else:
            features["guide_departure_frame_offset"].append(np.nan)
    return pd.DataFrame(features)


def compute_trunk_features(ts_dict, n_samples):
    """Trunk lean and rotation at release — targets all.

    Literature: Less forward trunk lean at release → better accuracy.
    Trunk rotation (transverse) is a key contributor to shot precision.
    """
    keys = [
        "trunk_forward_lean_at_release",  # angle of trunk from vertical
        "trunk_lean_change",              # setup-to-release lean change
        "trunk_rotation_at_release",      # shoulder x-offset / width
        "trunk_rotation_change",          # rotation change setup→release
        "trunk_lateral_lean",             # lateral lean angle at release
    ]
    features = {k: [] for k in keys}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(ts_dict["right_wrist_x"].iloc[i])
        rf_c = min(rf, nf - 1)

        # Trunk lean: angle between neck-hip vector and vertical (Y-axis)
        neck_r = _get_3d(ts_dict, "neck", i, rf_c)
        hip_r = _get_3d(ts_dict, "mid_hip", i, rf_c)
        if not (np.any(np.isnan(neck_r)) or np.any(np.isnan(hip_r))):
            trunk_vec = neck_r - hip_r
            trunk_len = np.linalg.norm(trunk_vec)
            if trunk_len > 0:
                # Forward lean = angle in Y-Z plane (sagittal)
                forward_lean = np.degrees(np.arctan2(trunk_vec[2], trunk_vec[1]))
                features["trunk_forward_lean_at_release"].append(forward_lean)
                # Lateral lean = angle in Y-X plane (frontal)
                lateral_lean = np.degrees(np.arctan2(trunk_vec[0], trunk_vec[1]))
                features["trunk_lateral_lean"].append(lateral_lean)
            else:
                features["trunk_forward_lean_at_release"].append(np.nan)
                features["trunk_lateral_lean"].append(np.nan)
        else:
            features["trunk_forward_lean_at_release"].append(np.nan)
            features["trunk_lateral_lean"].append(np.nan)

        # Lean change: compare setup (frame 10) to release
        neck_s = _get_3d(ts_dict, "neck", i, 10)
        hip_s = _get_3d(ts_dict, "mid_hip", i, 10)
        if not (np.any(np.isnan(neck_s)) or np.any(np.isnan(hip_s)) or
                np.any(np.isnan(neck_r)) or np.any(np.isnan(hip_r))):
            trunk_setup = neck_s - hip_s
            if np.linalg.norm(trunk_setup) > 0 and np.linalg.norm(neck_r - hip_r) > 0:
                lean_setup = np.degrees(np.arctan2(trunk_setup[2], trunk_setup[1]))
                lean_release = np.degrees(np.arctan2((neck_r - hip_r)[2], (neck_r - hip_r)[1]))
                features["trunk_lean_change"].append(lean_release - lean_setup)
            else:
                features["trunk_lean_change"].append(np.nan)
        else:
            features["trunk_lean_change"].append(np.nan)

        # Trunk rotation: shoulder X-offset normalized by shoulder width
        ls_r = _get_3d(ts_dict, "left_shoulder", i, rf_c)
        rs_r = _get_3d(ts_dict, "right_shoulder", i, rf_c)
        if not (np.any(np.isnan(ls_r)) or np.any(np.isnan(rs_r))):
            s_width = np.linalg.norm(ls_r - rs_r)
            # Rotation proxy: z-difference of shoulders / width
            rotation = (rs_r[2] - ls_r[2]) / (s_width + 1e-8)
            features["trunk_rotation_at_release"].append(rotation)

            # Rotation change from setup
            ls_s = _get_3d(ts_dict, "left_shoulder", i, 10)
            rs_s = _get_3d(ts_dict, "right_shoulder", i, 10)
            if not (np.any(np.isnan(ls_s)) or np.any(np.isnan(rs_s))):
                s_width_s = np.linalg.norm(ls_s - rs_s)
                rotation_s = (rs_s[2] - ls_s[2]) / (s_width_s + 1e-8)
                features["trunk_rotation_change"].append(rotation - rotation_s)
            else:
                features["trunk_rotation_change"].append(np.nan)
        else:
            features["trunk_rotation_at_release"].append(np.nan)
            features["trunk_rotation_change"].append(np.nan)
    return pd.DataFrame(features)


def compute_shot_plane_features(ts_dict, n_samples):
    """Shot plane alignment — targets left_right.

    Literature: Shot plane alignment was #1 predictor in multivariable
    regression for free-throw precision. The shooting arm should stay in
    a plane directed towards the basket.
    """
    keys = [
        "shot_plane_deviation",       # how far arm deviates from sagittal plane
        "elbow_lateral_deviation",    # elbow X offset from shoulder at release
        "wrist_elbow_x_alignment",    # wrist-elbow X difference (should be ~0)
        "shoulder_elbow_wrist_collinearity",  # how straight the arm is (X-plane)
    ]
    features = {k: [] for k in keys}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(ts_dict["right_wrist_x"].iloc[i])
        rf_c = min(rf, nf - 1)

        rs = _get_3d(ts_dict, "right_shoulder", i, rf_c)
        re = _get_3d(ts_dict, "right_elbow", i, rf_c)
        rw = _get_3d(ts_dict, "right_wrist", i, rf_c)

        if not (np.any(np.isnan(rs)) or np.any(np.isnan(re)) or np.any(np.isnan(rw))):
            # Elbow lateral deviation from shoulder (X-axis)
            features["elbow_lateral_deviation"].append(re[0] - rs[0])

            # Wrist-elbow X alignment (should be small for straight shot)
            features["wrist_elbow_x_alignment"].append(rw[0] - re[0])

            # Shot plane: fit a plane through shoulder→elbow→wrist in XZ
            # Deviation = how far the elbow deviates from the shoulder-wrist line in X
            sw_vec = rw - rs
            se_vec = re - rs
            sw_len = np.linalg.norm(sw_vec)
            if sw_len > 0:
                # Project elbow onto shoulder-wrist line
                proj = np.dot(se_vec, sw_vec) / (sw_len ** 2) * sw_vec
                deviation = np.linalg.norm(se_vec - proj)
                features["shot_plane_deviation"].append(deviation)
            else:
                features["shot_plane_deviation"].append(np.nan)

            # Collinearity: cross product magnitude (0 = perfectly straight)
            cross = np.cross(se_vec, rw - re)
            features["shoulder_elbow_wrist_collinearity"].append(np.linalg.norm(cross))
        else:
            for k in keys:
                features[k].append(np.nan)
    return pd.DataFrame(features)


def compute_wrist_snap_features(ts_dict, n_samples):
    """Wrist snap and forearm angle at release — targets depth.

    Literature: Forearm angle accounted for a significant portion of the
    variance in distinguishing made from missed shots. Wrist snap angular
    velocity controls backspin and depth.
    """
    keys = [
        "forearm_vertical_angle_at_release",  # forearm angle from vertical
        "forearm_angle_change_5f",            # forearm angle change ±2 frames
        "wrist_snap_angular_velocity",        # wrist joint angular velocity
        "wrist_angle_at_release",             # wrist angle (thumb-wrist-elbow)
    ]
    features = {k: [] for k in keys}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(ts_dict["right_wrist_x"].iloc[i])
        rf_c = min(rf, nf - 1)

        re = _get_3d(ts_dict, "right_elbow", i, rf_c)
        rw = _get_3d(ts_dict, "right_wrist", i, rf_c)

        if not (np.any(np.isnan(re)) or np.any(np.isnan(rw))):
            # Forearm angle from vertical
            forearm_vec = rw - re
            vertical = np.array([0, 1, 0])  # Y is up
            cos_a = np.dot(forearm_vec, vertical) / (np.linalg.norm(forearm_vec) + 1e-8)
            features["forearm_vertical_angle_at_release"].append(np.degrees(np.arccos(np.clip(cos_a, -1, 1))))
        else:
            features["forearm_vertical_angle_at_release"].append(np.nan)

        # Forearm angle change over 5 frames around release
        fa_angles = []
        for t in range(max(0, rf - 2), min(nf, rf + 3)):
            e = _get_3d(ts_dict, "right_elbow", i, t)
            w = _get_3d(ts_dict, "right_wrist", i, t)
            if not (np.any(np.isnan(e)) or np.any(np.isnan(w))):
                fv = w - e
                cos_v = np.dot(fv, np.array([0, 1, 0])) / (np.linalg.norm(fv) + 1e-8)
                fa_angles.append(np.degrees(np.arccos(np.clip(cos_v, -1, 1))))
        features["forearm_angle_change_5f"].append(
            fa_angles[-1] - fa_angles[0] if len(fa_angles) > 1 else np.nan)

        # Wrist snap angular velocity (elbow-wrist-thumb angle change rate)
        wrist_angles = []
        for t in range(max(0, rf - 3), min(nf, rf + 4)):
            e = _get_3d(ts_dict, "right_elbow", i, t)
            w = _get_3d(ts_dict, "right_wrist", i, t)
            th = _get_3d(ts_dict, "right_thumb", i, t)
            if not (np.any(np.isnan(e)) or np.any(np.isnan(w)) or np.any(np.isnan(th))):
                wrist_angles.append(joint_angle_3d(e, w, th))
        if len(wrist_angles) > 1:
            features["wrist_snap_angular_velocity"].append(
                (wrist_angles[-1] - wrist_angles[0]) / max(len(wrist_angles) - 1, 1))
            # Wrist angle at the release moment
            mid_idx = min(3, len(wrist_angles) - 1)
            features["wrist_angle_at_release"].append(wrist_angles[mid_idx])
        else:
            features["wrist_snap_angular_velocity"].append(np.nan)
            features["wrist_angle_at_release"].append(np.nan)
    return pd.DataFrame(features)


def compute_followthrough_features(ts_dict, n_samples):
    """Follow-through analysis — targets depth.

    Literature: Proficient shooters exhibit less wrist flexion and higher
    wrist position in follow-through. Follow-through duration is longer
    for missed shots.
    """
    keys = [
        "ft_wrist_max_height",       # max wrist Y after release
        "ft_wrist_height_gain",      # wrist Y gain post-release
        "ft_wrist_x_drift",          # lateral wrist drift in follow-through
        "ft_wrist_z_drift",          # forward wrist drift
        "ft_elbow_angle_final",      # elbow angle at end of follow-through
        "ft_hold_duration",          # frames wrist stays near peak
    ]
    features = {k: [] for k in keys}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(ts_dict["right_wrist_x"].iloc[i])
        rf_c = min(rf, nf - 1)

        # Follow-through window: release to release+20 frames
        ft_end = min(rf + 20, nf)

        wy = ts_dict["right_wrist_y"].iloc[i]
        wx = ts_dict["right_wrist_x"].iloc[i]
        wz = ts_dict["right_wrist_z"].iloc[i]

        ft_wy = wy[rf_c:ft_end]
        valid_ft = ft_wy[~np.isnan(ft_wy)]
        if len(valid_ft) > 2:
            max_h = np.max(valid_ft)
            features["ft_wrist_max_height"].append(max_h)
            features["ft_wrist_height_gain"].append(max_h - valid_ft[0])

            # X and Z drift
            ft_wx = wx[rf_c:ft_end]
            ft_wz = wz[rf_c:ft_end]
            valid_x = ft_wx[~np.isnan(ft_wx)]
            valid_z = ft_wz[~np.isnan(ft_wz)]
            features["ft_wrist_x_drift"].append(
                valid_x[-1] - valid_x[0] if len(valid_x) > 1 else np.nan)
            features["ft_wrist_z_drift"].append(
                valid_z[-1] - valid_z[0] if len(valid_z) > 1 else np.nan)

            # Hold duration: how long wrist stays within 90% of peak height
            threshold = valid_ft[0] + 0.9 * (max_h - valid_ft[0])
            hold = np.sum(valid_ft >= threshold)
            features["ft_hold_duration"].append(hold)
        else:
            features["ft_wrist_max_height"].append(np.nan)
            features["ft_wrist_height_gain"].append(np.nan)
            features["ft_wrist_x_drift"].append(np.nan)
            features["ft_wrist_z_drift"].append(np.nan)
            features["ft_hold_duration"].append(np.nan)

        # Elbow angle at end of follow-through
        ft_frame = min(rf + 15, nf - 1)
        rs = _get_3d(ts_dict, "right_shoulder", i, ft_frame)
        re = _get_3d(ts_dict, "right_elbow", i, ft_frame)
        rw = _get_3d(ts_dict, "right_wrist", i, ft_frame)
        if not (np.any(np.isnan(rs)) or np.any(np.isnan(re)) or np.any(np.isnan(rw))):
            features["ft_elbow_angle_final"].append(joint_angle_3d(rs, re, rw))
        else:
            features["ft_elbow_angle_final"].append(np.nan)
    return pd.DataFrame(features)


def compute_com_features(ts_dict, n_samples):
    """Center of mass analysis (mid_hip proxy) — targets depth.

    Literature: Proficient shooters demonstrate significantly lower peak
    and mean angular velocities of their center of mass, indicating
    more controlled and fluid motion.
    """
    keys = [
        "com_speed_at_release",         # mid_hip speed at release
        "com_peak_speed",               # peak mid_hip speed during shot
        "com_peak_speed_timing",        # when peak occurs (% of shot)
        "com_vertical_displacement",    # mid_hip Y change setup→release
        "com_speed_variability",        # std of mid_hip speed (fluidity)
        "com_lateral_displacement",     # mid_hip X change (sway)
    ]
    features = {k: [] for k in keys}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(ts_dict["right_wrist_x"].iloc[i])
        rf_c = min(rf, nf - 1)

        hip_speed = _speed_3d(ts_dict, "mid_hip", i)
        valid_speed = hip_speed[~np.isnan(hip_speed)]

        if len(valid_speed) > 5:
            features["com_speed_at_release"].append(
                hip_speed[min(rf_c, len(hip_speed) - 1)])
            features["com_peak_speed"].append(np.max(valid_speed))
            features["com_peak_speed_timing"].append(
                np.argmax(valid_speed) / len(valid_speed))
            features["com_speed_variability"].append(np.std(valid_speed))
        else:
            features["com_speed_at_release"].append(np.nan)
            features["com_peak_speed"].append(np.nan)
            features["com_peak_speed_timing"].append(np.nan)
            features["com_speed_variability"].append(np.nan)

        # Vertical displacement: Y change from setup to release
        hip_y = ts_dict["mid_hip_y"].iloc[i]
        if not (np.isnan(hip_y[10]) or np.isnan(hip_y[rf_c])):
            features["com_vertical_displacement"].append(hip_y[rf_c] - hip_y[10])
        else:
            features["com_vertical_displacement"].append(np.nan)

        # Lateral displacement: X sway
        hip_x = ts_dict["mid_hip_x"].iloc[i]
        valid_hx = hip_x[~np.isnan(hip_x)]
        features["com_lateral_displacement"].append(
            np.ptp(valid_hx) if len(valid_hx) > 0 else np.nan)
    return pd.DataFrame(features)


def compute_release_consistency_features(ts_dict, n_samples, participant_ids):
    """Per-PID release velocity consistency — targets depth.

    Literature: "The consistency (standard deviation) of release velocity
    is the #1 predictor of shooting performance." (NIH, multiple studies)
    """
    keys = [
        "wrist_speed_std_pid",    # std of wrist speed at release within PID
        "wrist_speed_cv_pid",     # coefficient of variation
        "release_height_std_pid", # std of release height within PID
        "wrist_speed_zscore_pid", # this shot's wrist speed z-score within PID
    ]
    features = {k: [] for k in keys}

    # First pass: collect per-PID release stats
    pid_wrist_speeds = {}
    pid_release_heights = {}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        speed = _speed_3d(ts_dict, "right_wrist", i)
        rf_s = min(rf, len(speed) - 1)
        ws = speed[rf_s]

        wy = ts_dict["right_wrist_y"].iloc[i]
        rh = np.nanmax(wy)

        pid = participant_ids.iloc[i] if hasattr(participant_ids, 'iloc') else participant_ids[i]
        if pid not in pid_wrist_speeds:
            pid_wrist_speeds[pid] = []
            pid_release_heights[pid] = []
        pid_wrist_speeds[pid].append((i, ws))
        pid_release_heights[pid].append((i, rh))

    # Second pass: compute per-PID statistics
    for i in range(n_samples):
        pid = participant_ids.iloc[i] if hasattr(participant_ids, 'iloc') else participant_ids[i]

        ws_values = np.array([v for _, v in pid_wrist_speeds[pid]])
        valid_ws = ws_values[~np.isnan(ws_values)]
        if len(valid_ws) > 2:
            ws_std = np.std(valid_ws)
            ws_mean = np.mean(valid_ws)
            features["wrist_speed_std_pid"].append(ws_std)
            features["wrist_speed_cv_pid"].append(ws_std / (ws_mean + 1e-8))
            # This shot's z-score
            this_ws = ws_values[[idx for idx, (j, _) in enumerate(pid_wrist_speeds[pid]) if j == i][0]]
            features["wrist_speed_zscore_pid"].append(
                (this_ws - ws_mean) / (ws_std + 1e-8) if not np.isnan(this_ws) else np.nan)
        else:
            features["wrist_speed_std_pid"].append(np.nan)
            features["wrist_speed_cv_pid"].append(np.nan)
            features["wrist_speed_zscore_pid"].append(np.nan)

        rh_values = np.array([v for _, v in pid_release_heights[pid]])
        valid_rh = rh_values[~np.isnan(rh_values)]
        features["release_height_std_pid"].append(
            np.std(valid_rh) if len(valid_rh) > 2 else np.nan)
    return pd.DataFrame(features)


def compute_body_alignment_features(ts_dict, n_samples):
    """Body alignment / midline features — targets left_right.

    Literature: Shooting shoulder, elbow, wrist should align vertically.
    Body midline offset predicts lateral misses.
    """
    keys = [
        "arm_x_alignment_deviation",  # X spread of shoulder→elbow→wrist
        "body_midline_to_wrist_x",    # hip center X vs wrist X at release
        "shoulder_center_to_wrist_x", # shoulder center X vs wrist X
        "elbow_above_shoulder",       # elbow Y - shoulder Y at release
    ]
    features = {k: [] for k in keys}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(ts_dict["right_wrist_x"].iloc[i])
        rf_c = min(rf, nf - 1)

        rs = _get_3d(ts_dict, "right_shoulder", i, rf_c)
        re = _get_3d(ts_dict, "right_elbow", i, rf_c)
        rw = _get_3d(ts_dict, "right_wrist", i, rf_c)
        ls = _get_3d(ts_dict, "left_shoulder", i, rf_c)
        lh = _get_3d(ts_dict, "left_hip", i, rf_c)
        rh = _get_3d(ts_dict, "right_hip", i, rf_c)

        if not (np.any(np.isnan(rs)) or np.any(np.isnan(re)) or np.any(np.isnan(rw))):
            # X-alignment: std dev of X coordinates of shoulder, elbow, wrist
            x_coords = np.array([rs[0], re[0], rw[0]])
            features["arm_x_alignment_deviation"].append(np.std(x_coords))

            # Elbow above shoulder
            features["elbow_above_shoulder"].append(re[1] - rs[1])
        else:
            features["arm_x_alignment_deviation"].append(np.nan)
            features["elbow_above_shoulder"].append(np.nan)

        if not (np.any(np.isnan(lh)) or np.any(np.isnan(rh)) or np.any(np.isnan(rw))):
            # Body midline X vs wrist X
            midline_x = (lh[0] + rh[0]) / 2.0
            features["body_midline_to_wrist_x"].append(rw[0] - midline_x)
        else:
            features["body_midline_to_wrist_x"].append(np.nan)

        if not (np.any(np.isnan(ls)) or np.any(np.isnan(rs)) or np.any(np.isnan(rw))):
            # Shoulder center X vs wrist X
            shoulder_center_x = (ls[0] + rs[0]) / 2.0
            features["shoulder_center_to_wrist_x"].append(rw[0] - shoulder_center_x)
        else:
            features["shoulder_center_to_wrist_x"].append(np.nan)
    return pd.DataFrame(features)


def build_features(df, ts_dict, participant_ids=None, label="train"):
    """Build the full feature matrix."""
    n = len(df)
    print(f"\n  Building features for {label} ({n} shots)...")
    t0 = time.time()
    stat_df = compute_stat_features(ts_dict, n)
    print(f"    Statistical:       {stat_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    t0 = time.time()
    angle_df = compute_angle_features(ts_dict, n)
    print(f"    Joint angles:      {angle_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    t0 = time.time()
    kinem_df = compute_kinematic_features(ts_dict, n)
    print(f"    Kinematics:        {kinem_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    t0 = time.time()
    spatial_df = compute_spatial_phase_features(ts_dict, n)
    print(f"    Spatial/phase:     {spatial_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    t0 = time.time()
    rim_df = compute_rim_geometry_features(ts_dict, n)
    print(f"    Rim geometry:      {rim_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    t0 = time.time()
    chain_df = compute_kinematic_chain_timing(ts_dict, n)
    print(f"    Chain timing:      {chain_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    t0 = time.time()
    phase_df = compute_phase_specific_stats(ts_dict, n)
    print(f"    Phase-specific:    {phase_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    t0 = time.time()
    stab_df = compute_stability_features(ts_dict, n)
    print(f"    Stability:         {stab_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    t0 = time.time()
    rw_df = compute_release_window_features(ts_dict, n)
    print(f"    Release window:    {rw_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")

    # ── v13 Biomechanics-driven features ──
    t0 = time.time()
    guide_df = compute_guide_hand_features(ts_dict, n)
    print(f"    Guide hand:        {guide_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    t0 = time.time()
    trunk_df = compute_trunk_features(ts_dict, n)
    print(f"    Trunk lean/rot:    {trunk_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    t0 = time.time()
    splane_df = compute_shot_plane_features(ts_dict, n)
    print(f"    Shot plane:        {splane_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    t0 = time.time()
    wsnap_df = compute_wrist_snap_features(ts_dict, n)
    print(f"    Wrist snap:        {wsnap_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    t0 = time.time()
    ft_df = compute_followthrough_features(ts_dict, n)
    print(f"    Follow-through:    {ft_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    t0 = time.time()
    com_df = compute_com_features(ts_dict, n)
    print(f"    Center of mass:    {com_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    t0 = time.time()
    align_df = compute_body_alignment_features(ts_dict, n)
    print(f"    Body alignment:    {align_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")

    parts = [stat_df, angle_df, kinem_df, spatial_df, rim_df, chain_df, phase_df, stab_df, rw_df,
             guide_df, trunk_df, splane_df, wsnap_df, ft_df, com_df, align_df]

    # Consistency features need participant IDs
    if participant_ids is not None:
        t0 = time.time()
        cons_df = compute_consistency_features(ts_dict, n, participant_ids)
        print(f"    Consistency:       {cons_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
        parts.append(cons_df)

        # v13: Release consistency features (per-PID wrist speed std)
        t0 = time.time()
        rcons_df = compute_release_consistency_features(ts_dict, n, participant_ids)
        print(f"    Release consist:   {rcons_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
        parts.append(rcons_df)

    X = pd.concat(parts, axis=1)
    if X.columns.duplicated().any():
        dupes = X.columns[X.columns.duplicated()].tolist()
        print(f"    ⚠ Removing {len(dupes)} duplicate columns")
        X = X.loc[:, ~X.columns.duplicated()]
    X = X.replace([np.inf, -np.inf], np.nan)
    print(f"    ── Total:          {X.shape[1]:4d} features")
    return X


# ════════════════════════════════════════════════════════════════════════════
#  4. STACKING ENSEMBLE TRAINING
# ════════════════════════════════════════════════════════════════════════════

def shap_select_features(model, X, top_k=TOP_K_FEATURES):
    """Select top-k features by mean |SHAP value|."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X.values.astype(np.float64))
    importance = np.abs(shap_values).mean(axis=0)
    indices = np.argsort(importance)[::-1][:top_k]
    return X.columns[indices].tolist()


def train_stacking(X_train, y_train, participant_ids, X_test, test_pids, seed=SEED):
    """Train stacking ensemble: XGB + LGB + CatBoost + Ridge → Ridge meta."""
    pids = sorted(participant_ids.unique())
    all_preds = {t: np.zeros(len(X_test)) for t in TARGET_COLS}
    all_metrics = []

    for pid in pids:
        pid_mask_train = participant_ids == pid
        pid_mask_test = test_pids == pid
        X_pid = X_train[pid_mask_train].copy()
        X_test_pid = X_test[pid_mask_test].copy()
        n_train = len(X_pid)
        n_test = int(pid_mask_test.sum())

        print(f"\n{'='*60}")
        print(f"  PID {pid}: {n_train} train / {n_test} test  [seed={seed}]")
        print(f"{'='*60}")

        # NaN fill with per-PID median
        for col in X_pid.columns:
            med = X_pid[col].median()
            X_pid[col] = X_pid[col].fillna(med)
            X_test_pid[col] = X_test_pid[col].fillna(med)

        for target in TARGET_COLS:
            y_pid = y_train[target][pid_mask_train].values

            # ── SHAP feature selection (using XGBoost) ──
            params_sel = XGB_PARAMS.copy()
            params_sel.pop("early_stopping_rounds", None)
            params_sel["n_estimators"] = 200
            params_sel["random_state"] = seed
            temp_model = xgb.XGBRegressor(**params_sel)
            temp_model.fit(X_pid.values.astype(np.float64), y_pid)
            selected = shap_select_features(temp_model, X_pid, top_k=TOP_K_FEATURES)

            X_sel = X_pid[selected].values.astype(np.float64)
            X_test_sel = X_test_pid[selected].values.astype(np.float64)

            # ── 5-fold CV to generate OOF predictions for each base model ──
            n_splits = min(5, n_train)
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

            n_models = 4  # XGB, LGB, CB, Ridge
            oof_preds = np.zeros((n_train, n_models))
            test_preds_base = np.zeros((n_test, n_models))

            for fold, (tr_idx, val_idx) in enumerate(kf.split(X_sel)):
                Xtr, ytr = X_sel[tr_idx], y_pid[tr_idx]
                Xvl, yvl = X_sel[val_idx], y_pid[val_idx]

                # Model 0: XGBoost
                xgb_p = XGB_PARAMS.copy()
                xgb_p["random_state"] = seed
                m_xgb = xgb.XGBRegressor(**xgb_p)
                m_xgb.fit(Xtr, ytr, eval_set=[(Xvl, yvl)], verbose=False)
                oof_preds[val_idx, 0] = m_xgb.predict(Xvl)
                test_preds_base[:, 0] += m_xgb.predict(X_test_sel) / n_splits

                # Model 1: LightGBM
                lgb_p = LGB_PARAMS.copy()
                lgb_p["random_state"] = seed
                m_lgb = lgb.LGBMRegressor(**lgb_p)
                m_lgb.fit(Xtr, ytr, eval_set=[(Xvl, yvl)])
                oof_preds[val_idx, 1] = m_lgb.predict(Xvl)
                test_preds_base[:, 1] += m_lgb.predict(X_test_sel) / n_splits

                # Model 2: CatBoost
                cb_p = CB_PARAMS.copy()
                cb_p["random_seed"] = seed
                m_cb = cb.CatBoostRegressor(**cb_p)
                m_cb.fit(Xtr, ytr, eval_set=(Xvl, yvl), verbose=0)
                oof_preds[val_idx, 2] = m_cb.predict(Xvl)
                test_preds_base[:, 2] += m_cb.predict(X_test_sel) / n_splits

                # Model 3: Ridge
                m_ridge = Ridge(alpha=RIDGE_ALPHA)
                m_ridge.fit(Xtr, ytr)
                oof_preds[val_idx, 3] = m_ridge.predict(Xvl)
                test_preds_base[:, 3] += m_ridge.predict(X_test_sel) / n_splits

            # ── Meta-learner: Ridge on OOF stack ──
            meta = Ridge(alpha=1.0)
            meta.fit(oof_preds, y_pid)
            final_pred = meta.predict(test_preds_base)
            all_preds[target][pid_mask_test] = final_pred

            # CV metrics from OOF
            meta_oof = meta.predict(oof_preds)
            cv_rmse = np.sqrt(mean_squared_error(y_pid, meta_oof))

            # Individual model CV
            model_names = ["XGB", "LGB", "CB", "Ridge"]
            model_rmses = []
            for m_idx in range(n_models):
                model_rmses.append(np.sqrt(mean_squared_error(y_pid, oof_preds[:, m_idx])))

            scaler_info = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}
            mn, mx = scaler_info[target]
            scaled_mse = (cv_rmse / (mx - mn)) ** 2

            meta_weights = meta.coef_
            all_metrics.append({
                "pid": pid, "target": target, "n_train": n_train,
                "cv_rmse": cv_rmse, "scaled_mse": scaled_mse,
                "meta_weights": meta_weights.tolist(),
                "xgb_rmse": model_rmses[0], "lgb_rmse": model_rmses[1],
                "cb_rmse": model_rmses[2], "ridge_rmse": model_rmses[3],
            })

            w_str = " ".join([f"{model_names[j]}={meta_weights[j]:.2f}" for j in range(n_models)])
            print(f"    {target:12s}  Stack RMSE={cv_rmse:.4f}  "
                  f"(XGB={model_rmses[0]:.4f} LGB={model_rmses[1]:.4f} "
                  f"CB={model_rmses[2]:.4f} Rdg={model_rmses[3]:.4f})  "
                  f"W=[{w_str}]  sMSE={scaled_mse:.6f}")

    return all_preds, pd.DataFrame(all_metrics)


# ════════════════════════════════════════════════════════════════════════════
#  5. MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    t_start = time.time()
    print("=" * 70)
    print("  SPL × UTSPAN 2026 — v6 Multi-Model Stacking Pipeline")
    print("=" * 70)

    # ── Load ──
    print("\n[1/6] Loading data...")
    train_df, train_ts = load_and_parse("train.csv")
    test_df, test_ts = load_and_parse("test.csv")
    print(f"  Train: {train_df.shape}  |  Test: {test_df.shape}")

    # ── Features ──
    print("\n[2/6] Feature engineering (v3 + release window + consistency)...")
    participant_ids = train_df["participant_id"]
    test_pids = test_df["participant_id"]
    X_train = build_features(train_df, train_ts, participant_ids, "train")
    X_test = build_features(test_df, test_ts, test_pids, "test")
    y_train = train_df[TARGET_COLS].copy()
    print(f"\n  Final: X_train={X_train.shape}, X_test={X_test.shape}")

    # ── Multi-seed stacking ──
    print(f"\n[3/6] Multi-seed stacking ({len(ENSEMBLE_SEEDS)} seeds)...")
    all_seed_preds = {t: [] for t in TARGET_COLS}
    all_seed_metrics = []

    for seed_idx, seed in enumerate(ENSEMBLE_SEEDS):
        print(f"\n{'#'*70}")
        print(f"  SEED {seed} ({seed_idx+1}/{len(ENSEMBLE_SEEDS)})")
        print(f"{'#'*70}")
        np.random.seed(seed)
        preds, metrics = train_stacking(
            X_train, y_train, participant_ids, X_test, test_pids, seed=seed
        )
        for t in TARGET_COLS:
            all_seed_preds[t].append(preds[t])
        metrics["seed"] = seed
        all_seed_metrics.append(metrics)

    # ── Average across seeds ──
    print("\n[4/6] Averaging predictions across seeds...")
    final_preds = {}
    for t in TARGET_COLS:
        stacked = np.column_stack(all_seed_preds[t])
        final_preds[t] = stacked.mean(axis=1)
        print(f"  {t}: per-seed std = {stacked.std(axis=1).mean():.4f}")

    # ── Summary ──
    print("\n\n" + "=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)
    all_metrics_df = pd.concat(all_seed_metrics, ignore_index=True)
    for target in TARGET_COLS:
        target_metrics = all_metrics_df[all_metrics_df["target"] == target]
        avg_smse = target_metrics["scaled_mse"].mean()
        avg_xgb = target_metrics["xgb_rmse"].mean()
        avg_lgb = target_metrics["lgb_rmse"].mean()
        avg_cb = target_metrics["cb_rmse"].mean()
        avg_rdg = target_metrics["ridge_rmse"].mean()
        avg_stack = target_metrics["cv_rmse"].mean()
        print(f"  {target:12s}  Stack={avg_stack:.4f}  "
              f"XGB={avg_xgb:.4f}  LGB={avg_lgb:.4f}  CB={avg_cb:.4f}  Rdg={avg_rdg:.4f}  "
              f"sMSE={avg_smse:.6f}")

    overall_mse = all_metrics_df.groupby("target")["scaled_mse"].mean().mean()
    print(f"\n  ★ Overall avg scaled MSE = {overall_mse:.6f}")

    # ── Submission ──
    print("\n[5/6] Generating submissions...")
    scaler_angle = joblib.load("scaler_angle.pkl")
    scaler_depth = joblib.load("scaler_depth.pkl")
    scaler_lr = joblib.load("scaler_left_right.pkl")

    def make_submission(preds_dict, filename):
        sa = np.clip(scaler_angle.transform(preds_dict["angle"].reshape(-1, 1)).flatten(), 0, 1)
        sd = np.clip(scaler_depth.transform(preds_dict["depth"].reshape(-1, 1)).flatten(), 0, 1)
        sl = np.clip(scaler_lr.transform(preds_dict["left_right"].reshape(-1, 1)).flatten(), 0, 1)
        sub = pd.DataFrame({
            "id": test_df["id"], "scaled_angle": sa, "scaled_depth": sd, "scaled_left_right": sl,
        })
        sub.to_csv(filename, index=False)
        print(f"  ✓ {filename}: {sub.shape}")
        return sub

    # Main stacking submission
    sub_stack = make_submission(final_preds, "submission_v6_stack.csv")

    # Also generate PID 5 blend variant
    sub_p5 = sub_stack.copy()
    pid5_mask = test_pids == 5
    for col in ["scaled_angle", "scaled_depth", "scaled_left_right"]:
        pid5_train_vals = []
        if col == "scaled_angle":
            raw = y_train["angle"][participant_ids == 5]
            pid5_train_vals = scaler_angle.transform(raw.values.reshape(-1, 1)).flatten()
        elif col == "scaled_depth":
            raw = y_train["depth"][participant_ids == 5]
            pid5_train_vals = scaler_depth.transform(raw.values.reshape(-1, 1)).flatten()
        else:
            raw = y_train["left_right"][participant_ids == 5]
            pid5_train_vals = scaler_lr.transform(raw.values.reshape(-1, 1)).flatten()
        median_val = np.clip(np.median(pid5_train_vals), 0, 1)
        sub_p5.loc[pid5_mask, col] = 0.5 * sub_p5.loc[pid5_mask, col] + 0.5 * median_val
    sub_p5.to_csv("submission_v6_stack_p5fix.csv", index=False)
    print(f"  ✓ submission_v6_stack_p5fix.csv")

    # ── Validate ──
    print("\n[6/6] Validation checks...")
    for fname in ["submission_v6_stack.csv", "submission_v6_stack_p5fix.csv"]:
        s = pd.read_csv(fname)
        assert len(s) == 113
        assert s[["scaled_angle", "scaled_depth", "scaled_left_right"]].min().min() >= 0
        assert s[["scaled_angle", "scaled_depth", "scaled_left_right"]].max().max() <= 1
        print(f"  ✓ {fname}: valid")

    elapsed = time.time() - t_start
    print(f"\n  Total runtime: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print("\n  Done! Upload submission_v6_stack.csv and submission_v6_stack_p5fix.csv to Kaggle.")


if __name__ == "__main__":
    main()
