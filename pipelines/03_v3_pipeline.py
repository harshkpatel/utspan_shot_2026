#!/usr/bin/env python3
"""
03_v3_pipeline.py — SPL × UTSPAN 2026 Data Challenge
=====================================================
v3 Per-Participant XGBoost Pipeline

Key improvements over v2:
  1. Per-participant × per-target models (15 independent XGBoost regressors)
  2. Rim-geometry features (distance/angle to rim [5.25, -25, 10])
  3. Kinematic chain timing (proximal-to-distal sequence delays)
  4. Phase-specific statistics (cocking vs release vs follow-through)
  5. Stability features (head variance, shoulder symmetry, hip sway)
  6. Per-participant SHAP-based feature selection

Usage:
  python3 03_v3_pipeline.py
"""

import json as json_lib
import warnings
import time

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from scipy import stats as sp_stats
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# ════════════════════════════════════════════════════════════════════════════
#  1. CONFIG
# ════════════════════════════════════════════════════════════════════════════
TARGET_COLS = ["angle", "depth", "left_right"]
META_COLS = ["id", "shot_id", "participant_id"]
RIM_CENTER = np.array([5.25, -25.0, 10.0])  # feet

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

# XGBoost v3 parameters (inherited from v2 regularisation + minor tuning)
XGB_PARAMS = {
    "n_estimators": 500,
    "max_depth": 3,
    "learning_rate": 0.02,
    "subsample": 0.7,
    "colsample_bytree": 0.6,
    "min_child_weight": 10,
    "reg_alpha": 1.5,
    "reg_lambda": 5.0,
    "random_state": SEED,
    "n_jobs": -1,
    "verbosity": 0,
    "early_stopping_rounds": 50,
}

TOP_K_FEATURES = 30  # per participant × target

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
#  3. FEATURE ENGINEERING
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
    dx = np.diff(x)
    dy = np.diff(y)
    dz = np.diff(z)
    return np.sqrt(dx**2 + dy**2 + dz**2)

def _release_frame(ts_dict, i):
    """Find release frame as argmax of right wrist Y (height)."""
    wy = ts_dict["right_wrist_y"].iloc[i]
    return int(np.nanargmax(wy))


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
                np.nanmax(arr) - np.nanmin(arr),
                np.nanmedian(arr),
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
    ba = a - b
    bc = c - b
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
            # At release
            a = _get_3d(ts_dict, j1, i, rf)
            b = _get_3d(ts_dict, j2, i, rf)
            c = _get_3d(ts_dict, j3, i, rf)
            features[f"{name}_release"].append(joint_angle_3d(a, b, c))

            # Over full trajectory → min and range
            angles_over_time = []
            step = max(1, n_frames // 30)  # sample ~30 frames for speed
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
            accel = np.diff(speed)
            jerk = np.diff(accel)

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
                np.nanargmax(speed) / n_frames if len(valid_speed) > 0 else np.nan
            )
            features[f"{prefix}_accel_mean"].append(np.nanmean(accel))
            valid_accel = accel[~np.isnan(accel)]
            features[f"{prefix}_accel_max"].append(np.nanmax(valid_accel) if len(valid_accel) > 0 else np.nan)
            features[f"{prefix}_jerk_mean"].append(np.nanmean(jerk) if len(jerk) > 0 else np.nan)
            valid_jerk = jerk[~np.isnan(jerk)]
            features[f"{prefix}_jerk_max"].append(np.nanmax(valid_jerk) if len(valid_jerk) > 0 else np.nan)

            # Vertical velocity at release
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


# ── NEW v3 FEATURES ────────────────────────────────────────────────────────

def compute_rim_geometry_features(ts_dict, n_samples):
    """Physics-augmented features using known rim centre [5.25, -25, 10]."""
    keys = [
        "rim_dist_at_release", "rim_lateral_offset", "rim_height_deficit",
        "rim_aiming_angle_horiz", "rim_aiming_angle_vert",
        "rim_dist_min", "rim_dist_at_setup",
        "shooting_plane_alignment",
    ]
    features = {k: [] for k in keys}

    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        wrist_release = _get_3d(ts_dict, "right_wrist", i, rf)
        wrist_setup = _get_3d(ts_dict, "right_wrist", i, 10)

        # Distance to rim at release
        diff = wrist_release - RIM_CENTER
        features["rim_dist_at_release"].append(np.linalg.norm(diff))

        # Lateral offset (Z-axis) — direct predictor of left_right
        features["rim_lateral_offset"].append(diff[2])

        # Height deficit (Y-axis)
        features["rim_height_deficit"].append(diff[1])

        # Aiming angles
        horiz_dist = np.sqrt(diff[0]**2 + diff[2]**2)
        features["rim_aiming_angle_horiz"].append(
            np.degrees(np.arctan2(diff[2], diff[0])) if horiz_dist > 0.01 else 0
        )
        features["rim_aiming_angle_vert"].append(
            np.degrees(np.arctan2(-diff[1], horiz_dist)) if horiz_dist > 0.01 else 0
        )

        # Minimum distance to rim over trajectory
        n_frames = len(ts_dict["right_wrist_x"].iloc[i])
        min_dist = np.inf
        step = max(1, n_frames // 30)
        for t in range(0, n_frames, step):
            wt = _get_3d(ts_dict, "right_wrist", i, t)
            if not np.any(np.isnan(wt)):
                d = np.linalg.norm(wt - RIM_CENTER)
                if d < min_dist:
                    min_dist = d
        features["rim_dist_min"].append(min_dist if min_dist < np.inf else np.nan)

        # Distance at setup
        features["rim_dist_at_setup"].append(
            np.linalg.norm(wrist_setup - RIM_CENTER) if not np.any(np.isnan(wrist_setup)) else np.nan
        )

        # Shooting plane alignment:
        # How well wrist-elbow-shoulder plane aligns with wrist→rim vector
        elbow_release = _get_3d(ts_dict, "right_elbow", i, rf)
        shoulder_release = _get_3d(ts_dict, "right_shoulder", i, rf)

        v1 = elbow_release - wrist_release
        v2 = shoulder_release - wrist_release
        plane_normal = np.cross(v1, v2)
        rim_vec = RIM_CENTER - wrist_release

        if np.linalg.norm(plane_normal) > 1e-10 and np.linalg.norm(rim_vec) > 1e-10:
            cos_align = abs(np.dot(plane_normal, rim_vec)) / (
                np.linalg.norm(plane_normal) * np.linalg.norm(rim_vec)
            )
            features["shooting_plane_alignment"].append(cos_align)
        else:
            features["shooting_plane_alignment"].append(np.nan)

    return pd.DataFrame(features)


def compute_kinematic_chain_timing(ts_dict, n_samples):
    """Proximal-to-distal timing: frame lags between peak joint velocities."""
    chain_joints = ["right_knee", "right_hip", "right_shoulder", "right_elbow", "right_wrist"]
    keys = []
    for j in range(len(chain_joints) - 1):
        keys.append(f"timing_lag_{chain_joints[j].replace('right_', '')}_{chain_joints[j+1].replace('right_', '')}")
    keys += [
        "chain_total_lag", "chain_sequence_correct",
        "wrist_peak_speed_frame_pct", "elbow_peak_speed_frame_pct",
    ]
    features = {k: [] for k in keys}

    for i in range(n_samples):
        n_frames = len(ts_dict["right_wrist_x"].iloc[i])
        peak_frames = {}
        for joint in chain_joints:
            speed = _speed_3d(ts_dict, joint, i)
            valid = speed[~np.isnan(speed)]
            if len(valid) > 0:
                peak_frames[joint] = int(np.nanargmax(speed))
            else:
                peak_frames[joint] = n_frames // 2  # fallback

        # Pairwise lags
        for j in range(len(chain_joints) - 1):
            lag = peak_frames[chain_joints[j + 1]] - peak_frames[chain_joints[j]]
            features[keys[j]].append(lag)

        # Total lag proximal → distal
        total_lag = peak_frames["right_wrist"] - peak_frames["right_knee"]
        features["chain_total_lag"].append(total_lag)

        # Is the sequence correct? (proximal peaks before distal)
        correct = all(
            peak_frames[chain_joints[j]] <= peak_frames[chain_joints[j + 1]]
            for j in range(len(chain_joints) - 1)
        )
        features["chain_sequence_correct"].append(int(correct))

        # Peak speed frame as % of total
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

        # Phase boundaries
        cocking_start = rf // 3
        release_end = min(rf + 10, n_frames)

        phases = {
            "cocking": (cocking_start, rf),
            "release_window": (max(0, rf - 5), min(rf + 5, n_frames)),
            "followthrough": (release_end, n_frames),
        }

        for joint in phase_joints:
            for phase_name, (start, end) in phases.items():
                if start >= end:
                    end = start + 1
                for axis in ["x", "y", "z"]:
                    col = f"{joint}_{axis}"
                    if col not in ts_dict:
                        continue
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
    keys = [
        "head_displacement_var", "head_total_displacement",
        "shoulder_symmetry_mean", "shoulder_symmetry_std",
        "hip_z_sway", "hip_z_range",
        "foot_z_distance_setup",
        "nose_x_range", "nose_z_range",
    ]
    features = {k: [] for k in keys}

    for i in range(n_samples):
        n_frames = len(ts_dict["right_wrist_x"].iloc[i])

        # Head displacement variance (nose)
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

        # Shoulder symmetry ratio over time
        ls_y = ts_dict["left_shoulder_y"].iloc[i]
        rs_y = ts_dict["right_shoulder_y"].iloc[i]
        ratio = ls_y / (rs_y + 1e-10)
        valid_ratio = ratio[~np.isnan(ratio)]
        features["shoulder_symmetry_mean"].append(np.mean(valid_ratio) if len(valid_ratio) > 0 else np.nan)
        features["shoulder_symmetry_std"].append(np.std(valid_ratio) if len(valid_ratio) > 0 else np.nan)

        # Hip lateral sway (Z-axis variance)
        hip_z = ts_dict["mid_hip_z"].iloc[i]
        valid_hz = hip_z[~np.isnan(hip_z)]
        features["hip_z_sway"].append(np.var(valid_hz) if len(valid_hz) > 0 else np.nan)
        features["hip_z_range"].append(np.ptp(valid_hz) if len(valid_hz) > 0 else np.nan)

        # Foot Z-distance at setup (stance width)
        la_z = ts_dict["left_ankle_z"].iloc[i][:30]
        ra_z = ts_dict["right_ankle_z"].iloc[i][:30]
        valid_la = la_z[~np.isnan(la_z)]
        valid_ra = ra_z[~np.isnan(ra_z)]
        if len(valid_la) > 0 and len(valid_ra) > 0:
            features["foot_z_distance_setup"].append(abs(np.mean(valid_la) - np.mean(valid_ra)))
        else:
            features["foot_z_distance_setup"].append(np.nan)

    return pd.DataFrame(features)


def build_features(df, ts_dict, label="train"):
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

    X = pd.concat([stat_df, angle_df, kinem_df, spatial_df, rim_df, chain_df, phase_df, stab_df], axis=1)

    # Deduplicate column names (prevents XGBoost/Pandas 2.x crash)
    if X.columns.duplicated().any():
        dupes = X.columns[X.columns.duplicated()].tolist()
        print(f"    ⚠ Removing {len(dupes)} duplicate columns: {dupes[:5]}...")
        X = X.loc[:, ~X.columns.duplicated()]

    # Clean
    X = X.replace([np.inf, -np.inf], np.nan)
    total = X.shape[1]
    print(f"    ── Total:          {total:4d} features")
    return X


# ════════════════════════════════════════════════════════════════════════════
#  4. PER-PARTICIPANT × PER-TARGET TRAINING
# ════════════════════════════════════════════════════════════════════════════

def shap_select_features(model, X, top_k=TOP_K_FEATURES):
    """Select top-k features by mean |SHAP value|."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X.values.astype(np.float64))
    importance = np.abs(shap_values).mean(axis=0)
    indices = np.argsort(importance)[::-1][:top_k]
    return X.columns[indices].tolist()


def train_per_participant(X_train, y_train, participant_ids, X_test, test_pids):
    """Train 5 × 3 = 15 per-participant XGBoost models."""
    pids = sorted(participant_ids.unique())
    all_preds = {}
    all_metrics = []
    all_selected_features = {}

    for target in TARGET_COLS:
        all_preds[target] = np.zeros(len(X_test))

    for pid in pids:
        pid_mask_train = participant_ids == pid
        pid_mask_test = test_pids == pid

        X_pid = X_train[pid_mask_train].copy()
        X_test_pid = X_test[pid_mask_test].copy()
        n_train_pid = len(X_pid)
        n_test_pid = int(pid_mask_test.sum())

        print(f"\n{'='*60}")
        print(f"  Participant {pid}: {n_train_pid} train / {n_test_pid} test shots")
        print(f"{'='*60}")

        # Fill NaN with median (per participant)
        for col in X_pid.columns:
            med = X_pid[col].median()
            X_pid[col] = X_pid[col].fillna(med)
            X_test_pid[col] = X_test_pid[col].fillna(med)

        for target in TARGET_COLS:
            y_pid = y_train[target][pid_mask_train].values

            # ── Step 1: Quick global model for SHAP selection ──
            params_select = XGB_PARAMS.copy()
            params_select.pop("early_stopping_rounds", None)
            params_select["n_estimators"] = 200
            temp_model = xgb.XGBRegressor(**params_select)
            temp_model.fit(X_pid.values.astype(np.float64), y_pid)
            selected = shap_select_features(temp_model, X_pid, top_k=TOP_K_FEATURES)
            all_selected_features[(pid, target)] = selected

            X_pid_sel = X_pid[selected].values.astype(np.float64)
            X_test_pid_sel = X_test_pid[selected].values.astype(np.float64)

            # ── Step 2: 5-fold CV ──
            n_splits = min(5, n_train_pid)
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
            cv_rmses = []
            oof_preds = np.zeros(n_train_pid)

            for fold, (tr_idx, val_idx) in enumerate(kf.split(X_pid_sel)):
                X_fold_tr = X_pid_sel[tr_idx]
                y_fold_tr = y_pid[tr_idx]
                X_fold_val = X_pid_sel[val_idx]
                y_fold_val = y_pid[val_idx]

                params_fold = XGB_PARAMS.copy()
                model = xgb.XGBRegressor(**params_fold)
                model.fit(
                    X_fold_tr, y_fold_tr,
                    eval_set=[(X_fold_val, y_fold_val)],
                    verbose=False,
                )
                fold_preds = model.predict(X_fold_val)
                oof_preds[val_idx] = fold_preds
                fold_rmse = np.sqrt(mean_squared_error(y_fold_val, fold_preds))
                cv_rmses.append(fold_rmse)

            cv_rmse = np.mean(cv_rmses)
            cv_std = np.std(cv_rmses)

            # ── Step 3: Retrain on all participant data ──
            params_final = XGB_PARAMS.copy()
            params_final.pop("early_stopping_rounds", None)
            final_model = xgb.XGBRegressor(**params_final)
            final_model.fit(X_pid_sel, y_pid)

            # ── Step 4: Predict test ──
            test_preds = final_model.predict(X_test_pid_sel)
            all_preds[target][pid_mask_test] = test_preds

            # Scale for reporting
            scaler_info = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}
            mn, mx = scaler_info[target]
            scaled_cv = cv_rmse / (mx - mn)
            scaled_mse = scaled_cv ** 2

            metrics = {
                "pid": pid, "target": target,
                "n_train": n_train_pid,
                "n_features_selected": len(selected),
                "cv_rmse": cv_rmse,
                "cv_std": cv_std,
                "scaled_mse": scaled_mse,
            }
            all_metrics.append(metrics)

            print(f"    {target:12s}  CV RMSE = {cv_rmse:.4f} ± {cv_std:.4f}  "
                  f"(scaled MSE = {scaled_mse:.6f})  [{len(selected)} features]")

    return all_preds, pd.DataFrame(all_metrics), all_selected_features


# ════════════════════════════════════════════════════════════════════════════
#  5. MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    t_start = time.time()
    print("=" * 70)
    print("  SPL × UTSPAN 2026 — v3 Per-Participant XGBoost Pipeline")
    print("=" * 70)

    # ── Load ──
    print("\n[1/5] Loading data...")
    train_df, train_ts = load_and_parse("train.csv")
    test_df, test_ts = load_and_parse("test.csv")
    print(f"  Train: {train_df.shape}  |  Test: {test_df.shape}")

    # ── Features ──
    print("\n[2/5] Feature engineering...")
    X_train = build_features(train_df, train_ts, "train")
    X_test = build_features(test_df, test_ts, "test")

    y_train = train_df[TARGET_COLS].copy()
    participant_ids = train_df["participant_id"]
    test_pids = test_df["participant_id"]

    print(f"\n  Final: X_train={X_train.shape}, X_test={X_test.shape}")

    # ── Train ──
    print("\n[3/5] Per-participant × per-target training...")
    preds, metrics_df, selected_features = train_per_participant(
        X_train, y_train, participant_ids, X_test, test_pids
    )

    # ── Summary ──
    print("\n\n" + "=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)

    summary = metrics_df.groupby("target").agg(
        avg_cv_rmse=("cv_rmse", "mean"),
        avg_scaled_mse=("scaled_mse", "mean"),
    ).reset_index()

    print("\n  Per-target averages (across all participants):")
    for _, row in summary.iterrows():
        print(f"    {row['target']:12s}  avg CV RMSE = {row['avg_cv_rmse']:.4f}  "
              f"  avg scaled MSE = {row['avg_scaled_mse']:.6f}")

    overall_mse = summary["avg_scaled_mse"].mean()
    print(f"\n  ★ Overall average scaled MSE = {overall_mse:.6f}")
    print(f"    (v2 baseline was ≈ 0.0092)")

    # ── Submission ──
    print("\n[4/5] Generating submission...")
    scaler_angle = joblib.load("scaler_angle.pkl")
    scaler_depth = joblib.load("scaler_depth.pkl")
    scaler_lr = joblib.load("scaler_left_right.pkl")

    scaled_angle = np.clip(scaler_angle.transform(preds["angle"].reshape(-1, 1)).flatten(), 0, 1)
    scaled_depth = np.clip(scaler_depth.transform(preds["depth"].reshape(-1, 1)).flatten(), 0, 1)
    scaled_lr = np.clip(scaler_lr.transform(preds["left_right"].reshape(-1, 1)).flatten(), 0, 1)

    submission = pd.DataFrame({
        "id": test_df["id"],
        "scaled_angle": scaled_angle,
        "scaled_depth": scaled_depth,
        "scaled_left_right": scaled_lr,
    })
    submission.to_csv("submission_v3.csv", index=False)

    # ── Validate ──
    print("\n[5/5] Validation checks...")
    assert len(submission) == 113, f"Wrong row count: {len(submission)}"
    assert (submission[["scaled_angle", "scaled_depth", "scaled_left_right"]].min().min() >= 0), "Values below 0!"
    assert (submission[["scaled_angle", "scaled_depth", "scaled_left_right"]].max().max() <= 1), "Values above 1!"
    print(f"  ✓ submission_v3.csv: {submission.shape} — all values in [0, 1]")
    print(f"\n  Raw prediction ranges:")
    for target in TARGET_COLS:
        print(f"    {target:12s}: [{preds[target].min():.2f}, {preds[target].max():.2f}]")

    # ── Detailed metrics table ──
    print("\n\n  Detailed per-participant × per-target metrics:")
    print("  " + "-" * 66)
    print(f"  {'PID':>4s}  {'Target':>12s}  {'n_train':>7s}  {'n_feat':>6s}  {'CV RMSE':>10s}  {'Scaled MSE':>11s}")
    print("  " + "-" * 66)
    for _, row in metrics_df.iterrows():
        print(f"  {int(row['pid']):4d}  {row['target']:>12s}  {int(row['n_train']):7d}  "
              f"{int(row['n_features_selected']):6d}  {row['cv_rmse']:10.4f}  {row['scaled_mse']:11.6f}")
    print("  " + "-" * 66)

    elapsed = time.time() - t_start
    print(f"\n  Total runtime: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print("\n  Done! Upload submission_v3.csv to Kaggle.")


if __name__ == "__main__":
    main()
