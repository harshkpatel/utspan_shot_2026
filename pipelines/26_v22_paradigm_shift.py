#!/usr/bin/env python3
"""
26_v22_paradigm_shift.py — SPL × UTSPAN 2026 Data Challenge
=============================================================
v22: PARADIGM SHIFT PIPELINE

Adds 3 new feature extraction layers on top of v21's FDA spline features:
  Layer 1: MiniRocket convolutional features (10,000 → PCA → 100)
  Layer 2: DTW consistency features (per-PID template distances)
  Layer 3: Full-sequence temporal features (post-release reaction leak)

Runs 6 INCREMENTAL experiments:
  A: v21 FDA only (baseline)
  B: FDA + MiniRocket
  C: FDA + DTW
  D: FDA + MiniRocket + DTW
  E: FDA + MiniRocket + DTW + Temporal
  F: ALL features + XGBoost alternative

Goal: Break the 0.0080 sMSE barrier via paradigm-shifting features.

Best previous: v17_multiseed LB = 0.008039
Competition leader: Tavi3340 LB = 0.006619

Usage:
  cd pipelines/
  python3 26_v22_paradigm_shift.py
"""

import json as json_lib
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.decomposition import PCA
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

# Known rim center from v6
RIM_CENTER = np.array([5.25, -25.0, 10.0])

# Keypoints used for feature extraction
ESSENTIAL_PARTS = [
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_thumb", "left_pinky",
    "right_thumb", "right_pinky", "mid_hip", "neck", "nose",
]
KEYPOINT_COLS = [f"{p}_{a}" for p in ESSENTIAL_PARTS for a in ["x", "y", "z"]]

# MiniRocket keypoints: subset for the 3D panel (fewer = cleaner signal)
ROCKET_JOINTS = [
    "right_wrist", "right_elbow", "right_shoulder",
    "left_wrist", "left_shoulder",
    "right_hip", "left_hip", "mid_hip",
    "right_knee", "left_knee",
    "neck", "nose",
]
ROCKET_COLS = [f"{p}_{a}" for p in ROCKET_JOINTS for a in ["x", "y", "z"]]

# DTW joints for consistency scoring
DTW_JOINTS = ["right_wrist", "right_elbow", "right_shoulder", "right_knee"]

# FDA spline smoothing
SPLINE_SMOOTHING = 0.5

# CV config
N_SPLITS = 5
N_REPEATS = 10

# Output directory
SUB_DIR = os.path.join(os.path.dirname(__file__), "..", "submissions", "v22")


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
    """
    Build a 3D numpy array from time-series dict.
    Output shape: (n_samples, n_timesteps, n_channels)
    
    Pads/truncates all sequences to a common length.
    """
    if joint_cols is None:
        joint_cols = ROCKET_COLS
    
    # Find max length
    first_col = joint_cols[0]
    lengths = [len(ts_dict[first_col].iloc[i]) for i in range(n_samples)]
    max_len = max(lengths)
    
    n_channels = len(joint_cols)
    arr = np.zeros((n_samples, max_len, n_channels), dtype=np.float64)
    
    for i in range(n_samples):
        for j, col in enumerate(joint_cols):
            series = ts_dict[col].iloc[i]
            n = len(series)
            arr[i, :n, j] = np.nan_to_num(series, nan=0.0)
    
    return arr


# ════════════════════════════════════════════════════════════════════════════
#  3. RELEASE FRAME DETECTION (from v6/v21)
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
#  4. FDA SPLINE FEATURES (from v21)
# ════════════════════════════════════════════════════════════════════════════

def _fit_spline_and_derivatives(coords, t_release, window=15):
    """Fit a cubic smoothing spline; return (position, velocity, acceleration) at release."""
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

        pos = float(spline(t_eval))
        vel = float(spline.derivative(n=1)(t_eval))
        acc = float(spline.derivative(n=2)(t_eval))
        return pos, vel, acc
    except Exception:
        return np.nan, np.nan, np.nan


def compute_fda_features(ts_dict, n_samples):
    """
    v21 Shift 2: FDA Spline Features.
    Returns ~48 carefully curated features per shot.
    """
    feature_data = []
    spline_joints = ["right_wrist", "right_elbow", "right_shoulder"]
    axes = ["x", "y", "z"]

    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        row = {}

        # A: Spline-derived position, velocity, acceleration
        for joint in spline_joints:
            for ax in axes:
                col = f"{joint}_{ax}"
                coords = ts_dict[col].iloc[i]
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
        row["fda_wrist_speed"] = speed
        horiz_speed = np.sqrt(vx**2 + vz**2)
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
            cos_align = abs(np.dot(plane_normal, rim_vec)) / (
                np.linalg.norm(plane_normal) * np.linalg.norm(rim_vec))
            row["fda_shooting_plane_align"] = cos_align
        else:
            row["fda_shooting_plane_align"] = np.nan

        # F: Guide hand features
        lw = _get_3d(ts_dict, "left_wrist", i, rf)
        rw = wrist_pos
        row["fda_guide_hand_separation"] = np.linalg.norm(lw - rw)
        row["fda_guide_hand_lateral_offset"] = lw[2] - rw[2]
        row["fda_guide_hand_height_diff"] = lw[1] - rw[1]

        # G: Trunk lean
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

        # H: Release height
        row["fda_release_height"] = wrist_pos[1]
        row["fda_release_height_above_hip"] = wrist_pos[1] - mid_hip[1]

        feature_data.append(row)

    df = pd.DataFrame(feature_data)
    print(f"    FDA features: {df.shape[1]} features")
    return df


# ════════════════════════════════════════════════════════════════════════════
#  5. MODULE 1: MiniRocket CONVOLUTIONAL FEATURES
# ════════════════════════════════════════════════════════════════════════════

def compute_minirocket_features(arr_train, arr_test, n_components=100):
    """
    Extract MiniRocket convolutional features from raw 3D skeleton sequences.
    
    MiniRocket transforms each time-series into 9,996 features via deterministic
    convolutional kernels with PPV pooling. We then PCA down to n_components
    to avoid the curse of dimensionality on N=345.
    
    Args:
        arr_train: (n_train, T, C) 3D array
        arr_test:  (n_test, T, C) 3D array
        n_components: PCA output dimensionality
    
    Returns:
        X_train_rocket: (n_train, n_components) feature matrix
        X_test_rocket:  (n_test, n_components) feature matrix
        feat_names: list of feature names
    """
    from sktime.transformations.panel.rocket import MiniRocket
    
    n_train, T, C = arr_train.shape
    n_test = arr_test.shape[0]
    
    print(f"    MiniRocket input: train={arr_train.shape}, test={arr_test.shape}")
    
    # sktime expects (n_instances, n_channels, n_timepoints) for 3D input
    # or a panel DataFrame. We'll use the numpy3D format.
    X_train_3d = np.transpose(arr_train, (0, 2, 1))  # (N, C, T)
    X_test_3d = np.transpose(arr_test, (0, 2, 1))     # (N, C, T)
    
    rocket = MiniRocket(num_kernels=10000, random_state=SEED)
    rocket.fit(X_train_3d)
    
    X_train_raw = rocket.transform(X_train_3d)  # DataFrame
    X_test_raw = rocket.transform(X_test_3d)
    
    # Convert to numpy
    X_train_np = X_train_raw.values.astype(np.float64)
    X_test_np = X_test_raw.values.astype(np.float64)
    
    print(f"    MiniRocket raw features: {X_train_np.shape[1]}")
    
    # PCA to reduce dimensionality
    # StandardScale first for PCA
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_np)
    X_test_scaled = scaler.transform(X_test_np)
    
    # Replace NaN/inf from scaling
    X_train_scaled = np.nan_to_num(X_train_scaled, nan=0, posinf=0, neginf=0)
    X_test_scaled = np.nan_to_num(X_test_scaled, nan=0, posinf=0, neginf=0)
    
    n_comp = min(n_components, X_train_np.shape[1], n_train - 1)
    pca = PCA(n_components=n_comp, random_state=SEED)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    
    var_explained = pca.explained_variance_ratio_.sum()
    print(f"    MiniRocket PCA: {n_comp} components, {var_explained:.1%} variance explained")
    
    feat_names = [f"rocket_pc{j}" for j in range(n_comp)]
    return X_train_pca, X_test_pca, feat_names


# ════════════════════════════════════════════════════════════════════════════
#  6. MODULE 2: DTW CONSISTENCY FEATURES
# ════════════════════════════════════════════════════════════════════════════

def compute_dtw_features(ts_dict, n_samples, pids):
    """
    DTW Consistency Features: for each shot, compute its DTW distance
    to the PID's average trajectory template.
    
    Returns ~15 features per shot.
    """
    from dtaidistance import dtw
    
    feature_data = []
    
    # Pre-compute per-PID templates
    unique_pids = sorted(np.unique(pids))
    templates = {}  # {pid: {col: 1D_array}}
    
    for pid in unique_pids:
        pid_mask = pids == pid
        pid_indices = np.where(pid_mask)[0]
        templates[pid] = {}
        
        for joint in DTW_JOINTS:
            for ax in ["x", "y", "z"]:
                col = f"{joint}_{ax}"
                if col not in ts_dict:
                    continue
                # Average trajectory for this PID
                sequences = [ts_dict[col].iloc[idx] for idx in pid_indices]
                # Pad to common length
                max_len = max(len(s) for s in sequences)
                padded = np.zeros((len(sequences), max_len))
                for k, s in enumerate(sequences):
                    padded[k, :len(s)] = np.nan_to_num(s, nan=0.0)
                templates[pid][col] = np.mean(padded, axis=0)
    
    for i in range(n_samples):
        pid = pids[i]
        row = {}
        rf = _release_frame(ts_dict, i)
        
        # Per-joint DTW to PID template
        total_dtw = 0
        n_dtw = 0
        
        for joint in DTW_JOINTS:
            for ax in ["x", "y", "z"]:
                col = f"{joint}_{ax}"
                if col not in ts_dict or col not in templates[pid]:
                    continue
                
                shot_seq = np.nan_to_num(ts_dict[col].iloc[i], nan=0.0)
                template_seq = templates[pid][col]
                
                # Truncate both to common length
                min_len = min(len(shot_seq), len(template_seq))
                if min_len < 5:
                    continue
                
                s1 = shot_seq[:min_len].astype(np.double)
                s2 = template_seq[:min_len].astype(np.double)
                
                try:
                    d = dtw.distance_fast(s1, s2)
                except Exception:
                    try:
                        d = dtw.distance(s1, s2)
                    except Exception:
                        d = np.sqrt(np.sum((s1 - s2)**2))
                
                jname = joint.replace("right_", "r_").replace("left_", "l_")
                row[f"dtw_{jname}_{ax}"] = d
                total_dtw += d
                n_dtw += 1
        
        # Aggregate DTW
        row["dtw_total"] = total_dtw
        row["dtw_mean"] = total_dtw / max(n_dtw, 1)
        
        # Pre-release DTW (only up to release frame)
        for ax in ["x", "y", "z"]:
            col = f"right_wrist_{ax}"
            if col not in ts_dict or col not in templates[pid]:
                row[f"dtw_wrist_{ax}_prerelease"] = 0
                continue
            shot_seq = np.nan_to_num(ts_dict[col].iloc[i][:rf], nan=0.0).astype(np.double)
            template_seq = templates[pid][col][:rf].astype(np.double)
            if len(shot_seq) < 5 or len(template_seq) < 5:
                row[f"dtw_wrist_{ax}_prerelease"] = 0
                continue
            min_len = min(len(shot_seq), len(template_seq))
            try:
                d = dtw.distance_fast(shot_seq[:min_len], template_seq[:min_len])
            except Exception:
                d = np.sqrt(np.sum((shot_seq[:min_len] - template_seq[:min_len])**2))
            row[f"dtw_wrist_{ax}_prerelease"] = d
        
        feature_data.append(row)
    
    df = pd.DataFrame(feature_data).fillna(0)
    print(f"    DTW features: {df.shape[1]} features")
    return df


# ════════════════════════════════════════════════════════════════════════════
#  7. MODULE 3: FULL-SEQUENCE TEMPORAL FEATURES (POST-RELEASE LEAK)
# ════════════════════════════════════════════════════════════════════════════

def compute_temporal_features(ts_dict, n_samples):
    """
    Extract features from the FULL 240-frame sequence, including post-release
    frames that encode the shooter's unconscious reaction to their shot quality.
    
    The key insight: shooters "know" if a shot is off — their body language
    after release encodes this knowledge (hand drop speed, gooseneck hold,
    head tracking, weight shift).
    
    Returns ~25 features per shot.
    """
    feature_data = []
    
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        row = {}
        
        wy = ts_dict["right_wrist_y"].iloc[i]
        wx = ts_dict["right_wrist_x"].iloc[i]
        wz = ts_dict["right_wrist_z"].iloc[i]
        nf = len(wy)
        
        # ── A: Follow-through / Gooseneck Hold ──
        # Good shooters hold their wrist high after release ("gooseneck")
        # Bad shots cause the hand to drop immediately
        
        post_release = wy[rf:]
        if len(post_release) > 5:
            # How many frames does the wrist stay near its release height?
            release_height = wy[rf]
            threshold = release_height - 0.5  # within 0.5 feet
            hold_frames = 0
            for val in post_release:
                if np.isnan(val) or val < threshold:
                    break
                hold_frames += 1
            row["temporal_gooseneck_hold_frames"] = hold_frames
            row["temporal_gooseneck_hold_ratio"] = hold_frames / len(post_release)
            
            # Hand drop speed (how fast does the wrist descend after release)
            post_vy = np.gradient(np.nan_to_num(post_release, nan=post_release[0]))
            row["temporal_hand_drop_speed_mean"] = np.mean(post_vy[:20]) if len(post_vy) >= 20 else np.mean(post_vy)
            row["temporal_hand_drop_speed_min"] = np.min(post_vy[:30]) if len(post_vy) >= 30 else np.min(post_vy)
            
            # Wrist height at various post-release checkpoints
            for checkpoint in [10, 20, 40, 60]:
                if rf + checkpoint < nf:
                    row[f"temporal_wrist_y_at_{checkpoint}f"] = wy[rf + checkpoint]
                    row[f"temporal_wrist_y_drop_{checkpoint}f"] = release_height - wy[rf + checkpoint]
                else:
                    row[f"temporal_wrist_y_at_{checkpoint}f"] = np.nan
                    row[f"temporal_wrist_y_drop_{checkpoint}f"] = np.nan
        else:
            row["temporal_gooseneck_hold_frames"] = 0
            row["temporal_gooseneck_hold_ratio"] = 0
            row["temporal_hand_drop_speed_mean"] = 0
            row["temporal_hand_drop_speed_min"] = 0
            for checkpoint in [10, 20, 40, 60]:
                row[f"temporal_wrist_y_at_{checkpoint}f"] = np.nan
                row[f"temporal_wrist_y_drop_{checkpoint}f"] = np.nan
        
        # ── B: Head Tracking ──
        # Shooters track the ball with their head; lateral head movement
        # post-release may indicate a shot going left/right
        nose_x = ts_dict["nose_x"].iloc[i]
        nose_z = ts_dict["nose_z"].iloc[i]
        nose_y = ts_dict["nose_y"].iloc[i]
        
        if rf + 20 < nf:
            # Head lateral movement post-release
            row["temporal_head_lateral_shift"] = nose_z[rf + 20] - nose_z[rf]
            row["temporal_head_forward_shift"] = nose_x[rf + 20] - nose_x[rf]
            row["temporal_head_vertical_shift"] = nose_y[rf + 20] - nose_y[rf]
        else:
            row["temporal_head_lateral_shift"] = 0
            row["temporal_head_forward_shift"] = 0
            row["temporal_head_vertical_shift"] = 0
        
        # ── C: Shoulder Asymmetry ──
        # Post-release shoulder asymmetry can indicate compensatory movements
        rs_y = ts_dict["right_shoulder_y"].iloc[i]
        ls_y = ts_dict["left_shoulder_y"].iloc[i]
        
        asym_at_release = rs_y[rf] - ls_y[rf] if rf < len(rs_y) and rf < len(ls_y) else 0
        if rf + 20 < min(len(rs_y), len(ls_y)):
            asym_post = rs_y[rf + 20] - ls_y[rf + 20]
            row["temporal_shoulder_asym_change"] = asym_post - asym_at_release
        else:
            row["temporal_shoulder_asym_change"] = 0
        row["temporal_shoulder_asym_at_release"] = asym_at_release
        
        # ── D: Weight Shift (hip tracking post-release) ──
        hip_x = ts_dict["mid_hip_x"].iloc[i]
        hip_z = ts_dict["mid_hip_z"].iloc[i]
        
        if rf + 30 < min(len(hip_x), len(hip_z)):
            row["temporal_hip_fwd_shift"] = hip_x[rf + 30] - hip_x[rf]
            row["temporal_hip_lateral_shift"] = hip_z[rf + 30] - hip_z[rf]
        else:
            row["temporal_hip_fwd_shift"] = 0
            row["temporal_hip_lateral_shift"] = 0
        
        # ── E: Full-sequence statistics ──
        # Overall motion energy (entire sequence, not just pre-release)
        speed_full = np.sqrt(
            np.gradient(np.nan_to_num(wx, nan=0.0))**2 +
            np.gradient(np.nan_to_num(wy, nan=0.0))**2 +
            np.gradient(np.nan_to_num(wz, nan=0.0))**2
        )
        row["temporal_wrist_speed_total_mean"] = np.mean(speed_full)
        row["temporal_wrist_speed_total_std"] = np.std(speed_full)
        row["temporal_wrist_speed_post_release_mean"] = (
            np.mean(speed_full[rf:]) if rf < nf else 0
        )
        
        feature_data.append(row)
    
    df = pd.DataFrame(feature_data).fillna(0)
    print(f"    Temporal features: {df.shape[1]} features")
    return df


# ════════════════════════════════════════════════════════════════════════════
#  8. WITHIN-SUBJECT Z-TRANSFORM (from v21)
# ════════════════════════════════════════════════════════════════════════════

def z_transform_features(X, pids, fit_stats=None):
    """Within-Subject Z-Transform for features."""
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
    """Within-Subject Z-Transform for targets."""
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
    """Un-scale z-transformed predictions."""
    y_pred = np.zeros_like(z_pred)
    for pid in sorted(np.unique(pids)):
        mask = pids == pid
        mu, sigma = target_stats[pid]
        y_pred[mask] = z_pred[mask] * sigma + mu
    return y_pred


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
#  10. REPEATED STRATIFIED K-FOLD CV ENGINE
# ════════════════════════════════════════════════════════════════════════════

def repeated_kfold_cv(X, y, pids, model_factory, n_splits=N_SPLITS,
                      n_repeats=N_REPEATS, label="", use_z_transform=True):
    """Repeated Stratified K-Fold CV with optional Z-transform."""
    strat_labels = pids.astype(str)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                    random_state=SEED)

    oof_accum = np.zeros(len(y))
    oof_count = np.zeros(len(y))

    for fold_idx, (train_idx, val_idx) in enumerate(rskf.split(X, strat_labels)):
        X_tr_fold = X[train_idx]
        y_tr_fold = y[train_idx]
        X_val_fold = X[val_idx]
        y_val_fold = y[val_idx]
        pids_tr_fold = pids[train_idx]
        pids_val_fold = pids[val_idx]

        if use_z_transform:
            X_tr_z, feat_stats = z_transform_features(X_tr_fold, pids_tr_fold)
            X_val_z, _ = z_transform_features(X_val_fold, pids_val_fold, fit_stats=feat_stats)
            y_tr_z, target_stats = z_transform_targets(y_tr_fold, pids_tr_fold)

            X_tr_z = np.nan_to_num(X_tr_z, nan=0, posinf=0, neginf=0)
            X_val_z = np.nan_to_num(X_val_z, nan=0, posinf=0, neginf=0)

            model = model_factory()
            model.fit(X_tr_z, y_tr_z)

            z_pred = model.predict(X_val_z)
            y_pred = unscale_predictions(z_pred, pids_val_fold, target_stats)
        else:
            X_tr_clean = np.nan_to_num(X_tr_fold, nan=0, posinf=0, neginf=0)
            X_val_clean = np.nan_to_num(X_val_fold, nan=0, posinf=0, neginf=0)

            model = model_factory()
            model.fit(X_tr_clean, y_tr_fold)
            y_pred = model.predict(X_val_clean)

        oof_accum[val_idx] += y_pred
        oof_count[val_idx] += 1

    oof_preds = oof_accum / np.maximum(oof_count, 1)
    return oof_preds


# ════════════════════════════════════════════════════════════════════════════
#  11. TARGET CASCADING
# ════════════════════════════════════════════════════════════════════════════

def run_cascading_pipeline(X_raw, y_dict, pids, model_factory, label="",
                           use_z_transform=True):
    """Target Cascading: Angle → Depth → L/R with OOF predictions as features."""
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

        X_cascaded = np.column_stack([X_cascaded, oof_preds])

    avg_smse = np.mean([compute_lb_metric(y_dict[t], oof_dict[t], t) for t in TARGET_COLS])
    print(f"      {'AVERAGE':12s}: sMSE = {avg_smse:.6f}")
    return oof_dict, avg_smse


# ════════════════════════════════════════════════════════════════════════════
#  12. SUBMISSION GENERATION
# ════════════════════════════════════════════════════════════════════════════

def generate_submission(X_train, y_dict, pids_train, X_test, pids_test,
                        model_factory, template_ids, filename,
                        use_z_transform=True, use_cascading=True):
    """Train on full training set and generate test predictions."""
    test_preds = {}
    X_tr_current = X_train.copy()
    X_te_current = X_test.copy()

    for target in TARGET_COLS:
        if use_z_transform:
            X_tr_z, feat_stats = z_transform_features(X_tr_current, pids_train)
            X_te_z, _ = z_transform_features(X_te_current, pids_test, fit_stats=feat_stats)
            y_tr_z, target_stats = z_transform_targets(y_dict[target], pids_train)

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

        if use_cascading:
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

    for target in TARGET_COLS:
        lo, hi = SCALER_INFO[target]
        pred_std = np.std(test_preds[target])
        print(f"    {target} pred std: {pred_std:.4f} (range: [{lo}, {hi}])")

    return sub


# ════════════════════════════════════════════════════════════════════════════
#  13. MODEL FACTORIES
# ════════════════════════════════════════════════════════════════════════════

def make_bayesian_ridge():
    return BayesianRidge(max_iter=500, tol=1e-6, alpha_init=1.0, lambda_init=1.0)

def make_ridge():
    return Ridge(alpha=10.0)


# ════════════════════════════════════════════════════════════════════════════
#  14. MAIN: 6 INCREMENTAL EXPERIMENTS
# ════════════════════════════════════════════════════════════════════════════

def main():
    t_start = time.time()
    print("=" * 70)
    print("  v22: PARADIGM SHIFT PIPELINE")
    print("  MiniRocket + DTW + Temporal Leak")
    print("=" * 70)

    # ── Load data ──
    print("\n[1/6] Loading data...")
    train_df, ts_tr = load_and_parse("train.csv")
    test_df, ts_te = load_and_parse("test.csv")

    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}

    n_train = len(train_df)
    n_test = len(test_df)
    print(f"  Train: {n_train} shots, Test: {n_test} shots")
    print(f"  PIDs: {sorted(np.unique(pids_tr))}")

    # ── Extract ALL features ──
    print(f"\n[2/6] Feature Extraction (4 modules)...")

    # Module 0: FDA Spline Features (from v21)
    print("\n  ── Module 0: FDA Spline Features ──")
    t0 = time.time()
    fda_train_df = compute_fda_features(ts_tr, n_train)
    fda_test_df = compute_fda_features(ts_te, n_test)
    X_fda_train = fda_train_df.values.astype(np.float64)
    X_fda_test = fda_test_df.values.astype(np.float64)
    fda_names = list(fda_train_df.columns)
    print(f"  FDA done in {time.time()-t0:.1f}s")

    # Module 1: MiniRocket
    print("\n  ── Module 1: MiniRocket Convolutional Features ──")
    t0 = time.time()
    arr_train = build_3d_arrays(ts_tr, n_train, ROCKET_COLS)
    arr_test = build_3d_arrays(ts_te, n_test, ROCKET_COLS)
    X_rocket_train, X_rocket_test, rocket_names = compute_minirocket_features(
        arr_train, arr_test, n_components=100
    )
    print(f"  MiniRocket done in {time.time()-t0:.1f}s")

    # Module 2: DTW Consistency
    print("\n  ── Module 2: DTW Consistency Features ──")
    t0 = time.time()
    dtw_train_df = compute_dtw_features(ts_tr, n_train, pids_tr)
    dtw_test_df = compute_dtw_features(ts_te, n_test, pids_te)
    X_dtw_train = dtw_train_df.values.astype(np.float64)
    X_dtw_test = dtw_test_df.values.astype(np.float64)
    dtw_names = list(dtw_train_df.columns)
    print(f"  DTW done in {time.time()-t0:.1f}s")

    # Module 3: Temporal Features (Post-Release)
    print("\n  ── Module 3: Temporal Features (Post-Release Leak) ──")
    t0 = time.time()
    temporal_train_df = compute_temporal_features(ts_tr, n_train)
    temporal_test_df = compute_temporal_features(ts_te, n_test)
    X_temporal_train = temporal_train_df.values.astype(np.float64)
    X_temporal_test = temporal_test_df.values.astype(np.float64)
    temporal_names = list(temporal_train_df.columns)
    print(f"  Temporal done in {time.time()-t0:.1f}s")

    # ════════════════════════════════════════════════════════════════════════
    #  EXPERIMENTS
    # ════════════════════════════════════════════════════════════════════════
    print(f"\n[3/6] Running 6 Incremental Experiments")
    print(f"  CV: {N_SPLITS}-fold × {N_REPEATS} repeats, BayesianRidge, Z-Transform + Cascading")
    print("=" * 70)

    results = {}
    factory = make_bayesian_ridge

    # ── A: FDA only (baseline — replicates v21) ──
    print("\n  ═══ A: FDA ONLY (v21 baseline) ═══")
    X_a_tr = X_fda_train
    X_a_te = X_fda_test
    oof_a, smse_a = run_cascading_pipeline(
        X_a_tr, y_dict, pids_tr, factory,
        label="A_FDA", use_z_transform=True,
    )
    results["A: FDA only (v21 baseline)"] = smse_a

    # ── B: FDA + MiniRocket ──
    print("\n  ═══ B: FDA + MINIROCKET ═══")
    X_b_tr = np.hstack([X_fda_train, X_rocket_train])
    X_b_te = np.hstack([X_fda_test, X_rocket_test])
    print(f"  Feature count: {X_b_tr.shape[1]} ({len(fda_names)} FDA + {len(rocket_names)} Rocket)")
    oof_b, smse_b = run_cascading_pipeline(
        X_b_tr, y_dict, pids_tr, factory,
        label="B_FDA_Rocket", use_z_transform=True,
    )
    results["B: FDA + MiniRocket"] = smse_b

    # ── C: FDA + DTW ──
    print("\n  ═══ C: FDA + DTW ═══")
    X_c_tr = np.hstack([X_fda_train, X_dtw_train])
    X_c_te = np.hstack([X_fda_test, X_dtw_test])
    print(f"  Feature count: {X_c_tr.shape[1]} ({len(fda_names)} FDA + {len(dtw_names)} DTW)")
    oof_c, smse_c = run_cascading_pipeline(
        X_c_tr, y_dict, pids_tr, factory,
        label="C_FDA_DTW", use_z_transform=True,
    )
    results["C: FDA + DTW"] = smse_c

    # ── D: FDA + MiniRocket + DTW ──
    print("\n  ═══ D: FDA + MINIROCKET + DTW ═══")
    X_d_tr = np.hstack([X_fda_train, X_rocket_train, X_dtw_train])
    X_d_te = np.hstack([X_fda_test, X_rocket_test, X_dtw_test])
    print(f"  Feature count: {X_d_tr.shape[1]}")
    oof_d, smse_d = run_cascading_pipeline(
        X_d_tr, y_dict, pids_tr, factory,
        label="D_FDA_Rocket_DTW", use_z_transform=True,
    )
    results["D: FDA + MiniRocket + DTW"] = smse_d

    # ── E: FDA + MiniRocket + DTW + Temporal ──
    print("\n  ═══ E: FDA + MINIROCKET + DTW + TEMPORAL ═══")
    X_e_tr = np.hstack([X_fda_train, X_rocket_train, X_dtw_train, X_temporal_train])
    X_e_te = np.hstack([X_fda_test, X_rocket_test, X_dtw_test, X_temporal_test])
    print(f"  Feature count: {X_e_tr.shape[1]}")
    oof_e, smse_e = run_cascading_pipeline(
        X_e_tr, y_dict, pids_tr, factory,
        label="E_FDA_Rocket_DTW_Temporal", use_z_transform=True,
    )
    results["E: FDA + Rocket + DTW + Temporal"] = smse_e

    # ── F: ALL features, BayesianRidge no cascading (ablation) ──
    print("\n  ═══ F: ALL FEATURES (No Cascading, Ablation) ═══")
    X_f_tr = np.hstack([X_fda_train, X_rocket_train, X_dtw_train, X_temporal_train])
    X_f_te = np.hstack([X_fda_test, X_rocket_test, X_dtw_test, X_temporal_test])
    oof_f = {}
    smses_f = {}
    for target in TARGET_COLS:
        oof = repeated_kfold_cv(
            X_f_tr, y_dict[target], pids_tr, factory,
            label=f"F_all_{target}", use_z_transform=True,
        )
        oof_f[target] = oof
        smses_f[target] = compute_lb_metric(y_dict[target], oof, target)
        print(f"    {target:12s}: sMSE = {smses_f[target]:.6f}")
    avg_f = np.mean(list(smses_f.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_f:.6f}")
    results["F: ALL (no cascade)"] = avg_f

    # ════════════════════════════════════════════════════════════════════════
    #  RESULTS TABLE
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [4/6] RESULTS SUMMARY")
    print("=" * 70)

    ref_v17 = 0.008039
    ref_leader = 0.006619

    print(f"\n  {'Experiment':<40s}  {'sMSE':>10s}  {'vs v17':>10s}  {'vs Leader':>10s}")
    print(f"  {'-'*40}  {'-'*10}  {'-'*10}  {'-'*10}")
    print(f"  {'v17 LB (best, ref)':<40s}  {ref_v17:10.6f}  {0:+9.2f}%  {(ref_v17/ref_leader-1)*100:+9.2f}%")
    print(f"  {'Competition leader':<40s}  {ref_leader:10.6f}  {(ref_leader/ref_v17-1)*100:+9.2f}%  {0:+9.2f}%")
    print()

    for name, avg in sorted(results.items(), key=lambda x: x[1]):
        delta_v17 = (avg / ref_v17 - 1) * 100
        delta_leader = (avg / ref_leader - 1) * 100
        marker = "  ★" if avg < ref_v17 else "   "
        print(f"{marker} {name:<40s}  {avg:10.6f}  {delta_v17:+9.2f}%  {delta_leader:+9.2f}%")

    # ════════════════════════════════════════════════════════════════════════
    #  GENERATE SUBMISSIONS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [5/6] GENERATING SUBMISSIONS")
    print("=" * 70)

    template = pd.read_csv("submission.csv") if os.path.exists("submission.csv") else None
    template_ids = template["id"].values if template is not None else test_df["id"].values

    # Generate submissions for ALL experiment configs
    configs = [
        ("A_fda_baseline", X_a_tr, X_a_te, True),
        ("B_fda_rocket", X_b_tr, X_b_te, True),
        ("C_fda_dtw", X_c_tr, X_c_te, True),
        ("D_fda_rocket_dtw", X_d_tr, X_d_te, True),
        ("E_all_cascade", X_e_tr, X_e_te, True),
        ("F_all_nocascade", X_f_tr, X_f_te, False),
    ]

    for sub_label, X_tr, X_te, use_cascade in configs:
        sub_path = os.path.join(SUB_DIR, f"submission_v22_{sub_label}.csv")
        print(f"\n  Generating: {sub_path}")
        generate_submission(
            X_tr, y_dict, pids_tr, X_te, pids_te,
            factory, template_ids, sub_path,
            use_z_transform=True, use_cascading=use_cascade,
        )

    # ════════════════════════════════════════════════════════════════════════
    #  FEATURE IMPORTANCE (BEST CONFIG)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [6/6] FEATURE IMPORTANCE (Best Config)")
    print("=" * 70)

    # Determine best experiment
    best_key = min(results, key=results.get)
    best_smse = results[best_key]
    print(f"\n  Best approach: {best_key} (CV sMSE = {best_smse:.6f})")

    # Use experiment E features for importance (fullest set with cascade)
    all_feat_names = fda_names + rocket_names + dtw_names + temporal_names
    X_full_train = X_e_tr

    X_z, _ = z_transform_features(X_full_train, pids_tr)
    X_z = np.nan_to_num(X_z, nan=0, posinf=0, neginf=0)

    for target in TARGET_COLS:
        y_z, _ = z_transform_targets(y_dict[target], pids_tr)
        model = make_bayesian_ridge()
        model.fit(X_z, y_z)

        coef_importance = np.abs(model.coef_)
        if len(all_feat_names) == len(coef_importance):
            ranked = sorted(zip(all_feat_names, coef_importance), key=lambda x: -x[1])
        else:
            ranked = sorted(
                zip([f"feat_{j}" for j in range(len(coef_importance))], coef_importance),
                key=lambda x: -x[1]
            )

        print(f"\n  Top 15 features for {target}:")
        for j, (fname, imp) in enumerate(ranked[:15]):
            # Tag the feature module
            if fname.startswith("fda_"):
                tag = "[FDA]"
            elif fname.startswith("rocket_"):
                tag = "[ROCKET]"
            elif fname.startswith("dtw_"):
                tag = "[DTW]"
            elif fname.startswith("temporal_"):
                tag = "[TEMPORAL]"
            else:
                tag = ""
            print(f"    {j+1:3d}. {tag:10s} {fname:>40s}: {imp:.4f}")

    # ── Done ──
    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  v22 COMPLETED in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
