#!/usr/bin/env python3
"""
06_v4_pipeline.py — SPL × UTSPAN 2026 Data Challenge
======================================================
v4: Per-Participant XGBoost with Revolutionary Biomechanics Features

Adds 5 new feature families discovered from biomechanics research
and PID-5 correlation analysis:

  1. Release Window Mechanics  (velocity, curvature, jerk at release)
  2. Follow-Through Quality    (hang time, speed decay, path straightness)
  3. Bilateral Symmetry        (guide hand, shoulder asymmetry trends)
  4. Lower Body Dynamics       (CoM velocity, knee extension, forward lean)
  5. Shooting Arm Alignment    (forearm-rim alignment, lateral aim)

These features had r = 0.35–0.65 with PID 5 targets but were MISSING
from v3's feature set.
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

TARGET_COLS = ["angle", "depth", "left_right"]
META_COLS = ["id", "shot_id", "participant_id"]
TOP_K_FEATURES = 35  # slightly more features since we have richer set

ESSENTIAL_PARTS = [
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_thumb", "left_pinky",
    "right_thumb", "right_pinky", "mid_hip", "neck",
]

KEYPOINT_COLS = [f"{p}_{a}" for p in ESSENTIAL_PARTS for a in ["x", "y", "z"]]

RIM_CENTER = np.array([5.25, -25.0, 10.0])


# ════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ════════════════════════════════════════════════════════════════════════════

def parse_ts(val):
    return np.array(json_lib.loads(val.replace("nan", "null")), dtype=float)


def load_and_parse(path):
    print(f"  Loading {path}...")
    df = pd.read_csv(path)
    ts = {}
    for col in KEYPOINT_COLS:
        if col in df.columns:
            ts[col] = df[col].apply(parse_ts)
    # Also parse nose for head stability
    for axis in ["x", "y", "z"]:
        col = f"nose_{axis}"
        if col in df.columns:
            ts[col] = df[col].apply(parse_ts)
    return df, ts


# ════════════════════════════════════════════════════════════════════════════
#  RELEASE FRAME DETECTION (ported from v3 — fixes ~34% of shots)
# ════════════════════════════════════════════════════════════════════════════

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

    # Wrist speed (smoothed)
    vx = np.gradient(wx)
    vy = np.gradient(wy)
    vz = np.gradient(wz)
    speed = np.sqrt(vx**2 + vy**2 + vz**2)
    kernel = np.ones(5) / 5
    speed_smooth = np.convolve(speed, kernel, mode='same')

    # Search in the middle portion to avoid edge artefacts
    search_start = int(nf * 0.15)
    search_end = int(nf * 0.95)

    rf_speed = search_start + int(np.nanargmax(speed_smooth[search_start:search_end]))
    rf_y = search_start + int(np.nanargmax(wy[search_start:search_end]))

    # Blend based on how reliable the y-peak is
    y_range = np.nanmax(wy) - np.nanmin(wy)
    if y_range > 2.0:
        rf = int(0.4 * rf_speed + 0.6 * rf_y)
    elif y_range > 1.0:
        rf = int(0.5 * rf_speed + 0.5 * rf_y)
    else:
        rf = rf_speed

    return max(5, min(rf, nf - 6))


def _last_valid_frame(ts_dict, i):
    """Find the last non-NaN frame for this shot (handles trailing NaN)."""
    wy = ts_dict["right_wrist_y"].iloc[i]
    nan_mask = np.isnan(wy)
    if not nan_mask.any():
        return len(wy) - 1
    return int(np.argmax(nan_mask)) - 1


# ════════════════════════════════════════════════════════════════════════════
#  FEATURE ENGINEERING — V3 FEATURES (reuse)
# ════════════════════════════════════════════════════════════════════════════

def compute_stat_features(ts_dict, n):
    """12 statistical aggregations per keypoint column."""
    features = {}
    for col, series in ts_dict.items():
        if col.startswith("nose"):
            continue  # handled separately
        vals = []
        for i in range(n):
            arr = series.iloc[i]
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
    ba = a - b; bc = c - b
    n1 = np.linalg.norm(ba); n2 = np.linalg.norm(bc)
    if n1 == 0 or n2 == 0:
        return np.nan
    cos_a = np.clip(np.dot(ba, bc) / (n1 * n2), -1, 1)
    return np.degrees(np.arccos(cos_a))


def compute_joint_angle_features(ts_dict, n):
    angle_defs = {
        "r_elbow_angle": ("right_shoulder", "right_elbow", "right_wrist"),
        "l_elbow_angle": ("left_shoulder", "left_elbow", "left_wrist"),
        "r_shoulder_angle": ("neck", "right_shoulder", "right_elbow"),
        "l_shoulder_angle": ("neck", "left_shoulder", "left_elbow"),  
        "r_knee_angle": ("right_hip", "right_knee", "right_ankle"),
        "l_knee_angle": ("left_hip", "left_knee", "left_ankle"),
        "r_hip_angle": ("right_shoulder", "right_hip", "right_knee"),
        "l_hip_angle": ("left_shoulder", "left_hip", "left_knee"),
        "trunk_angle": ("neck", "mid_hip", "right_hip"),
    }
    features = {}
    for name, (p1, p2, p3) in angle_defs.items():
        for stat_name in ["mean", "min", "max"]:
            features[f"{name}_{stat_name}"] = []
    
    for i in range(n):
        n_frames = len(ts_dict[f"{ESSENTIAL_PARTS[0]}_x"].iloc[i])
        for name, (p1, p2, p3) in angle_defs.items():
            angles = []
            for t in range(0, n_frames, max(1, n_frames // 20)):
                a = np.array([ts_dict[f"{p1}_{ax}"].iloc[i][t] for ax in "xyz"])
                b = np.array([ts_dict[f"{p2}_{ax}"].iloc[i][t] for ax in "xyz"])
                c = np.array([ts_dict[f"{p3}_{ax}"].iloc[i][t] for ax in "xyz"])
                ang = joint_angle_3d(a, b, c)
                if not np.isnan(ang):
                    angles.append(ang)
            if angles:
                features[f"{name}_mean"].append(np.mean(angles))
                features[f"{name}_min"].append(np.min(angles))
                features[f"{name}_max"].append(np.max(angles))
            else:
                for s in ["mean", "min", "max"]:
                    features[f"{name}_{s}"].append(np.nan)
    return pd.DataFrame(features)


def compute_kinematic_features(ts_dict, n):
    features = {}
    for joint in ESSENTIAL_PARTS:
        for feat in ["speed_mean", "speed_max", "speed_std", "speed_at_release",
                      "accel_max", "jerk_max", "vy_at_release"]:
            features[f"{joint}_{feat}"] = []
    
    for i in range(n):
        wrist_y = ts_dict["right_wrist_y"].iloc[i]
        rf = _release_frame(ts_dict, i)
        n_frames = len(wrist_y)
        
        for joint in ESSENTIAL_PARTS:
            x = ts_dict[f"{joint}_x"].iloc[i]
            y = ts_dict[f"{joint}_y"].iloc[i]
            z = ts_dict[f"{joint}_z"].iloc[i]
            vx, vy, vz = np.gradient(x), np.gradient(y), np.gradient(z)
            speed = np.sqrt(vx**2 + vy**2 + vz**2)
            ax, ay, az = np.gradient(vx), np.gradient(vy), np.gradient(vz)
            jx = np.gradient(ax)
            
            v_speed = speed[~np.isnan(speed)]
            features[f"{joint}_speed_mean"].append(np.nanmean(speed))
            features[f"{joint}_speed_max"].append(np.nanmax(v_speed) if len(v_speed) else np.nan)
            features[f"{joint}_speed_std"].append(np.nanstd(speed))
            features[f"{joint}_speed_at_release"].append(speed[min(rf, n_frames-1)])
            features[f"{joint}_accel_max"].append(np.nanmax(np.abs(ax[~np.isnan(ax)])) if np.any(~np.isnan(ax)) else np.nan)
            features[f"{joint}_jerk_max"].append(np.nanmax(np.abs(jx[~np.isnan(jx)])) if np.any(~np.isnan(jx)) else np.nan)
            features[f"{joint}_vy_at_release"].append(vy[min(rf, n_frames-1)])
    return pd.DataFrame(features)


def compute_spatial_phase_features(ts_dict, n):
    cols = ["release_height", "release_frame", "release_frame_pct",
            "upper_arm_len", "forearm_len", "arm_ratio", "torso_len",
            "shoulder_width", "hand_span",
            "shoulder_y_diff_at_release",
            "setup_duration", "cocking_duration", "release_duration", "followthrough_duration",
            "wrist_neck_x_release", "wrist_neck_y_release", "wrist_neck_z_release",
            "setup_knee_angle"]
    features = {c: [] for c in cols}
    
    for i in range(n):
        wy = ts_dict["right_wrist_y"].iloc[i]
        rf = _release_frame(ts_dict, i)
        nf = len(wy)
        
        features["release_height"].append(np.nanmax(wy))
        features["release_frame"].append(rf)
        features["release_frame_pct"].append(rf / nf)
        
        def avg_dist(p1, p2, frames=range(30)):
            dists = []
            for t in frames:
                if t >= nf: break
                a = np.array([ts_dict[f"{p1}_{ax}"].iloc[i][t] for ax in "xyz"])
                b = np.array([ts_dict[f"{p2}_{ax}"].iloc[i][t] for ax in "xyz"])
                d = np.linalg.norm(a - b)
                if not np.isnan(d): dists.append(d)
            return np.mean(dists) if dists else np.nan
        
        features["upper_arm_len"].append(avg_dist("right_shoulder", "right_elbow"))
        features["forearm_len"].append(avg_dist("right_elbow", "right_wrist"))
        ul = features["upper_arm_len"][-1]
        fl = features["forearm_len"][-1]
        features["arm_ratio"].append(fl / ul if ul > 0 else np.nan)
        features["torso_len"].append(avg_dist("neck", "mid_hip"))
        features["shoulder_width"].append(avg_dist("left_shoulder", "right_shoulder"))
        features["hand_span"].append(avg_dist("right_thumb", "right_pinky"))
        
        ls_y = ts_dict["left_shoulder_y"].iloc[i][min(rf, nf-1)]
        rs_y = ts_dict["right_shoulder_y"].iloc[i][min(rf, nf-1)]
        features["shoulder_y_diff_at_release"].append(ls_y - rs_y)
        
        # Phases
        knee_y = ts_dict["right_knee_y"].iloc[i]
        knee_min_f = int(np.nanargmin(knee_y[:max(1, rf)]))
        features["setup_duration"].append(knee_min_f)
        features["cocking_duration"].append(rf - knee_min_f)
        features["release_duration"].append(min(10, nf - rf))
        features["followthrough_duration"].append(nf - rf)
        
        neck_pos = np.array([ts_dict[f"neck_{ax}"].iloc[i][min(rf, nf-1)] for ax in "xyz"])
        wrist_pos = np.array([ts_dict[f"right_wrist_{ax}"].iloc[i][min(rf, nf-1)] for ax in "xyz"])
        offset = wrist_pos - neck_pos
        features["wrist_neck_x_release"].append(offset[0])
        features["wrist_neck_y_release"].append(offset[1])
        features["wrist_neck_z_release"].append(offset[2])
        
        # Setup knee angle
        setup_frames = range(min(10, nf))
        angles = []
        for t in setup_frames:
            hip = np.array([ts_dict[f"right_hip_{ax}"].iloc[i][t] for ax in "xyz"])
            knee = np.array([ts_dict[f"right_knee_{ax}"].iloc[i][t] for ax in "xyz"])
            ankle = np.array([ts_dict[f"right_ankle_{ax}"].iloc[i][t] for ax in "xyz"])
            a = joint_angle_3d(hip, knee, ankle)
            if not np.isnan(a): angles.append(a)
        features["setup_knee_angle"].append(np.mean(angles) if angles else np.nan)
    
    return pd.DataFrame(features)


def compute_rim_geometry_features(ts_dict, n):
    feats = {k: [] for k in ["rim_dist_at_release", "rim_angle_at_release",
             "rim_lateral_offset", "rim_height_deficit", "rim_dist_min",
             "setup_dist_to_rim", "aim_angle_horizontal", "aim_angle_vertical"]}
    
    for i in range(n):
        wy = ts_dict["right_wrist_y"].iloc[i]
        rf = _release_frame(ts_dict, i)
        nf = len(wy)
        
        def get3d(joint, t):
            t = min(t, nf-1)
            return np.array([ts_dict[f"{joint}_{ax}"].iloc[i][t] for ax in "xyz"])
        
        wrist = get3d("right_wrist", rf)
        to_rim = RIM_CENTER - wrist
        feats["rim_dist_at_release"].append(np.linalg.norm(to_rim))
        feats["rim_angle_at_release"].append(np.degrees(np.arctan2(to_rim[1], to_rim[0])))
        feats["rim_lateral_offset"].append(abs(wrist[2] - RIM_CENTER[2]))
        feats["rim_height_deficit"].append(RIM_CENTER[1] - wrist[1])
        
        dists = []
        for t in range(nf):
            w = get3d("right_wrist", t)
            dists.append(np.linalg.norm(RIM_CENTER - w))
        feats["rim_dist_min"].append(np.min(dists))
        
        setup_wrist = get3d("right_wrist", 0)
        feats["setup_dist_to_rim"].append(np.linalg.norm(RIM_CENTER - setup_wrist))
        
        feats["aim_angle_horizontal"].append(np.degrees(np.arctan2(to_rim[2], to_rim[0])))
        feats["aim_angle_vertical"].append(np.degrees(np.arctan2(to_rim[1], np.sqrt(to_rim[0]**2 + to_rim[2]**2))))
    
    return pd.DataFrame(feats)


# ════════════════════════════════════════════════════════════════════════════
#  NEW V4 FEATURE FAMILIES
# ════════════════════════════════════════════════════════════════════════════

def compute_release_window_features(ts_dict, n):
    """
    Feature Family 1: Release Window Mechanics
    Detailed kinematics in the ±5 frame window around ball release.
    Key research finding: wrist trajectory curvature and release velocity
    direction are strong predictors of shot accuracy.
    """
    cols = [
        "wrist_curvature_at_release", "release_velocity_elevation",
        "release_velocity_azimuth", "release_speed",
        "wrist_jerk_at_release", "wrist_accel_magnitude_at_release",
        "release_speed_ratio_to_max",
        # Elbow angular velocity at release
        "elbow_angular_velocity_at_release",
        # Wrist vertical/horizontal speed decomposition
        "wrist_vy_at_release_v4", "wrist_vx_at_release_v4", "wrist_vz_at_release_v4",
        # Pre-release acceleration buildup
        "pre_release_accel_buildup",
    ]
    feats = {c: [] for c in cols}
    
    for i in range(n):
        wy = ts_dict["right_wrist_y"].iloc[i]
        wx = ts_dict["right_wrist_x"].iloc[i]
        wz = ts_dict["right_wrist_z"].iloc[i]
        rf = _release_frame(ts_dict, i)
        nf = len(wy)
        last_valid = _last_valid_frame(ts_dict, i)
        rf_safe = min(rf, last_valid, nf - 2)
        
        vx, vy, vz = np.gradient(wx), np.gradient(wy), np.gradient(wz)
        speed = np.sqrt(vx**2 + vy**2 + vz**2)
        ax, ay, az = np.gradient(vx), np.gradient(vy), np.gradient(vz)
        jx, jy, jz = np.gradient(ax), np.gradient(ay), np.gradient(az)
        
        # Curvature = |v × a| / |v|³
        v_vec = np.array([vx[rf_safe], vy[rf_safe], vz[rf_safe]])
        a_vec = np.array([ax[rf_safe], ay[rf_safe], az[rf_safe]])
        cross = np.cross(v_vec, a_vec)
        sp = np.linalg.norm(v_vec)
        feats["wrist_curvature_at_release"].append(np.linalg.norm(cross) / (sp**3 + 1e-10))
        
        feats["release_velocity_elevation"].append(
            np.degrees(np.arctan2(vy[rf_safe], np.sqrt(vx[rf_safe]**2 + vz[rf_safe]**2))))
        feats["release_velocity_azimuth"].append(np.degrees(np.arctan2(vz[rf_safe], vx[rf_safe])))
        feats["release_speed"].append(sp)
        
        feats["wrist_jerk_at_release"].append(
            np.sqrt(jx[rf_safe]**2 + jy[rf_safe]**2 + jz[rf_safe]**2))
        feats["wrist_accel_magnitude_at_release"].append(np.linalg.norm(a_vec))
        
        max_speed = np.nanmax(speed)
        feats["release_speed_ratio_to_max"].append(sp / (max_speed + 1e-10))
        
        # Elbow angular velocity around release
        def get3d(joint, t):
            t = min(max(t, 0), nf-1)
            return np.array([ts_dict[f"{joint}_{ax}"].iloc[i][t] for ax in "xyz"])
        
        elbow_angles = []
        for t in range(max(0, rf-3), min(rf+3, nf)):
            a = joint_angle_3d(get3d("right_shoulder", t), get3d("right_elbow", t), get3d("right_wrist", t))
            if not np.isnan(a):
                elbow_angles.append(a)
        feats["elbow_angular_velocity_at_release"].append(
            np.mean(np.diff(elbow_angles)) if len(elbow_angles) > 1 else 0)
        
        feats["wrist_vy_at_release_v4"].append(vy[rf_safe])
        feats["wrist_vx_at_release_v4"].append(vx[rf_safe])
        feats["wrist_vz_at_release_v4"].append(vz[rf_safe])
        
        # Pre-release acceleration buildup (mean accel in 10 frames before release)
        pre_start = max(0, rf - 10)
        accel_mag = np.sqrt(ax**2 + ay**2 + az**2)
        feats["pre_release_accel_buildup"].append(np.mean(accel_mag[pre_start:rf]) if rf > 0 else 0)
    
    return pd.DataFrame(feats)


def compute_followthrough_features(ts_dict, n):
    """
    Feature Family 2: Follow-Through Quality
    Research shows follow-through consistency strongly predicts shot accuracy.
    - Hang time: how long wrist stays near peak
    - Speed decay: smooth deceleration = accurate shot
    - Path straightness: deviation from straight line during release
    """
    cols = [
        "wrist_hang_time", "followthrough_speed_std", "followthrough_speed_decay",
        "followthrough_speed_initial", "followthrough_max_decel",
        "release_path_straightness", "release_path_curvature_integral",
        "followthrough_wrist_vertical_drop",
        "followthrough_lateral_drift",
    ]
    feats = {c: [] for c in cols}
    
    for i in range(n):
        wy = ts_dict["right_wrist_y"].iloc[i]
        wx = ts_dict["right_wrist_x"].iloc[i]
        wz = ts_dict["right_wrist_z"].iloc[i]
        rf = _release_frame(ts_dict, i)
        nf = len(wy)
        last_valid = _last_valid_frame(ts_dict, i)
        
        vx, vy, vz = np.gradient(wx), np.gradient(wy), np.gradient(wz)
        speed = np.sqrt(vx**2 + vy**2 + vz**2)
        
        # Hang time — clamp to last valid frame
        peak = wy[rf]
        threshold = peak * 0.95
        hang = 0
        for t in range(rf, min(rf + 30, last_valid + 1)):
            if np.isnan(wy[t]):
                break
            if wy[t] >= threshold: hang += 1
            else: break
        feats["wrist_hang_time"].append(hang)
        
        # Follow-through speed analysis — clamp to last_valid
        ft_end_speed = min(rf + 20, last_valid + 1)
        ft = speed[rf:ft_end_speed]
        # Remove any NaN from gradient contamination
        ft = ft[~np.isnan(ft)]
        feats["followthrough_speed_std"].append(np.std(ft) if len(ft) > 1 else np.nan)
        feats["followthrough_speed_decay"].append((ft[-1] - ft[0]) if len(ft) > 1 else np.nan)
        feats["followthrough_speed_initial"].append(ft[0] if len(ft) > 0 else np.nan)
        
        accel_ft = np.diff(ft) if len(ft) > 1 else [0]
        feats["followthrough_max_decel"].append(np.min(accel_ft) if len(accel_ft) > 0 else 0)
        
        # Release path straightness (last 10 frames before release)
        start = max(0, rf - 10)
        path = np.array([[wx[t], wy[t], wz[t]] for t in range(start, rf + 1) if not np.isnan(wx[t])])
        if len(path) > 2:
            chord = path[-1] - path[0]
            chord_len = np.linalg.norm(chord)
            segments = np.linalg.norm(np.diff(path, axis=0), axis=1)
            path_len = np.sum(segments)
            feats["release_path_straightness"].append(chord_len / (path_len + 1e-10))
            
            # Curvature integral
            curvatures = []
            for t in range(1, len(path) - 1):
                v = path[t + 1] - path[t]
                v_prev = path[t] - path[t - 1]
                angle = np.arccos(np.clip(
                    np.dot(v, v_prev) / (np.linalg.norm(v) * np.linalg.norm(v_prev) + 1e-10), -1, 1))
                curvatures.append(angle)
            feats["release_path_curvature_integral"].append(np.sum(curvatures))
        else:
            feats["release_path_straightness"].append(np.nan)
            feats["release_path_curvature_integral"].append(np.nan)
        
        # Vertical drop and lateral drift after release — clamp to last_valid
        ft_end = min(rf + 15, last_valid)
        feats["followthrough_wrist_vertical_drop"].append(wy[ft_end] - wy[rf])
        feats["followthrough_lateral_drift"].append(abs(wz[ft_end] - wz[rf]))
    
    return pd.DataFrame(feats)


def compute_bilateral_symmetry_features(ts_dict, n):
    """
    Feature Family 3: Bilateral Symmetry
    Research finding: shoulder asymmetry at release correlates r=-0.41 with PID5 depth.
    Guide hand position correlates r=-0.43 with PID5 left/right.
    """
    cols = [
        "shoulder_asymmetry_at_release", "shoulder_asymmetry_max",
        "shoulder_asymmetry_trend", "shoulder_asymmetry_std",
        "guide_hand_separation", "guide_hand_z_offset", "guide_hand_y_offset",
        "guide_hand_x_offset",
        "guide_hand_release_speed",
        "hip_symmetry_at_release",
        "ankle_symmetry_at_release",
        "shoulder_symmetry_mean_v4",
    ]
    feats = {c: [] for c in cols}
    
    for i in range(n):
        wy = ts_dict["right_wrist_y"].iloc[i]
        rf = _release_frame(ts_dict, i)
        nf = len(wy)
        last_valid = _last_valid_frame(ts_dict, i)
        rf_safe = min(rf, last_valid, nf - 1)
        
        def get3d(joint, t):
            t = min(max(t, 0), nf - 1)
            return np.array([ts_dict[f"{joint}_{ax}"].iloc[i][t] for ax in "xyz"])
        
        # Shoulder asymmetry
        ls_y = ts_dict["left_shoulder_y"].iloc[i]
        rs_y = ts_dict["right_shoulder_y"].iloc[i]
        diff = ls_y - rs_y
        
        feats["shoulder_asymmetry_at_release"].append(diff[rf_safe])
        feats["shoulder_asymmetry_max"].append(np.max(np.abs(diff)))
        feats["shoulder_asymmetry_std"].append(np.std(diff))
        feats["shoulder_asymmetry_trend"].append(
            np.polyfit(np.arange(rf + 1), diff[:rf + 1], 1)[0] if rf > 2 else 0)
        
        # Guide hand (left wrist) position relative to shooting hand
        lw = get3d("left_wrist", rf)
        rw = get3d("right_wrist", rf)
        feats["guide_hand_separation"].append(np.linalg.norm(lw - rw))
        feats["guide_hand_z_offset"].append(lw[2] - rw[2])
        feats["guide_hand_y_offset"].append(lw[1] - rw[1])
        feats["guide_hand_x_offset"].append(lw[0] - rw[0])
        
        # Guide hand speed at release
        lw_x = ts_dict["left_wrist_x"].iloc[i]
        lw_y = ts_dict["left_wrist_y"].iloc[i]
        lw_z = ts_dict["left_wrist_z"].iloc[i]
        lvx, lvy, lvz = np.gradient(lw_x), np.gradient(lw_y), np.gradient(lw_z)
        feats["guide_hand_release_speed"].append(
            np.sqrt(lvx[rf_safe]**2 + lvy[rf_safe]**2 + lvz[rf_safe]**2))
        
        # Hip symmetry
        lh_y = ts_dict["left_hip_y"].iloc[i][rf_safe]
        rh_y = ts_dict["right_hip_y"].iloc[i][rf_safe]
        feats["hip_symmetry_at_release"].append(lh_y - rh_y)
        
        # Ankle symmetry
        la_y = ts_dict["left_ankle_y"].iloc[i][rf_safe]
        ra_y = ts_dict["right_ankle_y"].iloc[i][rf_safe]
        feats["ankle_symmetry_at_release"].append(la_y - ra_y)
        
        # Shoulder Y symmetry across all frames (mean of abs diff)
        feats["shoulder_symmetry_mean_v4"].append(np.mean(np.abs(diff)))
    
    return pd.DataFrame(feats)


def compute_lower_body_dynamics(ts_dict, n):
    """
    Feature Family 4: Lower Body & Center of Mass
    Research: center of mass velocity at release strongly affects shot distance.
    Knee extension timing affects energy transfer.
    """
    cols = [
        "com_vy_at_release", "com_vx_at_release", "com_vz_at_release",
        "com_speed_at_release",
        "knee_extension_at_release", "knee_extension_velocity",
        "forward_lean_at_release",
        "hip_rise_during_shot",
        "ankle_plantar_flexion",
        "foot_stance_width_at_setup",
        "com_vertical_displacement",
    ]
    feats = {c: [] for c in cols}
    
    for i in range(n):
        wy = ts_dict["right_wrist_y"].iloc[i]
        rf = _release_frame(ts_dict, i)
        nf = len(wy)
        last_valid = _last_valid_frame(ts_dict, i)
        rf_safe = min(rf, last_valid, nf - 1)
        
        def get3d(joint, t):
            t = min(max(t, 0), nf - 1)
            return np.array([ts_dict[f"{joint}_{ax}"].iloc[i][t] for ax in "xyz"])
        
        # CoM (mid_hip as proxy)
        hx = ts_dict["mid_hip_x"].iloc[i]
        hy = ts_dict["mid_hip_y"].iloc[i]
        hz = ts_dict["mid_hip_z"].iloc[i]
        hvx, hvy, hvz = np.gradient(hx), np.gradient(hy), np.gradient(hz)
        
        feats["com_vy_at_release"].append(hvy[rf_safe])
        feats["com_vx_at_release"].append(hvx[rf_safe])
        feats["com_vz_at_release"].append(hvz[rf_safe])
        feats["com_speed_at_release"].append(
            np.sqrt(hvx[rf_safe]**2 + hvy[rf_safe]**2 + hvz[rf_safe]**2))
        
        # Knee extension
        knee_angle = joint_angle_3d(
            get3d("right_hip", rf_safe), get3d("right_knee", rf_safe), get3d("right_ankle", rf_safe))
        feats["knee_extension_at_release"].append(knee_angle)
        
        # Knee angular velocity
        if rf > 3:
            ka_prev = joint_angle_3d(
                get3d("right_hip", rf - 3), get3d("right_knee", rf - 3), get3d("right_ankle", rf - 3))
            feats["knee_extension_velocity"].append((knee_angle - ka_prev) / 3 if not np.isnan(ka_prev) else 0)
        else:
            feats["knee_extension_velocity"].append(0)
        
        # Forward lean
        ankle_x = ts_dict["right_ankle_x"].iloc[i][rf_safe]
        hip_x = hx[rf_safe]
        feats["forward_lean_at_release"].append(hip_x - ankle_x)
        
        # Hip rise
        feats["hip_rise_during_shot"].append(hy[rf_safe] - hy[0])
        
        # Ankle plantar flexion
        ankle_angle = joint_angle_3d(
            get3d("right_knee", rf_safe), get3d("right_ankle", rf_safe), get3d("right_heel", rf_safe))
        feats["ankle_plantar_flexion"].append(ankle_angle)
        
        # Stance width at setup
        la = get3d("left_ankle", 0)
        ra = get3d("right_ankle", 0)
        feats["foot_stance_width_at_setup"].append(np.linalg.norm(la - ra))
        
        # Total vertical CoM displacement
        feats["com_vertical_displacement"].append(np.max(hy) - np.min(hy))
    
    return pd.DataFrame(feats)


def compute_shooting_arm_alignment(ts_dict, n):
    """
    Feature Family 5: Shooting Arm Alignment with Rim
    Research: forearm-rim alignment correlates r=-0.35 with PID5 depth.
    Lateral aim angle predicts left/right deviation.
    """
    cols = [
        "forearm_rim_alignment", "forearm_lateral_aim",
        "upper_arm_rim_alignment",
        "wrist_to_rim_x", "wrist_to_rim_y", "wrist_to_rim_z",
        "shooting_plane_angle",
        "elbow_above_shoulder_at_release",
        "wrist_above_elbow_at_release",
    ]
    feats = {c: [] for c in cols}
    
    for i in range(n):
        wy = ts_dict["right_wrist_y"].iloc[i]
        rf = _release_frame(ts_dict, i)
        nf = len(wy)
        last_valid = _last_valid_frame(ts_dict, i)
        rf_safe = min(rf, last_valid, nf - 1)
        
        def get3d(joint, t):
            t = min(max(t, 0), nf - 1)
            return np.array([ts_dict[f"{joint}_{ax}"].iloc[i][t] for ax in "xyz"])
        
        wrist = get3d("right_wrist", rf_safe)
        elbow = get3d("right_elbow", rf_safe)
        shoulder = get3d("right_shoulder", rf_safe)
        
        arm_vec = wrist - elbow
        rim_vec = RIM_CENTER - wrist
        
        # Forearm-rim alignment
        cos_align = np.dot(arm_vec, rim_vec) / (np.linalg.norm(arm_vec) * np.linalg.norm(rim_vec) + 1e-10)
        feats["forearm_rim_alignment"].append(cos_align)
        feats["forearm_lateral_aim"].append(arm_vec[2] / (np.linalg.norm(arm_vec) + 1e-10))
        
        # Upper arm alignment
        upper_vec = elbow - shoulder
        cos_upper = np.dot(upper_vec, rim_vec) / (np.linalg.norm(upper_vec) * np.linalg.norm(rim_vec) + 1e-10)
        feats["upper_arm_rim_alignment"].append(cos_upper)
        
        # Wrist-to-rim components
        feats["wrist_to_rim_x"].append(rim_vec[0])
        feats["wrist_to_rim_y"].append(rim_vec[1])
        feats["wrist_to_rim_z"].append(rim_vec[2])
        
        # Shooting plane angle (alignment of shoulder-elbow-wrist plane with rim)
        se = elbow - shoulder
        ew = wrist - elbow
        normal = np.cross(se, ew)
        to_rim_dir = rim_vec / (np.linalg.norm(rim_vec) + 1e-10)
        feats["shooting_plane_angle"].append(
            np.degrees(np.arcsin(np.clip(np.dot(normal, to_rim_dir) / (np.linalg.norm(normal) + 1e-10), -1, 1))))
        
        # Vertical positioning
        feats["elbow_above_shoulder_at_release"].append(elbow[1] - shoulder[1])
        feats["wrist_above_elbow_at_release"].append(wrist[1] - elbow[1])
    
    return pd.DataFrame(feats)


def compute_phase_specific_stats(ts_dict, n):
    """Phase-specific joint statistics (v3 feature)."""
    key_joints = ["right_wrist", "right_elbow", "right_shoulder", "mid_hip", "right_knee"]
    feats = {}
    
    for i in range(n):
        wy = ts_dict["right_wrist_y"].iloc[i]
        rf = _release_frame(ts_dict, i)
        nf = len(wy)
        last_valid = _last_valid_frame(ts_dict, i)
        cocking_start = max(0, rf - 20)
        release_end = min(rf + 5, last_valid + 1, nf)
        ft_end = min(rf + 20, last_valid + 1, nf)
        
        phases = {
            "cocking": (cocking_start, rf),
            "release_window": (max(0, rf - 5), release_end),
            "followthrough": (rf, ft_end),
        }
        
        for joint in key_joints:
            for axis in "xyz":
                col = f"{joint}_{axis}"
                arr = ts_dict[col].iloc[i]
                for phase_name, (start, end) in phases.items():
                    segment = arr[start:end]
                    valid = segment[~np.isnan(segment)]
                    fname = f"{joint}_{axis}_{phase_name}"
                    key_mean = f"{fname}_mean"
                    key_std = f"{fname}_std"
                    key_range = f"{fname}_range"
                    if i == 0:
                        feats[key_mean] = []
                        feats[key_std] = []
                        feats[key_range] = []
                    feats[key_mean].append(np.mean(valid) if len(valid) else np.nan)
                    feats[key_std].append(np.std(valid) if len(valid) else np.nan)
                    feats[key_range].append((np.max(valid) - np.min(valid)) if len(valid) else np.nan)
    
    return pd.DataFrame(feats)


def compute_stability_features(ts_dict, n):
    """Body stability features (v3)."""
    cols = ["head_displacement_var", "head_total_displacement",
            "shoulder_symmetry_ratio", "hip_lateral_sway_var",
            "hip_lateral_sway_range", "foot_stance_width_setup",
            "head_x_range", "head_y_range", "head_z_range"]
    feats = {c: [] for c in cols}
    
    for i in range(n):
        nf = len(ts_dict["right_wrist_y"].iloc[i])
        
        nx = ts_dict.get("nose_x", pd.Series([np.zeros(nf)])).__getitem__(min(i, len(ts_dict.get("nose_x", pd.Series([])))-1)) if "nose_x" in ts_dict else np.zeros(nf)
        ny = ts_dict.get("nose_y", pd.Series([np.zeros(nf)])).__getitem__(min(i, len(ts_dict.get("nose_y", pd.Series([])))-1)) if "nose_y" in ts_dict else np.zeros(nf)
        nz = ts_dict.get("nose_z", pd.Series([np.zeros(nf)])).__getitem__(min(i, len(ts_dict.get("nose_z", pd.Series([])))-1)) if "nose_z" in ts_dict else np.zeros(nf)
        
        if isinstance(nx, (pd.Series,)):
            nx = nx.values if hasattr(nx, 'values') else np.zeros(nf)
        
        displacements = np.sqrt(np.diff(nx)**2 + np.diff(ny)**2 + np.diff(nz)**2)
        feats["head_displacement_var"].append(np.var(displacements) if len(displacements) else 0)
        feats["head_total_displacement"].append(np.sum(displacements) if len(displacements) else 0)
        feats["head_x_range"].append(np.ptp(nx) if len(nx) else 0)
        feats["head_y_range"].append(np.ptp(ny) if len(ny) else 0)
        feats["head_z_range"].append(np.ptp(nz) if len(nz) else 0)
        
        ls_y = ts_dict["left_shoulder_y"].iloc[i]
        rs_y = ts_dict["right_shoulder_y"].iloc[i]
        feats["shoulder_symmetry_ratio"].append(np.mean(np.abs(ls_y - rs_y)))
        
        hz = ts_dict["mid_hip_z"].iloc[i]
        feats["hip_lateral_sway_var"].append(np.var(hz))
        feats["hip_lateral_sway_range"].append(np.ptp(hz))
        
        la = np.array([ts_dict["left_ankle_z"].iloc[i][0]])
        ra = np.array([ts_dict["right_ankle_z"].iloc[i][0]])
        feats["foot_stance_width_setup"].append(abs(la[0] - ra[0]))
    
    return pd.DataFrame(feats)


def compute_kinematic_chain_timing(ts_dict, n):
    """Kinematic chain timing features (v3)."""
    cols = ["knee_hip_lag", "hip_shoulder_lag", "shoulder_elbow_lag",
            "elbow_wrist_lag", "total_chain_lag", "chain_sequence_correct",
            "peak_speed_frame_pct", "wrist_peak_speed"]
    feats = {c: [] for c in cols}
    chain_joints = [
        ("right_knee", "right_hip"), ("right_hip", "right_shoulder"),
        ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ]
    lag_names = ["knee_hip_lag", "hip_shoulder_lag", "shoulder_elbow_lag", "elbow_wrist_lag"]
    
    for i in range(n):
        nf = len(ts_dict["right_wrist_y"].iloc[i])
        peak_frames = []
        for prox, dist in chain_joints:
            x = ts_dict[f"{dist}_x"].iloc[i]
            y = ts_dict[f"{dist}_y"].iloc[i]
            z = ts_dict[f"{dist}_z"].iloc[i]
            vx, vy, vz = np.gradient(x), np.gradient(y), np.gradient(z)
            speed = np.sqrt(vx**2 + vy**2 + vz**2)
            peak_frames.append(np.nanargmax(speed))
        
        lags = np.diff(peak_frames)
        for j, name in enumerate(lag_names):
            feats[name].append(lags[j] if j < len(lags) else 0)
        feats["total_chain_lag"].append(peak_frames[-1] - peak_frames[0])
        feats["chain_sequence_correct"].append(int(all(l >= 0 for l in lags)))
        feats["peak_speed_frame_pct"].append(peak_frames[-1] / nf)
        
        wx = ts_dict["right_wrist_x"].iloc[i]
        wy = ts_dict["right_wrist_y"].iloc[i]
        wz = ts_dict["right_wrist_z"].iloc[i]
        wvx, wvy, wvz = np.gradient(wx), np.gradient(wy), np.gradient(wz)
        feats["wrist_peak_speed"].append(np.nanmax(np.sqrt(wvx**2 + wvy**2 + wvz**2)))
    
    return pd.DataFrame(feats)


# ════════════════════════════════════════════════════════════════════════════
#  BUILD ALL FEATURES
# ════════════════════════════════════════════════════════════════════════════

def build_features(df, ts, label):
    n = len(df)
    print(f"\n  Building v4 features for {label} ({n} shots)...")
    parts = []
    
    t0 = time.time()
    stat = compute_stat_features(ts, n)
    parts.append(("Statistical", stat, time.time() - t0))
    
    t0 = time.time()
    angles = compute_joint_angle_features(ts, n)
    parts.append(("Joint angles", angles, time.time() - t0))
    
    t0 = time.time()
    kin = compute_kinematic_features(ts, n)
    parts.append(("Kinematics", kin, time.time() - t0))
    
    t0 = time.time()
    spatial = compute_spatial_phase_features(ts, n)
    parts.append(("Spatial/phase", spatial, time.time() - t0))
    
    t0 = time.time()
    rim = compute_rim_geometry_features(ts, n)
    parts.append(("Rim geometry", rim, time.time() - t0))
    
    t0 = time.time()
    chain = compute_kinematic_chain_timing(ts, n)
    parts.append(("Chain timing", chain, time.time() - t0))
    
    t0 = time.time()
    phase = compute_phase_specific_stats(ts, n)
    parts.append(("Phase-specific", phase, time.time() - t0))
    
    t0 = time.time()
    stab = compute_stability_features(ts, n)
    parts.append(("Stability", stab, time.time() - t0))
    
    # === NEW V4 FAMILIES ===
    t0 = time.time()
    release = compute_release_window_features(ts, n)
    parts.append(("★ Release window", release, time.time() - t0))
    
    t0 = time.time()
    followthrough = compute_followthrough_features(ts, n)
    parts.append(("★ Follow-through", followthrough, time.time() - t0))
    
    t0 = time.time()
    bilateral = compute_bilateral_symmetry_features(ts, n)
    parts.append(("★ Bilateral symmetry", bilateral, time.time() - t0))
    
    t0 = time.time()
    lower = compute_lower_body_dynamics(ts, n)
    parts.append(("★ Lower body", lower, time.time() - t0))
    
    t0 = time.time()
    alignment = compute_shooting_arm_alignment(ts, n)
    parts.append(("★ Arm alignment", alignment, time.time() - t0))
    
    for name, part, elapsed in parts:
        print(f"    {name:25s}: {part.shape[1]:>4d} features  ({elapsed:.1f}s)")
    
    X = pd.concat([p for _, p, _ in parts], axis=1)
    
    # Deduplicate
    dups = X.columns[X.columns.duplicated()]
    if len(dups) > 0:
        print(f"    ⚠ Removing {len(dups)} duplicate columns...")
        X = X.loc[:, ~X.columns.duplicated()]
    
    print(f"    ── Total:          {X.shape[1]:>4d} features")
    return X


# ════════════════════════════════════════════════════════════════════════════
#  SHAP FEATURE SELECTION
# ════════════════════════════════════════════════════════════════════════════

def shap_select(X, y, k=TOP_K_FEATURES):
    m = xgb.XGBRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.03,
        min_child_weight=10, reg_alpha=1.5, reg_lambda=5.0,
        random_state=SEED, n_jobs=-1, verbosity=0,
    )
    m.fit(X.values.astype(np.float64), y)
    explainer = shap.TreeExplainer(m)
    sv = explainer.shap_values(X.values.astype(np.float64))
    imp = np.abs(sv).mean(axis=0)
    idx = np.argsort(imp)[::-1][:k]
    selected = X.columns[idx].tolist()
    return selected


# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    t_start = time.time()
    print("=" * 70)
    print("  SPL × UTSPAN 2026 — v4 Revolutionary Biomechanics Pipeline")
    print("=" * 70)

    # Load
    print("\n[1/4] Loading data...")
    train_df, train_ts = load_and_parse("train.csv")
    test_df, test_ts = load_and_parse("test.csv")

    # Features
    X_train = build_features(train_df, train_ts, "train")
    X_test = build_features(test_df, test_ts, "test")
    y_train = train_df[TARGET_COLS]
    pids_train = train_df["participant_id"]
    pids_test = test_df["participant_id"]

    # Fill NaN per-participant
    for col in X_train.columns:
        med = X_train[col].median()
        X_train[col] = X_train[col].fillna(med)
        X_test[col] = X_test[col].fillna(med)

    # Model
    print(f"\n[2/4] Training per-participant models...")
    XGB_PARAMS = {
        "n_estimators": 500, "max_depth": 3, "learning_rate": 0.02,
        "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 10,
        "reg_alpha": 1.5, "reg_lambda": 5.0, "random_state": SEED,
        "n_jobs": -1, "verbosity": 0,
    }

    preds = {t: np.zeros(len(X_test)) for t in TARGET_COLS}
    all_metrics = []
    scaler_info = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}

    for pid in sorted(pids_train.unique()):
        mask_tr = pids_train == pid
        mask_te = pids_test == pid
        X_pid = X_train[mask_tr].copy()
        X_test_pid = X_test[mask_te].copy()
        n_tr = len(X_pid)
        n_te = int(mask_te.sum())

        print(f"\n  PID {pid}: {n_tr} train / {n_te} test")

        for target in TARGET_COLS:
            y_pid = y_train[target][mask_tr].values

            # SHAP select
            sel = shap_select(X_pid, y_pid, TOP_K_FEATURES)
            X_sel = X_pid[sel].values.astype(np.float64)
            X_test_sel = X_test_pid[sel].values.astype(np.float64)

            # CV
            kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
            oof = np.zeros(n_tr)
            for tr_idx, val_idx in kf.split(X_sel):
                m = xgb.XGBRegressor(**XGB_PARAMS)
                m.fit(X_sel[tr_idx], y_pid[tr_idx])
                oof[val_idx] = m.predict(X_sel[val_idx])
            
            cv_rmse = np.sqrt(mean_squared_error(y_pid, oof))
            mn, mx = scaler_info[target]
            scaled_mse = (cv_rmse / (mx - mn)) ** 2

            # Final model
            model = xgb.XGBRegressor(**XGB_PARAMS)
            model.fit(X_sel, y_pid)
            preds[target][mask_te] = model.predict(X_test_sel)

            # Check how many new v4 features made it into top-k
            v4_features = [f for f in sel if any(f.startswith(pfx) for pfx in 
                          ["wrist_curvature", "release_velocity", "release_speed",
                           "wrist_jerk", "wrist_accel", "followthrough_", "wrist_hang",
                           "release_path", "shoulder_asymmetry", "guide_hand",
                           "forearm_rim", "forearm_lateral", "com_v", "com_speed",
                           "knee_extension", "forward_lean", "hip_rise",
                           "shooting_plane", "elbow_above", "wrist_above",
                           "elbow_angular_velocity", "bilateral", "ankle_symmetry",
                           "hip_symmetry", "upper_arm_rim", "wrist_to_rim",
                           "pre_release", "followthrough_lateral", "followthrough_wrist",
                           "guide_hand_release", "ankle_plantar", "shoulder_symmetry_mean_v4",
                           "com_vertical", "foot_stance", "setup_knee",
                           "release_path_curvature", "followthrough_max_decel",
                           "followthrough_speed_initial"])]
            
            all_metrics.append({
                "pid": pid, "target": target, "cv_rmse": cv_rmse,
                "scaled_mse": scaled_mse, "n_v4_features": len(v4_features),
            })

            print(f"    {target:12s}  CV RMSE={cv_rmse:.4f}  scaled MSE={scaled_mse:.6f}  "
                  f"({len(v4_features)}/{TOP_K_FEATURES} new v4 features)")

    # Results
    metrics_df = pd.DataFrame(all_metrics)
    
    print("\n\n" + "=" * 70)
    print("  RESULTS SUMMARY (v3 → v4)")
    print("=" * 70)

    v3_baselines = {"angle": 0.003751, "depth": 0.005587, "left_right": 0.004813}
    
    for target in TARGET_COLS:
        sub = metrics_df[metrics_df["target"] == target]
        avg = sub["scaled_mse"].mean()
        baseline = v3_baselines[target]
        delta = (avg - baseline) / baseline * 100
        print(f"  {target:12s}  v3={baseline:.6f}  v4={avg:.6f}  ({delta:+.1f}%)")
    
    overall_v3 = np.mean(list(v3_baselines.values()))
    overall_v4 = metrics_df["scaled_mse"].mean()
    delta = (overall_v4 - overall_v3) / overall_v3 * 100
    print(f"\n  ★ Overall: {overall_v3:.6f} → {overall_v4:.6f}  ({delta:+.1f}%)")
    
    # PID 5 specifically
    p5 = metrics_df[metrics_df["pid"] == 5]
    p5_v3 = {"angle": 0.008758, "depth": 0.012931, "left_right": 0.006338}
    print(f"\n  PID 5 (bottleneck):")
    for _, row in p5.iterrows():
        b = p5_v3.get(row["target"], 0)
        d = (row["scaled_mse"] - b) / b * 100 if b else 0
        print(f"    {row['target']:12s}  v3={b:.6f}  v4={row['scaled_mse']:.6f}  ({d:+.1f}%)")

    # Submission
    print("\n[3/4] Generating submission...")
    scaler_angle = joblib.load("scaler_angle.pkl")
    scaler_depth = joblib.load("scaler_depth.pkl")
    scaler_lr = joblib.load("scaler_left_right.pkl")

    submission = pd.DataFrame({
        "id": test_df["id"],
        "scaled_angle": np.clip(scaler_angle.transform(preds["angle"].reshape(-1, 1)).flatten(), 0, 1),
        "scaled_depth": np.clip(scaler_depth.transform(preds["depth"].reshape(-1, 1)).flatten(), 0, 1),
        "scaled_left_right": np.clip(scaler_lr.transform(preds["left_right"].reshape(-1, 1)).flatten(), 0, 1),
    })
    submission.to_csv("submission_v4_fixed.csv", index=False)

    # Validate
    print("\n[4/4] Validation...")
    assert len(submission) == 113
    assert submission[["scaled_angle", "scaled_depth", "scaled_left_right"]].min().min() >= 0
    assert submission[["scaled_angle", "scaled_depth", "scaled_left_right"]].max().max() <= 1
    print(f"  ✓ submission_v4_fixed.csv: {submission.shape}")

    for t in TARGET_COLS:
        print(f"  {t:12s}  range=[{preds[t].min():.2f}, {preds[t].max():.2f}]")

    # New v4 features usage
    print(f"\n  V4 feature usage across models:")
    avg_v4 = metrics_df["n_v4_features"].mean()
    print(f"    Average {avg_v4:.1f}/{TOP_K_FEATURES} selected features are NEW v4 features")

    elapsed = time.time() - t_start
    print(f"\n  Runtime: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print("\n  Done! Upload submission_v4.csv to Kaggle.")


if __name__ == "__main__":
    main()
