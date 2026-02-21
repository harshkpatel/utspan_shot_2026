#!/usr/bin/env python3
"""
11_v10_physics_features.py — SPL × UTSPAN 2026 Data Challenge
================================================================
v10: Physics-Informed Features + Residual Prediction

Key ideas:
  1. Physics features: launch angle, projectile prediction, wrist rotation,
     shooting plane consistency, follow-through curvature, body-rim alignment
  2. Residual prediction: predict (target - PID_mean) instead of raw target
  3. Evaluation with no-SHAP LOOCV (proven to match LB within 1.3%)

Usage:
  python3 11_v10_physics_features.py
"""

import json as json_lib
import warnings
import time
import sys
import importlib.util

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}

# v3's best XGB params
XGB_PARAMS = {
    "n_estimators": 500, "max_depth": 3, "learning_rate": 0.02,
    "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 10,
    "reg_alpha": 1.5, "reg_lambda": 5.0,
    "random_state": SEED, "n_jobs": -1, "verbosity": 0,
}

ESSENTIAL_PARTS = [
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_thumb", "left_pinky",
    "right_thumb", "right_pinky", "mid_hip", "neck", "nose",
]
KEYPOINT_COLS = [f"{p}_{a}" for p in ESSENTIAL_PARTS for a in ["x", "y", "z"]]
RIM_CENTER = np.array([5.25, -25.0, 10.0])
GRAVITY = 32.174  # ft/s², acceleration due to gravity


# ════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ════════════════════════════════════════════════════════════════════════════
def load_and_parse(csv_path):
    print(f"  Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    ts = {}
    for col in KEYPOINT_COLS:
        if col in df.columns:
            ts[col] = df[col].apply(
                lambda v: np.array(json_lib.loads(v.replace("nan", "null")), dtype=float)
            )
    return df, ts


def _get_3d(ts_dict, joint, i, frame):
    n = len(ts_dict[f"{joint}_x"].iloc[i])
    f = min(frame, n - 1)
    return np.array([
        ts_dict[f"{joint}_x"].iloc[i][f],
        ts_dict[f"{joint}_y"].iloc[i][f],
        ts_dict[f"{joint}_z"].iloc[i][f],
    ])


def _release_frame(ts_dict, i):
    wy = ts_dict["right_wrist_y"].iloc[i]
    nf = len(wy)
    vx = np.gradient(ts_dict["right_wrist_x"].iloc[i])
    vy = np.gradient(wy)
    vz = np.gradient(ts_dict["right_wrist_z"].iloc[i])
    speed = np.sqrt(vx**2 + vy**2 + vz**2)
    kernel = np.ones(5) / 5
    speed_smooth = np.convolve(speed, kernel, mode='same')
    s0 = int(nf * 0.15)
    s1 = int(nf * 0.95)
    rf_speed = s0 + int(np.nanargmax(speed_smooth[s0:s1]))
    rf_y = s0 + int(np.nanargmax(wy[s0:s1]))
    y_range = np.nanmax(wy) - np.nanmin(wy)
    if y_range > 2.0:
        rf = int(0.4 * rf_speed + 0.6 * rf_y)
    elif y_range > 1.0:
        rf = int(0.5 * rf_speed + 0.5 * rf_y)
    else:
        rf = rf_speed
    return max(5, min(rf, nf - 6))


def joint_angle_3d(a, b, c):
    ba = a - b; bc = c - b
    cos_a = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-10)
    return np.degrees(np.arccos(np.clip(cos_a, -1, 1)))


# ════════════════════════════════════════════════════════════════════════════
#  PHYSICS-INFORMED FEATURES
# ════════════════════════════════════════════════════════════════════════════
def compute_physics_features(df, ts_dict):
    """Physics-informed features based on projectile mechanics."""
    n = len(df)
    feat = {k: [] for k in [
        # Launch mechanics
        "launch_angle_deg", "launch_speed", "launch_vx", "launch_vy", "launch_vz",
        "launch_speed_horizontal", "launch_speed_vertical",
        "launch_angle_lateral", "launch_elevation_angle",
        # Projectile estimates
        "proj_predicted_depth", "proj_predicted_lr", "proj_time_to_rim",
        "proj_apex_height", "proj_velocity_at_rim",
        # Wrist rotation / spin proxy
        "wrist_angular_vel_release", "wrist_angular_vel_pre",
        "thumb_pinky_rotation_rate",
        # Shooting plane
        "shooting_plane_deviation", "shooting_plane_consistency",
        "arm_plane_to_rim_angle",
        # Follow-through
        "followthru_curvature", "followthru_direction_change",
        "followthru_height_gain", "followthru_lateral_drift",
        "followthru_speed_decay",
        # Body-rim alignment
        "shoulder_rim_alignment", "hip_rim_alignment",
        "body_facing_angle", "stance_width_z",
        # Smoothness / quality
        "wrist_jerk_at_release", "elbow_jerk_at_release",
        "velocity_smoothness_pre_release",
        # Coordination timing
        "knee_elbow_velocity_lag", "hip_shoulder_velocity_lag",
        "elbow_wrist_velocity_lag",
        # Center of mass estimates
        "com_x_at_release", "com_y_at_release", "com_z_at_release",
        "com_velocity_y_at_release",
        # Acceleration features
        "wrist_accel_at_release", "wrist_accel_max_pre_release",
        "deceleration_after_release",
    ]}
    
    # Frame rate (approximate — ~30fps for 240 frames over ~8 seconds)
    FPS = 30.0
    DT = 1.0 / FPS
    
    for i in range(n):
        rf = _release_frame(ts_dict, i)
        nf = len(ts_dict["right_wrist_y"].iloc[i])
        
        # ── Wrist position & velocity time series ──
        wx = ts_dict["right_wrist_x"].iloc[i]
        wy = ts_dict["right_wrist_y"].iloc[i]
        wz = ts_dict["right_wrist_z"].iloc[i]
        
        vx = np.gradient(wx) * FPS
        vy = np.gradient(wy) * FPS
        vz = np.gradient(wz) * FPS
        
        ax = np.gradient(vx) * FPS
        ay = np.gradient(vy) * FPS
        az = np.gradient(vz) * FPS
        
        jx = np.gradient(ax) * FPS
        jy = np.gradient(ay) * FPS
        jz = np.gradient(az) * FPS
        
        rfi = min(rf, nf - 1)
        
        # ── 1. LAUNCH MECHANICS ──
        vx_r = vx[rfi]; vy_r = vy[rfi]; vz_r = vz[rfi]
        speed_r = np.sqrt(vx_r**2 + vy_r**2 + vz_r**2)
        horiz_speed = np.sqrt(vx_r**2 + vz_r**2)
        
        launch_angle = np.degrees(np.arctan2(vy_r, horiz_speed)) if horiz_speed > 0.01 else 0
        lateral_angle = np.degrees(np.arctan2(vz_r, vx_r)) if abs(vx_r) > 0.01 else 0
        elev_angle = np.degrees(np.arctan2(vy_r, np.sqrt(vx_r**2 + vz_r**2))) if speed_r > 0.01 else 0
        
        feat["launch_angle_deg"].append(launch_angle)
        feat["launch_speed"].append(speed_r)
        feat["launch_vx"].append(vx_r)
        feat["launch_vy"].append(vy_r)
        feat["launch_vz"].append(vz_r)
        feat["launch_speed_horizontal"].append(horiz_speed)
        feat["launch_speed_vertical"].append(vy_r)
        feat["launch_angle_lateral"].append(lateral_angle)
        feat["launch_elevation_angle"].append(elev_angle)
        
        # ── 2. PROJECTILE ESTIMATES ──
        w_pos = np.array([wx[rfi], wy[rfi], wz[rfi]])
        to_rim = RIM_CENTER - w_pos
        horiz_dist = np.sqrt(to_rim[0]**2 + to_rim[2]**2)
        
        if horiz_speed > 0.5:
            t_flight = horiz_dist / horiz_speed
            pred_y = w_pos[1] + vy_r * t_flight - 0.5 * GRAVITY * t_flight**2
            pred_depth = pred_y - RIM_CENTER[1]
            
            if vx_r != 0:
                pred_z = w_pos[2] + vz_r * t_flight
                pred_lr = pred_z - RIM_CENTER[2]
            else:
                pred_lr = 0
            
            apex_time = vy_r / GRAVITY if vy_r > 0 else 0
            apex_h = w_pos[1] + vy_r * apex_time - 0.5 * GRAVITY * apex_time**2
            
            v_at_rim = np.sqrt(vx_r**2 + (vy_r - GRAVITY * t_flight)**2 + vz_r**2)
        else:
            t_flight = 0; pred_depth = 0; pred_lr = 0
            apex_h = w_pos[1]; v_at_rim = 0
        
        feat["proj_predicted_depth"].append(pred_depth)
        feat["proj_predicted_lr"].append(pred_lr)
        feat["proj_time_to_rim"].append(t_flight)
        feat["proj_apex_height"].append(apex_h)
        feat["proj_velocity_at_rim"].append(v_at_rim)
        
        # ── 3. WRIST ROTATION / SPIN PROXY ──
        # Angular velocity of wrist (how fast wrist direction changes)
        window = 3
        if rfi >= window and rfi + window < nf:
            v_before = np.array([vx[rfi-window], vy[rfi-window], vz[rfi-window]])
            v_after = np.array([vx[rfi], vy[rfi], vz[rfi]])
            n1 = np.linalg.norm(v_before); n2 = np.linalg.norm(v_after)
            if n1 > 0.1 and n2 > 0.1:
                cos_a = np.dot(v_before, v_after) / (n1 * n2)
                ang_vel = np.degrees(np.arccos(np.clip(cos_a, -1, 1))) / (window * DT)
            else:
                ang_vel = 0
            
            v_pre = np.array([vx[rfi-2*window], vy[rfi-2*window], vz[rfi-2*window]])
            n0 = np.linalg.norm(v_pre)
            if n0 > 0.1 and n1 > 0.1:
                cos_pre = np.dot(v_pre, v_before) / (n0 * n1)
                ang_vel_pre = np.degrees(np.arccos(np.clip(cos_pre, -1, 1))) / (window * DT)
            else:
                ang_vel_pre = 0
        else:
            ang_vel = 0; ang_vel_pre = 0
        
        feat["wrist_angular_vel_release"].append(ang_vel)
        feat["wrist_angular_vel_pre"].append(ang_vel_pre)
        
        # Thumb-pinky rotation rate (proxy for ball spin)
        try:
            thumb = _get_3d(ts_dict, "right_thumb", i, rfi)
            pinky = _get_3d(ts_dict, "right_pinky", i, rfi)
            if rfi >= 3:
                thumb_pre = _get_3d(ts_dict, "right_thumb", i, rfi - 3)
                pinky_pre = _get_3d(ts_dict, "right_pinky", i, rfi - 3)
                tp_vec = thumb - pinky
                tp_pre = thumb_pre - pinky_pre
                n1 = np.linalg.norm(tp_vec); n2 = np.linalg.norm(tp_pre)
                if n1 > 0.01 and n2 > 0.01:
                    cos_tp = np.dot(tp_vec, tp_pre) / (n1 * n2)
                    feat["thumb_pinky_rotation_rate"].append(
                        np.degrees(np.arccos(np.clip(cos_tp, -1, 1))) / (3 * DT))
                else:
                    feat["thumb_pinky_rotation_rate"].append(0)
            else:
                feat["thumb_pinky_rotation_rate"].append(0)
        except:
            feat["thumb_pinky_rotation_rate"].append(0)
        
        # ── 4. SHOOTING PLANE ──
        shoulder = _get_3d(ts_dict, "right_shoulder", i, rfi)
        elbow = _get_3d(ts_dict, "right_elbow", i, rfi)
        wrist = _get_3d(ts_dict, "right_wrist", i, rfi)
        
        # Arm plane normal
        v1 = elbow - shoulder; v2 = wrist - elbow
        plane_normal = np.cross(v1, v2)
        pn_norm = np.linalg.norm(plane_normal)
        
        # Deviation: how far the rim is from the shooting plane
        if pn_norm > 0.01:
            plane_normal /= pn_norm
            rim_vec = RIM_CENTER - wrist
            deviation = abs(np.dot(rim_vec, plane_normal))
            feat["shooting_plane_deviation"].append(deviation)
            feat["arm_plane_to_rim_angle"].append(
                np.degrees(np.arcsin(np.clip(deviation / (np.linalg.norm(rim_vec) + 1e-6), -1, 1))))
        else:
            feat["shooting_plane_deviation"].append(np.nan)
            feat["arm_plane_to_rim_angle"].append(np.nan)
        
        # Plane consistency: how much the arm plane changes during the shot
        plane_normals = []
        for t in range(max(0, rfi - 10), min(nf - 1, rfi + 5)):
            s_t = _get_3d(ts_dict, "right_shoulder", i, t)
            e_t = _get_3d(ts_dict, "right_elbow", i, t)
            w_t = _get_3d(ts_dict, "right_wrist", i, t)
            v1_t = e_t - s_t; v2_t = w_t - e_t
            pn = np.cross(v1_t, v2_t)
            pnn = np.linalg.norm(pn)
            if pnn > 0.01:
                plane_normals.append(pn / pnn)
        
        if len(plane_normals) > 2:
            angles = []
            for j in range(1, len(plane_normals)):
                c = np.dot(plane_normals[j], plane_normals[j-1])
                angles.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
            feat["shooting_plane_consistency"].append(np.mean(angles))
        else:
            feat["shooting_plane_consistency"].append(np.nan)
        
        # ── 5. FOLLOW-THROUGH ──
        ft_start = rfi
        ft_end = min(rfi + 10, nf - 1)
        ft_frames = range(ft_start, ft_end + 1)
        
        if len(ft_frames) > 3:
            ft_x = wx[ft_start:ft_end+1]
            ft_y = wy[ft_start:ft_end+1]
            ft_z = wz[ft_start:ft_end+1]
            
            # Curvature (average change in direction)
            dx = np.diff(ft_x); dy = np.diff(ft_y); dz = np.diff(ft_z)
            speeds = np.sqrt(dx**2 + dy**2 + dz**2)
            if len(speeds) > 2:
                ddx = np.diff(dx); ddy = np.diff(dy); ddz = np.diff(dz)
                curvatures = np.sqrt(ddx**2 + ddy**2 + ddz**2) / (speeds[:-1]**2 + 1e-6)
                feat["followthru_curvature"].append(np.nanmean(curvatures))
            else:
                feat["followthru_curvature"].append(0)
            
            # Direction change
            if len(speeds) > 1:
                directions = np.column_stack([dx, dy, dz])
                norms = np.linalg.norm(directions, axis=1)
                norms[norms < 1e-6] = 1e-6
                directions = directions / norms[:, np.newaxis]
                dir_changes = []
                for j in range(1, len(directions)):
                    c = np.dot(directions[j], directions[j-1])
                    dir_changes.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
                feat["followthru_direction_change"].append(np.mean(dir_changes))
            else:
                feat["followthru_direction_change"].append(0)
            
            feat["followthru_height_gain"].append(ft_y[-1] - ft_y[0])
            feat["followthru_lateral_drift"].append(ft_z[-1] - ft_z[0])
            
            # Speed decay
            ft_speeds = np.sqrt(np.diff(ft_x)**2 + np.diff(ft_y)**2 + np.diff(ft_z)**2)
            if len(ft_speeds) > 1 and ft_speeds[0] > 0.01:
                feat["followthru_speed_decay"].append(ft_speeds[-1] / ft_speeds[0])
            else:
                feat["followthru_speed_decay"].append(1.0)
        else:
            for k in ["followthru_curvature", "followthru_direction_change",
                       "followthru_height_gain", "followthru_lateral_drift",
                       "followthru_speed_decay"]:
                feat[k].append(0)
        
        # ── 6. BODY-RIM ALIGNMENT ──
        ls = _get_3d(ts_dict, "left_shoulder", i, rfi)
        rs = _get_3d(ts_dict, "right_shoulder", i, rfi)
        lh = _get_3d(ts_dict, "left_hip", i, rfi)
        rh = _get_3d(ts_dict, "right_hip", i, rfi)
        
        # Shoulder vector in XZ plane
        shoulder_vec = rs - ls
        shoulder_xz = np.array([shoulder_vec[0], shoulder_vec[2]])
        rim_dir = np.array([RIM_CENTER[0] - (ls[0]+rs[0])/2, RIM_CENTER[2] - (ls[2]+rs[2])/2])
        
        s_n = np.linalg.norm(shoulder_xz); r_n = np.linalg.norm(rim_dir)
        if s_n > 0.01 and r_n > 0.01:
            cos_s = np.dot(shoulder_xz, rim_dir) / (s_n * r_n)
            feat["shoulder_rim_alignment"].append(np.degrees(np.arccos(np.clip(cos_s, -1, 1))))
        else:
            feat["shoulder_rim_alignment"].append(90)
        
        hip_vec = rh - lh
        hip_xz = np.array([hip_vec[0], hip_vec[2]])
        h_n = np.linalg.norm(hip_xz)
        if h_n > 0.01 and r_n > 0.01:
            cos_h = np.dot(hip_xz, rim_dir) / (h_n * r_n)
            feat["hip_rim_alignment"].append(np.degrees(np.arccos(np.clip(cos_h, -1, 1))))
        else:
            feat["hip_rim_alignment"].append(90)
        
        # Body facing angle (mid_hip to nose direction vs rim direction)
        mid_hip = _get_3d(ts_dict, "mid_hip", i, rfi)
        nose = _get_3d(ts_dict, "nose", i, rfi)
        facing = nose - mid_hip
        facing_xz = np.array([facing[0], facing[2]])
        fn = np.linalg.norm(facing_xz)
        if fn > 0.01 and r_n > 0.01:
            cos_f = np.dot(facing_xz, rim_dir) / (fn * r_n)
            feat["body_facing_angle"].append(np.degrees(np.arccos(np.clip(cos_f, -1, 1))))
        else:
            feat["body_facing_angle"].append(0)
        
        # Stance width
        la = _get_3d(ts_dict, "left_ankle", i, 10)
        ra = _get_3d(ts_dict, "right_ankle", i, 10)
        feat["stance_width_z"].append(abs(la[2] - ra[2]))
        
        # ── 7. SMOOTHNESS / JERK ──
        feat["wrist_jerk_at_release"].append(
            np.sqrt(jx[rfi]**2 + jy[rfi]**2 + jz[rfi]**2))
        
        ex = ts_dict["right_elbow_x"].iloc[i]
        ey = ts_dict["right_elbow_y"].iloc[i]
        ez = ts_dict["right_elbow_z"].iloc[i]
        e_vx = np.gradient(ex) * FPS
        e_vy = np.gradient(ey) * FPS
        e_vz = np.gradient(ez) * FPS
        e_ax = np.gradient(e_vx) * FPS
        e_ay = np.gradient(e_vy) * FPS
        e_az = np.gradient(e_vz) * FPS
        e_jx = np.gradient(e_ax) * FPS
        e_jy = np.gradient(e_ay) * FPS
        e_jz = np.gradient(e_az) * FPS
        feat["elbow_jerk_at_release"].append(
            np.sqrt(e_jx[rfi]**2 + e_jy[rfi]**2 + e_jz[rfi]**2))
        
        # Velocity smoothness (std of speed in pre-release window)
        pre_window = max(0, rfi - 15)
        pre_speed = np.sqrt(vx[pre_window:rfi]**2 + vy[pre_window:rfi]**2 + vz[pre_window:rfi]**2)
        feat["velocity_smoothness_pre_release"].append(
            np.std(np.diff(pre_speed)) if len(pre_speed) > 2 else 0)
        
        # ── 8. COORDINATION TIMING ──
        # Peak velocity frame for each joint
        def peak_vel_frame(joint, start=None, end=None):
            jx_ = np.gradient(ts_dict[f"{joint}_x"].iloc[i])
            jy_ = np.gradient(ts_dict[f"{joint}_y"].iloc[i])
            jz_ = np.gradient(ts_dict[f"{joint}_z"].iloc[i])
            s = np.sqrt(jx_**2 + jy_**2 + jz_**2)
            s0 = start if start else int(nf * 0.15)
            s1 = end if end else int(nf * 0.85)
            return s0 + np.argmax(s[s0:s1])
        
        try:
            f_knee = peak_vel_frame("right_knee")
            f_hip = peak_vel_frame("right_hip")
            f_shoulder = peak_vel_frame("right_shoulder")
            f_elbow = peak_vel_frame("right_elbow")
            f_wrist = peak_vel_frame("right_wrist")
            
            feat["knee_elbow_velocity_lag"].append((f_elbow - f_knee) * DT)
            feat["hip_shoulder_velocity_lag"].append((f_shoulder - f_hip) * DT)
            feat["elbow_wrist_velocity_lag"].append((f_wrist - f_elbow) * DT)
        except:
            feat["knee_elbow_velocity_lag"].append(0)
            feat["hip_shoulder_velocity_lag"].append(0)
            feat["elbow_wrist_velocity_lag"].append(0)
        
        # ── 9. CENTER OF MASS ESTIMATE ──
        # Approximate COM as weighted average of key joints
        com_joints = ["mid_hip", "left_shoulder", "right_shoulder", "neck"]
        com_weights = [0.4, 0.15, 0.15, 0.3]
        com = np.zeros(3)
        for joint, w in zip(com_joints, com_weights):
            com += w * _get_3d(ts_dict, joint, i, rfi)
        
        feat["com_x_at_release"].append(com[0])
        feat["com_y_at_release"].append(com[1])
        feat["com_z_at_release"].append(com[2])
        
        # COM vertical velocity
        com_y_series = np.zeros(nf)
        for t in range(nf):
            for joint, w in zip(com_joints, com_weights):
                com_y_series[t] += w * ts_dict[f"{joint}_y"].iloc[i][t]
        com_vy = np.gradient(com_y_series) * FPS
        feat["com_velocity_y_at_release"].append(com_vy[rfi])
        
        # ── 10. ACCELERATION FEATURES ──
        accel = np.sqrt(ax**2 + ay**2 + az**2)
        feat["wrist_accel_at_release"].append(accel[rfi])
        feat["wrist_accel_max_pre_release"].append(
            np.max(accel[max(0, rfi-20):rfi]) if rfi > 5 else accel[rfi])
        
        post_start = min(rfi + 1, nf - 1)
        post_end = min(rfi + 8, nf)
        if post_end > post_start + 1:
            speed_post = np.sqrt(vx[post_start:post_end]**2 + 
                                 vy[post_start:post_end]**2 + 
                                 vz[post_start:post_end]**2)
            feat["deceleration_after_release"].append(
                (speed_post[-1] - speed_post[0]) / (len(speed_post) * DT) if len(speed_post) > 1 else 0)
        else:
            feat["deceleration_after_release"].append(0)
    
    return pd.DataFrame(feat)


# ════════════════════════════════════════════════════════════════════════════
#  NO-SHAP LOOCV (the reliable metric)
# ════════════════════════════════════════════════════════════════════════════
def compute_lb_metric(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


def loocv_no_shap(X, y, pids, target, xgb_params=None, residual=False, pid_means=None):
    """No-SHAP LOOCV — proven to match LB within 1.3%."""
    if xgb_params is None:
        xgb_params = XGB_PARAMS.copy()
    unique_pids = sorted(np.unique(pids))
    all_oof = np.zeros(len(y))
    
    for pid in unique_pids:
        mask = pids == pid
        X_pid = X[mask].copy()
        
        # Handle NaN/Inf
        pid_medians = np.nanmedian(X_pid, axis=0)
        X_pid = np.where(np.isnan(X_pid), pid_medians[np.newaxis, :], X_pid)
        X_pid = np.where(np.isinf(X_pid), 0, X_pid)
        
        if residual and pid_means is not None:
            y_pid = y[mask] - pid_means[pid]
        else:
            y_pid = y[mask]
        
        n = len(X_pid)
        loo = LeaveOneOut()
        
        for tr, val in loo.split(X_pid):
            params = xgb_params.copy()
            params.pop("early_stopping_rounds", None)
            m = xgb.XGBRegressor(**params)
            m.fit(X_pid[tr], y_pid[tr])
            pred = m.predict(X_pid[val])
            
            if residual and pid_means is not None:
                pred = pred + pid_means[pid]
            
            all_oof[np.where(mask)[0][val]] = pred
    
    smse = compute_lb_metric(y, all_oof, target)
    rmse = np.sqrt(mean_squared_error(y, all_oof))
    return smse, rmse, all_oof


def full_eval(X, y_dict, pids, label="", xgb_params=None, residual=False, 
              pid_means_dict=None):
    """Full 3-target evaluation."""
    total = 0
    rmses = {}
    for target in TARGET_COLS:
        pm = pid_means_dict[target] if pid_means_dict else None
        smse, rmse, _ = loocv_no_shap(
            X, y_dict[target], pids, target, xgb_params, residual, pm)
        total += smse
        rmses[target] = rmse
    avg = total / 3
    if label:
        print(f"  {label:45s}  "
              f"angle={rmses['angle']:.4f}  depth={rmses['depth']:.4f}  "
              f"lr={rmses['left_right']:.4f}  sMSE={avg:.6f}")
    return avg, rmses


# ════════════════════════════════════════════════════════════════════════════
#  SUBMISSION GENERATION
# ════════════════════════════════════════════════════════════════════════════
def gen_submission(X_train, y_dict, pids_tr, X_test, pids_te, test_ids,
                   filename, xgb_params=None, residual=False, pid_means_dict=None,
                   n_seeds=1, seeds=None):
    if xgb_params is None:
        xgb_params = XGB_PARAMS.copy()
    if seeds is None:
        seeds = [SEED]
    
    all_preds = {t: [] for t in TARGET_COLS}
    
    for seed in seeds[:n_seeds]:
        preds = {t: np.zeros(len(X_test)) for t in TARGET_COLS}
        
        for pid in sorted(np.unique(pids_tr)):
            tr_mask = pids_tr == pid; te_mask = pids_te == pid
            X_pid = X_train[tr_mask].copy()
            X_te = X_test[te_mask].copy()
            
            med = np.nanmedian(X_pid, axis=0)
            X_pid = np.where(np.isnan(X_pid), med[np.newaxis, :], X_pid)
            X_pid = np.where(np.isinf(X_pid), 0, X_pid)
            X_te = np.where(np.isnan(X_te), med[np.newaxis, :], X_te)
            X_te = np.where(np.isinf(X_te), 0, X_te)
            
            for target in TARGET_COLS:
                if residual and pid_means_dict:
                    y_pid = y_dict[target][tr_mask] - pid_means_dict[target][pid]
                else:
                    y_pid = y_dict[target][tr_mask]
                
                p = xgb_params.copy()
                p.pop("early_stopping_rounds", None)
                p["random_state"] = seed
                m = xgb.XGBRegressor(**p)
                m.fit(X_pid, y_pid)
                pred = m.predict(X_te)
                
                if residual and pid_means_dict:
                    pred = pred + pid_means_dict[target][pid]
                
                preds[target][te_mask] = pred
        
        for t in TARGET_COLS:
            all_preds[t].append(preds[t])
    
    sub = pd.DataFrame({"id": test_ids})
    for target in TARGET_COLS:
        avg = np.mean(all_preds[target], axis=0)
        lo, hi = SCALER_INFO[target]
        sub[f"scaled_{target}"] = np.clip((avg - lo) / (hi - lo), 0, 1)
    
    sub.to_csv(filename, index=False)
    return sub


# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════
def main():
    t_start = time.time()
    print("=" * 70)
    print("  SPL × UTSPAN 2026 — v10 Physics-Informed Features")
    print("=" * 70)
    
    # ── Load data ──
    print("\n[1/5] Loading data...")
    train_df, train_ts = load_and_parse("train.csv")
    test_df, test_ts = load_and_parse("test.csv")
    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}
    
    # ── Compute PID means (for residual prediction) ──
    pid_means = {}
    for target in TARGET_COLS:
        pid_means[target] = {}
        for pid in sorted(np.unique(pids_tr)):
            pid_means[target][pid] = np.mean(y_dict[target][pids_tr == pid])
    
    # ── Build features ──
    print("\n[2/5] Building features...")
    
    # v6 features (the proven 1015)
    print("  Building v6 features...")
    v6 = importlib.util.module_from_spec(
        importlib.util.spec_from_file_location("v6", "07_v6_stacking_pipeline.py"))
    importlib.util.spec_from_file_location("v6", "07_v6_stacking_pipeline.py").loader.exec_module(v6)
    
    X_v6_train = v6.build_features(train_df, train_ts, train_df["participant_id"], "train")
    X_v6_test = v6.build_features(test_df, test_ts, test_df["participant_id"], "test")
    v6_names = list(X_v6_train.columns)
    
    # Physics features (new)
    print("  Building physics features...")
    t0 = time.time()
    X_phys_train = compute_physics_features(train_df, train_ts)
    X_phys_test = compute_physics_features(test_df, test_ts)
    print(f"  → {X_phys_train.shape[1]} physics features in {time.time()-t0:.1f}s")
    
    # Combined features
    X_combined_train = pd.concat([X_v6_train, X_phys_train], axis=1)
    X_combined_test = pd.concat([X_v6_test, X_phys_test], axis=1)
    
    # Remove duplicates
    dups = X_combined_train.columns.duplicated()
    if dups.any():
        X_combined_train = X_combined_train.loc[:, ~dups]
        X_combined_test = X_combined_test.loc[:, ~dups]
    
    print(f"\n  v6 features:      {X_v6_train.shape[1]}")
    print(f"  Physics features: {X_phys_train.shape[1]}")
    print(f"  Combined:         {X_combined_train.shape[1]}")
    
    # Convert to arrays
    X_v6 = X_v6_train.values.astype(np.float64)
    X_phys = X_phys_train.values.astype(np.float64)
    X_comb = X_combined_train.values.astype(np.float64)
    
    X_v6_te = X_v6_test.values.astype(np.float64)
    X_phys_te = X_phys_test.values.astype(np.float64)
    X_comb_te = X_combined_test.values.astype(np.float64)
    
    # ════════════════════════════════════════════════════════════════════════
    #  EXPERIMENTS (no-SHAP LOOCV — the reliable metric)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [3/5] NO-SHAP LOOCV EXPERIMENTS")
    print("  Baseline: v3 no-SHAP LOOCV = 0.008232 ≈ LB 0.008124")
    print("=" * 70)
    
    results = []
    
    # Baseline: v6 features only  
    print("\n  ── Feature set comparison ──")
    s1, _ = full_eval(X_v6, y_dict, pids_tr, "v6 features only (1015)")
    results.append(("v6_only", s1))
    
    # Physics features only
    s2, _ = full_eval(X_phys, y_dict, pids_tr, "Physics features only (41)")
    results.append(("physics_only", s2))
    
    # Combined
    s3, _ = full_eval(X_comb, y_dict, pids_tr, "v6 + Physics combined")
    results.append(("v6_plus_physics", s3))
    
    # ── Residual prediction ──
    print("\n  ── Residual prediction (target - PID_mean) ──")
    s4, _ = full_eval(X_v6, y_dict, pids_tr, "v6 + residual",
                      residual=True, pid_means_dict=pid_means)
    results.append(("v6_residual", s4))
    
    s5, _ = full_eval(X_comb, y_dict, pids_tr, "v6+phys + residual",
                      residual=True, pid_means_dict=pid_means)
    results.append(("combined_residual", s5))
    
    # ── Shallow trees (best from v9) ──
    print("\n  ── Best hyperparams from v9 ──")
    shallow_params = XGB_PARAMS.copy()
    shallow_params.update({"max_depth": 2, "min_child_weight": 8, "reg_lambda": 3.0})
    
    s6, _ = full_eval(X_v6, y_dict, pids_tr, "v6 + shallow_d2",
                      xgb_params=shallow_params)
    results.append(("v6_shallow", s6))
    
    s7, _ = full_eval(X_comb, y_dict, pids_tr, "v6+phys + shallow_d2",
                      xgb_params=shallow_params)
    results.append(("combined_shallow", s7))
    
    s8, _ = full_eval(X_comb, y_dict, pids_tr, "v6+phys + shallow_d2 + residual",
                      xgb_params=shallow_params, residual=True, pid_means_dict=pid_means)
    results.append(("combined_shallow_residual", s8))
    
    # ── Sort results ──
    print("\n\n" + "=" * 70)
    print("  [4/5] RESULTS LEADERBOARD (no-SHAP LOOCV)")
    print("=" * 70)
    
    results.sort(key=lambda x: x[1])
    print(f"\n  {'Rank':>4s}  {'Config':40s}  {'LOOCV sMSE':>12s}  {'vs baseline':>12s}")
    for i, (name, smse) in enumerate(results):
        gap = ((smse / 0.008232) - 1) * 100
        marker = " ★" if i == 0 else ""
        print(f"  {i+1:4d}  {name:40s}  {smse:12.6f}  {gap:+10.1f}%{marker}")
    print(f"\n  v3 LB:  0.008124  |  v3 no-SHAP LOOCV:  0.008232")
    print(f"  Top-3:  0.006774  |  Gap to close:  {((0.008124/0.006774)-1)*100:.1f}%")
    
    # ════════════════════════════════════════════════════════════════════════
    #  GENERATE SUBMISSIONS for top approaches
    # ════════════════════════════════════════════════════════════════════════
    print("\n\n" + "=" * 70)
    print("  [5/5] GENERATING SUBMISSIONS")
    print("=" * 70)
    
    best_name, best_smse = results[0]
    print(f"\n  Best: {best_name} (LOOCV={best_smse:.6f})")
    
    # Generate for each promising approach
    for name, smse in results[:4]:  # Top 4
        # Determine config
        use_residual = "residual" in name
        use_shallow = "shallow" in name
        params = shallow_params if use_shallow else XGB_PARAMS
        
        if "combined" in name or "plus_physics" in name:
            X_tr, X_te = X_comb, X_comb_te
        elif "physics" in name:
            X_tr, X_te = X_phys, X_phys_te
        else:
            X_tr, X_te = X_v6, X_v6_te
        
        pm = pid_means if use_residual else None
        
        fname = f"submission_v10_{name}.csv"
        gen_submission(X_tr, y_dict, pids_tr, X_te, pids_te, test_df["id"],
                       fname, xgb_params=params, residual=use_residual,
                       pid_means_dict=pm)
        print(f"  ✓ {fname} (LOOCV={smse:.6f})")
        
        # Multi-seed version
        fname_ms = f"submission_v10_{name}_5seed.csv"
        gen_submission(X_tr, y_dict, pids_tr, X_te, pids_te, test_df["id"],
                       fname_ms, xgb_params=params, residual=use_residual,
                       pid_means_dict=pm, n_seeds=5, seeds=[42, 7, 2025, 123, 999])
        print(f"  ✓ {fname_ms}")
    
    # Blend best v10 with v3
    try:
        v3_sub = pd.read_csv("submission_v3_fixed_final.csv")
        best_sub = pd.read_csv(f"submission_v10_{results[0][0]}.csv")
        
        for alpha in [0.5, 0.3]:
            blend = v3_sub.copy()
            for col in ["scaled_angle", "scaled_depth", "scaled_left_right"]:
                blend[col] = np.clip(alpha * v3_sub[col] + (1 - alpha) * best_sub[col], 0, 1)
            bname = f"submission_v10_blend_{int(alpha*100)}v3_{int((1-alpha)*100)}best.csv"
            blend.to_csv(bname, index=False)
            print(f"  ✓ {bname}")
    except FileNotFoundError:
        pass
    
    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  Completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
