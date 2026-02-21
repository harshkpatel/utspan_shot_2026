#!/usr/bin/env python3
"""
17_v15_ensemble.py — SPL × UTSPAN 2026 Data Challenge
=======================================================
v15: Ridge+XGB Ensemble + Finger Joint Features

KEY DISCOVERIES:
  - 145 unused columns = ALL finger joints (both hands, 5 fingers, 4 joints each)
  - Finger positioning at release DIRECTLY controls ball spin, direction, arc
  - Right hand fingers = shooting hand grip and release mechanics
  - Left hand fingers = guide hand stability and departure timing

STRATEGY:
  1. Extract features from finger joint trajectories (right index/middle fingers
     are especially important — they're the last contact points with the ball)
  2. Ridge regression as complementary model (captures linear relationships
     that XGBoost may miss; much less prone to overfitting on small N)
  3. Optimal XGB+Ridge blending (different bias/variance tradeoffs)
  4. Blend with v13 submission for final submission

Usage:
  python3 17_v15_ensemble.py
"""

import json as json_lib
import sys
import time
import warnings
import importlib.util

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import LeaveOneOut
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.preprocessing import StandardScaler
from scipy import stats as sp_stats

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}

XGB_PARAMS = {
    "n_estimators": 500, "max_depth": 3, "learning_rate": 0.02,
    "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 10,
    "reg_alpha": 1.5, "reg_lambda": 5.0,
    "random_state": SEED, "n_jobs": -1, "verbosity": 0,
}

PID_PARAMS = {
    1: {"reg_alpha": 1.5, "reg_lambda": 5.0, "min_child_weight": 10},
    2: {"reg_alpha": 1.5, "reg_lambda": 5.0, "min_child_weight": 10},
    3: {"reg_alpha": 2.0, "reg_lambda": 6.0, "min_child_weight": 12},
    4: {"reg_alpha": 2.0, "reg_lambda": 6.0, "min_child_weight": 10},
    5: {"reg_alpha": 3.0, "reg_lambda": 8.0, "min_child_weight": 15},
}

PID_TARGET_PARAMS = {
    "angle": {
        1: {"max_depth": 2, "n_estimators": 300},
        2: {"max_depth": 3, "n_estimators": 400},
        3: {"max_depth": 2, "n_estimators": 300},
        4: {"max_depth": 3, "n_estimators": 500},
        5: {"max_depth": 4, "n_estimators": 500},
    },
    "depth": {
        1: {"max_depth": 3, "n_estimators": 500},
        2: {"max_depth": 3, "n_estimators": 500},
        3: {"max_depth": 2, "n_estimators": 400},
        4: {"max_depth": 3, "n_estimators": 500},
        5: {"max_depth": 4, "n_estimators": 600, "min_child_weight": 8},
    },
    "left_right": {
        1: {"max_depth": 3, "n_estimators": 500},
        2: {"max_depth": 3, "n_estimators": 500},
        3: {"max_depth": 2, "n_estimators": 400},
        4: {"max_depth": 3, "n_estimators": 500},
        5: {"max_depth": 4, "n_estimators": 600, "min_child_weight": 8},
    },
}

# ═══════════════════════════════════════════════════════════════════
#  FINGER JOINT FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════

# Right hand (shooting hand) finger joints — critical for release mechanics
RIGHT_FINGERS = {
    "index": "right_second_finger",
    "middle": "right_third_finger",
    "ring": "right_fourth_finger",
    "pinky": "right_fifth_finger",
    "thumb": "right_first_finger",
}

# Left hand (guide hand) finger joints
LEFT_FINGERS = {
    "index": "left_second_finger",
    "middle": "left_third_finger",
    "ring": "left_fourth_finger",
    "pinky": "left_fifth_finger",
    "thumb": "left_first_finger",
}

FINGER_JOINTS = ["mcp", "pip", "dip", "distal"]  # proximal to distal


def _get_finger_3d(ts_dict, finger_base, joint, i, frame):
    """Get 3D position of a finger joint at a specific frame."""
    # Handle thumb which uses ip instead of pip, and cmc instead of mcp
    if "first_finger" in finger_base:
        if joint == "mcp":
            joint = "mcp"
        elif joint == "pip":
            joint = "ip"
    
    col_x = f"{finger_base}_{joint}_x"
    col_y = f"{finger_base}_{joint}_y"
    col_z = f"{finger_base}_{joint}_z"
    
    if col_x not in ts_dict:
        return np.array([np.nan, np.nan, np.nan])
    
    n = len(ts_dict[col_x].iloc[i])
    f = min(frame, n - 1)
    return np.array([
        ts_dict[col_x].iloc[i][f],
        ts_dict[col_y].iloc[i][f],
        ts_dict[col_z].iloc[i][f],
    ])


def _release_frame_v15(ts_dict, i):
    """Detect release frame using wrist speed peak."""
    wy = ts_dict["right_wrist_y"].iloc[i]
    nf = len(wy)
    
    # Compute wrist speed
    wx = ts_dict["right_wrist_x"].iloc[i]
    wz = ts_dict["right_wrist_z"].iloc[i]
    dx = np.diff(wx)
    dy = np.diff(wy)
    dz = np.diff(wz)
    speed = np.sqrt(dx**2 + dy**2 + dz**2)
    
    # Smooth
    kernel = np.ones(5) / 5
    speed_smooth = np.convolve(speed, kernel, mode='same')
    
    # Search in middle portion (40%-80% of shot)
    search_start = int(nf * 0.4)
    search_end = int(nf * 0.8)
    
    rf_speed = search_start + int(np.nanargmax(speed_smooth[search_start:search_end]))
    
    # Also check Y peak
    rf_y = search_start + int(np.nanargmax(wy[search_start:search_end]))
    
    y_range = np.nanmax(wy) - np.nanmin(wy)
    if y_range > 0.5:
        rf = rf_y
    else:
        rf = rf_speed
    
    return max(5, min(rf, nf - 6))


def compute_finger_features(ts_dict, n_samples):
    """Extract features from finger joint trajectories.
    
    Key biomechanics features:
    1. Right index/middle fingertip spread at release (controls ball spin axis)
    2. Right finger curl angle (MCP→PIP→DIP angle = grip tightness)
    3. Right fingertip velocity at release (spin imparting speed)
    4. Right hand finger splay (spread of all fingers)
    5. Left hand finger departure timing (guide hand release)
    6. Finger symmetry/alignment in X-axis (lateral control)
    """
    features = {
        # Right hand (shooting) features
        "r_index_tip_x_at_release": [],
        "r_index_tip_y_at_release": [],
        "r_index_tip_z_at_release": [],
        "r_middle_tip_x_at_release": [],
        "r_middle_tip_y_at_release": [],
        "r_middle_tip_z_at_release": [],
        "r_index_middle_spread": [],          # X-Z distance between index & middle tips
        "r_index_curl_angle": [],              # Index finger curl (MCP-PIP-DIP angle)
        "r_middle_curl_angle": [],             # Middle finger curl
        "r_index_tip_speed_at_release": [],    # Index fingertip speed at release
        "r_middle_tip_speed_at_release": [],   # Middle fingertip speed
        "r_finger_splay": [],                  # Spread of all right finger tips
        "r_index_tip_vx_at_release": [],       # Lateral velocity of index tip
        "r_index_tip_vy_at_release": [],       # Vertical velocity of index tip
        "r_thumb_index_spread": [],            # Thumb-index spread at release
        "r_ring_pinky_spread": [],             # Ring-pinky spread
        "r_index_extension_rate": [],          # Index extension rate near release
        # Left hand (guide) features
        "l_index_tip_x_at_release": [],
        "l_finger_splay": [],
        "l_thumb_index_spread": [],
        "l_finger_departure_speed": [],        # Guide hand finger speed at release
    }
    
    for i in range(n_samples):
        rf = _release_frame_v15(ts_dict, i)
        nf = len(ts_dict["right_wrist_y"].iloc[i])
        
        # ── Right hand fingertip positions at release ──
        r_index_tip = _get_finger_3d(ts_dict, RIGHT_FINGERS["index"], "distal", i, rf)
        r_middle_tip = _get_finger_3d(ts_dict, RIGHT_FINGERS["middle"], "distal", i, rf)
        r_ring_tip = _get_finger_3d(ts_dict, RIGHT_FINGERS["ring"], "distal", i, rf)
        r_pinky_tip = _get_finger_3d(ts_dict, RIGHT_FINGERS["pinky"], "distal", i, rf)
        r_thumb_tip = _get_finger_3d(ts_dict, RIGHT_FINGERS["thumb"], "distal", i, rf)
        
        features["r_index_tip_x_at_release"].append(r_index_tip[0])
        features["r_index_tip_y_at_release"].append(r_index_tip[1])
        features["r_index_tip_z_at_release"].append(r_index_tip[2])
        features["r_middle_tip_x_at_release"].append(r_middle_tip[0])
        features["r_middle_tip_y_at_release"].append(r_middle_tip[1])
        features["r_middle_tip_z_at_release"].append(r_middle_tip[2])
        
        # ── Finger spreads ──
        if not (np.any(np.isnan(r_index_tip)) or np.any(np.isnan(r_middle_tip))):
            diff = r_index_tip - r_middle_tip
            features["r_index_middle_spread"].append(np.sqrt(diff[0]**2 + diff[2]**2))
        else:
            features["r_index_middle_spread"].append(np.nan)
        
        if not (np.any(np.isnan(r_thumb_tip)) or np.any(np.isnan(r_index_tip))):
            diff = r_thumb_tip - r_index_tip
            features["r_thumb_index_spread"].append(np.linalg.norm(diff))
        else:
            features["r_thumb_index_spread"].append(np.nan)
        
        if not (np.any(np.isnan(r_ring_tip)) or np.any(np.isnan(r_pinky_tip))):
            diff = r_ring_tip - r_pinky_tip
            features["r_ring_pinky_spread"].append(np.linalg.norm(diff))
        else:
            features["r_ring_pinky_spread"].append(np.nan)
        
        # ── Finger splay (total spread of all fingertips) ──
        tips = [r_index_tip, r_middle_tip, r_ring_tip, r_pinky_tip, r_thumb_tip]
        valid_tips = [t for t in tips if not np.any(np.isnan(t))]
        if len(valid_tips) >= 3:
            x_coords = [t[0] for t in valid_tips]
            z_coords = [t[2] for t in valid_tips]
            features["r_finger_splay"].append(
                (max(x_coords) - min(x_coords)) + (max(z_coords) - min(z_coords))
            )
        else:
            features["r_finger_splay"].append(np.nan)
        
        # ── Finger curl angles (MCP → PIP → DIP) ──
        for fname, fbase, curl_key in [
            ("index", RIGHT_FINGERS["index"], "r_index_curl_angle"),
            ("middle", RIGHT_FINGERS["middle"], "r_middle_curl_angle"),
        ]:
            mcp = _get_finger_3d(ts_dict, fbase, "mcp", i, rf)
            pip = _get_finger_3d(ts_dict, fbase, "pip", i, rf)
            dip = _get_finger_3d(ts_dict, fbase, "dip", i, rf)
            
            if not (np.any(np.isnan(mcp)) or np.any(np.isnan(pip)) or np.any(np.isnan(dip))):
                v1 = mcp - pip
                v2 = dip - pip
                cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
                features[curl_key].append(np.degrees(np.arccos(np.clip(cos_a, -1, 1))))
            else:
                features[curl_key].append(np.nan)
        
        # ── Fingertip velocities at release ──
        for fname, fbase, speed_key, vx_key, vy_key in [
            ("index", RIGHT_FINGERS["index"], "r_index_tip_speed_at_release",
             "r_index_tip_vx_at_release", "r_index_tip_vy_at_release"),
            ("middle", RIGHT_FINGERS["middle"], "r_middle_tip_speed_at_release", None, None),
        ]:
            tip_pre = _get_finger_3d(ts_dict, fbase, "distal", i, max(0, rf - 2))
            tip_post = _get_finger_3d(ts_dict, fbase, "distal", i, min(nf - 1, rf + 2))
            
            if not (np.any(np.isnan(tip_pre)) or np.any(np.isnan(tip_post))):
                vel = (tip_post - tip_pre) / 4.0  # 4 frames span
                features[speed_key].append(np.linalg.norm(vel))
                if vx_key:
                    features[vx_key].append(vel[0])  # lateral velocity
                if vy_key:
                    features[vy_key].append(vel[1])  # vertical velocity
            else:
                features[speed_key].append(np.nan)
                if vx_key:
                    features[vx_key].append(np.nan)
                if vy_key:
                    features[vy_key].append(np.nan)
        
        # ── Index finger extension rate (curl change near release) ──
        curl_angles_pre = []
        for t in range(max(0, rf - 5), rf):
            mcp = _get_finger_3d(ts_dict, RIGHT_FINGERS["index"], "mcp", i, t)
            pip = _get_finger_3d(ts_dict, RIGHT_FINGERS["index"], "pip", i, t)
            dip = _get_finger_3d(ts_dict, RIGHT_FINGERS["index"], "dip", i, t)
            if not (np.any(np.isnan(mcp)) or np.any(np.isnan(pip)) or np.any(np.isnan(dip))):
                v1 = mcp - pip
                v2 = dip - pip
                cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
                curl_angles_pre.append(np.degrees(np.arccos(np.clip(cos_a, -1, 1))))
        
        if len(curl_angles_pre) >= 2:
            features["r_index_extension_rate"].append(curl_angles_pre[-1] - curl_angles_pre[0])
        else:
            features["r_index_extension_rate"].append(np.nan)
        
        # ── Left hand (guide) features ──
        l_index_tip = _get_finger_3d(ts_dict, LEFT_FINGERS["index"], "distal", i, rf)
        l_middle_tip = _get_finger_3d(ts_dict, LEFT_FINGERS["middle"], "distal", i, rf)
        l_ring_tip = _get_finger_3d(ts_dict, LEFT_FINGERS["ring"], "distal", i, rf)
        l_pinky_tip = _get_finger_3d(ts_dict, LEFT_FINGERS["pinky"], "distal", i, rf)
        l_thumb_tip = _get_finger_3d(ts_dict, LEFT_FINGERS["thumb"], "distal", i, rf)
        
        features["l_index_tip_x_at_release"].append(l_index_tip[0])
        
        l_tips = [l_index_tip, l_middle_tip, l_ring_tip, l_pinky_tip, l_thumb_tip]
        valid_l_tips = [t for t in l_tips if not np.any(np.isnan(t))]
        if len(valid_l_tips) >= 3:
            x_coords = [t[0] for t in valid_l_tips]
            z_coords = [t[2] for t in valid_l_tips]
            features["l_finger_splay"].append(
                (max(x_coords) - min(x_coords)) + (max(z_coords) - min(z_coords))
            )
        else:
            features["l_finger_splay"].append(np.nan)
        
        if not (np.any(np.isnan(l_thumb_tip)) or np.any(np.isnan(l_index_tip))):
            features["l_thumb_index_spread"].append(np.linalg.norm(l_thumb_tip - l_index_tip))
        else:
            features["l_thumb_index_spread"].append(np.nan)
        
        # Guide hand finger speed at release
        l_index_pre = _get_finger_3d(ts_dict, LEFT_FINGERS["index"], "distal", i, max(0, rf - 2))
        l_index_post = _get_finger_3d(ts_dict, LEFT_FINGERS["index"], "distal", i, min(nf - 1, rf + 2))
        if not (np.any(np.isnan(l_index_pre)) or np.any(np.isnan(l_index_post))):
            features["l_finger_departure_speed"].append(
                np.linalg.norm((l_index_post - l_index_pre) / 4.0))
        else:
            features["l_finger_departure_speed"].append(np.nan)
    
    return pd.DataFrame(features)


# ═══════════════════════════════════════════════════════════════════
#  METRIC AND EVALUATION
# ═══════════════════════════════════════════════════════════════════

def compute_lb_metric(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


def loocv_xgb(X, y, pids, target, use_pid_params=False):
    """Per-PID LOO CV with XGBoost."""
    unique_pids = sorted(np.unique(pids))
    oof = np.zeros(len(y))

    for pid in unique_pids:
        mask = pids == pid
        X_pid = X[mask].copy()
        y_pid = y[mask].copy()
        med = np.nanmedian(X_pid, axis=0)
        X_pid = np.where(np.isnan(X_pid), med[np.newaxis, :], X_pid)
        X_pid = np.where(np.isinf(X_pid), 0, X_pid)

        loo = LeaveOneOut()
        for tr, val in loo.split(X_pid):
            params = XGB_PARAMS.copy()
            if use_pid_params:
                params.update(PID_PARAMS.get(pid, {}))
                if target in PID_TARGET_PARAMS and pid in PID_TARGET_PARAMS[target]:
                    params.update(PID_TARGET_PARAMS[target][pid])
            m = xgb.XGBRegressor(**params)
            m.fit(X_pid[tr], y_pid[tr])
            oof[np.where(mask)[0][val]] = m.predict(X_pid[val])

    return compute_lb_metric(y, oof, target), oof


def loocv_ridge(X, y, pids, target, alpha=10.0):
    """Per-PID LOO CV with Ridge regression (L2 regularized linear model)."""
    unique_pids = sorted(np.unique(pids))
    oof = np.zeros(len(y))

    for pid in unique_pids:
        mask = pids == pid
        X_pid = X[mask].copy()
        y_pid = y[mask].copy()

        med = np.nanmedian(X_pid, axis=0)
        X_pid = np.where(np.isnan(X_pid), med[np.newaxis, :], X_pid)
        X_pid = np.where(np.isinf(X_pid), 0, X_pid)

        loo = LeaveOneOut()
        for tr, val in loo.split(X_pid):
            scaler = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_pid[tr])
            X_val_sc = scaler.transform(X_pid[val])

            m = Ridge(alpha=alpha, random_state=SEED)
            m.fit(X_tr_sc, y_pid[tr])
            oof[np.where(mask)[0][val]] = m.predict(X_val_sc)

    return compute_lb_metric(y, oof, target), oof


def loocv_elasticnet(X, y, pids, target, alpha=1.0, l1_ratio=0.5):
    """Per-PID LOO CV with ElasticNet."""
    unique_pids = sorted(np.unique(pids))
    oof = np.zeros(len(y))

    for pid in unique_pids:
        mask = pids == pid
        X_pid = X[mask].copy()
        y_pid = y[mask].copy()
        med = np.nanmedian(X_pid, axis=0)
        X_pid = np.where(np.isnan(X_pid), med[np.newaxis, :], X_pid)
        X_pid = np.where(np.isinf(X_pid), 0, X_pid)

        loo = LeaveOneOut()
        for tr, val in loo.split(X_pid):
            scaler = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_pid[tr])
            X_val_sc = scaler.transform(X_pid[val])
            m = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=SEED, max_iter=5000)
            m.fit(X_tr_sc, y_pid[tr])
            oof[np.where(mask)[0][val]] = m.predict(X_val_sc)

    return compute_lb_metric(y, oof, target), oof


def apply_optimal_shrinkage(oof, y, pids, target):
    unique_pids = sorted(np.unique(pids))
    base_smse = compute_lb_metric(y, oof, target)
    best_alpha = 0
    best_smse = base_smse

    for alpha in np.arange(0, 0.6, 0.02):
        shrunk = oof.copy()
        for pid in unique_pids:
            mask = pids == pid
            indices = np.where(mask)[0]
            for idx in indices:
                others = y[mask & (np.arange(len(y)) != idx)]
                pid_mean = np.mean(others)
                shrunk[idx] = (1 - alpha) * oof[idx] + alpha * pid_mean
        s = compute_lb_metric(y, shrunk, target)
        if s < best_smse:
            best_smse = s
            best_alpha = alpha

    return best_smse, best_alpha


def optimal_blend(oof_a, oof_b, y, pids, target):
    """Find optimal blend weight between two OOF prediction sets."""
    best_w = 0
    best_smse = compute_lb_metric(y, oof_a, target)

    for w in np.arange(0, 1.01, 0.05):
        blended = w * oof_a + (1 - w) * oof_b
        s = compute_lb_metric(y, blended, target)
        if s < best_smse:
            best_smse = s
            best_w = w

    return best_smse, best_w


def generate_test_preds_xgb(X, y, pids, X_test, pids_te, target,
                            use_pid_params=False, shrinkage_alpha=0):
    lo, hi = SCALER_INFO[target]
    preds = np.zeros(len(pids_te))

    for pid in sorted(np.unique(pids_te)):
        mask_tr = pids == pid
        mask_te = pids_te == pid
        X_pid_tr = X[mask_tr].copy()
        y_pid_tr = y[mask_tr].copy()
        X_pid_te = X_test[mask_te].copy()

        med = np.nanmedian(X_pid_tr, axis=0)
        X_pid_tr = np.where(np.isnan(X_pid_tr), med[np.newaxis, :], X_pid_tr)
        X_pid_tr = np.where(np.isinf(X_pid_tr), 0, X_pid_tr)
        X_pid_te = np.where(np.isnan(X_pid_te), med[np.newaxis, :], X_pid_te)
        X_pid_te = np.where(np.isinf(X_pid_te), 0, X_pid_te)

        params = XGB_PARAMS.copy()
        if use_pid_params:
            params.update(PID_PARAMS.get(pid, {}))
            if target in PID_TARGET_PARAMS and pid in PID_TARGET_PARAMS[target]:
                params.update(PID_TARGET_PARAMS[target][pid])

        m = xgb.XGBRegressor(**params)
        m.fit(X_pid_tr, y_pid_tr)
        raw = m.predict(X_pid_te)
        pid_mean = np.mean(y_pid_tr)
        preds[mask_te] = (1 - shrinkage_alpha) * raw + shrinkage_alpha * pid_mean

    return np.clip((preds - lo) / (hi - lo), 0, 1)


def generate_test_preds_ridge(X, y, pids, X_test, pids_te, target,
                              ridge_alpha=10.0, shrinkage_alpha=0):
    lo, hi = SCALER_INFO[target]
    preds = np.zeros(len(pids_te))

    for pid in sorted(np.unique(pids_te)):
        mask_tr = pids == pid
        mask_te = pids_te == pid
        X_pid_tr = X[mask_tr].copy()
        y_pid_tr = y[mask_tr].copy()
        X_pid_te = X_test[mask_te].copy()

        med = np.nanmedian(X_pid_tr, axis=0)
        X_pid_tr = np.where(np.isnan(X_pid_tr), med[np.newaxis, :], X_pid_tr)
        X_pid_tr = np.where(np.isinf(X_pid_tr), 0, X_pid_tr)
        X_pid_te = np.where(np.isnan(X_pid_te), med[np.newaxis, :], X_pid_te)
        X_pid_te = np.where(np.isinf(X_pid_te), 0, X_pid_te)

        scaler = StandardScaler()
        X_pid_tr_sc = scaler.fit_transform(X_pid_tr)
        X_pid_te_sc = scaler.transform(X_pid_te)

        m = Ridge(alpha=ridge_alpha, random_state=SEED)
        m.fit(X_pid_tr_sc, y_pid_tr)
        raw = m.predict(X_pid_te_sc)
        pid_mean = np.mean(y_pid_tr)
        preds[mask_te] = (1 - shrinkage_alpha) * raw + shrinkage_alpha * pid_mean

    return np.clip((preds - lo) / (hi - lo), 0, 1)


def main():
    t_start = time.time()
    print("=" * 70)
    print("  v15: RIDGE+XGB ENSEMBLE + FINGER JOINT FEATURES")
    print("=" * 70)

    # ── Load data ──
    print("\n[1/7] Loading data...")
    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")
    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}

    # ── Build v13 features ──
    print("\n[2/7] Building v13 base features...")
    ESSENTIAL_PARTS = [
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle",
        "left_heel", "right_heel", "left_thumb", "left_pinky",
        "right_thumb", "right_pinky", "mid_hip", "neck", "nose",
    ]
    KEYPOINT_COLS = [f"{p}_{a}" for p in ESSENTIAL_PARTS for a in ["x", "y", "z"]]

    ts_tr, ts_te = {}, {}
    for col in KEYPOINT_COLS:
        if col in train_df.columns:
            ts_tr[col] = train_df[col].apply(
                lambda v: np.array(json_lib.loads(v.replace("nan", "null")), dtype=float))
        if col in test_df.columns:
            ts_te[col] = test_df[col].apply(
                lambda v: np.array(json_lib.loads(v.replace("nan", "null")), dtype=float))

    v6 = importlib.util.module_from_spec(
        importlib.util.spec_from_file_location("v6", "07_v6_stacking_pipeline.py"))
    importlib.util.spec_from_file_location("v6", "07_v6_stacking_pipeline.py").loader.exec_module(v6)
    X_train_df = v6.build_features(train_df, ts_tr, train_df["participant_id"], "train")
    X_test_df = v6.build_features(test_df, ts_te, test_df["participant_id"], "test")

    print(f"  Base features: {X_train_df.shape[1]}")

    # ── Build finger joint features ──
    print("\n[3/7] Building finger joint features...")
    # Parse finger joint time series
    FINGER_PARTS = []
    for hand_dict in [RIGHT_FINGERS, LEFT_FINGERS]:
        for finger_name, finger_base in hand_dict.items():
            for joint in ["mcp", "pip", "dip", "distal"]:
                # Handle thumb special joints
                if "first_finger" in finger_base:
                    if joint == "mcp":
                        joint_actual = "mcp"
                    elif joint == "pip":
                        joint_actual = "ip"
                    else:
                        joint_actual = joint
                else:
                    joint_actual = joint
                for axis in ["x", "y", "z"]:
                    col = f"{finger_base}_{joint_actual}_{axis}"
                    FINGER_PARTS.append(col)
    
    FINGER_PARTS = list(set(FINGER_PARTS))  # deduplicate
    
    ts_finger_tr, ts_finger_te = {}, {}
    for col in FINGER_PARTS:
        if col in train_df.columns:
            ts_finger_tr[col] = train_df[col].apply(
                lambda v: np.array(json_lib.loads(v.replace("nan", "null")), dtype=float))
        if col in test_df.columns:
            ts_finger_te[col] = test_df[col].apply(
                lambda v: np.array(json_lib.loads(v.replace("nan", "null")), dtype=float))
    
    # Merge finger ts with existing ts (need wrist for release frame detection)
    ts_finger_tr.update(ts_tr)
    ts_finger_te.update(ts_te)
    
    t0 = time.time()
    finger_tr = compute_finger_features(ts_finger_tr, len(train_df))
    finger_te = compute_finger_features(ts_finger_te, len(test_df))
    print(f"  Finger features: {finger_tr.shape[1]} ({time.time()-t0:.1f}s)")
    
    # Check NaN rates
    for col in finger_tr.columns:
        nan_pct = finger_tr[col].isna().mean() * 100
        if nan_pct > 0:
            print(f"    {col}: {nan_pct:.0f}% NaN")
    
    # ── Combine all features ──
    X_full_tr = pd.concat([X_train_df, finger_tr], axis=1)
    X_full_te = pd.concat([X_test_df, finger_te], axis=1)
    
    # Remove any duplicates
    dup_cols = X_full_tr.columns[X_full_tr.columns.duplicated()]
    if len(dup_cols) > 0:
        print(f"  Removing {len(dup_cols)} duplicate columns")
        X_full_tr = X_full_tr.loc[:, ~X_full_tr.columns.duplicated()]
        X_full_te = X_full_te.loc[:, ~X_full_te.columns.duplicated()]
    
    X = X_full_tr.values.astype(np.float64)
    X_test_vals = X_full_te.values.astype(np.float64)
    feat_names = list(X_full_tr.columns)
    
    # Also keep v13 features (without fingers) for comparison
    X_v13 = X_train_df.values.astype(np.float64)
    X_test_v13 = X_test_df.values.astype(np.float64)
    
    print(f"  Total features: {len(feat_names)}")

    # ════════════════════════════════════════════════════════════════════════
    #  EXPERIMENTS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [4/7] RUNNING EXPERIMENTS")
    print("=" * 70)

    results = {}

    # ── A: v13 baseline (confirm) ──
    print("\n  ── A: v13 XGB Baseline (1056 features) ──")
    smses_a = {}
    oof_xgb_v13 = {}
    for target in TARGET_COLS:
        s, o = loocv_xgb(X_v13, y_dict[target], pids_tr, target)
        smses_a[target] = s
        oof_xgb_v13[target] = o
        print(f"    {target:12s}: sMSE = {s:.6f}")
    avg_a = np.mean(list(smses_a.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_a:.6f}")
    results["A: v13 XGB"] = avg_a

    # ── B: v15 XGB (with finger features) ──
    print("\n  ── B: v15 XGB (v13 + finger features) ──")
    smses_b = {}
    oof_xgb_v15 = {}
    for target in TARGET_COLS:
        s, o = loocv_xgb(X, y_dict[target], pids_tr, target)
        smses_b[target] = s
        oof_xgb_v15[target] = o
        print(f"    {target:12s}: sMSE = {s:.6f}")
    avg_b = np.mean(list(smses_b.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_b:.6f}")
    results["B: v15 XGB"] = avg_b

    # ── C: Ridge regression on v13 features ──
    print("\n  ── C: Ridge on v13 features ──")
    best_ridge_alpha = {}
    oof_ridge_v13 = {}
    for target in TARGET_COLS:
        best_s = 999
        best_a = 10
        best_o = None
        for ridge_a in [0.1, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0, 1000.0]:
            s, o = loocv_ridge(X_v13, y_dict[target], pids_tr, target, alpha=ridge_a)
            if s < best_s:
                best_s = s
                best_a = ridge_a
                best_o = o
        oof_ridge_v13[target] = best_o
        best_ridge_alpha[target] = best_a
        print(f"    {target:12s}: sMSE = {best_s:.6f} (α={best_a})")
    avg_c = np.mean([compute_lb_metric(y_dict[t], oof_ridge_v13[t], t) for t in TARGET_COLS])
    print(f"    {'AVERAGE':12s}: sMSE = {avg_c:.6f}")
    results["C: Ridge v13"] = avg_c

    # ── D: Ridge on v15 features ──
    print("\n  ── D: Ridge on v15 features (with fingers) ──")
    best_ridge_alpha_v15 = {}
    oof_ridge_v15 = {}
    for target in TARGET_COLS:
        best_s = 999
        best_a = 10
        best_o = None
        for ridge_a in [0.1, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0, 1000.0]:
            s, o = loocv_ridge(X, y_dict[target], pids_tr, target, alpha=ridge_a)
            if s < best_s:
                best_s = s
                best_a = ridge_a
                best_o = o
        oof_ridge_v15[target] = best_o
        best_ridge_alpha_v15[target] = best_a
        print(f"    {target:12s}: sMSE = {best_s:.6f} (α={best_a})")
    avg_d = np.mean([compute_lb_metric(y_dict[t], oof_ridge_v15[t], t) for t in TARGET_COLS])
    print(f"    {'AVERAGE':12s}: sMSE = {avg_d:.6f}")
    results["D: Ridge v15"] = avg_d

    # ── E: ElasticNet on v15 features ──
    print("\n  ── E: ElasticNet on v15 features ──")
    oof_enet = {}
    best_enet_params = {}
    for target in TARGET_COLS:
        best_s = 999
        best_params = (1.0, 0.5)
        best_o = None
        for en_alpha in [0.01, 0.1, 0.5, 1.0, 5.0]:
            for l1_ratio in [0.1, 0.3, 0.5, 0.7, 0.9]:
                s, o = loocv_elasticnet(X, y_dict[target], pids_tr, target,
                                        alpha=en_alpha, l1_ratio=l1_ratio)
                if s < best_s:
                    best_s = s
                    best_params = (en_alpha, l1_ratio)
                    best_o = o
        oof_enet[target] = best_o
        best_enet_params[target] = best_params
        print(f"    {target:12s}: sMSE = {best_s:.6f} (α={best_params[0]}, l1={best_params[1]})")
    avg_e = np.mean([compute_lb_metric(y_dict[t], oof_enet[t], t) for t in TARGET_COLS])
    print(f"    {'AVERAGE':12s}: sMSE = {avg_e:.6f}")
    results["E: ElasticNet"] = avg_e

    # ── F: XGB + Ridge ensemble (optimal blend) ──
    print("\n  ── F: XGB + Ridge Ensemble (v15 features) ──")
    smses_f = {}
    blend_weights = {}
    oof_ensemble = {}
    for target in TARGET_COLS:
        # Blend XGB v15 with Ridge v15
        s, w = optimal_blend(oof_xgb_v15[target], oof_ridge_v15[target],
                            y_dict[target], pids_tr, target)
        smses_f[target] = s
        blend_weights[target] = w
        oof_ensemble[target] = w * oof_xgb_v15[target] + (1 - w) * oof_ridge_v15[target]
        print(f"    {target:12s}: sMSE = {s:.6f} (XGB={w:.0%}, Ridge={1-w:.0%})")
    avg_f = np.mean(list(smses_f.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_f:.6f}")
    results["F: XGB+Ridge blend"] = avg_f

    # ── F2: Ensemble + shrinkage ──
    print("\n  ── F2: XGB+Ridge Ensemble + Shrinkage ──")
    smses_f2 = {}
    alphas_f2 = {}
    for target in TARGET_COLS:
        s, alpha = apply_optimal_shrinkage(oof_ensemble[target], y_dict[target], pids_tr, target)
        smses_f2[target] = s
        alphas_f2[target] = alpha
        print(f"    {target:12s}: sMSE = {s:.6f} (shrink α={alpha:.2f})")
    avg_f2 = np.mean(list(smses_f2.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_f2:.6f}")
    results["F2: XGB+Ridge+shrink"] = avg_f2

    # ── G: XGB v13 + Ridge v13 ensemble (without finger features) ──
    print("\n  ── G: XGB + Ridge Ensemble (v13 features only) ──")
    smses_g = {}
    blend_weights_g = {}
    oof_ens_v13 = {}
    for target in TARGET_COLS:
        s, w = optimal_blend(oof_xgb_v13[target], oof_ridge_v13[target],
                            y_dict[target], pids_tr, target)
        smses_g[target] = s
        blend_weights_g[target] = w
        oof_ens_v13[target] = w * oof_xgb_v13[target] + (1 - w) * oof_ridge_v13[target]
        print(f"    {target:12s}: sMSE = {s:.6f} (XGB={w:.0%}, Ridge={1-w:.0%})")
    avg_g = np.mean(list(smses_g.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_g:.6f}")
    results["G: XGB+Ridge v13"] = avg_g

    # ── G2: v13 Ensemble + shrinkage ──
    print("\n  ── G2: XGB+Ridge v13 + Shrinkage ──")
    smses_g2 = {}
    alphas_g2 = {}
    for target in TARGET_COLS:
        s, alpha = apply_optimal_shrinkage(oof_ens_v13[target], y_dict[target], pids_tr, target)
        smses_g2[target] = s
        alphas_g2[target] = alpha
        print(f"    {target:12s}: sMSE = {s:.6f} (shrink α={alpha:.2f})")
    avg_g2 = np.mean(list(smses_g2.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_g2:.6f}")
    results["G2: XGB+Ridge v13+s"] = avg_g2

    # ── H: Triple blend: XGB v15 + Ridge v15 + ElasticNet v15 ──
    print("\n  ── H: Triple Ensemble (XGB + Ridge + ElasticNet) ──")
    smses_h = {}
    for target in TARGET_COLS:
        best_s = 999
        best_w = (0.5, 0.3, 0.2)
        for w1 in np.arange(0, 1.01, 0.1):
            for w2 in np.arange(0, 1.01 - w1, 0.1):
                w3 = 1 - w1 - w2
                blended = (w1 * oof_xgb_v15[target] +
                          w2 * oof_ridge_v15[target] +
                          w3 * oof_enet[target])
                s = compute_lb_metric(y_dict[target], blended, target)
                if s < best_s:
                    best_s = s
                    best_w = (w1, w2, w3)
        smses_h[target] = best_s
        print(f"    {target:12s}: sMSE = {best_s:.6f} (XGB={best_w[0]:.0%}, Ridge={best_w[1]:.0%}, EN={best_w[2]:.0%})")
    avg_h = np.mean(list(smses_h.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_h:.6f}")
    results["H: Triple blend"] = avg_h

    # ════════════════════════════════════════════════════════════════════════
    #  SUMMARY
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [5/7] RESULTS SUMMARY")
    print("=" * 70)

    ref_v6 = 0.008232
    ref_v13_lb = 0.008043

    print(f"\n  {'Experiment':<25s}  {'sMSE':>10s}  {'vs v6':>10s}")
    print(f"  {'-'*25}  {'-'*10}  {'-'*10}")
    for name, avg in sorted(results.items(), key=lambda x: x[1]):
        delta = (avg / ref_v6 - 1) * 100
        marker = " 🏆" if avg == min(results.values()) else ""
        print(f"  {name:<25s}  {avg:10.6f}  {delta:+9.2f}%{marker}")

    print(f"\n  v13 LB:   {ref_v13_lb}")
    print(f"  Top-3 LB: 0.006774")

    # ════════════════════════════════════════════════════════════════════════
    #  GENERATE SUBMISSIONS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [6/7] GENERATING SUBMISSIONS")
    print("=" * 70)

    template = pd.read_csv("submission.csv")

    # 1. Best XGB v15 + shrinkage
    print("\n  Generating XGB v15 + shrinkage...")
    xgb_preds = {}
    for target in TARGET_COLS:
        s, alpha = apply_optimal_shrinkage(oof_xgb_v15[target], y_dict[target], pids_tr, target)
        xgb_preds[target] = generate_test_preds_xgb(
            X, y_dict[target], pids_tr, X_test_vals, pids_te, target,
            shrinkage_alpha=alpha)
    sub1 = pd.DataFrame({
        "id": template["id"].values,
        "scaled_angle": xgb_preds["angle"],
        "scaled_depth": xgb_preds["depth"],
        "scaled_left_right": xgb_preds["left_right"],
    })
    sub1.to_csv("submission_v15_xgb.csv", index=False)
    print("  ✓ submission_v15_xgb.csv")

    # 2. Ridge v15
    print("\n  Generating Ridge v15...")
    ridge_preds = {}
    for target in TARGET_COLS:
        ridge_preds[target] = generate_test_preds_ridge(
            X, y_dict[target], pids_tr, X_test_vals, pids_te, target,
            ridge_alpha=best_ridge_alpha_v15[target])
    sub2 = pd.DataFrame({
        "id": template["id"].values,
        "scaled_angle": ridge_preds["angle"],
        "scaled_depth": ridge_preds["depth"],
        "scaled_left_right": ridge_preds["left_right"],
    })
    sub2.to_csv("submission_v15_ridge.csv", index=False)
    print("  ✓ submission_v15_ridge.csv")

    # 3. XGB+Ridge blend (per-target optimal weights)
    print("\n  Generating XGB+Ridge blend...")
    sub3 = pd.DataFrame({"id": template["id"].values})
    for target in TARGET_COLS:
        col = f"scaled_{target}"
        w = blend_weights.get(target, 0.7)
        sub3[col] = w * xgb_preds[target] + (1 - w) * ridge_preds[target]
    sub3.to_csv("submission_v15_ensemble.csv", index=False)
    print("  ✓ submission_v15_ensemble.csv")

    # 4. v13 XGB + v13 Ridge blend
    print("\n  Generating v13 XGB+Ridge blend...")
    xgb_v13_preds = {}
    ridge_v13_preds = {}
    for target in TARGET_COLS:
        s, alpha = apply_optimal_shrinkage(oof_xgb_v13[target], y_dict[target], pids_tr, target)
        xgb_v13_preds[target] = generate_test_preds_xgb(
            X_v13, y_dict[target], pids_tr, X_test_v13, pids_te, target,
            shrinkage_alpha=alpha)
        ridge_v13_preds[target] = generate_test_preds_ridge(
            X_v13, y_dict[target], pids_tr, X_test_v13, pids_te, target,
            ridge_alpha=best_ridge_alpha[target])
    
    sub4 = pd.DataFrame({"id": template["id"].values})
    for target in TARGET_COLS:
        col = f"scaled_{target}"
        w = blend_weights_g.get(target, 0.7)
        sub4[col] = w * xgb_v13_preds[target] + (1 - w) * ridge_v13_preds[target]
    sub4.to_csv("submission_v15_v13ensemble.csv", index=False)
    print("  ✓ submission_v15_v13ensemble.csv")

    # ════════════════════════════════════════════════════════════════════════
    #  BLENDING WITH PREVIOUS BEST
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [7/7] BLENDING WITH PREVIOUS SUBMISSIONS")
    print("=" * 70)

    try:
        v13 = pd.read_csv("submission_v13_biomechanics.csv")
        
        # Blend v15 ensemble with v13
        for pct in [0.3, 0.4, 0.5, 0.6]:
            blend = pd.DataFrame({"id": template["id"].values})
            for col in ["scaled_angle", "scaled_depth", "scaled_left_right"]:
                blend[col] = pct * sub3[col] + (1 - pct) * v13[col]
            fname = f"submission_v15_v13mix{int(pct*100)}.csv"
            blend.to_csv(fname, index=False)
            print(f"  ✓ {fname}")

        # Blend v13 ensemble with v13 standalone
        for pct in [0.3, 0.4, 0.5, 0.6]:
            blend = pd.DataFrame({"id": template["id"].values})
            for col in ["scaled_angle", "scaled_depth", "scaled_left_right"]:
                blend[col] = pct * sub4[col] + (1 - pct) * v13[col]
            fname = f"submission_v15_v13ens_v13mix{int(pct*100)}.csv"
            blend.to_csv(fname, index=False)
            print(f"  ✓ {fname}")

    except FileNotFoundError:
        print("  ⚠ Previous submissions not found")

    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  Completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
