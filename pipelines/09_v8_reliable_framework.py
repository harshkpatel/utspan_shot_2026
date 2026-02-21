#!/usr/bin/env python3
"""
09_v8_reliable_framework.py — SPL × UTSPAN 2026 Data Challenge
===============================================================
v8: Reliable Testing Framework

Key differences from v3-v7:
  1. LOOCV (Leave-One-Out CV) — most reliable CV for tiny datasets
  2. Manually-chosen biomechanical features (10-15, not 1015)
  3. Multiple model comparison: Ridge, ElasticNet, XGBoost (extreme reg)
  4. Global model (345 samples) vs per-PID (66 samples) comparison
  5. Correlates LOOCV score with known LB scores to validate framework

Usage:
  python3 09_v8_reliable_framework.py
"""

import json as json_lib
import warnings
import time
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, ElasticNet, Lasso
from sklearn.model_selection import LeaveOneOut, KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# ════════════════════════════════════════════════════════════════════════════
#  1. CONFIG
# ════════════════════════════════════════════════════════════════════════════
TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}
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


# ════════════════════════════════════════════════════════════════════════════
#  2. DATA LOADING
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


# ════════════════════════════════════════════════════════════════════════════
#  3. CORE HELPER FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════
def _get_3d(ts_dict, joint, i, frame):
    n = len(ts_dict[f"{joint}_x"].iloc[i])
    f = min(frame, n - 1)
    return np.array([
        ts_dict[f"{joint}_x"].iloc[i][f],
        ts_dict[f"{joint}_y"].iloc[i][f],
        ts_dict[f"{joint}_z"].iloc[i][f],
    ])

def _speed_3d(ts_dict, joint, i):
    x = ts_dict[f"{joint}_x"].iloc[i]
    y = ts_dict[f"{joint}_y"].iloc[i]
    z = ts_dict[f"{joint}_z"].iloc[i]
    dx = np.diff(x); dy = np.diff(y); dz = np.diff(z)
    return np.sqrt(dx**2 + dy**2 + dz**2)

def _release_frame(ts_dict, i):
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
    ba = a - b; bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-10)
    return np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))


# ════════════════════════════════════════════════════════════════════════════
#  4. HANDPICKED BIOMECHANICAL FEATURES
# ════════════════════════════════════════════════════════════════════════════
def build_biomech_features(df, ts_dict):
    """Build a small set of causally-motivated biomechanical features.
    
    Each feature is chosen because physics says it should matter:
    - Release mechanics → angle, depth
    - Lateral alignment → left_right
    - Stability → all targets
    """
    n = len(df)
    features = {}
    
    for i in range(n):
        rf = _release_frame(ts_dict, i)
        nf = len(ts_dict["right_wrist_y"].iloc[i])
        
        # ── Release mechanics (→ angle, depth) ──
        # 1. Release height
        wy = ts_dict["right_wrist_y"].iloc[i]
        if i == 0:
            features["release_height"] = []
            features["release_frame_pct"] = []
            features["wrist_speed_at_release"] = []
            features["wrist_vy_at_release"] = []
            features["wrist_vx_at_release"] = []
            features["wrist_vz_at_release"] = []
            features["r_elbow_angle_release"] = []
            features["r_shoulder_angle_release"] = []
            features["r_knee_angle_release"] = []
            features["trunk_lean_release"] = []
            features["rim_dist_at_release"] = []
            features["rim_lateral_offset"] = []
            features["rim_height_deficit"] = []
            features["rim_aiming_angle_horiz"] = []
            features["shooting_plane_alignment"] = []
            features["shoulder_y_diff_release"] = []
            features["wrist_above_head"] = []
            features["hip_z_sway"] = []
            features["nose_z_range"] = []
            features["foot_z_distance"] = []
            features["wrist_y_range"] = []
            features["wrist_z_at_release"] = []
            features["elbow_extension_rate"] = []
            features["knee_extension_speed"] = []
            features["follow_through_height"] = []
            features["wrist_speed_max"] = []
            features["r_hip_angle_release"] = []
            features["shoulder_width"] = []
        
        features["release_height"].append(wy[min(rf, nf-1)])
        features["release_frame_pct"].append(rf / nf)
        
        # 2. Wrist speed at release
        speed = _speed_3d(ts_dict, "right_wrist", i)
        rf_s = min(rf, len(speed) - 1)
        features["wrist_speed_at_release"].append(speed[rf_s])
        features["wrist_speed_max"].append(np.nanmax(speed))
        
        # 3. Wrist velocity components at release
        vx = np.gradient(ts_dict["right_wrist_x"].iloc[i])
        vy = np.gradient(ts_dict["right_wrist_y"].iloc[i])
        vz = np.gradient(ts_dict["right_wrist_z"].iloc[i])
        features["wrist_vx_at_release"].append(vx[min(rf, nf-1)])
        features["wrist_vy_at_release"].append(vy[min(rf, nf-1)])
        features["wrist_vz_at_release"].append(vz[min(rf, nf-1)])
        
        # 4. Wrist Y range (how much the wrist moves vertically)
        features["wrist_y_range"].append(np.nanmax(wy) - np.nanmin(wy))
        
        # 5. Wrist Z at release (lateral position)
        features["wrist_z_at_release"].append(
            ts_dict["right_wrist_z"].iloc[i][min(rf, nf-1)])
        
        # ── Joint angles at release ──
        # 6. Elbow angle
        s = _get_3d(ts_dict, "right_shoulder", i, rf)
        e = _get_3d(ts_dict, "right_elbow", i, rf)
        w = _get_3d(ts_dict, "right_wrist", i, rf)
        features["r_elbow_angle_release"].append(joint_angle_3d(s, e, w))
        
        # 7. Shoulder angle
        neck = _get_3d(ts_dict, "neck", i, rf)
        features["r_shoulder_angle_release"].append(joint_angle_3d(neck, s, e))
        
        # 8. Knee angle
        hip = _get_3d(ts_dict, "right_hip", i, rf)
        knee = _get_3d(ts_dict, "right_knee", i, rf)
        ankle = _get_3d(ts_dict, "right_ankle", i, rf)
        features["r_knee_angle_release"].append(joint_angle_3d(hip, knee, ankle))
        
        # 9. Hip angle
        features["r_hip_angle_release"].append(joint_angle_3d(s, hip, knee))
        
        # 10. Trunk lean (neck to mid_hip angle from vertical)
        mid_hip = _get_3d(ts_dict, "mid_hip", i, rf)
        trunk_vec = neck - mid_hip
        vertical = np.array([0, 1, 0])
        cos_trunk = np.dot(trunk_vec, vertical) / (np.linalg.norm(trunk_vec) + 1e-10)
        features["trunk_lean_release"].append(np.degrees(np.arccos(np.clip(cos_trunk, -1, 1))))
        
        # ── Rim geometry (→ all targets) ──
        wrist_release = w
        diff = wrist_release - RIM_CENTER
        features["rim_dist_at_release"].append(np.linalg.norm(diff))
        features["rim_lateral_offset"].append(diff[2])  # Z = lateral
        features["rim_height_deficit"].append(diff[1])   # Y = vertical
        horiz_dist = np.sqrt(diff[0]**2 + diff[2]**2)
        features["rim_aiming_angle_horiz"].append(
            np.degrees(np.arctan2(diff[2], diff[0])) if horiz_dist > 0.01 else 0)
        
        # Shooting plane alignment
        v1 = e - w; v2 = s - w
        plane_normal = np.cross(v1, v2); rim_vec = RIM_CENTER - w
        if np.linalg.norm(plane_normal) > 1e-10 and np.linalg.norm(rim_vec) > 1e-10:
            features["shooting_plane_alignment"].append(
                abs(np.dot(plane_normal, rim_vec)) / 
                (np.linalg.norm(plane_normal) * np.linalg.norm(rim_vec)))
        else:
            features["shooting_plane_alignment"].append(np.nan)
        
        # ── Body alignment (→ left_right, stability) ──
        ls_y = ts_dict["left_shoulder_y"].iloc[i][min(rf, nf-1)]
        rs_y = ts_dict["right_shoulder_y"].iloc[i][min(rf, nf-1)]
        features["shoulder_y_diff_release"].append(ls_y - rs_y)
        
        # Wrist above head
        nose_y = ts_dict["nose_y"].iloc[i][min(rf, nf-1)]
        features["wrist_above_head"].append(wy[min(rf, nf-1)] - nose_y)
        
        # Shoulder width
        ls = _get_3d(ts_dict, "left_shoulder", i, 10)
        rs = _get_3d(ts_dict, "right_shoulder", i, 10)
        features["shoulder_width"].append(np.linalg.norm(ls - rs))
        
        # ── Stability features (→ left_right) ──
        hip_z = ts_dict["mid_hip_z"].iloc[i]
        valid_hz = hip_z[~np.isnan(hip_z)]
        features["hip_z_sway"].append(np.var(valid_hz) if len(valid_hz) > 0 else np.nan)
        
        nose_z = ts_dict["nose_z"].iloc[i]
        valid_nz = nose_z[~np.isnan(nose_z)]
        features["nose_z_range"].append(np.ptp(valid_nz) if len(valid_nz) > 0 else np.nan)
        
        la_z = ts_dict["left_ankle_z"].iloc[i][:30]
        ra_z = ts_dict["right_ankle_z"].iloc[i][:30]
        valid_la = la_z[~np.isnan(la_z)]; valid_ra = ra_z[~np.isnan(ra_z)]
        features["foot_z_distance"].append(
            abs(np.mean(valid_la) - np.mean(valid_ra)) if len(valid_la) > 0 and len(valid_ra) > 0 else np.nan)
        
        # ── Dynamic features ──
        # Elbow extension rate near release
        angles = []
        for t in range(max(0, rf-3), min(nf, rf+4)):
            a_t = _get_3d(ts_dict, "right_shoulder", i, t)
            b_t = _get_3d(ts_dict, "right_elbow", i, t)
            c_t = _get_3d(ts_dict, "right_wrist", i, t)
            if not (np.any(np.isnan(a_t)) or np.any(np.isnan(b_t)) or np.any(np.isnan(c_t))):
                angles.append(joint_angle_3d(a_t, b_t, c_t))
        features["elbow_extension_rate"].append(
            (angles[-1] - angles[0]) / max(len(angles), 1) if len(angles) > 1 else np.nan)
        
        # Knee extension speed at release
        knee_speed = _speed_3d(ts_dict, "right_knee", i)
        features["knee_extension_speed"].append(
            knee_speed[min(rf, len(knee_speed)-1)])
        
        # Follow-through height (wrist Y 5 frames after release)
        ft_frame = min(rf + 5, nf - 1)
        features["follow_through_height"].append(wy[ft_frame])
    
    return pd.DataFrame(features)


# ════════════════════════════════════════════════════════════════════════════
#  5. LOOCV EVALUATION
# ════════════════════════════════════════════════════════════════════════════
def loocv_evaluate(X, y, model_fn, target_name, verbose=False):
    """Leave-One-Out CV — most reliable for tiny datasets."""
    n = len(X)
    loo = LeaveOneOut()
    predictions = np.zeros(n)
    
    for train_idx, val_idx in loo.split(X):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        
        # Scale features
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_val_s = scaler.transform(X_val)
        
        model = model_fn()
        model.fit(X_tr_s, y_tr)
        predictions[val_idx] = model.predict(X_val_s)
    
    rmse = np.sqrt(mean_squared_error(y, predictions))
    lo, hi = SCALER_INFO[target_name]
    smse = (rmse / (hi - lo))**2
    return rmse, smse, predictions


def kfold_evaluate(X, y, model_fn, target_name, n_splits=5, n_repeats=10):
    """Repeated K-Fold CV — more reliable than single K-Fold."""
    all_rmses = []
    for rep in range(n_repeats):
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED + rep)
        oof = np.zeros(len(X))
        for train_idx, val_idx in kf.split(X):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr = y[train_idx]
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_val_s = scaler.transform(X_val)
            model = model_fn()
            model.fit(X_tr_s, y_tr)
            oof[val_idx] = model.predict(X_val_s)
        all_rmses.append(np.sqrt(mean_squared_error(y, oof)))
    
    mean_rmse = np.mean(all_rmses)
    std_rmse = np.std(all_rmses)
    lo, hi = SCALER_INFO[target_name]
    smse = (mean_rmse / (hi - lo))**2
    return mean_rmse, std_rmse, smse


# ════════════════════════════════════════════════════════════════════════════
#  6. MODEL DEFINITIONS
# ════════════════════════════════════════════════════════════════════════════
def make_ridge(alpha=10.0):
    return lambda: Ridge(alpha=alpha)

def make_elasticnet(alpha=1.0, l1_ratio=0.5):
    return lambda: ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000)

def make_lasso(alpha=1.0):
    return lambda: Lasso(alpha=alpha, max_iter=5000)

def make_xgb_ultra_reg():
    return lambda: xgb.XGBRegressor(
        n_estimators=100, max_depth=2, learning_rate=0.05,
        subsample=0.7, colsample_bytree=0.5, min_child_weight=15,
        reg_alpha=3.0, reg_lambda=10.0, random_state=SEED,
        n_jobs=-1, verbosity=0,
    )

def make_xgb_v3_style():
    """Replicate v3's XGBoost settings for comparison."""
    return lambda: xgb.XGBRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.02,
        subsample=0.7, colsample_bytree=0.6, min_child_weight=10,
        reg_alpha=1.5, reg_lambda=5.0, random_state=SEED,
        n_jobs=-1, verbosity=0,
    )


# ════════════════════════════════════════════════════════════════════════════
#  7. MAIN
# ════════════════════════════════════════════════════════════════════════════
def main():
    t_start = time.time()
    print("=" * 70)
    print("  SPL × UTSPAN 2026 — v8 Reliable Testing Framework")
    print("=" * 70)
    
    # ── Load data ──
    print("\n[1/6] Loading data...")
    train_df, train_ts = load_and_parse("train.csv")
    test_df, test_ts = load_and_parse("test.csv")
    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    y_train = train_df[TARGET_COLS].copy()
    
    # ── Build biomechanical features ──
    print("\n[2/6] Building handpicked biomechanical features...")
    t0 = time.time()
    X_train_df = build_biomech_features(train_df, train_ts)
    X_test_df = build_biomech_features(test_df, test_ts)
    print(f"  → {X_train_df.shape[1]} features in {time.time()-t0:.1f}s")
    print(f"  Features: {list(X_train_df.columns)}")
    
    # Handle NaN
    for col in X_train_df.columns:
        med = X_train_df[col].median()
        X_train_df[col] = X_train_df[col].fillna(med)
        X_test_df[col] = X_test_df[col].fillna(med)
    
    X_train_df = X_train_df.replace([np.inf, -np.inf], 0)
    X_test_df = X_test_df.replace([np.inf, -np.inf], 0)
    
    # ── Add PID as feature for global models ──
    X_train_global = X_train_df.copy()
    X_train_global["participant_id"] = pids_tr
    X_test_global = X_test_df.copy()
    X_test_global["participant_id"] = pids_te
    
    # ════════════════════════════════════════════════════════════════════════
    #  EXPERIMENT 1: LOOCV comparison across models (GLOBAL)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [3/6] EXPERIMENT 1: LOOCV — Global Models (all 345 samples)")
    print("=" * 70)
    
    models = {
        "Ridge(α=1)":     make_ridge(1.0),
        "Ridge(α=5)":     make_ridge(5.0),
        "Ridge(α=10)":    make_ridge(10.0),
        "Ridge(α=50)":    make_ridge(50.0),
        "Ridge(α=100)":   make_ridge(100.0),
        "ElasticNet(0.1)": make_elasticnet(0.1, 0.5),
        "ElasticNet(1.0)": make_elasticnet(1.0, 0.5),
        "Lasso(0.1)":     make_lasso(0.1),
        "Lasso(1.0)":     make_lasso(1.0),
        "XGB_ultra_reg":  make_xgb_ultra_reg(),
        "XGB_v3_style":   make_xgb_v3_style(),
    }
    
    results = []
    X_global = X_train_global.values.astype(np.float64)
    
    for model_name, model_fn in models.items():
        row = {"model": model_name, "scope": "global"}
        total_smse = 0
        for target in TARGET_COLS:
            y = y_train[target].values
            rmse, smse, _ = loocv_evaluate(X_global, y, model_fn, target)
            row[f"{target}_rmse"] = rmse
            row[f"{target}_smse"] = smse
            total_smse += smse
        row["avg_smse"] = total_smse / 3
        results.append(row)
        print(f"  {model_name:20s}  "
              f"angle={row['angle_rmse']:.4f}  depth={row['depth_rmse']:.4f}  "
              f"lr={row['left_right_rmse']:.4f}  avg_sMSE={row['avg_smse']:.6f}")
    
    # ════════════════════════════════════════════════════════════════════════
    #  EXPERIMENT 2: LOOCV — Per-PID Models (like v3)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [4/6] EXPERIMENT 2: LOOCV — Per-PID Models")
    print("=" * 70)
    
    # Test best models from Experiment 1 per-PID
    per_pid_models = {
        "Ridge(α=10)":    make_ridge(10.0),
        "Ridge(α=50)":    make_ridge(50.0),
        "XGB_ultra_reg":  make_xgb_ultra_reg(),
        "XGB_v3_style":   make_xgb_v3_style(),
    }
    
    for model_name, model_fn in per_pid_models.items():
        row = {"model": model_name, "scope": "per-PID"}
        all_oof = {t: np.zeros(len(X_train_df)) for t in TARGET_COLS}
        
        for pid in sorted(np.unique(pids_tr)):
            mask = pids_tr == pid
            X_pid = X_train_df[mask].values.astype(np.float64)
            
            for target in TARGET_COLS:
                y_pid = y_train[target].values[mask]
                _, _, preds = loocv_evaluate(X_pid, y_pid, model_fn, target)
                all_oof[target][mask] = preds
        
        total_smse = 0
        for target in TARGET_COLS:
            y_all = y_train[target].values
            rmse = np.sqrt(mean_squared_error(y_all, all_oof[target]))
            lo, hi = SCALER_INFO[target]
            smse = (rmse / (hi - lo))**2
            row[f"{target}_rmse"] = rmse
            row[f"{target}_smse"] = smse
            total_smse += smse
        row["avg_smse"] = total_smse / 3
        results.append(row)
        print(f"  {model_name:20s}  "
              f"angle={row['angle_rmse']:.4f}  depth={row['depth_rmse']:.4f}  "
              f"lr={row['left_right_rmse']:.4f}  avg_sMSE={row['avg_smse']:.6f}")
    
    # ════════════════════════════════════════════════════════════════════════
    #  EXPERIMENT 3: Feature subset analysis
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [5/6] EXPERIMENT 3: Feature Importance (per target)")
    print("=" * 70)
    
    # Use Ridge to find which features matter most per target
    from sklearn.preprocessing import StandardScaler as SS
    scaler = SS()
    X_scaled = scaler.fit_transform(X_train_global.values.astype(np.float64))
    
    for target in TARGET_COLS:
        y = y_train[target].values
        m = Ridge(alpha=10.0)
        m.fit(X_scaled, y)
        importances = np.abs(m.coef_)
        sorted_idx = np.argsort(importances)[::-1]
        feature_names = list(X_train_global.columns)
        print(f"\n  Top 10 for {target}:")
        for rank, idx in enumerate(sorted_idx[:10]):
            print(f"    {rank+1:2d}. {feature_names[idx]:30s}  coef={m.coef_[idx]:+.4f}  |coef|={importances[idx]:.4f}")
    
    # ════════════════════════════════════════════════════════════════════════
    #  GENERATE SUBMISSIONS from best approach
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [6/6] Generating submissions from best approaches")
    print("=" * 70)
    
    # Sort results by avg_smse
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("avg_smse")
    print("\n  LEADERBOARD (LOOCV avg scaled MSE):")
    print(f"  {'Rank':>4s}  {'Model':20s}  {'Scope':>8s}  {'avg_sMSE':>10s}  "
          f"{'angle':>8s}  {'depth':>8s}  {'l/r':>8s}")
    for rank, (_, r) in enumerate(results_df.iterrows()):
        marker = " ←" if rank == 0 else ""
        print(f"  {rank+1:4d}  {r['model']:20s}  {r['scope']:>8s}  {r['avg_smse']:10.6f}  "
              f"{r['angle_rmse']:8.4f}  {r['depth_rmse']:8.4f}  {r['left_right_rmse']:8.4f}{marker}")
    
    # Generate submissions for top 3 approaches
    best_approaches = results_df.head(3)
    
    for rank, (_, r) in enumerate(best_approaches.iterrows()):
        model_name = r['model']
        scope = r['scope']
        
        sub = pd.DataFrame({"id": test_df["id"]})
        
        for target in TARGET_COLS:
            y = y_train[target].values
            
            if scope == "global":
                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(X_train_global.values.astype(np.float64))
                X_te_s = scaler.transform(X_test_global.values.astype(np.float64))
                
                model_fn_name = model_name
                # Recreate model
                if "Ridge" in model_name:
                    alpha = float(model_name.split("α=")[1].rstrip(")"))
                    model = Ridge(alpha=alpha)
                elif "ElasticNet" in model_name:
                    alpha = float(model_name.split("(")[1].rstrip(")"))
                    model = ElasticNet(alpha=alpha, l1_ratio=0.5, max_iter=5000)
                elif "XGB_ultra" in model_name:
                    model = make_xgb_ultra_reg()()
                else:
                    model = make_xgb_v3_style()()
                
                model.fit(X_tr_s, y)
                preds = model.predict(X_te_s)
            else:
                preds = np.zeros(len(test_df))
                for pid in sorted(np.unique(pids_tr)):
                    tr_mask = pids_tr == pid
                    te_mask = pids_te == pid
                    X_pid = X_train_df[tr_mask].values.astype(np.float64)
                    X_te_pid = X_test_df[te_mask].values.astype(np.float64)
                    y_pid = y[tr_mask]
                    
                    scaler = StandardScaler()
                    X_pid_s = scaler.fit_transform(X_pid)
                    X_te_pid_s = scaler.transform(X_te_pid)
                    
                    if "Ridge" in model_name:
                        alpha = float(model_name.split("α=")[1].rstrip(")"))
                        model = Ridge(alpha=alpha)
                    elif "XGB_ultra" in model_name:
                        model = make_xgb_ultra_reg()()
                    else:
                        model = make_xgb_v3_style()()
                    
                    model.fit(X_pid_s, y_pid)
                    preds[te_mask] = model.predict(X_te_pid_s)
            
            lo, hi = SCALER_INFO[target]
            sub[f"scaled_{target}"] = np.clip((preds - lo) / (hi - lo), 0, 1)
        
        safe_name = model_name.replace("(", "").replace(")", "").replace("=", "").replace("α", "a").replace(".", "p")
        fname = f"submission_v8_{scope}_{safe_name}.csv"
        sub.to_csv(fname, index=False)
        print(f"\n  ✓ {fname}  (LOOCV sMSE={r['avg_smse']:.6f})")
    
    # ── Also: multi-seed XGBoost with biomech features (reduced feature set) ──
    print("\n  Also generating multi-seed XGBoost on biomech features...")
    SEEDS = [42, 7, 2025, 123, 999, 314, 271, 1337, 8675, 5555]
    
    for scope in ["global", "per-PID"]:
        all_preds = {t: [] for t in TARGET_COLS}
        
        for seed in SEEDS:
            test_pred = {t: np.zeros(len(test_df)) for t in TARGET_COLS}
            
            if scope == "global":
                scaler_g = StandardScaler()
                X_tr_s = scaler_g.fit_transform(X_train_global.values.astype(np.float64))
                X_te_s = scaler_g.transform(X_test_global.values.astype(np.float64))
                for target in TARGET_COLS:
                    y = y_train[target].values
                    m = xgb.XGBRegressor(
                        n_estimators=200, max_depth=2, learning_rate=0.03,
                        subsample=0.7, colsample_bytree=0.5, min_child_weight=15,
                        reg_alpha=3.0, reg_lambda=10.0, random_state=seed,
                        n_jobs=-1, verbosity=0)
                    m.fit(X_tr_s, y)
                    test_pred[target] = m.predict(X_te_s)
            else:
                for pid in sorted(np.unique(pids_tr)):
                    tr_mask = pids_tr == pid; te_mask = pids_te == pid
                    scaler_p = StandardScaler()
                    X_pid_s = scaler_p.fit_transform(X_train_df[tr_mask].values.astype(np.float64))
                    X_te_pid_s = scaler_p.transform(X_test_df[te_mask].values.astype(np.float64))
                    for target in TARGET_COLS:
                        y_pid = y_train[target].values[tr_mask]
                        m = xgb.XGBRegressor(
                            n_estimators=200, max_depth=2, learning_rate=0.03,
                            subsample=0.7, colsample_bytree=0.5, min_child_weight=15,
                            reg_alpha=3.0, reg_lambda=10.0, random_state=seed,
                            n_jobs=-1, verbosity=0)
                        m.fit(X_pid_s, y_pid)
                        test_pred[target][te_mask] = m.predict(X_te_pid_s)
            
            for t in TARGET_COLS:
                all_preds[t].append(test_pred[t])
        
        sub = pd.DataFrame({"id": test_df["id"]})
        for target in TARGET_COLS:
            avg = np.mean(all_preds[target], axis=0)
            lo, hi = SCALER_INFO[target]
            sub[f"scaled_{target}"] = np.clip((avg - lo) / (hi - lo), 0, 1)
        
        fname = f"submission_v8_{scope}_xgb_10seed.csv"
        sub.to_csv(fname, index=False)
        print(f"  ✓ {fname}")
    
    # ── Blend with v3 ──
    print("\n  Creating blends with v3 baseline...")
    try:
        v3 = pd.read_csv("submission_v3_fixed_final.csv")
        for fname_v8 in [
            f"submission_v8_global_xgb_10seed.csv",
            f"submission_v8_per-PID_xgb_10seed.csv",
        ]:
            v8 = pd.read_csv(fname_v8)
            for alpha in [0.7, 0.5]:
                blend = v3.copy()
                for col in ["scaled_angle", "scaled_depth", "scaled_left_right"]:
                    blend[col] = np.clip(alpha * v3[col] + (1 - alpha) * v8[col], 0, 1)
                bname = f"{fname_v8.replace('.csv', '')}_{int(alpha*100)}v3blend.csv"
                blend.to_csv(bname, index=False)
                print(f"  ✓ {bname}")
    except FileNotFoundError:
        print("  ⚠ No v3 baseline found")
    
    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  Completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")
    
    # ── KNOWN LB SCORES for correlation ──
    print("\n\n  ╔══════════════════════════════════════════════════════════╗")
    print("  ║  LB CORRELATION CHECK:                                   ║")
    print("  ║  Compare LOOCV sMSE to known LB scores to validate       ║")
    print("  ║  whether LOOCV is a reliable proxy for LB performance.    ║")
    print("  ╚══════════════════════════════════════════════════════════╝")
    print("\n  Known LB scores:")
    print("    v3_fixed_final:      0.008124  (our best)")
    print("    v6_stack:            0.008861  (stacking)")
    print("    v7_hybrid_70xgb_30: 0.008392  (CNN blend)")
    print("    v7_target_v1:       0.008504  (CNN target blend)")
    print("    v7_smart_v1:        0.009043  (CNN smart blend)")


if __name__ == "__main__":
    main()
