#!/usr/bin/env python3
# Disable MPS/Metal before ANY import to prevent segfaults on Mac
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
"""
28_v23_kitchen_sink.py — SPL × UTSPAN 2026 Data Challenge
=============================================================
v23: Kitchen Sink + Learned Features

Combines EVERYTHING:
  - v6's ~1,056 tabular features (14 extraction functions)
  - v21b's 47 FDA spline features
  - v22's MiniRocket (PCA → 100), DTW (~17), Temporal (~22)
  - Denoising Autoencoder learned features (64D) — Jane Street inspired
  - Physics-informed XGBoost (base_margin, constraints, 10-seed ensemble)
  - BayesianRidge (continuous prior)
  - Simple MLP (nonlinear smooth)
  - Target cascading, Z-transform

8 Experiments:
  A: v6 features (~1,056) + XGBoost
  B: Full stack (~1,242) + XGBoost
  C: v6 features (~1,056) + BayesianRidge
  D: Full stack + AE latent (64D) + XGBoost (Jane Street)
  E: Full stack + AE latent + BayesianRidge
  F: Full stack + MLP
  G: Full stack + AE latent + MLP (Jane Street full)
  H: Weighted ensemble of best

Usage:
  cd pipelines/
  python3 28_v23_kitchen_sink.py
"""

import importlib.util
import json as json_lib
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.interpolate import UnivariateSpline
from sklearn.decomposition import PCA
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# ════════════════════════════════════════════════════════════════════════════
#  CONFIG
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

SUB_DIR = os.path.join(os.path.dirname(__file__), "..", "submissions", "v23")

XGB_BASE_PARAMS = {
    "max_depth": 3, "learning_rate": 0.02, "n_estimators": 500,
    "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 10,
    "reg_alpha": 1.5, "reg_lambda": 5.0,
    "random_state": SEED, "n_jobs": -1, "verbosity": 0,
}

# DAE config
DAE_LATENT_DIM = 64
DAE_NOISE_STD = 0.1
DAE_EPOCHS = 200
DAE_LR = 1e-3
DAE_BATCH = 64

# MLP config
MLP_HIDDEN = [256, 128, 64]
MLP_EPOCHS = 300
MLP_LR = 1e-3
MLP_BATCH = 64


# ════════════════════════════════════════════════════════════════════════════
#  IMPORT v6 build_features
# ════════════════════════════════════════════════════════════════════════════

def _load_v6_module():
    """Import v6 pipeline module for its build_features function."""
    v6_path = os.path.join(os.path.dirname(__file__), "07_v6_stacking_pipeline.py")
    spec = importlib.util.spec_from_file_location("v6", v6_path)
    v6 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v6)
    return v6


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


def build_3d_arrays(ts_dict, n_samples, joint_cols=None):
    if joint_cols is None: joint_cols = ROCKET_COLS
    first_col = joint_cols[0]
    lengths = [len(ts_dict[first_col].iloc[i]) for i in range(n_samples)]
    max_len = max(lengths)
    arr = np.zeros((n_samples, max_len, len(joint_cols)), dtype=np.float64)
    for i in range(n_samples):
        for j, col in enumerate(joint_cols):
            series = ts_dict[col].iloc[i]
            arr[i, :len(series), j] = np.nan_to_num(series, nan=0.0)
    return arr


# ════════════════════════════════════════════════════════════════════════════
#  HELPERS (release frame, angles, splines)
# ════════════════════════════════════════════════════════════════════════════

def _get_3d(ts_dict, joint, i, frame):
    n = len(ts_dict[f"{joint}_x"].iloc[i])
    f = min(frame, n - 1)
    return np.array([ts_dict[f"{joint}_x"].iloc[i][f],
                     ts_dict[f"{joint}_y"].iloc[i][f],
                     ts_dict[f"{joint}_z"].iloc[i][f]])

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
#  FDA SPLINE FEATURES (47 — from v21b)
# ════════════════════════════════════════════════════════════════════════════

def _fit_spline_and_derivatives(coords, t_release, window=15):
    nf = len(coords); start = max(0, t_release - window); end = min(nf, t_release + 5)
    segment = coords[start:end]; valid_mask = ~np.isnan(segment)
    if valid_mask.sum() < 4: return np.nan, np.nan, np.nan
    t = np.arange(len(segment)); t_valid, s_valid = t[valid_mask], segment[valid_mask]
    try:
        spline = UnivariateSpline(t_valid, s_valid, k=3, s=SPLINE_SMOOTHING * len(t_valid))
        t_eval = t_release - start
        return float(spline(t_eval)), float(spline.derivative(1)(t_eval)), float(spline.derivative(2)(t_eval))
    except Exception: return np.nan, np.nan, np.nan

def compute_fda_features(ts_dict, n_samples):
    spline_joints = ["right_wrist", "right_elbow", "right_shoulder"]
    axes = ["x", "y", "z"]; feature_data = []
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i); row = {}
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
        else: row["fda_shooting_plane_align"] = np.nan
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
#  MiniRocket FEATURES (100 PCA)
# ════════════════════════════════════════════════════════════════════════════

def compute_minirocket_features(arr_train, arr_test, n_components=100):
    from sktime.transformations.panel.rocket import MiniRocket
    X_train_3d = np.transpose(arr_train, (0, 2, 1))
    X_test_3d = np.transpose(arr_test, (0, 2, 1))
    rocket = MiniRocket(num_kernels=10000, random_state=SEED)
    rocket.fit(X_train_3d)
    X_tr_raw = rocket.transform(X_train_3d).values.astype(np.float64)
    X_te_raw = rocket.transform(X_test_3d).values.astype(np.float64)
    scaler = StandardScaler()
    X_tr_s = np.nan_to_num(scaler.fit_transform(X_tr_raw), nan=0, posinf=0, neginf=0)
    X_te_s = np.nan_to_num(scaler.transform(X_te_raw), nan=0, posinf=0, neginf=0)
    n_comp = min(n_components, X_tr_raw.shape[1], arr_train.shape[0] - 1)
    pca = PCA(n_components=n_comp, random_state=SEED)
    X_tr_pca = pca.fit_transform(X_tr_s)
    X_te_pca = pca.transform(X_te_s)
    print(f"    MiniRocket PCA: {n_comp} components, {pca.explained_variance_ratio_.sum():.1%} variance")
    return X_tr_pca, X_te_pca, [f"rocket_pc{j}" for j in range(n_comp)]


# ════════════════════════════════════════════════════════════════════════════
#  DTW CONSISTENCY FEATURES (~17)
# ════════════════════════════════════════════════════════════════════════════

def compute_dtw_features(ts_dict, n_samples, pids):
    from dtaidistance import dtw
    unique_pids = sorted(np.unique(pids))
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
#  TEMPORAL POST-RELEASE (~22)
# ════════════════════════════════════════════════════════════════════════════

def compute_temporal_features(ts_dict, n_samples):
    feature_data = []
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i); row = {}
        wy = ts_dict["right_wrist_y"].iloc[i]
        wx = ts_dict["right_wrist_x"].iloc[i]
        wz = ts_dict["right_wrist_z"].iloc[i]
        nf = len(wy)
        post = wy[rf:]
        if len(post) > 5:
            rh = wy[rf]; thresh = rh - 0.5
            hold = sum(1 for v in post if not np.isnan(v) and v >= thresh)
            row["tmp_hold_frames"] = hold; row["tmp_hold_ratio"] = hold / len(post)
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
        nz = ts_dict["nose_z"].iloc[i]; nx = ts_dict["nose_x"].iloc[i]; ny = ts_dict["nose_y"].iloc[i]
        if rf + 20 < nf:
            row["tmp_head_lat"] = nz[rf+20] - nz[rf]
            row["tmp_head_fwd"] = nx[rf+20] - nx[rf]
            row["tmp_head_vert"] = ny[rf+20] - ny[rf]
        else: row["tmp_head_lat"] = 0; row["tmp_head_fwd"] = 0; row["tmp_head_vert"] = 0
        rsy = ts_dict["right_shoulder_y"].iloc[i]; lsy = ts_dict["left_shoulder_y"].iloc[i]
        asym_r = rsy[rf] - lsy[rf] if rf < min(len(rsy), len(lsy)) else 0
        row["tmp_shoulder_asym"] = asym_r
        if rf + 20 < min(len(rsy), len(lsy)):
            row["tmp_shoulder_asym_change"] = (rsy[rf+20] - lsy[rf+20]) - asym_r
        else: row["tmp_shoulder_asym_change"] = 0
        hx = ts_dict["mid_hip_x"].iloc[i]; hz = ts_dict["mid_hip_z"].iloc[i]
        if rf + 30 < min(len(hx), len(hz)):
            row["tmp_hip_fwd"] = hx[rf+30] - hx[rf]; row["tmp_hip_lat"] = hz[rf+30] - hz[rf]
        else: row["tmp_hip_fwd"] = 0; row["tmp_hip_lat"] = 0
        spd = np.sqrt(np.gradient(np.nan_to_num(wx,nan=0))**2 + np.gradient(np.nan_to_num(wy,nan=0))**2 + np.gradient(np.nan_to_num(wz,nan=0))**2)
        row["tmp_speed_mean"] = np.mean(spd); row["tmp_speed_std"] = np.std(spd)
        row["tmp_speed_post_mean"] = np.mean(spd[rf:]) if rf < nf else 0
        feature_data.append(row)
    df = pd.DataFrame(feature_data).fillna(0)
    print(f"    Temporal features: {df.shape[1]}")
    return df


# ════════════════════════════════════════════════════════════════════════════
#  DENOISING AUTOENCODER (Jane Street inspired)
# ════════════════════════════════════════════════════════════════════════════

def build_dae_oof_features(X_train, y_dict, pids, n_folds=5):
    """Train a Supervised Denoising AE using OOF to generate latent features."""

    n_features = X_train.shape[1]  # columns
    n_targets = len(TARGET_COLS)

    class SupervisedDAE(nn.Module):
        def __init__(self, input_dim, latent_dim, n_targets):
            super().__init__()
            self.noise_std = DAE_NOISE_STD
            # Encoder
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, 512), nn.BatchNorm1d(512), nn.SiLU(), nn.Dropout(0.3),
                nn.Linear(512, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.2),
                nn.Linear(256, latent_dim),
            )
            # Decoder (reconstruction)
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, 256), nn.BatchNorm1d(256), nn.SiLU(),
                nn.Linear(256, 512), nn.BatchNorm1d(512), nn.SiLU(),
                nn.Linear(512, input_dim),
            )
            # Supervised head (predict targets from latent)
            self.predictor = nn.Sequential(
                nn.Linear(latent_dim, 32), nn.SiLU(),
                nn.Linear(32, n_targets),
            )

        def forward(self, x, add_noise=True):
            if add_noise and self.training:
                x_noisy = x + torch.randn_like(x) * self.noise_std
            else:
                x_noisy = x
            latent = self.encoder(x_noisy)
            recon = self.decoder(latent)
            pred = self.predictor(latent)
            return latent, recon, pred

    # Prepare targets matrix
    Y = np.column_stack([y_dict[t] for t in TARGET_COLS]).astype(np.float64)

    # Standardize features
    scaler_x = StandardScaler()
    X_scaled = scaler_x.fit_transform(np.nan_to_num(X_train, nan=0, posinf=0, neginf=0))
    scaler_y = StandardScaler()
    Y_scaled = scaler_y.fit_transform(Y)

    # OOF latent features
    oof_latent = np.zeros((len(X_train), DAE_LATENT_DIM), dtype=np.float64)
    device = torch.device("cpu")  # CPU-only to avoid MPS segfault

    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_scaled, pids)):
        X_tr_t = torch.FloatTensor(X_scaled[tr_idx]).to(device)
        Y_tr_t = torch.FloatTensor(Y_scaled[tr_idx]).to(device)
        X_val_t = torch.FloatTensor(X_scaled[val_idx]).to(device)

        ds = TensorDataset(X_tr_t, Y_tr_t)
        dl = DataLoader(ds, batch_size=DAE_BATCH, shuffle=True, drop_last=False)

        model = SupervisedDAE(n_features, DAE_LATENT_DIM, n_targets).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=DAE_LR, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=DAE_EPOCHS)

        model.train()
        for epoch in range(DAE_EPOCHS):
            for xb, yb in dl:
                latent, recon, pred = model(xb)
                loss_recon = nn.MSELoss()(recon, xb)
                loss_pred = nn.MSELoss()(pred, yb)
                loss = loss_recon + 0.5 * loss_pred   # Joint loss
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            scheduler.step()

        model.eval()
        with torch.no_grad():
            val_latent, _, _ = model(X_val_t, add_noise=False)
            oof_latent[val_idx] = val_latent.cpu().numpy()

    latent_names = [f"dae_latent_{j}" for j in range(DAE_LATENT_DIM)]
    print(f"    DAE latent: {DAE_LATENT_DIM} features (OOF, {n_folds}-fold)")
    return oof_latent, latent_names, scaler_x


def build_dae_test_features(X_train, y_dict, pids, X_test, scaler_x):
    """Train DAE on full train, predict latent for test set."""

    n_features = X_train.shape[1]
    n_targets = len(TARGET_COLS)

    class SupervisedDAE(nn.Module):
        def __init__(self, input_dim, latent_dim, n_tgt):
            super().__init__()
            self.noise_std = DAE_NOISE_STD
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, 512), nn.BatchNorm1d(512), nn.SiLU(), nn.Dropout(0.3),
                nn.Linear(512, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.2),
                nn.Linear(256, latent_dim),
            )
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, 256), nn.BatchNorm1d(256), nn.SiLU(),
                nn.Linear(256, 512), nn.BatchNorm1d(512), nn.SiLU(),
                nn.Linear(512, input_dim),
            )
            self.predictor = nn.Sequential(
                nn.Linear(latent_dim, 32), nn.SiLU(), nn.Linear(32, n_tgt),
            )
        def forward(self, x, add_noise=True):
            if add_noise and self.training:
                x_noisy = x + torch.randn_like(x) * self.noise_std
            else: x_noisy = x
            latent = self.encoder(x_noisy)
            return latent, self.decoder(latent), self.predictor(latent)

    Y = np.column_stack([y_dict[t] for t in TARGET_COLS]).astype(np.float64)
    X_tr_s = scaler_x.transform(np.nan_to_num(X_train, nan=0, posinf=0, neginf=0))
    X_te_s = scaler_x.transform(np.nan_to_num(X_test, nan=0, posinf=0, neginf=0))
    scaler_y = StandardScaler()
    Y_s = scaler_y.fit_transform(Y)

    device = torch.device("cpu")  # CPU-only to avoid MPS segfault
    X_tr_t = torch.FloatTensor(X_tr_s).to(device)
    Y_tr_t = torch.FloatTensor(Y_s).to(device)
    X_te_t = torch.FloatTensor(X_te_s).to(device)

    # Average over 3 seeds for robustness
    all_latent = []
    for s in [SEED, SEED+1, SEED+2]:
        torch.manual_seed(s)
        model = SupervisedDAE(n_features, DAE_LATENT_DIM, n_targets).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=DAE_LR, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=DAE_EPOCHS)
        ds = TensorDataset(X_tr_t, Y_tr_t)
        dl = DataLoader(ds, batch_size=DAE_BATCH, shuffle=True)
        model.train()
        for epoch in range(DAE_EPOCHS):
            for xb, yb in dl:
                lat, rec, pred = model(xb)
                loss = nn.MSELoss()(rec, xb) + 0.5 * nn.MSELoss()(pred, yb)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            scheduler.step()
        model.eval()
        with torch.no_grad():
            te_lat, _, _ = model(X_te_t, add_noise=False)
            all_latent.append(te_lat.cpu().numpy())
    return np.mean(all_latent, axis=0)


# ════════════════════════════════════════════════════════════════════════════
#  Z-TRANSFORM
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
        else: mu, sigma = stats[pid]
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
        else: mu, sigma = stats[pid]
        z_y[mask] = (y[mask] - mu) / sigma
    return z_y, stats

def unscale_predictions(z_pred, pids, target_stats):
    y_pred = np.zeros_like(z_pred)
    for pid in sorted(np.unique(pids)):
        mask = pids == pid; mu, sigma = target_stats[pid]
        y_pred[mask] = z_pred[mask] * sigma + mu
    return y_pred

def z_transform_base_margin(prior, pids, target_stats):
    z = np.zeros_like(prior)
    for pid in sorted(np.unique(pids)):
        mask = pids == pid; mu, sigma = target_stats[pid]
        z[mask] = (prior[mask] - mu) / sigma
    return z


# ════════════════════════════════════════════════════════════════════════════
#  PHYSICS HACKS (from v21b)
# ════════════════════════════════════════════════════════════════════════════

def get_monotone_constraints(feat_names, target):
    constraints = [0] * len(feat_names)
    rules = {
        "angle": {"fda_release_elevation_angle": 1, "fda_release_height": 1, "fda_release_height_above_hip": 1},
        "depth": {"fda_wrist_speed": 1, "fda_wrist_v_squared": 1, "fda_release_height": 1},
        "left_right": {"fda_trunk_lateral_lean": 1, "fda_guide_hand_lateral_offset": 1,
                       "fda_release_lateral_angle": 1, "fda_rim_lateral_offset": 1},
    }
    for i, fn in enumerate(feat_names):
        if fn in rules.get(target, {}): constraints[i] = rules[target][fn]
    return tuple(constraints)

def get_interaction_constraints(feat_names):
    groups = {
        "shooting_arm": ["fda_r_wrist_", "fda_r_elbow_"],
        "shoulder": ["fda_r_shoulder_"],
        "trunk_body": ["fda_trunk_", "fda_release_height"],
        "guide_hand": ["fda_guide_hand_"],
        "rim_geometry": ["fda_rim_"],
        "composite": ["fda_wrist_speed", "fda_release_elevation_angle", "fda_release_lateral_angle",
                       "fda_wrist_v_squared", "fda_wrist_vy_squared", "fda_elbow_angle",
                       "fda_shoulder_angle", "fda_shooting_plane_align"],
        "rocket": ["rocket_pc"], "dtw": ["dtw_"], "temporal": ["tmp_"],
        "v6_stat": ["stat_", "speed_", "vel_", "acc_", "jerk_"],
        "v6_biomech": ["guide_", "trunk_", "shot_plane_", "wrist_snap_", "forearm_",
                       "com_", "arm_x_", "body_mid", "shoulder_center", "elbow_above"],
        "dae": ["dae_latent_"],
    }
    interaction = []; assigned = set()
    for gn, prefixes in groups.items():
        indices = [i for i, fn in enumerate(feat_names)
                   if any(fn.startswith(p) or fn == p for p in prefixes)]
        if indices: interaction.append(indices); assigned.update(indices)
    for i in range(len(feat_names)):
        if i not in assigned: interaction.append([i])
    return interaction


# ════════════════════════════════════════════════════════════════════════════
#  COMPETITION METRIC
# ════════════════════════════════════════════════════════════════════════════

def compute_lb_metric(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


# ════════════════════════════════════════════════════════════════════════════
#  XGBoost CV (multi-seed physics-informed)
# ════════════════════════════════════════════════════════════════════════════

def physics_xgb_cv(X_raw, y, pids, feat_names, target,
                    use_bm=True, use_mono=True, use_inter=True, use_z=True, seed=SEED):
    strat_labels = pids.astype(str)
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed)
    oof_accum = np.zeros(len(y)); oof_count = np.zeros(len(y))
    for train_idx, val_idx in rskf.split(X_raw, strat_labels):
        X_tr, X_val = X_raw[train_idx].copy(), X_raw[val_idx].copy()
        y_tr = y[train_idx].copy(); pids_tr, pids_val = pids[train_idx], pids[val_idx]
        if use_bm:
            pid_means = {pid: np.mean(y_tr[pids_tr == pid]) for pid in np.unique(pids_tr)}
            gm = np.mean(y_tr)
            prior_tr = np.array([pid_means[p] for p in pids_tr])
            prior_val = np.array([pid_means.get(p, gm) for p in pids_val])
        if use_z:
            X_tr, fs = z_transform_features(X_tr, pids_tr)
            X_val, _ = z_transform_features(X_val, pids_val, fit_stats=fs)
            y_tr_z, ts = z_transform_targets(y_tr, pids_tr)
            if use_bm:
                prior_tr = z_transform_base_margin(prior_tr, pids_tr, ts)
                prior_val = z_transform_base_margin(prior_val, pids_val, ts)
        else: y_tr_z = y_tr; ts = None
        X_tr = np.nan_to_num(X_tr, nan=0, posinf=0, neginf=0)
        X_val = np.nan_to_num(X_val, nan=0, posinf=0, neginf=0)
        params = XGB_BASE_PARAMS.copy(); params["random_state"] = seed
        if use_mono: params["monotone_constraints"] = get_monotone_constraints(feat_names, target)
        if use_inter: params["interaction_constraints"] = str(get_interaction_constraints(feat_names))
        model = xgb.XGBRegressor(**params)
        if use_bm:
            model.fit(X_tr, y_tr_z, base_margin=prior_tr)
            z_pred = model.predict(X_val, base_margin=prior_val)
        else: model.fit(X_tr, y_tr_z); z_pred = model.predict(X_val)
        y_pred = unscale_predictions(z_pred, pids_val, ts) if use_z else z_pred
        oof_accum[val_idx] += y_pred; oof_count[val_idx] += 1
    return oof_accum / np.maximum(oof_count, 1)

def multi_seed_cv(X, y, pids, feat_names, target, use_bm=True, use_mono=True,
                  use_inter=True, use_z=True, seeds=None):
    if seeds is None: seeds = ENSEMBLE_SEEDS
    all_oof = [physics_xgb_cv(X, y, pids, feat_names, target, use_bm, use_mono, use_inter, use_z, s)
               for s in seeds]
    return np.mean(all_oof, axis=0)

def run_cascading_xgb(X_raw, y_dict, pids, feat_names, label="",
                       use_bm=True, use_mono=True, use_inter=True, use_z=True):
    oof_dict = {}; X_cascaded = X_raw.copy(); cur_names = list(feat_names)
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
#  BayesianRidge CV (with cascading)
# ════════════════════════════════════════════════════════════════════════════

def bayesian_ridge_cv(X_raw, y, pids, target, seed=SEED):
    strat_labels = pids.astype(str)
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed)
    oof_accum = np.zeros(len(y)); oof_count = np.zeros(len(y))
    for train_idx, val_idx in rskf.split(X_raw, strat_labels):
        X_tr, X_val = X_raw[train_idx].copy(), X_raw[val_idx].copy()
        y_tr = y[train_idx].copy(); pids_tr, pids_val = pids[train_idx], pids[val_idx]
        X_tr, fs = z_transform_features(X_tr, pids_tr)
        X_val, _ = z_transform_features(X_val, pids_val, fit_stats=fs)
        y_tr_z, ts = z_transform_targets(y_tr, pids_tr)
        X_tr = np.nan_to_num(X_tr, nan=0, posinf=0, neginf=0)
        X_val = np.nan_to_num(X_val, nan=0, posinf=0, neginf=0)
        model = BayesianRidge(alpha_1=1e-6, alpha_2=1e-6, lambda_1=1e-6, lambda_2=1e-6)
        model.fit(X_tr, y_tr_z)
        z_pred = model.predict(X_val)
        y_pred = unscale_predictions(z_pred, pids_val, ts)
        oof_accum[val_idx] += y_pred; oof_count[val_idx] += 1
    return oof_accum / np.maximum(oof_count, 1)

def run_cascading_bayesian(X_raw, y_dict, pids, feat_names, label=""):
    oof_dict = {}; X_cascaded = X_raw.copy()
    for target in TARGET_COLS:
        print(f"    Cascading: {target} ({X_cascaded.shape[1]} feats)...")
        oof = bayesian_ridge_cv(X_cascaded, y_dict[target], pids, target)
        oof_dict[target] = oof
        smse = compute_lb_metric(y_dict[target], oof, target)
        print(f"      {target:12s}: sMSE = {smse:.6f}")
        X_cascaded = np.column_stack([X_cascaded, oof])
    avg = np.mean([compute_lb_metric(y_dict[t], oof_dict[t], t) for t in TARGET_COLS])
    print(f"      {'AVERAGE':12s}: sMSE = {avg:.6f}")
    return oof_dict, avg


# ════════════════════════════════════════════════════════════════════════════
#  MLP CV (with cascading)
# ════════════════════════════════════════════════════════════════════════════

def mlp_cv(X_raw, y, pids, target, seed=SEED):

    class SimpleReg(nn.Module):
        def __init__(self, in_dim):
            super().__init__()
            layers = []
            prev = in_dim
            for h in MLP_HIDDEN:
                layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(0.2)]
                prev = h
            layers.append(nn.Linear(prev, 1))
            self.net = nn.Sequential(*layers)
        def forward(self, x): return self.net(x).squeeze(-1)

    device = torch.device("cpu")  # CPU-only to avoid MPS segfault
    strat_labels = pids.astype(str)
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed)
    oof_accum = np.zeros(len(y)); oof_count = np.zeros(len(y))

    for train_idx, val_idx in rskf.split(X_raw, strat_labels):
        X_tr, X_val = X_raw[train_idx].copy(), X_raw[val_idx].copy()
        y_tr = y[train_idx].copy(); pids_tr, pids_val = pids[train_idx], pids[val_idx]
        X_tr, fs = z_transform_features(X_tr, pids_tr)
        X_val, _ = z_transform_features(X_val, pids_val, fit_stats=fs)
        y_tr_z, ts = z_transform_targets(y_tr, pids_tr)
        X_tr = np.nan_to_num(X_tr, nan=0, posinf=0, neginf=0)
        X_val = np.nan_to_num(X_val, nan=0, posinf=0, neginf=0)

        torch.manual_seed(seed)
        model = SimpleReg(X_tr.shape[1]).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=MLP_LR, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MLP_EPOCHS)
        ds = TensorDataset(torch.FloatTensor(X_tr).to(device), torch.FloatTensor(y_tr_z).to(device))
        dl = DataLoader(ds, batch_size=MLP_BATCH, shuffle=True)

        model.train()
        for epoch in range(MLP_EPOCHS):
            for xb, yb in dl:
                pred = model(xb)
                loss = nn.MSELoss()(pred, yb)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            scheduler.step()

        model.eval()
        with torch.no_grad():
            z_pred = model(torch.FloatTensor(X_val).to(device)).cpu().numpy()
        y_pred = unscale_predictions(z_pred, pids_val, ts)
        oof_accum[val_idx] += y_pred; oof_count[val_idx] += 1
    return oof_accum / np.maximum(oof_count, 1)

def run_cascading_mlp(X_raw, y_dict, pids, feat_names, label=""):
    oof_dict = {}; X_cascaded = X_raw.copy()
    for target in TARGET_COLS:
        print(f"    Cascading: {target} ({X_cascaded.shape[1]} feats)...")
        oof = mlp_cv(X_cascaded, y_dict[target], pids, target)
        oof_dict[target] = oof
        smse = compute_lb_metric(y_dict[target], oof, target)
        print(f"      {target:12s}: sMSE = {smse:.6f}")
        X_cascaded = np.column_stack([X_cascaded, oof])
    avg = np.mean([compute_lb_metric(y_dict[t], oof_dict[t], t) for t in TARGET_COLS])
    print(f"      {'AVERAGE':12s}: sMSE = {avg:.6f}")
    return oof_dict, avg


# ════════════════════════════════════════════════════════════════════════════
#  SUBMISSION GENERATION
# ════════════════════════════════════════════════════════════════════════════

def generate_submission(X_train, y_dict, pids_train, X_test, pids_test,
                        feat_names, template_ids, filename,
                        use_bm=True, use_mono=True, use_inter=True,
                        use_z=True, use_cascade=True, seeds=None):
    if seeds is None: seeds = ENSEMBLE_SEEDS
    test_preds = {}; X_tr_c, X_te_c = X_train.copy(), X_test.copy()
    cur_names = list(feat_names)
    for target in TARGET_COLS:
        if use_bm:
            pm = {pid: np.mean(y_dict[target][pids_train == pid]) for pid in np.unique(pids_train)}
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
                pz_tr = prior_tr if use_bm else None; pz_te = prior_te if use_bm else None
            Xz_tr = np.nan_to_num(Xz_tr, nan=0, posinf=0, neginf=0)
            Xz_te = np.nan_to_num(Xz_te, nan=0, posinf=0, neginf=0)
            params = XGB_BASE_PARAMS.copy(); params["random_state"] = seed
            if use_mono: params["monotone_constraints"] = get_monotone_constraints(cur_names, target)
            if use_inter: params["interaction_constraints"] = str(get_interaction_constraints(cur_names))
            mdl = xgb.XGBRegressor(**params)
            if use_bm:
                mdl.fit(Xz_tr, yz_tr, base_margin=pz_tr)
                zp = mdl.predict(Xz_te, base_margin=pz_te)
            else: mdl.fit(Xz_tr, yz_tr); zp = mdl.predict(Xz_te)
            seed_preds.append(unscale_predictions(zp, pids_test, ts) if use_z else zp)
        y_pred_test = np.mean(seed_preds, axis=0)
        test_preds[target] = y_pred_test
        if use_cascade and target != TARGET_COLS[-1]:
            train_preds_seeds = []
            for seed in seeds:
                if use_z:
                    Xz, fs = z_transform_features(X_tr_c, pids_train)
                    yz, ts = z_transform_targets(y_dict[target], pids_train)
                    pz = z_transform_base_margin(prior_tr, pids_train, ts) if use_bm else None
                else: Xz = X_tr_c.copy(); yz = y_dict[target]; ts = None; pz = prior_tr if use_bm else None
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
    for t in TARGET_COLS: print(f"    {t} pred std: {np.std(test_preds[t]):.4f}")
    return sub


# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    t_start = time.time()
    print("=" * 70)
    print("  v23: KITCHEN SINK + LEARNED FEATURES")
    print("  v6 features + FDA + MiniRocket + DTW + Temporal + DAE + Multi-Model")
    print("=" * 70)

    # ── Load ──
    print("\n[1/8] Loading data...")
    train_df, ts_tr = load_and_parse("train.csv")
    test_df, ts_te = load_and_parse("test.csv")
    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}
    n_tr, n_te = len(train_df), len(test_df)
    print(f"  Train: {n_tr}, Test: {n_te}")

    # ── Feature extraction ──
    print("\n[2/8] Feature Extraction — 5 modules...")

    # Module 0: v6 tabular features (~1,056)
    print("\n  Module 0: v6 Tabular Features (14 extraction functions)")
    t0 = time.time()
    v6 = _load_v6_module()
    v6_tr_df = v6.build_features(train_df, ts_tr, participant_ids=pd.Series(pids_tr), label="train")
    v6_te_df = v6.build_features(test_df, ts_te, participant_ids=pd.Series(pids_te), label="test")

    # Align columns
    common_cols = sorted(set(v6_tr_df.columns) & set(v6_te_df.columns))
    v6_tr_df = v6_tr_df[common_cols]
    v6_te_df = v6_te_df[common_cols]
    X_v6_tr = v6_tr_df.values.astype(np.float64)
    X_v6_te = v6_te_df.values.astype(np.float64)
    v6_names = list(v6_tr_df.columns)
    print(f"    v6 total: {len(v6_names)} features in {time.time()-t0:.1f}s")

    # Module 1: FDA Splines (47)
    print("\n  Module 1: FDA Splines")
    t0 = time.time()
    fda_tr_df = compute_fda_features(ts_tr, n_tr)
    fda_te_df = compute_fda_features(ts_te, n_te)
    X_fda_tr = fda_tr_df.values.astype(np.float64)
    X_fda_te = fda_te_df.values.astype(np.float64)
    fda_names = list(fda_tr_df.columns)
    print(f"    {len(fda_names)} features in {time.time()-t0:.1f}s")

    # Module 2: MiniRocket (100 PCA)
    print("\n  Module 2: MiniRocket")
    t0 = time.time()
    arr_tr = build_3d_arrays(ts_tr, n_tr, ROCKET_COLS)
    arr_te = build_3d_arrays(ts_te, n_te, ROCKET_COLS)
    X_rk_tr, X_rk_te, rk_names = compute_minirocket_features(arr_tr, arr_te, 100)
    print(f"    {len(rk_names)} features in {time.time()-t0:.1f}s")

    # Module 3: DTW
    print("\n  Module 3: DTW")
    t0 = time.time()
    dtw_tr_df = compute_dtw_features(ts_tr, n_tr, pids_tr)
    dtw_te_df = compute_dtw_features(ts_te, n_te, pids_te)
    X_dtw_tr = dtw_tr_df.values.astype(np.float64)
    X_dtw_te = dtw_te_df.values.astype(np.float64)
    dtw_names = list(dtw_tr_df.columns)
    print(f"    {len(dtw_names)} features in {time.time()-t0:.1f}s")

    # Module 4: Temporal
    print("\n  Module 4: Temporal")
    t0 = time.time()
    tmp_tr_df = compute_temporal_features(ts_tr, n_tr)
    tmp_te_df = compute_temporal_features(ts_te, n_te)
    X_tmp_tr = tmp_tr_df.values.astype(np.float64)
    X_tmp_te = tmp_te_df.values.astype(np.float64)
    tmp_names = list(tmp_tr_df.columns)
    print(f"    {len(tmp_names)} features in {time.time()-t0:.1f}s")

    # ── Assemble feature stacks ──
    print("\n[3/8] Assembling feature stacks...")

    # v6 only (for Exp A, C)
    print(f"  v6 only: {len(v6_names)} features")

    # Full stack = v6 + FDA + Rocket + DTW + Temporal
    X_full_tr = np.hstack([X_v6_tr, X_fda_tr, X_rk_tr, X_dtw_tr, X_tmp_tr])
    X_full_te = np.hstack([X_v6_te, X_fda_te, X_rk_te, X_dtw_te, X_tmp_te])
    full_names = v6_names + fda_names + rk_names + dtw_names + tmp_names
    print(f"  Full stack: {len(full_names)} features")

    # ── Denoising Autoencoder (subprocess to avoid sktime/PyTorch memory conflict) ──
    print("\n[4/8] Supervised Denoising Autoencoder (Jane Street inspired)...")
    t0 = time.time()
    import pickle, subprocess, tempfile
    dae_ok = False
    try:
        tmpdir = tempfile.mkdtemp(prefix="v23_dae_")
        inp_path = os.path.join(tmpdir, "dae_input.pkl")
        out_path = os.path.join(tmpdir, "dae_output.pkl")

        # Save inputs
        Y_matrix = np.column_stack([y_dict[t] for t in TARGET_COLS])
        with open(inp_path, "wb") as f:
            pickle.dump({
                "X_full_tr": X_full_tr, "X_full_te": X_full_te,
                "Y": Y_matrix, "pids_tr": pids_tr,
                "SEED": SEED, "DAE_LATENT_DIM": DAE_LATENT_DIM,
                "DAE_NOISE_STD": DAE_NOISE_STD, "DAE_EPOCHS": DAE_EPOCHS,
                "DAE_LR": DAE_LR, "DAE_BATCH": DAE_BATCH,
            }, f)

        # DAE subprocess script
        dae_script = os.path.join(tmpdir, "run_dae.py")
        with open(dae_script, "w") as f:
            f.write('''#!/usr/bin/env python3
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
import pickle, sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

with open(sys.argv[1], "rb") as f:
    data = pickle.load(f)

X_full_tr = data["X_full_tr"]; X_full_te = data["X_full_te"]
Y = data["Y"]; pids = data["pids_tr"]
SEED = data["SEED"]; LAT = data["DAE_LATENT_DIM"]
NOISE = data["DAE_NOISE_STD"]; EPOCHS = data["DAE_EPOCHS"]
LR = data["DAE_LR"]; BS = data["DAE_BATCH"]
n_features = X_full_tr.shape[1]; n_targets = Y.shape[1]

class SupervisedDAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, 512), nn.BatchNorm1d(512), nn.SiLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.2),
            nn.Linear(256, LAT))
        self.decoder = nn.Sequential(
            nn.Linear(LAT, 256), nn.BatchNorm1d(256), nn.SiLU(),
            nn.Linear(256, 512), nn.BatchNorm1d(512), nn.SiLU(),
            nn.Linear(512, n_features))
        self.predictor = nn.Sequential(nn.Linear(LAT, 32), nn.SiLU(), nn.Linear(32, n_targets))
    def forward(self, x, add_noise=True):
        if add_noise and self.training:
            x = x + torch.randn_like(x) * NOISE
        lat = self.encoder(x)
        return lat, self.decoder(lat), self.predictor(lat)

device = torch.device("cpu")
scaler_x = StandardScaler()
X_s = scaler_x.fit_transform(np.nan_to_num(X_full_tr, nan=0, posinf=0, neginf=0))
scaler_y = StandardScaler()
Y_s = scaler_y.fit_transform(Y)

# OOF latent
oof_lat = np.zeros((len(X_full_tr), LAT), dtype=np.float64)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
for fold, (tr_idx, val_idx) in enumerate(skf.split(X_s, pids)):
    X_tr = torch.FloatTensor(X_s[tr_idx]).to(device)
    Y_tr = torch.FloatTensor(Y_s[tr_idx]).to(device)
    X_val = torch.FloatTensor(X_s[val_idx]).to(device)
    ds = TensorDataset(X_tr, Y_tr)
    dl = DataLoader(ds, batch_size=BS, shuffle=True)
    model = SupervisedDAE().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    model.train()
    for e in range(EPOCHS):
        for xb, yb in dl:
            lat, rec, pred = model(xb)
            loss = nn.MSELoss()(rec, xb) + 0.5 * nn.MSELoss()(pred, yb)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        vl, _, _ = model(X_val, add_noise=False)
        oof_lat[val_idx] = vl.cpu().numpy()
    print(f"  DAE fold {fold+1}/5 done")

# Test latent (average 3 seeds)
X_te_s = scaler_x.transform(np.nan_to_num(X_full_te, nan=0, posinf=0, neginf=0))
all_lat = []
for s in [SEED, SEED+1, SEED+2]:
    torch.manual_seed(s)
    X_tr_t = torch.FloatTensor(X_s).to(device)
    Y_tr_t = torch.FloatTensor(Y_s).to(device)
    X_te_t = torch.FloatTensor(X_te_s).to(device)
    model = SupervisedDAE().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ds = TensorDataset(X_tr_t, Y_tr_t)
    dl = DataLoader(ds, batch_size=BS, shuffle=True)
    model.train()
    for e in range(EPOCHS):
        for xb, yb in dl:
            lat, rec, pred = model(xb)
            loss = nn.MSELoss()(rec, xb) + 0.5 * nn.MSELoss()(pred, yb)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        tl, _, _ = model(X_te_t, add_noise=False)
        all_lat.append(tl.cpu().numpy())
test_lat = np.mean(all_lat, axis=0)
print(f"  DAE test latent: {test_lat.shape}")

with open(sys.argv[2], "wb") as f:
    pickle.dump({"oof_latent": oof_lat, "test_latent": test_lat}, f)
print("DAE DONE")
''')

        print("    Running DAE in subprocess (isolating PyTorch)...")
        result = subprocess.run(
            [sys.executable, dae_script, inp_path, out_path],
            capture_output=True, text=True, timeout=600
        )
        print(result.stdout)
        if result.returncode != 0:
            print(f"    ⚠ DAE subprocess failed (exit {result.returncode}):")
            print(result.stderr[-500:] if result.stderr else "no stderr")
            raise RuntimeError("DAE subprocess failed")

        with open(out_path, "rb") as f:
            dae_result = pickle.load(f)
        dae_oof_tr = dae_result["oof_latent"]
        dae_te = dae_result["test_latent"]
        dae_names = [f"dae_latent_{j}" for j in range(DAE_LATENT_DIM)]
        dae_ok = True
        print(f"    DAE complete in {time.time()-t0:.1f}s ({DAE_LATENT_DIM} latent features)")

    except Exception as e:
        print(f"    ⚠ DAE FAILED: {e}")
        print("    Skipping DAE-dependent experiments (D, E, G)")

    # Full + DAE (if available)
    if dae_ok:
        X_full_dae_tr = np.hstack([X_full_tr, dae_oof_tr])
        X_full_dae_te = np.hstack([X_full_te, dae_te])
        full_dae_names = full_names + dae_names
        print(f"  Full + DAE: {len(full_dae_names)} features")
    else:
        X_full_dae_tr = X_full_dae_te = None
        full_dae_names = None

    # ════════════════════════════════════════════════════════════════════════
    #  EXPERIMENTS
    # ════════════════════════════════════════════════════════════════════════
    print(f"\n[5/8] Experiments ({N_SPLITS}-fold × {N_REPEATS} reps × {len(ENSEMBLE_SEEDS)} seeds)")
    print("=" * 70)

    results = {}
    all_oof = {}

    # ── A: v6 features + XGBoost (no physics constraints — v22b showed constraints hurt) ──
    print("\n  ═══ A: v6 FEATURES + XGBoost (no constraints) ═══")
    oof_a, smse_a = run_cascading_xgb(X_v6_tr, y_dict, pids_tr, v6_names, "A",
                                       use_bm=True, use_mono=False, use_inter=False, use_z=True)
    results["A: v6 + XGB"] = smse_a
    all_oof["A"] = oof_a

    # ── B: Full stack + XGBoost (no constraints) ──
    print("\n  ═══ B: FULL STACK + XGBoost (no constraints) ═══")
    print(f"  Features: {len(full_names)}")
    oof_b, smse_b = run_cascading_xgb(X_full_tr, y_dict, pids_tr, full_names, "B",
                                       use_bm=True, use_mono=False, use_inter=False, use_z=True)
    results["B: Full + XGB"] = smse_b
    all_oof["B"] = oof_b

    # ── C: v6 features + BayesianRidge ──
    print("\n  ═══ C: v6 FEATURES + BayesianRidge ═══")
    oof_c, smse_c = run_cascading_bayesian(X_v6_tr, y_dict, pids_tr, v6_names, "C")
    results["C: v6 + BayesRidge"] = smse_c
    all_oof["C"] = oof_c

    # ── D: Full + DAE + XGBoost (Jane Street) ══
    if dae_ok:
        print("\n  ═══ D: FULL + DAE + XGBoost (Jane Street approach) ═══")
        print(f"  Features: {len(full_dae_names)}")
        oof_d, smse_d = run_cascading_xgb(X_full_dae_tr, y_dict, pids_tr, full_dae_names, "D",
                                           use_bm=True, use_mono=False, use_inter=False, use_z=True)
        results["D: Full+DAE + XGB"] = smse_d
        all_oof["D"] = oof_d
    else:
        print("\n  ═══ D: SKIPPED (DAE unavailable) ═══")

    # ── E: Full + DAE + BayesianRidge ──
    if dae_ok:
        print("\n  ═══ E: FULL + DAE + BayesianRidge ═══")
        print(f"  Features: {len(full_dae_names)}")
        oof_e, smse_e = run_cascading_bayesian(X_full_dae_tr, y_dict, pids_tr, full_dae_names, "E")
        results["E: Full+DAE + BayesRidge"] = smse_e
        all_oof["E"] = oof_e
    else:
        print("\n  ═══ E: SKIPPED (DAE unavailable) ═══")

    # ── F: Full stack + MLP ──
    print("\n  ═══ F: FULL STACK + MLP ═══")
    print(f"  Features: {len(full_names)}")
    oof_f, smse_f = run_cascading_mlp(X_full_tr, y_dict, pids_tr, full_names, "F")
    results["F: Full + MLP"] = smse_f
    all_oof["F"] = oof_f

    # ── G: Full + DAE + MLP (Jane Street full) ──
    if dae_ok:
        print("\n  ═══ G: FULL + DAE + MLP (Jane Street full) ═══")
        print(f"  Features: {len(full_dae_names)}")
        oof_g, smse_g = run_cascading_mlp(X_full_dae_tr, y_dict, pids_tr, full_dae_names, "G")
        results["G: Full+DAE + MLP"] = smse_g
        all_oof["G"] = oof_g
    else:
        print("\n  ═══ G: SKIPPED (DAE unavailable) ═══")

    # ── H: Weighted Ensemble of best experiments ──
    print("\n  ═══ H: WEIGHTED ENSEMBLE ═══")
    # Pick top 3 by CV and blend
    sorted_results = sorted(results.items(), key=lambda x: x[1])
    top3_keys = [k.split(":")[0].strip() for k, v in sorted_results[:3]]
    print(f"  Top 3: {top3_keys}")

    # Weight by inverse sMSE
    weights = {}
    total_inv = 0
    for key in top3_keys:
        inv = 1.0 / results[[k for k in results if k.startswith(key)][0]]
        weights[key] = inv
        total_inv += inv
    for key in weights:
        weights[key] /= total_inv

    oof_h = {}
    for target in TARGET_COLS:
        blend = np.zeros(n_tr)
        for key in top3_keys:
            blend += weights[key] * all_oof[key][target]
        oof_h[target] = blend

    smse_h_parts = [compute_lb_metric(y_dict[t], oof_h[t], t) for t in TARGET_COLS]
    smse_h = np.mean(smse_h_parts)
    results["H: Weighted Ensemble"] = smse_h
    for t, s in zip(TARGET_COLS, smse_h_parts):
        print(f"      {t:12s}: sMSE = {s:.6f}")
    print(f"      {'AVERAGE':12s}: sMSE = {smse_h:.6f}")
    print(f"  Weights: {', '.join(f'{k}={v:.2f}' for k, v in weights.items())}")

    # ════════════════════════════════════════════════════════════════════════
    #  RESULTS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [6/8] RESULTS")
    print("=" * 70)

    v17_ref = 0.008039
    leader_ref = 0.006619
    print(f"\n  {'Experiment':<50s} {'sMSE':>10s} {'vs v17':>10s}")
    print(f"  {'-'*40}  {'-'*10}  {'-'*10}")
    print(f"  {'v17 LB ref':<50s} {v17_ref:10.6f}  {'baseline':>10s}")
    print(f"  {'Leader':<50s} {leader_ref:10.6f}  {(leader_ref-v17_ref)/v17_ref:>+10.2%}")
    print()

    for name, smse in sorted(results.items(), key=lambda x: x[1]):
        delta = (smse - v17_ref) / v17_ref
        marker = " ★" if smse == min(results.values()) else "  "
        print(f" {marker} {name:<50s} {smse:10.6f}  {delta:>+10.2%}")

    # ════════════════════════════════════════════════════════════════════════
    #  SUBMISSIONS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [7/8] SUBMISSIONS")
    print("=" * 70)

    template_ids = test_df["id"].values

    # Generate for top submissions
    submissions = {
        "B_full_xgb": (X_full_tr, X_full_te, full_names, True, False, False, True),
    }
    if dae_ok:
        submissions["D_full_dae_xgb"] = (X_full_dae_tr, X_full_dae_te, full_dae_names, True, False, False, True)

    for label, (Xtr, Xte, names, bm, mono, inter, z) in submissions.items():
        fname = os.path.join(SUB_DIR, f"submission_v23_{label}.csv")
        print(f"\n  {label}:")
        generate_submission(Xtr, y_dict, pids_tr, Xte, pids_te, names, template_ids, fname,
                            use_bm=bm, use_mono=mono, use_inter=inter, use_z=z)

    # Ensemble submission — use best single model
    print(f"\n  H_ensemble:")
    best_key = sorted_results[0][0].split(":")[0].strip()
    fname = os.path.join(SUB_DIR, "submission_v23_H_ensemble_best.csv")
    if best_key == "D" and dae_ok:
        print(f"  Best single model is D (DAE+XGB), using that for the ensemble submission")
        generate_submission(X_full_dae_tr, y_dict, pids_tr, X_full_dae_te, pids_te,
                            full_dae_names, template_ids, fname,
                            use_bm=True, use_mono=False, use_inter=False, use_z=True)
    else:
        print(f"  Best single model is {best_key}, using full stack for ensemble")
        generate_submission(X_full_tr, y_dict, pids_tr, X_full_te, pids_te,
                            full_names, template_ids, fname,
                            use_bm=True, use_mono=False, use_inter=False, use_z=True)

    # ════════════════════════════════════════════════════════════════════════
    #  DONE
    # ════════════════════════════════════════════════════════════════════════
    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  v23 DONE in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
