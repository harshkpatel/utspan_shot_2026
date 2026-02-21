#!/usr/bin/env python3
"""
v28: Hybrid First Principles Blueprint + Rich Features
======================================================
Combines the mathematical rigor of the First Principles Blueprint 
(Within-Subject Z-Transforms, Repeated 5-Fold Stratified CV, Target Cascading, Bayesian Ridge/GPR)
with the informational power of the v24b feature stack:
  - MotionBERT embeddings compressed to PCA(200)
  - Biomechanical handcrafted features

Usage:
  python3 pipelines/30_v28_hybrid_blueprint.py
"""

import os
import json
import time
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import BayesianRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ════════════════════════════════════════════════════════════════════════════

SEED = 42
np.random.seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
SUB_DIR = os.path.join(BASE_DIR, "submissions")
os.makedirs(SUB_DIR, exist_ok=True)

TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}

# To save space and avoid re-implementing 500 lines of biomech code, 
# we'll dynamically load it from v24b
import sys
import importlib.util

def load_v24b_module():
    module_path = os.path.join(BASE_DIR, "pipelines", "29_v24b_motionbert_biomech.py")
    spec = importlib.util.spec_from_file_location("v24b", module_path)
    v24b = importlib.util.module_from_spec(spec)
    sys.modules["v24b"] = v24b
    spec.loader.exec_module(v24b)
    return v24b

try:
    v24b = load_v24b_module()
except Exception as e:
    print(f"Failed to load v24b module: {e}")
    sys.exit(1)

# ════════════════════════════════════════════════════════════════════════════
#  FIRST PRINCIPLES SCALER
# ════════════════════════════════════════════════════════════════════════════

class WithinSubjectScaler:
    """Standardizes inputs and targets per-PID to isolate the physics manifold."""
    def __init__(self):
        self.stats = {}
    
    def fit(self, X, y, pids):
        self.stats = {}
        for pid in np.unique(pids):
            mask = pids == pid
            if mask.sum() > 0:
                self.stats[pid] = {
                    'X_mean': np.nanmean(X[mask], axis=0),
                    'X_std': np.nanstd(X[mask], axis=0) + 1e-8,
                    'y_mean': np.nanmean(y[mask], axis=0),
                    'y_std': np.nanstd(y[mask], axis=0) + 1e-8
                }
        return self
        
    def transform_X(self, X, pids):
        X_new = np.zeros_like(X)
        for pid in np.unique(pids):
            if pid not in self.stats:
                continue
            mask = pids == pid
            p_mean = self.stats[pid]['X_mean']
            p_std = self.stats[pid]['X_std']
            X_new[mask] = (X[mask] - p_mean) / p_std
        return np.nan_to_num(X_new, nan=0.0)

    def transform_y(self, y, pids):
        y_new = np.zeros_like(y)
        for pid in np.unique(pids):
            if pid not in self.stats:
                continue
            mask = pids == pid
            p_mean = self.stats[pid]['y_mean']
            p_std = self.stats[pid]['y_std']
            y_new[mask] = (y[mask] - p_mean) / p_std
        return y_new

    def inverse_transform_y(self, y_z, pids):
        y_inv = np.zeros_like(y_z)
        for pid in np.unique(pids):
            if pid not in self.stats:
                # Fallback
                p_mean, p_std = 0, 1
            else:
                p_mean = self.stats[pid]['y_mean']
                p_std = self.stats[pid]['y_std']
            mask = pids == pid
            y_inv[mask] = y_z[mask] * p_std + p_mean
        return y_inv

# ════════════════════════════════════════════════════════════════════════════
#  EVALUATION METRICS
# ════════════════════════════════════════════════════════════════════════════

def compute_smse(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)

def evaluate_repeated_kfold(X, y_dict, pids, model_class, use_cascading=True, n_splits=5, n_repeats=10, name="Model"):
    print(f"\nEvaluating {name} with Repeated {n_splits}-Fold CV ({n_repeats} repeats)...")
    
    total_smse = {t: [] for t in TARGET_COLS}
    
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED + r)
        
        y_angle = y_dict["angle"]
        y_depth = y_dict["depth"]
        y_lr = y_dict["left_right"]
        
        oof_angle = np.zeros(len(y_angle))
        oof_depth = np.zeros(len(y_depth))
        oof_lr = np.zeros(len(y_lr))
        
        # We process target by target due to cascading
        # However, StratifiedKFold.split needs y, we just pass pids to stratify by PID
        for train_idx, val_idx in skf.split(X, pids):
            X_tr, X_va = X[train_idx].copy(), X[val_idx].copy()
            pids_tr, pids_va = pids[train_idx], pids[val_idx]
            
            # --- Angle ---
            scaler_a = WithinSubjectScaler().fit(X_tr, y_angle[train_idx], pids_tr)
            X_tr_z = scaler_a.transform_X(X_tr, pids_tr)
            X_va_z = scaler_a.transform_X(X_va, pids_va)
            y_tr_z = scaler_a.transform_y(y_angle[train_idx], pids_tr)
            
            m_a = model_class("angle")
            m_a.fit(X_tr_z, y_tr_z)
            preds_a_z = m_a.predict(X_va_z)
            oof_angle[val_idx] = scaler_a.inverse_transform_y(preds_a_z, pids_va)
            
        for train_idx, val_idx in skf.split(X, pids):
            X_tr, X_va = X[train_idx].copy(), X[val_idx].copy()
            pids_tr, pids_va = pids[train_idx], pids[val_idx]
            
            # --- Depth ---
            if use_cascading:
                # Add true angle for training, pred angle for inference
                X_tr_d = np.column_stack([X_tr, y_angle[train_idx]])
                X_va_d = np.column_stack([X_va, oof_angle[val_idx]])
            else:
                X_tr_d, X_va_d = X_tr, X_va
            
            scaler_d = WithinSubjectScaler().fit(X_tr_d, y_depth[train_idx], pids_tr)
            X_tr_z = scaler_d.transform_X(X_tr_d, pids_tr)
            X_va_z = scaler_d.transform_X(X_va_d, pids_va)
            y_tr_z = scaler_d.transform_y(y_depth[train_idx], pids_tr)
            
            m_d = model_class("depth")
            m_d.fit(X_tr_z, y_tr_z)
            preds_d_z = m_d.predict(X_va_z)
            oof_depth[val_idx] = scaler_d.inverse_transform_y(preds_d_z, pids_va)
            
        for train_idx, val_idx in skf.split(X, pids):
            X_tr, X_va = X[train_idx].copy(), X[val_idx].copy()
            pids_tr, pids_va = pids[train_idx], pids[val_idx]

            # --- Left/Right ---
            if use_cascading:
                X_tr_lr = np.column_stack([X_tr, y_angle[train_idx], y_depth[train_idx]])
                X_va_lr = np.column_stack([X_va, oof_angle[val_idx], oof_depth[val_idx]])
            else:
                X_tr_lr, X_va_lr = X_tr, X_va
                
            scaler_lr = WithinSubjectScaler().fit(X_tr_lr, y_lr[train_idx], pids_tr)
            X_tr_z = scaler_lr.transform_X(X_tr_lr, pids_tr)
            X_va_z = scaler_lr.transform_X(X_va_lr, pids_va)
            y_tr_z = scaler_lr.transform_y(y_lr[train_idx], pids_tr)
            
            m_lr = model_class("left_right")
            m_lr.fit(X_tr_z, y_tr_z)
            preds_lr_z = m_lr.predict(X_va_z)
            oof_lr[val_idx] = scaler_lr.inverse_transform_y(preds_lr_z, pids_va)
            
        # Compute scores for this repeat
        total_smse["angle"].append(compute_smse(y_angle, oof_angle, "angle"))
        total_smse["depth"].append(compute_smse(y_depth, oof_depth, "depth"))
        total_smse["left_right"].append(compute_smse(y_lr, oof_lr, "left_right"))

    avg_a = np.mean(total_smse["angle"])
    avg_d = np.mean(total_smse["depth"])
    avg_lr = np.mean(total_smse["left_right"])
    std_a = np.std(total_smse["angle"])
    std_d = np.std(total_smse["depth"])
    std_lr = np.std(total_smse["left_right"])
    
    total_avg = (avg_a + avg_d + avg_lr) / 3
    
    print(f"  Result for {name}:")
    print(f"    Angle: {avg_a:.6f} \u00B1 {std_a:.6f}")
    print(f"    Depth: {avg_d:.6f} \u00B1 {std_d:.6f}")
    print(f"    L / R: {avg_lr:.6f} \u00B1 {std_lr:.6f}")
    print(f"    TOTAL: {total_avg:.6f}\n")
    return total_avg

# ════════════════════════════════════════════════════════════════════════════
#  MODEL FACTORIES
# ════════════════════════════════════════════════════════════════════════════

def get_bayesian_ridge(target):
    return BayesianRidge(max_iter=300, compute_score=True)

def get_gpr(target):
    # Gaussian Processes are sensitive to dimension.
    kernel = 1.0 * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-3, 1e1))
    return GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2, random_state=SEED, normalize_y=True)

def get_xgb(target):
    # A generic regularized XGBoost config
    return xgb.XGBRegressor(
        max_depth=3, learning_rate=0.03, n_estimators=400,
        subsample=0.8, colsample_bytree=0.5, min_child_weight=5,
        reg_alpha=1.0, reg_lambda=5.0,
        random_state=SEED, n_jobs=-1, verbosity=0, tree_method="hist"
    )

def get_xgb_unregularized(target):
    # Less regularized XGBoost to see if Z-transform helps it extrapolate
    return xgb.XGBRegressor(
        max_depth=4, learning_rate=0.03, n_estimators=400,
        subsample=0.8, colsample_bytree=0.5, min_child_weight=1,
        reg_alpha=0.01, reg_lambda=0.5,
        random_state=SEED, n_jobs=-1, verbosity=0, tree_method="hist"
    )

# ════════════════════════════════════════════════════════════════════════════
#  SUBMISSION GENERATION
# ════════════════════════════════════════════════════════════════════════════

def generate_submission(X_tr_full, y_dict, pids_tr, X_te_full, pids_te, test_ids, model_class, name):
    print(f"\nGenerating submission for {name}...")
    
    y_angle = y_dict["angle"]
    y_depth = y_dict["depth"]
    y_lr = y_dict["left_right"]
    
    sub = pd.DataFrame({"id": test_ids})
    preds = {}
    
    # ── 1. Angle ──
    scaler_a = WithinSubjectScaler().fit(X_tr_full, y_angle, pids_tr)
    X_tr_z = scaler_a.transform_X(X_tr_full, pids_tr)
    X_te_z = scaler_a.transform_X(X_te_full, pids_te) # Note: assumes test PIDs are in train PIDs, which they are
    y_tr_z = scaler_a.transform_y(y_angle, pids_tr)
    
    m_a = model_class("angle")
    print("  Training Angle model...")
    m_a.fit(X_tr_z, y_tr_z)
    
    # Get predictions on train (for cascading) and test
    preds_a_z_tr = m_a.predict(X_tr_z)
    preds_a_tr = scaler_a.inverse_transform_y(preds_a_z_tr, pids_tr)
    preds_a_z_te = m_a.predict(X_te_z)
    preds_a_te = scaler_a.inverse_transform_y(preds_a_z_te, pids_te)
    preds["angle"] = preds_a_te
    
    # ── 2. Depth ──
    X_tr_d = np.column_stack([X_tr_full, preds_a_tr])
    X_te_d = np.column_stack([X_te_full, preds_a_te])
    
    scaler_d = WithinSubjectScaler().fit(X_tr_d, y_depth, pids_tr)
    X_tr_z = scaler_d.transform_X(X_tr_d, pids_tr)
    X_te_z = scaler_d.transform_X(X_te_d, pids_te)
    y_tr_z = scaler_d.transform_y(y_depth, pids_tr)
    
    m_d = model_class("depth")
    print("  Training Depth model...")
    m_d.fit(X_tr_z, y_tr_z)
    
    preds_d_z_tr = m_d.predict(X_tr_z)
    preds_d_tr = scaler_d.inverse_transform_y(preds_d_z_tr, pids_tr)
    preds_d_z_te = m_d.predict(X_te_z)
    preds_d_te = scaler_d.inverse_transform_y(preds_d_z_te, pids_te)
    preds["depth"] = preds_d_te
    
    # ── 3. Left/Right ──
    X_tr_lr = np.column_stack([X_tr_full, preds_a_tr, preds_d_tr])
    X_te_lr = np.column_stack([X_te_full, preds_a_te, preds_d_te])
    
    scaler_lr = WithinSubjectScaler().fit(X_tr_lr, y_lr, pids_tr)
    X_tr_z = scaler_lr.transform_X(X_tr_lr, pids_tr)
    X_te_z = scaler_lr.transform_X(X_te_lr, pids_te)
    y_tr_z = scaler_lr.transform_y(y_lr, pids_tr)
    
    m_lr = model_class("left_right")
    print("  Training Left/Right model...")
    m_lr.fit(X_tr_z, y_tr_z)
    
    preds_lr_z_te = m_lr.predict(X_te_z)
    preds_lr_te = scaler_lr.inverse_transform_y(preds_lr_z_te, pids_te)
    preds["left_right"] = preds_lr_te
    
    # Scale back to 0-1 range for submission
    for t in TARGET_COLS:
        lo, hi = SCALER_INFO[t]
        sub[t] = np.clip((preds[t] - lo) / (hi - lo), 0, 1)
        
    out_path = os.path.join(SUB_DIR, f"v28_{name.lower().replace(' ', '_')}.csv")
    sub.to_csv(out_path, index=False)
    print(f"  Saved submission to: {out_path}")

# ════════════════════════════════════════════════════════════════════════════
#  MAIN SCRIPT
# ════════════════════════════════════════════════════════════════════════════

def main():
    print(f"Loading data via v24b module...")
    train_df, train_ts = v24b.load_and_parse(os.path.join(DATA_DIR, "train.csv"))
    test_df, test_ts = v24b.load_and_parse(os.path.join(DATA_DIR, "test.csv"))
    
    y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}
    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    test_ids = test_df["id"].values
    
    print("Building H36M sequences...")
    train_seqs, train_lengths = v24b.build_h36m_sequences(train_ts, len(train_df))
    test_seqs, test_lengths = v24b.build_h36m_sequences(test_ts, len(test_df))
    train_lengths = [min(l, v24b.MAX_FRAMES) for l in train_lengths]
    test_lengths = [min(l, v24b.MAX_FRAMES) for l in test_lengths]
    
    print("Computing biomechanical features...")
    bio_train = v24b.compute_biomechanical_features(train_seqs, train_lengths)
    bio_test = v24b.compute_biomechanical_features(test_seqs, test_lengths)
    X_bio_train = bio_train.values
    X_bio_test = bio_test.values
    
    emb_cache_tr = os.path.join(CACHE_DIR, "motionbert_emb_train.npy")
    emb_cache_te = os.path.join(CACHE_DIR, "motionbert_emb_test.npy")
    
    if os.path.exists(emb_cache_tr) and os.path.exists(emb_cache_te):
        print("Loading cached MotionBERT embeddings...")
        X_emb_train = np.load(emb_cache_tr)
        X_emb_test = np.load(emb_cache_te)
    else:
        print("ERROR: MotionBERT embeddings not found in cache. Run v24b first.")
        return
        
    print(f"Computing PCA(200) on {X_emb_train.shape[1]} embeddings...")
    pca = PCA(n_components=200, random_state=SEED)
    X_pca_train = pca.fit_transform(X_emb_train)
    X_pca_test = pca.transform(X_emb_test)
    
    X_train_full = np.hstack([X_bio_train, X_pca_train])
    X_test_full = np.hstack([X_bio_test, X_pca_test])
    print(f"Final Feature Matrix: train={X_train_full.shape}, test={X_test_full.shape}")

    # -------- EVALUATION --------
    print("\n--- Starting Repeated K-Fold CV ---")
    
    evaluate_repeated_kfold(
        X_train_full, y_dict, pids_tr, 
        model_class=get_bayesian_ridge, 
        use_cascading=True, 
        n_repeats=5, 
        name="Bayesian Ridge Regression (Cascaded)"
    )
    
    evaluate_repeated_kfold(
        X_train_full, y_dict, pids_tr, 
        model_class=get_gpr, 
        use_cascading=True, 
        n_repeats=1, 
        name="Gaussian Process (Cascaded)"
    )
    
    evaluate_repeated_kfold(
        X_train_full, y_dict, pids_tr, 
        model_class=get_xgb, 
        use_cascading=True, 
        n_repeats=5, 
        name="XGBoost Regularized (Cascaded)"
    )
    
    evaluate_repeated_kfold(
        X_train_full, y_dict, pids_tr, 
        model_class=get_xgb_unregularized, 
        use_cascading=True, 
        n_repeats=5, 
        name="XGBoost Unregularized (Cascaded)"
    )
    
    # -------- SUBMISSION --------
    generate_submission(
        X_train_full, y_dict, pids_tr, 
        X_test_full, pids_te, test_ids, 
        model_class=get_gpr, 
        name="gpr_cascaded"
    )
    
    generate_submission(
        X_train_full, y_dict, pids_tr, 
        X_test_full, pids_te, test_ids, 
        model_class=get_xgb, 
        name="xgb_cascaded"
    )

    print("\nDONE!")

if __name__ == "__main__":
    main()
