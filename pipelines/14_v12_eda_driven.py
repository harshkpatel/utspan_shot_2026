#!/usr/bin/env python3
"""
14_v12_eda_driven.py — SPL × UTSPAN 2026 Data Challenge
=========================================================
v12: EDA-Driven Improvements

Key insights from deep EDA (13_deep_eda.py):
  1. Angle is nearly optimal (0.007505 vs noise 0.007360)
     → Apply shrinkage toward PID mean (α=0.48 → -5%)
  2. Depth is our WORST target (0.009606)
     → Each PID has strong but DIFFERENT correlated features (r=0.5+)
     → Need PID-specific feature selection
  3. Left_right (0.007584) also highly PID-specific
     → PID 4 & 5 have r=0.6+ features
  4. PID 5 is a chaos agent (std=4.07 angle, 8.1 depth)
     → Needs more regularization
  5. PID 4 has angle↔depth anticorrelation (r=-0.56)
     → Multi-target residual could help

EXPERIMENTS:
  A. v6 baseline (confirm 0.008232)
  B. v6 + angle shrinkage (α=0.48)
  C. v6 + per-PID feature pre-selection (keep top-N per-PID correlated feats)
  D. v6 + PID-adaptive regularization (more reg for noisy PIDs)
  E. v6 + all of above combined
  F. v6 + multi-target (predict all 3 targets, use cross-target features)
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

# Per-PID adaptive params based on EDA variance analysis
# More regularization for high-variance PIDs
PID_PARAMS = {
    1: {"reg_alpha": 1.5, "reg_lambda": 5.0, "min_child_weight": 10},
    2: {"reg_alpha": 1.5, "reg_lambda": 5.0, "min_child_weight": 10},
    3: {"reg_alpha": 2.0, "reg_lambda": 6.0, "min_child_weight": 12},  # tighter variance
    4: {"reg_alpha": 2.0, "reg_lambda": 6.0, "min_child_weight": 10},  # angle-depth corr
    5: {"reg_alpha": 3.0, "reg_lambda": 8.0, "min_child_weight": 15},  # chaos agent
}

# Per-target PID-specific params: depth/LR need different regularization
PID_TARGET_PARAMS = {
    "angle": {
        1: {"max_depth": 2, "n_estimators": 300},  # tight, only 1.3 std
        2: {"max_depth": 3, "n_estimators": 400},
        3: {"max_depth": 2, "n_estimators": 300},  # tight, only 1.6 std
        4: {"max_depth": 3, "n_estimators": 500},
        5: {"max_depth": 4, "n_estimators": 500},  # more flexible for wild PID 5
    },
    "depth": {
        1: {"max_depth": 3, "n_estimators": 500},
        2: {"max_depth": 3, "n_estimators": 500},
        3: {"max_depth": 2, "n_estimators": 400},  # only 2.3 std, keep tight
        4: {"max_depth": 3, "n_estimators": 500},
        5: {"max_depth": 4, "n_estimators": 600, "min_child_weight": 8},  # 8.1 std - need flexibility
    },
    "left_right": {
        1: {"max_depth": 3, "n_estimators": 500},
        2: {"max_depth": 3, "n_estimators": 500},
        3: {"max_depth": 2, "n_estimators": 400},  # 2.8 std
        4: {"max_depth": 3, "n_estimators": 500},
        5: {"max_depth": 4, "n_estimators": 600, "min_child_weight": 8},  # 4.1 std
    },
}

SHRINKAGE_ALPHAS = {"angle": 0.48, "depth": 0.0, "left_right": 0.0}

def compute_lb_metric(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


def per_pid_feature_preselection(X, y, feat_names, pid_mask, top_n=100):
    """Select top_n features with highest |Pearson r| with target for this PID."""
    X_pid = X[pid_mask]
    y_pid = y[pid_mask]
    
    correlations = []
    for i, fname in enumerate(feat_names):
        col = X_pid[:, i]
        valid = ~np.isnan(col) & ~np.isinf(col)
        if valid.sum() > 10:
            r, p = sp_stats.pearsonr(col[valid], y_pid[valid])
            if not np.isnan(r):
                correlations.append((i, abs(r)))
    
    correlations.sort(key=lambda x: -x[1])
    selected_idx = [c[0] for c in correlations[:top_n]]
    return sorted(selected_idx)


def loocv_standard(X, y, pids, feat_names, target, label="baseline"):
    """Standard per-PID LOOCV with XGBoost."""
    unique_pids = sorted(np.unique(pids))
    oof = np.zeros(len(y))
    
    for pid in unique_pids:
        mask = pids == pid
        X_pid = X[mask].copy()
        y_pid = y[mask].copy()
        
        # Clean 
        med = np.nanmedian(X_pid, axis=0)
        X_pid = np.where(np.isnan(X_pid), med[np.newaxis, :], X_pid)
        X_pid = np.where(np.isinf(X_pid), 0, X_pid)
        
        n = len(X_pid)
        loo = LeaveOneOut()
        
        for tr, val in loo.split(X_pid):
            params = XGB_PARAMS.copy()
            m = xgb.XGBRegressor(**params)
            m.fit(X_pid[tr], y_pid[tr])
            oof[np.where(mask)[0][val]] = m.predict(X_pid[val])
    
    smse = compute_lb_metric(y, oof, target)
    return smse, oof


def loocv_with_shrinkage(X, y, pids, feat_names, target, alphas_to_test=None):
    """Standard LOOCV + optimal shrinkage toward PID mean."""
    smse_base, oof = loocv_standard(X, y, pids, feat_names, target)
    
    if alphas_to_test is None:
        alphas_to_test = np.arange(0, 0.6, 0.02)
    
    unique_pids = sorted(np.unique(pids))
    best_alpha = 0
    best_smse = smse_base
    
    for alpha in alphas_to_test:
        shrunk = oof.copy()
        for pid in unique_pids:
            mask = pids == pid
            # Use LOO PID mean (excluding test point)
            indices = np.where(mask)[0]
            for idx in indices:
                others = y[mask & (np.arange(len(y)) != idx)]
                pid_mean = np.mean(others)
                shrunk[idx] = (1 - alpha) * oof[idx] + alpha * pid_mean
        
        s = compute_lb_metric(y, shrunk, target)
        if s < best_smse:
            best_smse = s
            best_alpha = alpha
    
    return best_smse, best_alpha, oof


def loocv_pid_features(X, y, pids, feat_names, target, top_n=100):
    """Per-PID LOOCV with PID-specific feature preselection."""
    unique_pids = sorted(np.unique(pids))
    oof = np.zeros(len(y))
    
    for pid in unique_pids:
        mask = pids == pid
        X_pid = X[mask].copy()
        y_pid = y[mask].copy()
        
        # Clean
        med = np.nanmedian(X_pid, axis=0)
        X_pid = np.where(np.isnan(X_pid), med[np.newaxis, :], X_pid)
        X_pid = np.where(np.isinf(X_pid), 0, X_pid)
        
        n = len(X_pid)
        loo = LeaveOneOut()
        
        for tr, val in loo.split(X_pid):
            # Select features using training fold only (no leakage!)
            tr_corrs = []
            for i in range(X_pid.shape[1]):
                col = X_pid[tr, i]
                valid = ~np.isnan(col) & ~np.isinf(col)
                if valid.sum() > 8:
                    r, p = sp_stats.pearsonr(col[valid], y_pid[tr][valid])
                    if not np.isnan(r):
                        tr_corrs.append((i, abs(r)))
            
            tr_corrs.sort(key=lambda x: -x[1])
            selected = [c[0] for c in tr_corrs[:top_n]]
            
            if len(selected) < 5:
                selected = list(range(min(top_n, X_pid.shape[1])))
            
            params = XGB_PARAMS.copy()
            m = xgb.XGBRegressor(**params)
            m.fit(X_pid[tr][:, selected], y_pid[tr])
            oof[np.where(mask)[0][val]] = m.predict(X_pid[val][:, selected])
    
    smse = compute_lb_metric(y, oof, target)
    return smse, oof


def loocv_pid_adaptive(X, y, pids, feat_names, target):
    """Per-PID LOOCV with PID-adaptive hyperparameters."""
    unique_pids = sorted(np.unique(pids))
    oof = np.zeros(len(y))
    
    for pid in unique_pids:
        mask = pids == pid
        X_pid = X[mask].copy()
        y_pid = y[mask].copy()
        
        med = np.nanmedian(X_pid, axis=0)
        X_pid = np.where(np.isnan(X_pid), med[np.newaxis, :], X_pid)
        X_pid = np.where(np.isinf(X_pid), 0, X_pid)
        
        n = len(X_pid)
        loo = LeaveOneOut()
        
        for tr, val in loo.split(X_pid):
            params = XGB_PARAMS.copy()
            # Apply PID-specific regularization
            params.update(PID_PARAMS.get(pid, {}))
            # Apply PID+target specific params
            if target in PID_TARGET_PARAMS and pid in PID_TARGET_PARAMS[target]:
                params.update(PID_TARGET_PARAMS[target][pid])
            
            m = xgb.XGBRegressor(**params)
            m.fit(X_pid[tr], y_pid[tr])
            oof[np.where(mask)[0][val]] = m.predict(X_pid[val])
    
    smse = compute_lb_metric(y, oof, target)
    return smse, oof


def loocv_combined(X, y, pids, feat_names, target, top_n=100):
    """Combined: PID-adaptive params + PID-specific feature selection + shrinkage."""
    unique_pids = sorted(np.unique(pids))
    oof = np.zeros(len(y))
    
    for pid in unique_pids:
        mask = pids == pid
        X_pid = X[mask].copy()
        y_pid = y[mask].copy()
        
        med = np.nanmedian(X_pid, axis=0)
        X_pid = np.where(np.isnan(X_pid), med[np.newaxis, :], X_pid)
        X_pid = np.where(np.isinf(X_pid), 0, X_pid)
        
        n = len(X_pid)
        loo = LeaveOneOut()
        
        for tr, val in loo.split(X_pid):
            # PID-specific feature selection (train-only)
            tr_corrs = []
            for i in range(X_pid.shape[1]):
                col = X_pid[tr, i]
                valid = ~np.isnan(col) & ~np.isinf(col)
                if valid.sum() > 8:
                    r, p = sp_stats.pearsonr(col[valid], y_pid[tr][valid])
                    if not np.isnan(r):
                        tr_corrs.append((i, abs(r)))
            
            tr_corrs.sort(key=lambda x: -x[1])
            selected = [c[0] for c in tr_corrs[:top_n]]
            
            if len(selected) < 5:
                selected = list(range(min(top_n, X_pid.shape[1])))
            
            # PID-adaptive params
            params = XGB_PARAMS.copy()
            params.update(PID_PARAMS.get(pid, {}))
            if target in PID_TARGET_PARAMS and pid in PID_TARGET_PARAMS[target]:
                params.update(PID_TARGET_PARAMS[target][pid])
            
            m = xgb.XGBRegressor(**params)
            m.fit(X_pid[tr][:, selected], y_pid[tr])
            oof[np.where(mask)[0][val]] = m.predict(X_pid[val][:, selected])
    
    smse_base = compute_lb_metric(y, oof, target)
    
    # Apply optimal shrinkage
    best_alpha = 0
    best_smse = smse_base
    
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
    
    return smse_base, best_smse, best_alpha, oof


def loocv_multi_target_residual(X, y_dict, pids, feat_names, target):
    """Two-stage: predict other targets first, then use their predictions as features."""
    unique_pids = sorted(np.unique(pids))
    oof = np.zeros(len(y_dict[target]))
    
    other_targets = [t for t in TARGET_COLS if t != target]
    
    for pid in unique_pids:
        mask = pids == pid
        X_pid = X[mask].copy()
        y_pid = y_dict[target][mask].copy()
        
        med = np.nanmedian(X_pid, axis=0)
        X_pid = np.where(np.isnan(X_pid), med[np.newaxis, :], X_pid)
        X_pid = np.where(np.isinf(X_pid), 0, X_pid)
        
        # Get off-target predictions for augmentation
        other_oof = {}
        for ot in other_targets:
            y_ot = y_dict[ot][mask]
            other_preds = np.zeros(len(y_ot))
            loo = LeaveOneOut()
            for tr, val in loo.split(X_pid):
                m = xgb.XGBRegressor(**XGB_PARAMS)
                m.fit(X_pid[tr], y_ot[tr])
                other_preds[val] = m.predict(X_pid[val])
            other_oof[ot] = other_preds
        
        # Augment features with other target predictions
        aug_features = [X_pid]
        for ot in other_targets:
            aug_features.append(other_oof[ot].reshape(-1, 1))
        X_aug = np.hstack(aug_features)
        
        # Now LOOCV with augmented features
        loo = LeaveOneOut()
        for tr, val in loo.split(X_aug):
            params = XGB_PARAMS.copy()
            m = xgb.XGBRegressor(**params)
            m.fit(X_aug[tr], y_pid[tr])
            oof[np.where(mask)[0][val]] = m.predict(X_aug[val])
    
    smse = compute_lb_metric(y_dict[target], oof, target)
    return smse, oof


def main():
    t_start = time.time()
    print("=" * 70)
    print("  SPL × UTSPAN 2026 — v12 EDA-Driven Improvements")
    print("=" * 70)

    # ── Load data ──
    print("\n[1/5] Loading data...")
    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")
    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}

    # ── Build features ──
    print("\n[2/5] Building v6 features...")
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

    X = X_train_df.values.astype(np.float64)
    X_test = X_test_df.values.astype(np.float64)
    feat_names = list(X_train_df.columns)
    print(f"  Features: {len(feat_names)}")

    # ════════════════════════════════════════════════════════════════════════
    #  EXPERIMENTS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [3/5] RUNNING EXPERIMENTS")
    print("=" * 70)

    results = {}

    # ── A: Baseline ──
    print("\n  ── A: v6 Baseline (confirm 0.008232) ──")
    smses_a = {}
    oof_a = {}
    for target in TARGET_COLS:
        s, o = loocv_standard(X, y_dict[target], pids_tr, feat_names, target)
        smses_a[target] = s
        oof_a[target] = o
        print(f"    {target:12s}: sMSE = {s:.6f}")
    avg_a = np.mean(list(smses_a.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_a:.6f}")
    results["A: baseline"] = avg_a

    # ── B: Baseline + optimal shrinkage per target ──
    print("\n  ── B: v6 + Optimal Shrinkage ──")
    smses_b = {}
    alphas_b = {}
    for target in TARGET_COLS:
        s, alpha, o = loocv_with_shrinkage(X, y_dict[target], pids_tr, feat_names, target)
        smses_b[target] = s
        alphas_b[target] = alpha
        print(f"    {target:12s}: sMSE = {s:.6f} (α={alpha:.2f})")
    avg_b = np.mean(list(smses_b.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_b:.6f}")
    results["B: shrinkage"] = avg_b

    # ── C: PID-specific feature preselection ──
    for top_n in [50, 100, 200]:
        label = f"C{top_n}: pid-feat-{top_n}"
        print(f"\n  ── C: PID-specific Feature Selection (top {top_n}) ──")
        smses_c = {}
        for target in TARGET_COLS:
            s, o = loocv_pid_features(X, y_dict[target], pids_tr, feat_names, target, top_n=top_n)
            smses_c[target] = s
            print(f"    {target:12s}: sMSE = {s:.6f}")
        avg_c = np.mean(list(smses_c.values()))
        print(f"    {'AVERAGE':12s}: sMSE = {avg_c:.6f}")
        results[label] = avg_c

    # ── D: PID-adaptive regularization ──
    print("\n  ── D: PID-Adaptive Regularization ──")
    smses_d = {}
    oof_d = {}
    for target in TARGET_COLS:
        s, o = loocv_pid_adaptive(X, y_dict[target], pids_tr, feat_names, target)
        smses_d[target] = s
        oof_d[target] = o
        print(f"    {target:12s}: sMSE = {s:.6f}")
    avg_d = np.mean(list(smses_d.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_d:.6f}")
    results["D: pid-adaptive"] = avg_d

    # ── D2: PID-adaptive + shrinkage ──
    print("\n  ── D2: PID-Adaptive + Shrinkage ──")
    smses_d2 = {}
    unique_pids = sorted(np.unique(pids_tr))
    for target in TARGET_COLS:
        oof = oof_d[target]
        y = y_dict[target]
        best_alpha = 0
        best_smse = smses_d[target]
        
        for alpha in np.arange(0, 0.6, 0.02):
            shrunk = oof.copy()
            for pid in unique_pids:
                mask = pids_tr == pid
                indices = np.where(mask)[0]
                for idx in indices:
                    others = y[mask & (np.arange(len(y)) != idx)]
                    pid_mean = np.mean(others)
                    shrunk[idx] = (1 - alpha) * oof[idx] + alpha * pid_mean
            s = compute_lb_metric(y, shrunk, target)
            if s < best_smse:
                best_smse = s
                best_alpha = alpha
        
        smses_d2[target] = best_smse
        print(f"    {target:12s}: sMSE = {best_smse:.6f} (α={best_alpha:.2f})")
    avg_d2 = np.mean(list(smses_d2.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_d2:.6f}")
    results["D2: pid-adpt+shrink"] = avg_d2

    # ── E: Combined (PID-adaptive + PID-features + shrinkage) ──
    for top_n in [50, 100, 200]:
        label = f"E{top_n}: combined-{top_n}"
        print(f"\n  ── E: Combined (pid-feat-{top_n} + pid-adaptive + shrinkage) ──")
        smses_e = {}
        for target in TARGET_COLS:
            base_s, shrunk_s, alpha, o = loocv_combined(
                X, y_dict[target], pids_tr, feat_names, target, top_n=top_n)
            smses_e[target] = shrunk_s
            print(f"    {target:12s}: sMSE = {shrunk_s:.6f} (base={base_s:.6f}, α={alpha:.2f})")
        avg_e = np.mean(list(smses_e.values()))
        print(f"    {'AVERAGE':12s}: sMSE = {avg_e:.6f}")
        results[label] = avg_e

    # ── F: Multi-target residual ──
    print("\n  ── F: Multi-Target Residual (cross-target features) ──")
    smses_f = {}
    for target in TARGET_COLS:
        s, o = loocv_multi_target_residual(X, y_dict, pids_tr, feat_names, target)
        smses_f[target] = s
        print(f"    {target:12s}: sMSE = {s:.6f}")
    avg_f = np.mean(list(smses_f.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_f:.6f}")
    results["F: multi-target"] = avg_f

    # ════════════════════════════════════════════════════════════════════════
    #  SUMMARY
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [4/5] RESULTS SUMMARY")
    print("=" * 70)

    baseline = results["A: baseline"]
    print(f"\n  {'Experiment':<25s}  {'sMSE':>10s}  {'vs baseline':>12s}")
    print(f"  {'-'*25}  {'-'*10}  {'-'*12}")
    for name, val in sorted(results.items(), key=lambda x: x[1]):
        diff = (val / baseline - 1) * 100
        marker = " 🏆" if val == min(results.values()) else ""
        print(f"  {name:<25s}  {val:10.6f}  {diff:+11.2f}%{marker}")

    print(f"\n  v3 LB:    0.008124")
    print(f"  Top-3 LB: 0.006774")

    # ════════════════════════════════════════════════════════════════════════
    #  GENERATE SUBMISSIONS FOR BEST APPROACH
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [5/5] GENERATING SUBMISSIONS")
    print("=" * 70)

    # Generate submission for best approach
    # We'll generate for the combined approach with optimal top_n
    best_key = min(results, key=results.get)
    print(f"\n  Best approach: {best_key}")

    # Always generate: baseline + shrinkage, PID-adaptive + shrinkage, and best combined
    submissions_to_generate = [
        ("v12_shrinkage", "B"),
        ("v12_pid_adaptive_shrink", "D2"),
    ]

    for sub_name, approach in submissions_to_generate:
        print(f"\n  Generating {sub_name} submission...")

        test_preds = {}
        for target in TARGET_COLS:
            lo, hi = SCALER_INFO[target]
            y = y_dict[target]

            if approach == "B":
                # Train on all, predict test, apply shrinkage
                alpha = alphas_b[target]
                unique_pids_te = sorted(np.unique(pids_te))
                preds = np.zeros(len(pids_te))

                for pid in unique_pids_te:
                    mask_tr = pids_tr == pid
                    mask_te = pids_te == pid

                    X_pid_tr = X[mask_tr].copy()
                    y_pid_tr = y[mask_tr].copy()
                    X_pid_te = X_test[mask_te].copy()

                    med = np.nanmedian(X_pid_tr, axis=0)
                    X_pid_tr = np.where(np.isnan(X_pid_tr), med[np.newaxis, :], X_pid_tr)
                    X_pid_tr = np.where(np.isinf(X_pid_tr), 0, X_pid_tr)
                    X_pid_te = np.where(np.isnan(X_pid_te), med[np.newaxis, :], X_pid_te)
                    X_pid_te = np.where(np.isinf(X_pid_te), 0, X_pid_te)

                    m = xgb.XGBRegressor(**XGB_PARAMS)
                    m.fit(X_pid_tr, y_pid_tr)
                    raw_preds = m.predict(X_pid_te)
                    pid_mean = np.mean(y_pid_tr)
                    preds[mask_te] = (1 - alpha) * raw_preds + alpha * pid_mean

            elif approach == "D2":
                # PID-adaptive params + shrinkage
                # First get optimal alpha from CV
                oof = oof_d[target]
                best_alpha = 0
                best_smse = smses_d[target]
                for alpha in np.arange(0, 0.6, 0.02):
                    shrunk = oof.copy()
                    for pid in unique_pids:
                        mask = pids_tr == pid
                        indices = np.where(mask)[0]
                        for idx in indices:
                            others = y[mask & (np.arange(len(y)) != idx)]
                            pid_mean_loo = np.mean(others)
                            shrunk[idx] = (1 - alpha) * oof[idx] + alpha * pid_mean_loo
                    s = compute_lb_metric(y, shrunk, target)
                    if s < best_smse:
                        best_smse = s
                        best_alpha = alpha

                preds = np.zeros(len(pids_te))
                for pid in sorted(np.unique(pids_te)):
                    mask_tr = pids_tr == pid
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
                    params.update(PID_PARAMS.get(pid, {}))
                    if target in PID_TARGET_PARAMS and pid in PID_TARGET_PARAMS[target]:
                        params.update(PID_TARGET_PARAMS[target][pid])

                    m = xgb.XGBRegressor(**params)
                    m.fit(X_pid_tr, y_pid_tr)
                    raw_preds = m.predict(X_pid_te)
                    pid_mean = np.mean(y_pid_tr)
                    preds[mask_te] = (1 - best_alpha) * raw_preds + best_alpha * pid_mean

            test_preds[target] = preds

        # Scale and save
        sub = pd.DataFrame({"shot_id": test_df["shot_id"]})
        for target in TARGET_COLS:
            lo, hi = SCALER_INFO[target]
            sub[target] = np.clip((test_preds[target] - lo) / (hi - lo), 0, 1)
        fname = f"submission_{sub_name}.csv"
        sub.to_csv(fname, index=False)
        print(f"  ✓ {fname}")

    # Also blend with v3
    v3 = pd.read_csv("submission_v3_fixed_final.csv")
    for sub_name in ["v12_shrinkage", "v12_pid_adaptive_shrink"]:
        v12 = pd.read_csv(f"submission_{sub_name}.csv")
        for blend_pct in [0.7, 0.5]:
            blend = v3.copy()
            for target in TARGET_COLS:
                blend[target] = blend_pct * v3[target] + (1 - blend_pct) * v12[target]
            fname = f"submission_{sub_name}_blend{int(blend_pct*100)}v3.csv"
            blend.to_csv(fname, index=False)
            print(f"  ✓ {fname}")

    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  Completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
