#!/usr/bin/env python3
"""
19_v17_gap_closing.py — SPL × UTSPAN 2026 Data Challenge
==========================================================
v17: Gap-Closing Pipeline

Diagnostic findings:
  - PID 5 has 5x the error of PID 3 (0.0158 vs 0.0032)
  - Predictions under-spread (38-68% of true variance)
  - Model diversity is useless (XGB ≈ GBM ≈ RF at the ceiling)
  - Top-20 worst shots = 42-47% of total error

Attack vectors:
  A: Per-PID hyperparameter tuning (especially for PID 5)
  B: Huber loss (reduce outlier shot impact)
  C: Prediction calibration (stretch predictions to match true variance)
  D: Per-PID feature selection (top-K SHAP features per PID x target)
  E: Multi-seed ensemble (reduce variance from random seed)
  F: Temporal features from raw sequences (1D-CNN features as additionals)
"""

import sys, os, time, json
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from xgboost import XGBRegressor
from sklearn.ensemble import GradientBoostingRegressor
import importlib.util

# Import v6 for base features
spec = importlib.util.spec_from_file_location("v6", "07_v6_stacking_pipeline.py")
v6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v6)

TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}


def compute_lb_metric(y_true, y_pred, target):
    """Competition metric: MSE on [0,1]-normalized predictions."""
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


# ════════════════════════════════════════════════════════════════════════════
#  PER-PID HYPERPARAMETER CONFIGS
# ════════════════════════════════════════════════════════════════════════════

# Baseline (what we've been using)
XGB_BASE = {
    "n_estimators": 300, "max_depth": 3, "learning_rate": 0.05,
    "subsample": 0.8, "colsample_bytree": 0.5, "reg_alpha": 1.0,
    "reg_lambda": 5.0, "min_child_weight": 5, "random_state": 42,
}

# PID 5 has high variance — needs more regularization, fewer estimators
# Also lower learning rate to avoid overfitting to outlier shots
XGB_PID5 = {
    "n_estimators": 150, "max_depth": 2, "learning_rate": 0.03,
    "subsample": 0.7, "colsample_bytree": 0.3, "reg_alpha": 3.0,
    "reg_lambda": 15.0, "min_child_weight": 10, "random_state": 42,
}

# PID-specific configs (tuned based on diagnostic)
PID_CONFIGS = {
    1: XGB_BASE.copy(),                          # OK performance
    2: XGB_BASE.copy(),                          # Average
    3: {**XGB_BASE, "max_depth": 4, "n_estimators": 400},  # Easy PID, can go deeper
    4: XGB_BASE.copy(),                          # Average
    5: XGB_PID5,                                  # Catastrophic → heavy regularization
}

# Huber-loss config (for outlier robustness)
XGB_HUBER = {
    "n_estimators": 300, "max_depth": 3, "learning_rate": 0.05,
    "subsample": 0.8, "colsample_bytree": 0.5, "reg_alpha": 1.0,
    "reg_lambda": 5.0, "min_child_weight": 5, "random_state": 42,
    "objective": "reg:pseudohubererror",
    "huber_slope": 1.0,  # transition point between L1 and L2
}


# ════════════════════════════════════════════════════════════════════════════
#  LOO-CV ENGINE
# ════════════════════════════════════════════════════════════════════════════

def loocv_flexible(X, y_all, pids, get_params_fn, label="Experiment",
                   calibrate=False, top_k_features=None):
    """
    Flexible LOO-CV with:
    - Per-PID hyperparameter configs (via get_params_fn)
    - Optional prediction calibration
    - Optional per-PID feature selection (top_k_features)
    
    Returns: results_base, results_shrink, best_alphas, oof_preds
    """
    oof_preds = {t: np.full(len(X), np.nan) for t in TARGET_COLS}
    pid_means = {t: {} for t in TARGET_COLS}
    pid_stds = {t: {} for t in TARGET_COLS}
    
    for pid in sorted(pids.unique()):
        mask = pids == pid
        for t in TARGET_COLS:
            pid_means[t][pid] = y_all[t][mask].mean()
            pid_stds[t][pid] = y_all[t][mask].std()
    
    for pid in sorted(pids.unique()):
        pid_mask = pids == pid
        X_pid = X[pid_mask].copy()
        n_pid = len(X_pid)
        
        # Feature selection per PID if requested
        if top_k_features and pid in top_k_features:
            feat_cols = top_k_features[pid]
            X_pid = X_pid[feat_cols]
        
        # Fill NaN
        for col in X_pid.columns:
            med = X_pid[col].median()
            X_pid[col] = X_pid[col].fillna(med)
        
        params = get_params_fn(pid)
        
        for target in TARGET_COLS:
            y_pid = y_all[target][pid_mask].values
            
            for loo_idx in range(n_pid):
                train_mask = np.ones(n_pid, dtype=bool)
                train_mask[loo_idx] = False
                
                Xt = X_pid.iloc[train_mask].values.astype(np.float64)
                yt = y_pid[train_mask]
                Xv = X_pid.iloc[[loo_idx]].values.astype(np.float64)
                
                model = XGBRegressor(**params)
                model.fit(Xt, yt, verbose=False)
                pred = model.predict(Xv)[0]
                
                global_idx = X_pid.index[loo_idx]
                oof_preds[target][global_idx] = pred
        
        # Post-hoc calibration: stretch predictions to match true variance
        if calibrate:
            for target in TARGET_COLS:
                pid_indices = X_pid.index
                pred_vals = oof_preds[target][pid_indices]
                valid = ~np.isnan(pred_vals)
                if valid.sum() > 2:
                    pred_mean = np.mean(pred_vals[valid])
                    pred_std = np.std(pred_vals[valid])
                    true_std = pid_stds[target][pid]
                    
                    if pred_std > 0:
                        # Stretch predictions: recenter and rescale
                        calibrated = pid_means[target][pid] + \
                            (pred_vals - pred_mean) * (true_std / pred_std)
                        oof_preds[target][pid_indices] = calibrated
    
    # Compute metrics and find optimal shrinkage
    results_base = {}
    results_shrink = {}
    best_alphas = {}
    
    for target in TARGET_COLS:
        valid = ~np.isnan(oof_preds[target])
        y_true = y_all[target].values[valid]
        y_pred = oof_preds[target][valid]
        
        base_smse = compute_lb_metric(y_true, y_pred, target)
        results_base[target] = base_smse
        
        pid_mean_arr = np.array([
            pid_means[target][pids.iloc[idx]]
            for idx in range(len(pids)) if valid[idx]
        ])
        
        best_smse = base_smse
        best_alpha = 0.0
        for alpha in np.arange(0, 1.01, 0.02):
            blended = (1 - alpha) * y_pred + alpha * pid_mean_arr
            smse = compute_lb_metric(y_true, blended, target)
            if smse < best_smse:
                best_smse = smse
                best_alpha = alpha
        
        results_shrink[target] = best_smse
        best_alphas[target] = best_alpha
    
    results_base["AVERAGE"] = np.mean([results_base[t] for t in TARGET_COLS])
    results_shrink["AVERAGE"] = np.mean([results_shrink[t] for t in TARGET_COLS])
    return results_base, results_shrink, best_alphas, oof_preds


def multi_seed_loocv(X, y_all, pids, base_params, seeds, label=""):
    """Average predictions across multiple random seeds."""
    all_oof = {t: [] for t in TARGET_COLS}
    
    for seed in seeds:
        params = {**base_params, "random_state": seed}
        oof = {t: np.full(len(X), np.nan) for t in TARGET_COLS}
        
        for pid in sorted(pids.unique()):
            pid_mask = pids == pid
            X_pid = X[pid_mask].copy()
            n_pid = len(X_pid)
            
            for col in X_pid.columns:
                med = X_pid[col].median()
                X_pid[col] = X_pid[col].fillna(med)
            
            for target in TARGET_COLS:
                y_pid = y_all[target][pid_mask].values
                for i in range(n_pid):
                    mask = np.ones(n_pid, dtype=bool)
                    mask[i] = False
                    Xt = X_pid.iloc[mask].values.astype(np.float64)
                    yt = y_pid[mask]
                    Xv = X_pid.iloc[[i]].values.astype(np.float64)
                    
                    m = XGBRegressor(**params)
                    m.fit(Xt, yt, verbose=False)
                    oof[target][X_pid.index[i]] = m.predict(Xv)[0]
        
        for t in TARGET_COLS:
            all_oof[t].append(oof[t])
    
    # Average
    avg_oof = {t: np.mean(all_oof[t], axis=0) for t in TARGET_COLS}
    
    # Compute metrics + shrinkage
    pid_means = {t: {} for t in TARGET_COLS}
    for pid in sorted(pids.unique()):
        mask = pids == pid
        for t in TARGET_COLS:
            pid_means[t][pid] = y_all[t][mask].mean()
    
    results = {}
    best_alphas = {}
    for t in TARGET_COLS:
        y_true = y_all[t].values
        y_pred = avg_oof[t]
        base = compute_lb_metric(y_true, y_pred, t)
        
        pid_mean_arr = np.array([pid_means[t][pids.iloc[i]] for i in range(len(pids))])
        best_smse = base
        best_alpha = 0.0
        for alpha in np.arange(0, 1.01, 0.02):
            blended = (1 - alpha) * y_pred + alpha * pid_mean_arr
            smse = compute_lb_metric(y_true, blended, t)
            if smse < best_smse:
                best_smse = smse
                best_alpha = alpha
        
        results[t] = best_smse
        best_alphas[t] = best_alpha
    
    results["AVERAGE"] = np.mean([results[t] for t in TARGET_COLS])
    return results, best_alphas, avg_oof


def get_top_features_per_pid(X, y_all, pids, top_k=100):
    """Select top-K features per PID using XGB importance."""
    top_features = {}
    
    for pid in sorted(pids.unique()):
        pid_mask = pids == pid
        X_pid = X[pid_mask].copy()
        for col in X_pid.columns:
            X_pid[col] = X_pid[col].fillna(X_pid[col].median())
        
        importance = np.zeros(X_pid.shape[1])
        for target in TARGET_COLS:
            y_pid = y_all[target][pid_mask].values
            m = XGBRegressor(**XGB_BASE)
            m.fit(X_pid.values.astype(np.float64), y_pid, verbose=False)
            importance += m.feature_importances_
        
        top_idx = np.argsort(importance)[-top_k:]
        top_features[pid] = X_pid.columns[top_idx].tolist()
    
    return top_features


# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  v17: GAP-CLOSING PIPELINE")
    print("=" * 70)
    
    # ── Load data ──
    print("\n[1/4] Loading data...")
    train_df, train_ts = v6.load_and_parse("train.csv")
    test_df, test_ts = v6.load_and_parse("test.csv")
    
    pids = train_df["participant_id"]
    test_pids = test_df["participant_id"]
    y_all = train_df[TARGET_COLS]
    
    # ── Build features ──
    print("\n[2/4] Building features...")
    X_train = v6.build_features(train_df, train_ts, participant_ids=pids, label="train")
    X_test = v6.build_features(test_df, test_ts, participant_ids=test_pids, label="test")
    
    # Remove inf
    X_train.replace([np.inf, -np.inf], np.nan, inplace=True)
    X_test.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    print(f"  Features: {X_train.shape[1]}")
    
    # ── Experiments ──
    print("\n" + "=" * 70)
    print("  [3/4] RUNNING EXPERIMENTS")
    print("=" * 70)
    
    results_table = []
    
    # ── A: Baseline (same as v13) ──
    print(f"\n  ── A: v13 Baseline ──")
    t0 = time.time()
    _, res_a, alphas_a, _ = loocv_flexible(
        X_train, y_all, pids, 
        get_params_fn=lambda pid: XGB_BASE,
        label="v13 baseline"
    )
    print(f"    Time: {time.time()-t0:.0f}s")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_a[t]:.6f} (α={alphas_a[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_a['AVERAGE']:.6f}")
    results_table.append(("A: v13 baseline", res_a["AVERAGE"]))
    
    # ── B: Per-PID tuning ──
    print(f"\n  ── B: Per-PID Tuned ──")
    t0 = time.time()
    _, res_b, alphas_b, _ = loocv_flexible(
        X_train, y_all, pids,
        get_params_fn=lambda pid: PID_CONFIGS[pid],
        label="per-PID tuned"
    )
    print(f"    Time: {time.time()-t0:.0f}s")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_b[t]:.6f} (α={alphas_b[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_b['AVERAGE']:.6f}")
    results_table.append(("B: per-PID tuned", res_b["AVERAGE"]))
    
    # ── C: Huber loss ──
    print(f"\n  ── C: Huber Loss ──")
    t0 = time.time()
    _, res_c, alphas_c, _ = loocv_flexible(
        X_train, y_all, pids,
        get_params_fn=lambda pid: XGB_HUBER,
        label="Huber loss"
    )
    print(f"    Time: {time.time()-t0:.0f}s")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_c[t]:.6f} (α={alphas_c[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_c['AVERAGE']:.6f}")
    results_table.append(("C: Huber loss", res_c["AVERAGE"]))
    
    # ── D: Per-PID tuning + Huber for PID 5 ──
    print(f"\n  ── D: Per-PID + Huber(PID5) ──")
    pid5_huber = {**XGB_PID5, "objective": "reg:pseudohubererror", "huber_slope": 1.0}
    pid_configs_d = {
        1: XGB_BASE.copy(),
        2: XGB_BASE.copy(),
        3: {**XGB_BASE, "max_depth": 4, "n_estimators": 400},
        4: XGB_BASE.copy(),
        5: pid5_huber,
    }
    t0 = time.time()
    _, res_d, alphas_d, _ = loocv_flexible(
        X_train, y_all, pids,
        get_params_fn=lambda pid: pid_configs_d[pid],
        label="per-PID+Huber5"
    )
    print(f"    Time: {time.time()-t0:.0f}s")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_d[t]:.6f} (α={alphas_d[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_d['AVERAGE']:.6f}")
    results_table.append(("D: per-PID+Huber5", res_d["AVERAGE"]))
    
    # ── E: Prediction calibration (stretch to match true variance) ──
    print(f"\n  ── E: Baseline + Calibration ──")
    t0 = time.time()
    _, res_e, alphas_e, _ = loocv_flexible(
        X_train, y_all, pids,
        get_params_fn=lambda pid: XGB_BASE,
        calibrate=True,
        label="calibrated"
    )
    print(f"    Time: {time.time()-t0:.0f}s")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_e[t]:.6f} (α={alphas_e[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_e['AVERAGE']:.6f}")
    results_table.append(("E: calibrated", res_e["AVERAGE"]))
    
    # ── F: Per-PID tuned + calibrated ──
    print(f"\n  ── F: Per-PID Tuned + Calibrated ──")
    t0 = time.time()
    _, res_f, alphas_f, _ = loocv_flexible(
        X_train, y_all, pids,
        get_params_fn=lambda pid: PID_CONFIGS[pid],
        calibrate=True,
        label="per-PID+cal"
    )
    print(f"    Time: {time.time()-t0:.0f}s")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_f[t]:.6f} (α={alphas_f[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_f['AVERAGE']:.6f}")
    results_table.append(("F: per-PID+cal", res_f["AVERAGE"]))
    
    # ── G: Multi-seed ensemble (5 seeds) ──
    print(f"\n  ── G: Multi-seed Ensemble (5 seeds) ──")
    t0 = time.time()
    res_g, alphas_g, oof_g = multi_seed_loocv(
        X_train, y_all, pids, XGB_BASE,
        seeds=[42, 123, 456, 789, 2026],
        label="5-seed"
    )
    print(f"    Time: {time.time()-t0:.0f}s")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_g[t]:.6f} (α={alphas_g[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_g['AVERAGE']:.6f}")
    results_table.append(("G: 5-seed ensemble", res_g["AVERAGE"]))
    
    # ── H: Per-PID feature selection (top 100) ──
    print(f"\n  ── H: Per-PID Feature Selection (top 100) ──")
    t0 = time.time()
    top_feats = get_top_features_per_pid(X_train, y_all, pids, top_k=100)
    for pid, feats in top_feats.items():
        print(f"    PID {pid}: {len(feats)} features selected")
    
    _, res_h, alphas_h, _ = loocv_flexible(
        X_train, y_all, pids,
        get_params_fn=lambda pid: XGB_BASE,
        top_k_features=top_feats,
        label="top-100-feats"
    )
    print(f"    Time: {time.time()-t0:.0f}s")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_h[t]:.6f} (α={alphas_h[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_h['AVERAGE']:.6f}")
    results_table.append(("H: top-100 per-PID", res_h["AVERAGE"]))
    
    # ── I: Best combo: per-PID tuned + top-100 features ──
    print(f"\n  ── I: Per-PID Tuned + Top-100 Features ──")
    t0 = time.time()
    _, res_i, alphas_i, _ = loocv_flexible(
        X_train, y_all, pids,
        get_params_fn=lambda pid: PID_CONFIGS[pid],
        top_k_features=top_feats,
        label="per-PID+top100"
    )
    print(f"    Time: {time.time()-t0:.0f}s")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_i[t]:.6f} (α={alphas_i[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_i['AVERAGE']:.6f}")
    results_table.append(("I: per-PID+top100", res_i["AVERAGE"]))
    
    # ── Results summary ──
    print("\n" + "=" * 70)
    print("  [4/4] RESULTS SUMMARY")
    print("=" * 70)
    
    results_table.sort(key=lambda x: x[1])
    ref = 0.008043  # v13 LB
    
    print(f"\n  {'Experiment':30s} {'sMSE':>10s} {'vs v13 LB':>10s}")
    print(f"  {'-'*30} {'-'*10} {'-'*10}")
    for name, smse in results_table:
        delta = (smse - ref) / ref * 100
        flag = " 🏆" if smse == results_table[0][1] else ""
        print(f"  {name:30s} {smse:10.6f} {delta:+9.2f}%{flag}")
    
    print(f"\n  v13 LB:   0.008043")
    print(f"  Top-3 LB: 0.006774")
    print(f"  Gap to close: {(0.008043 - 0.006774) / 0.008043 * 100:.1f}%")
    
    # ── Generate submissions for top experiments ──
    print("\n" + "=" * 70)
    print("  GENERATING SUBMISSIONS")
    print("=" * 70)
    
    # Generate for top 3 configs
    configs_to_submit = []
    for name, smse in results_table[:3]:
        letter = name[0]
        if letter == "A":
            configs_to_submit.append(("v17_baseline", lambda pid: XGB_BASE, alphas_a, False, None))
        elif letter == "B":
            configs_to_submit.append(("v17_pid_tuned", lambda pid: PID_CONFIGS[pid], alphas_b, False, None))
        elif letter == "C":
            configs_to_submit.append(("v17_huber", lambda pid: XGB_HUBER, alphas_c, False, None))
        elif letter == "D":
            configs_to_submit.append(("v17_pid_huber5", lambda pid: pid_configs_d[pid], alphas_d, False, None))
        elif letter == "E":
            configs_to_submit.append(("v17_calibrated", lambda pid: XGB_BASE, alphas_e, True, None))
        elif letter == "F":
            configs_to_submit.append(("v17_pid_cal", lambda pid: PID_CONFIGS[pid], alphas_f, True, None))
        elif letter == "G":
            # Multi-seed needs special handling
            pass
        elif letter == "H":
            configs_to_submit.append(("v17_top100", lambda pid: XGB_BASE, alphas_h, False, top_feats))
        elif letter == "I":
            configs_to_submit.append(("v17_pid_top100", lambda pid: PID_CONFIGS[pid], alphas_i, False, top_feats))
    
    pid_means_train = {t: {} for t in TARGET_COLS}
    pid_stds_train = {t: {} for t in TARGET_COLS}
    for pid in sorted(pids.unique()):
        mask = pids == pid
        for t in TARGET_COLS:
            pid_means_train[t][pid] = y_all[t][mask].mean()
            pid_stds_train[t][pid] = y_all[t][mask].std()
    
    for sub_name, params_fn, s_alphas, do_calibrate, feat_select in configs_to_submit:
        test_preds = {t: np.zeros(len(test_df)) for t in TARGET_COLS}
        
        for pid in sorted(pids.unique()):
            pid_train_mask = pids == pid
            pid_test_mask = test_pids == pid
            
            X_pid_tr = X_train[pid_train_mask].copy()
            X_pid_te = X_test[pid_test_mask].copy()
            
            if feat_select and pid in feat_select:
                X_pid_tr = X_pid_tr[feat_select[pid]]
                X_pid_te = X_pid_te[feat_select[pid]]
            
            for col in X_pid_tr.columns:
                med = X_pid_tr[col].median()
                X_pid_tr[col] = X_pid_tr[col].fillna(med)
                X_pid_te[col] = X_pid_te[col].fillna(med)
            
            params = params_fn(pid)
            
            for target in TARGET_COLS:
                y_pid = y_all[target][pid_train_mask].values
                
                model = XGBRegressor(**params)
                model.fit(X_pid_tr.values.astype(np.float64), y_pid, verbose=False)
                preds = model.predict(X_pid_te.values.astype(np.float64))
                
                test_preds[target][pid_test_mask] = preds
            
            # Calibrate if needed
            if do_calibrate:
                for target in TARGET_COLS:
                    pred_vals = test_preds[target][pid_test_mask]
                    if len(pred_vals) > 0:
                        pred_mean = np.mean(pred_vals)
                        pred_std = np.std(pred_vals) if len(pred_vals) > 1 else 1.0
                        true_std = pid_stds_train[target][pid]
                        if pred_std > 0:
                            test_preds[target][pid_test_mask] = \
                                pid_means_train[target][pid] + \
                                (pred_vals - pred_mean) * (true_std / pred_std)
        
        # Apply shrinkage
        for target in TARGET_COLS:
            for pid in sorted(pids.unique()):
                mask = test_pids == pid
                pid_mean = pid_means_train[target][pid]
                test_preds[target][mask] = (
                    (1 - s_alphas[target]) * test_preds[target][mask] +
                    s_alphas[target] * pid_mean
                )
        
        # Scale to [0,1]
        sub = test_df[["id"]].copy()
        for t in TARGET_COLS:
            lo, hi = SCALER_INFO[t]
            sub[f"scaled_{t}"] = np.clip((test_preds[t] - lo) / (hi - lo), 0, 1)
        
        fname = f"submission_{sub_name}.csv"
        sub.to_csv(fname, index=False)
        print(f"  ✓ {fname}")
    
    # ── Multi-seed submission ──
    print("\n  Generating multi-seed submission...")
    seed_preds = {t: [] for t in TARGET_COLS}
    for seed in [42, 123, 456, 789, 2026]:
        params = {**XGB_BASE, "random_state": seed}
        test_preds_seed = {t: np.zeros(len(test_df)) for t in TARGET_COLS}
        
        for pid in sorted(pids.unique()):
            pid_train_mask = pids == pid
            pid_test_mask = test_pids == pid
            
            X_pid_tr = X_train[pid_train_mask].copy()
            X_pid_te = X_test[pid_test_mask].copy()
            
            for col in X_pid_tr.columns:
                med = X_pid_tr[col].median()
                X_pid_tr[col] = X_pid_tr[col].fillna(med)
                X_pid_te[col] = X_pid_te[col].fillna(med)
            
            for target in TARGET_COLS:
                y_pid = y_all[target][pid_train_mask].values
                m = XGBRegressor(**params)
                m.fit(X_pid_tr.values.astype(np.float64), y_pid, verbose=False)
                test_preds_seed[target][pid_test_mask] = m.predict(
                    X_pid_te.values.astype(np.float64)
                )
        
        for t in TARGET_COLS:
            seed_preds[t].append(test_preds_seed[t])
    
    # Average and apply shrinkage
    sub = test_df[["id"]].copy()
    for t in TARGET_COLS:
        avg_pred = np.mean(seed_preds[t], axis=0)
        for pid in sorted(pids.unique()):
            mask = test_pids == pid
            pid_mean = pid_means_train[t][pid]
            avg_pred[mask] = (1 - alphas_g[t]) * avg_pred[mask] + alphas_g[t] * pid_mean
        lo, hi = SCALER_INFO[t]
        sub[f"scaled_{t}"] = np.clip((avg_pred - lo) / (hi - lo), 0, 1)
    
    sub.to_csv("submission_v17_multiseed.csv", index=False)
    print("  ✓ submission_v17_multiseed.csv")
    
    # ── Blend best v17 with v13 ──
    v13_path = "submission_v13_biomechanics.csv"
    if os.path.exists(v13_path):
        v13_sub = pd.read_csv(v13_path)
        
        best_name = results_table[0][0][3:]  # strip "X: "
        best_fname = f"submission_v17_{best_name.replace(' ', '_').replace('+', '_')}.csv"
        if os.path.exists(best_fname):
            v17_sub = pd.read_csv(best_fname)
            for w in [0.3, 0.5]:
                blend = v13_sub.copy()
                for t in ["scaled_angle", "scaled_depth", "scaled_left_right"]:
                    if t in v17_sub.columns and t in v13_sub.columns:
                        blend[t] = w * v17_sub[t] + (1-w) * v13_sub[t]
                bname = f"submission_v17_v13blend{int(w*100)}.csv"
                blend.to_csv(bname, index=False)
                print(f"  ✓ {bname}")


t_start = time.time()
main()
elapsed = time.time() - t_start
print(f"\n{'='*70}")
print(f"  Completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
print(f"{'='*70}")
