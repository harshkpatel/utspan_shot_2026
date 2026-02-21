#!/usr/bin/env python3
"""
10_v9_loocv_optimizer.py — SPL × UTSPAN 2026 Data Challenge
=============================================================
v9: LOOCV-Guided Optimization Pipeline

Uses known LB scores to calibrate our offline metric, then sweeps
improvements over v3's proven feature set + per-PID XGBoost approach.

Key insight: v3 LOOCV sMSE = 0.008230, LB = 0.008124 (1.3% gap).
LOOCV IS reliable, we just need to use it correctly.

Known LB scores (for calibration):
  v3_fixed_final:      0.008124
  v3:                  0.008181
  v3_p5fix:            0.008164
  v3_blend:            0.008187
  v3_fixed_multiseed:  0.008200
  v3_fixed_p5fix:      0.008278
  v3_ensemble:         0.008431
  v6_stack:            0.008930
  v6_stack_p5fix:      0.008861
  v3_optuna:           0.008948
  v4_fixed:            0.009523
  v7_smart_v1:         0.009043
  v7_target_v1:        0.008504
  v7_hybrid_70_30:     0.008392

Usage:
  python3 10_v9_loocv_optimizer.py
"""

import json as json_lib
import warnings
import time
import sys
import importlib.util

import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from sklearn.model_selection import LeaveOneOut, KFold
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# ════════════════════════════════════════════════════════════════════════════
#  1. CONFIG
# ════════════════════════════════════════════════════════════════════════════
TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}

# v3's original XGBoost parameters
V3_XGB_PARAMS = {
    "n_estimators": 500, "max_depth": 3, "learning_rate": 0.02,
    "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 10,
    "reg_alpha": 1.5, "reg_lambda": 5.0,
    "random_state": SEED, "n_jobs": -1, "verbosity": 0,
    "early_stopping_rounds": 50,
}
TOP_K_FEATURES = 30

# ════════════════════════════════════════════════════════════════════════════
#  2. IMPORT v6 FEATURES (same as v3 + extras)
# ════════════════════════════════════════════════════════════════════════════
def import_v6_module():
    """Import the v6 pipeline to reuse its feature engineering."""
    spec = importlib.util.spec_from_file_location("v6", "07_v6_stacking_pipeline.py")
    v6 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v6)
    return v6


# ════════════════════════════════════════════════════════════════════════════
#  3. LOOCV SCORING (calibrated to match LB metric exactly)
# ════════════════════════════════════════════════════════════════════════════
def compute_lb_metric(y_true, y_pred, target):
    """Compute the same scaled MSE as the LB."""
    lo, hi = SCALER_INFO[target]
    # Scale predictions and truth to [0,1], then MSE
    scaled_true = (y_true - lo) / (hi - lo)
    scaled_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((scaled_true - scaled_pred) ** 2)


def loocv_score(X, y, pids, target, model_fn, shap_select=True, 
                top_k=TOP_K_FEATURES, verbose=False):
    """LOOCV with per-PID models (exactly like v3 approach)."""
    unique_pids = sorted(np.unique(pids))
    all_oof = np.zeros(len(y))
    
    for pid in unique_pids:
        mask = pids == pid
        X_pid = X[mask]
        y_pid = y[mask]
        n = len(X_pid)
        
        # NaN fill with PID-level median
        pid_medians = np.nanmedian(X_pid, axis=0)
        X_pid_clean = np.where(np.isnan(X_pid), pid_medians[np.newaxis, :], X_pid)
        X_pid_clean = np.where(np.isinf(X_pid_clean), 0, X_pid_clean)
        
        if shap_select:
            # SHAP feature selection (trained on all PID data, same as v3)
            params_sel = V3_XGB_PARAMS.copy()
            params_sel.pop("early_stopping_rounds", None)
            params_sel["n_estimators"] = 200
            temp = xgb.XGBRegressor(**params_sel)
            temp.fit(X_pid_clean, y_pid)
            explainer = shap.TreeExplainer(temp)
            shap_values = explainer.shap_values(X_pid_clean)
            importance = np.abs(shap_values).mean(axis=0)
            selected_idx = np.argsort(importance)[::-1][:top_k]
        else:
            selected_idx = np.arange(X_pid_clean.shape[1])
        
        X_sel = X_pid_clean[:, selected_idx]
        
        # LOO within this PID
        loo = LeaveOneOut()
        for tr, val in loo.split(X_sel):
            model = model_fn()
            # For models with early stopping, use a small subset for eval
            if hasattr(model, 'early_stopping_rounds') and model.early_stopping_rounds:
                # Can't do early stopping with LOO (1 val sample), so disable it
                model.set_params(early_stopping_rounds=None)
            model.fit(X_sel[tr], y_pid[tr])
            all_oof[np.where(mask)[0][val]] = model.predict(X_sel[val])
    
    smse = compute_lb_metric(y, all_oof, target)
    rmse = np.sqrt(mean_squared_error(y, all_oof))
    return smse, rmse, all_oof


def full_loocv_score(X, y_dict, pids, model_fn, label="", 
                     shap_select=True, top_k=TOP_K_FEATURES):
    """Compute full LOOCV across all 3 targets (matching LB metric)."""
    results = {}
    total_smse = 0
    for target in TARGET_COLS:
        smse, rmse, oof = loocv_score(
            X, y_dict[target], pids, target, model_fn,
            shap_select=shap_select, top_k=top_k
        )
        results[target] = {"smse": smse, "rmse": rmse, "oof": oof}
        total_smse += smse
    
    avg_smse = total_smse / 3
    results["avg_smse"] = avg_smse
    
    if label:
        print(f"  {label:35s}  "
              f"angle={results['angle']['rmse']:.4f}  "
              f"depth={results['depth']['rmse']:.4f}  "
              f"lr={results['left_right']['rmse']:.4f}  "
              f"avg_sMSE={avg_smse:.6f}")
    
    return results


# ════════════════════════════════════════════════════════════════════════════
#  4. GENERATE SUBMISSION
# ════════════════════════════════════════════════════════════════════════════
def generate_submission(X_train, y_dict, pids_tr, X_test, pids_te, test_ids,
                        model_fn, filename, shap_select=True, top_k=TOP_K_FEATURES,
                        n_seeds=1, seeds=None):
    """Generate submission using per-PID models (matching v3 flow)."""
    if seeds is None:
        seeds = [SEED]
    
    all_seed_preds = {t: [] for t in TARGET_COLS}
    
    for seed in seeds[:n_seeds]:
        preds = {t: np.zeros(len(X_test)) for t in TARGET_COLS}
        
        for pid in sorted(np.unique(pids_tr)):
            tr_mask = pids_tr == pid
            te_mask = pids_te == pid
            X_pid = X_train[tr_mask].copy()
            X_te_pid = X_test[te_mask].copy()
            
            # NaN fill
            pid_medians = np.nanmedian(X_pid, axis=0)
            X_pid = np.where(np.isnan(X_pid), pid_medians[np.newaxis, :], X_pid)
            X_pid = np.where(np.isinf(X_pid), 0, X_pid)
            X_te_pid = np.where(np.isnan(X_te_pid), pid_medians[np.newaxis, :], X_te_pid)
            X_te_pid = np.where(np.isinf(X_te_pid), 0, X_te_pid)
            
            for target in TARGET_COLS:
                y_pid = y_dict[target][tr_mask]
                
                if shap_select:
                    params_sel = V3_XGB_PARAMS.copy()
                    params_sel.pop("early_stopping_rounds", None)
                    params_sel["n_estimators"] = 200
                    params_sel["random_state"] = seed
                    temp = xgb.XGBRegressor(**params_sel)
                    temp.fit(X_pid, y_pid)
                    explainer = shap.TreeExplainer(temp)
                    shap_values = explainer.shap_values(X_pid)
                    importance = np.abs(shap_values).mean(axis=0)
                    sel = np.argsort(importance)[::-1][:top_k]
                else:
                    sel = np.arange(X_pid.shape[1])
                
                X_sel = X_pid[:, sel]
                X_te_sel = X_te_pid[:, sel]
                
                params = V3_XGB_PARAMS.copy()
                params.pop("early_stopping_rounds", None)
                params["random_state"] = seed
                m = xgb.XGBRegressor(**params)
                m.fit(X_sel, y_pid)
                preds[target][te_mask] = m.predict(X_te_sel)
        
        for t in TARGET_COLS:
            all_seed_preds[t].append(preds[t])
    
    # Average across seeds
    sub = pd.DataFrame({"id": test_ids})
    for target in TARGET_COLS:
        avg_pred = np.mean(all_seed_preds[target], axis=0)
        lo, hi = SCALER_INFO[target]
        sub[f"scaled_{target}"] = np.clip((avg_pred - lo) / (hi - lo), 0, 1)
    
    sub.to_csv(filename, index=False)
    return sub


# ════════════════════════════════════════════════════════════════════════════
#  5. MAIN — EXPERIMENT SWEEP
# ════════════════════════════════════════════════════════════════════════════
def main():
    t_start = time.time()
    print("=" * 70)
    print("  SPL × UTSPAN 2026 — v9 LOOCV-Guided Optimizer")
    print("=" * 70)
    
    # ── Load data ──
    print("\n[1/5] Loading data...")
    v6 = import_v6_module()
    train_df, train_ts = v6.load_and_parse("train.csv")
    test_df, test_ts = v6.load_and_parse("test.csv")
    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    
    # ── Build v6 features ──
    print("\n[2/5] Building features...")
    X_train_df = v6.build_features(train_df, train_ts, train_df["participant_id"], "train")
    X_test_df = v6.build_features(test_df, test_ts, test_df["participant_id"], "test")
    
    X_train = X_train_df.values.astype(np.float64)
    X_test = X_test_df.values.astype(np.float64)
    feature_names = list(X_train_df.columns)
    
    y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}
    
    print(f"\n  Features: {X_train.shape[1]}  |  Train: {len(X_train)}  |  Test: {len(X_test)}")
    
    # ════════════════════════════════════════════════════════════════════════
    #  EXPERIMENT SWEEP
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [3/5] LOOCV EXPERIMENT SWEEP")
    print("  Known LB: v3_fixed_final = 0.008124")
    print("=" * 70)
    
    all_results = []
    
    # ── Experiment 1: Replicate v3 baseline (LOOCV) ──
    print("\n  ── EXP 1: v3 baseline replication ──")
    
    def make_v3_model():
        p = V3_XGB_PARAMS.copy()
        p.pop("early_stopping_rounds", None)
        return xgb.XGBRegressor(**p)
    
    r1 = full_loocv_score(X_train, y_dict, pids_tr, make_v3_model,
                          "v3_baseline (SHAP30)", shap_select=True, top_k=30)
    all_results.append(("v3_baseline_shap30", r1["avg_smse"]))
    
    # ── Experiment 2: More features (top 40, 50) ──
    print("\n  ── EXP 2: Feature count sweep ──")
    
    for k in [20, 40, 50]:
        r = full_loocv_score(X_train, y_dict, pids_tr, make_v3_model,
                             f"v3_shap_top{k}", shap_select=True, top_k=k)
        all_results.append((f"v3_shap_top{k}", r["avg_smse"]))
    
    # ── Experiment 3: No SHAP (use all features) ──
    print("\n  ── EXP 3: No SHAP selection ──")
    r3 = full_loocv_score(X_train, y_dict, pids_tr, make_v3_model,
                          "v3_all_features", shap_select=False)
    all_results.append(("v3_all_features", r3["avg_smse"]))
    
    # ── Experiment 4: Different XGB configs ──
    print("\n  ── EXP 4: XGBoost hyperparameter variants ──")
    
    configs = {
        "deeper_d4": {"max_depth": 4, "min_child_weight": 15, "reg_lambda": 8.0},
        "shallow_d2": {"max_depth": 2, "min_child_weight": 8, "reg_lambda": 3.0},
        "more_reg": {"reg_alpha": 3.0, "reg_lambda": 10.0, "min_child_weight": 15},
        "less_reg": {"reg_alpha": 0.5, "reg_lambda": 2.0, "min_child_weight": 5},
        "fast_lr005": {"learning_rate": 0.05, "n_estimators": 200},
        "slow_lr01": {"learning_rate": 0.01, "n_estimators": 800},
        "wide_col08": {"colsample_bytree": 0.8},
        "narrow_col04": {"colsample_bytree": 0.4},
        "more_subsample": {"subsample": 0.85},
        "less_subsample": {"subsample": 0.5},
    }
    
    for name, overrides in configs.items():
        def make_model(ov=overrides):
            p = V3_XGB_PARAMS.copy()
            p.pop("early_stopping_rounds", None)
            p.update(ov)
            return xgb.XGBRegressor(**p)
        
        r = full_loocv_score(X_train, y_dict, pids_tr, make_model,
                             f"xgb_{name}", shap_select=True, top_k=30)
        all_results.append((f"xgb_{name}", r["avg_smse"]))
    
    # ── Experiment 5: Target-specific top_k ──
    print("\n  ── EXP 5: Target-specific SHAP top_k ──")
    
    # Find best top_k per target
    best_per_target = {}
    for target in TARGET_COLS:
        best_k = 30
        best_smse = 999
        for k in [15, 20, 25, 30, 40, 50]:
            smse, rmse, _ = loocv_score(
                X_train, y_dict[target], pids_tr, target, make_v3_model,
                shap_select=True, top_k=k
            )
            if smse < best_smse:
                best_smse = smse
                best_k = k
            print(f"    {target:12s} k={k:2d}: sMSE={smse:.6f}  RMSE={rmse:.4f}")
        best_per_target[target] = (best_k, best_smse)
        print(f"    ★ Best: k={best_k}, sMSE={best_smse:.6f}")
    
    # ── Sort and show leaderboard ──
    print("\n\n" + "=" * 70)
    print("  [4/5] EXPERIMENT LEADERBOARD")
    print("=" * 70)
    
    all_results.sort(key=lambda x: x[1])
    print(f"\n  {'Rank':>4s}  {'Experiment':40s}  {'LOOCV sMSE':>12s}  {'vs v3 LB':>10s}")
    for i, (name, smse) in enumerate(all_results):
        gap = ((smse / 0.008124) - 1) * 100
        marker = " ★" if i == 0 else ""
        print(f"  {i+1:4d}  {name:40s}  {smse:12.6f}  {gap:+8.1f}%{marker}")
    
    print(f"\n  v3 LB baseline:  0.008124")
    print(f"  Top-3 target:    < 0.006774")
    
    # ── Generate submissions for top approaches ──
    print("\n\n" + "=" * 70)
    print("  [5/5] GENERATING SUBMISSIONS")
    print("=" * 70)
    
    # Submission 1: Best overall experiment
    best_name, best_smse = all_results[0]
    print(f"\n  Best approach: {best_name} (LOOCV={best_smse:.6f})")
    
    # Recreate the best model config
    if "deeper_d4" in best_name:
        def make_best(): 
            p = V3_XGB_PARAMS.copy(); p.pop("early_stopping_rounds", None)
            p.update({"max_depth": 4, "min_child_weight": 15, "reg_lambda": 8.0})
            return xgb.XGBRegressor(**p)
        best_top_k = 30
    elif "shallow_d2" in best_name:
        def make_best():
            p = V3_XGB_PARAMS.copy(); p.pop("early_stopping_rounds", None)
            p.update({"max_depth": 2, "min_child_weight": 8, "reg_lambda": 3.0})
            return xgb.XGBRegressor(**p)
        best_top_k = 30
    elif "more_reg" in best_name:
        def make_best():
            p = V3_XGB_PARAMS.copy(); p.pop("early_stopping_rounds", None)
            p.update({"reg_alpha": 3.0, "reg_lambda": 10.0, "min_child_weight": 15})
            return xgb.XGBRegressor(**p)
        best_top_k = 30
    elif "shap_top" in best_name:
        k = int(best_name.split("top")[1])
        best_top_k = k
        make_best = make_v3_model
    else:
        make_best = make_v3_model
        best_top_k = 30
    
    # Single-seed best approach
    generate_submission(
        X_train, y_dict, pids_tr, X_test, pids_te, test_df["id"],
        make_best, "submission_v9_best.csv",
        shap_select=True, top_k=best_top_k
    )
    print(f"  ✓ submission_v9_best.csv (LOOCV={best_smse:.6f})")
    
    # Multi-seed (5 seeds) best approach
    generate_submission(
        X_train, y_dict, pids_tr, X_test, pids_te, test_df["id"],
        make_best, "submission_v9_best_5seed.csv",
        shap_select=True, top_k=best_top_k,
        n_seeds=5, seeds=[42, 7, 2025, 123, 999]
    )
    print(f"  ✓ submission_v9_best_5seed.csv (5-seed avg)")
    
    # Multi-seed (10 seeds) best approach
    generate_submission(
        X_train, y_dict, pids_tr, X_test, pids_te, test_df["id"],
        make_best, "submission_v9_best_10seed.csv",
        shap_select=True, top_k=best_top_k,
        n_seeds=10, seeds=[42, 7, 2025, 123, 999, 314, 271, 1337, 8675, 5555]
    )
    print(f"  ✓ submission_v9_best_10seed.csv (10-seed avg)")
    
    # v3 replicated (sanity check — should match v3_fixed_final closely)
    generate_submission(
        X_train, y_dict, pids_tr, X_test, pids_te, test_df["id"],
        make_v3_model, "submission_v9_v3replica.csv",
        shap_select=True, top_k=30
    )
    print(f"  ✓ submission_v9_v3replica.csv (v3 replica, should match ~0.008124)")
    
    # Blends
    try:
        v3_sub = pd.read_csv("submission_v3_fixed_final.csv")
        best_sub = pd.read_csv("submission_v9_best.csv")
        
        for alpha in [0.7, 0.5, 0.3]:
            blend = v3_sub.copy()
            for col in ["scaled_angle", "scaled_depth", "scaled_left_right"]:
                blend[col] = np.clip(alpha * v3_sub[col] + (1 - alpha) * best_sub[col], 0, 1)
            fname = f"submission_v9_blend_{int(alpha*100)}v3_{int((1-alpha)*100)}best.csv"
            blend.to_csv(fname, index=False)
            print(f"  ✓ {fname}")
    except FileNotFoundError:
        pass
    
    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  Completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
