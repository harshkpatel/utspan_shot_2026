#!/usr/bin/env python3
"""
15_v13_biomechanics.py — SPL × UTSPAN 2026 Data Challenge
==========================================================
v13 Biomechanics-Driven Feature Engineering Pipeline

Adds 41 new features based on exhaustive biomechanics literature review:
  - Guide hand analysis (8 features) → left_right
  - Trunk lean & rotation (5 features) → all targets
  - Shot plane alignment (4 features) → left_right
  - Wrist snap & forearm angle (4 features) → depth
  - Follow-through analysis (6 features) → depth
  - Center of mass (6 features) → depth
  - Release consistency per-PID (4 features) → depth
  - Body alignment (4 features) → left_right

Uses v6's build_features() which now includes all biomechanics features.
Evaluation: per-PID Leave-One-Out CV with scaled MSE metric (matching v12).

Usage:
  python3 15_v13_biomechanics.py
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

# Per-PID adaptive params from v12 EDA analysis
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


def compute_lb_metric(y_true, y_pred, target):
    """Compute leaderboard metric: MSE on min-max scaled values."""
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


def loocv_standard(X, y, pids, target, label="baseline"):
    """Per-PID LOO CV with XGBoost — matches v12 protocol exactly."""
    unique_pids = sorted(np.unique(pids))
    oof = np.zeros(len(y))

    for pid in unique_pids:
        mask = pids == pid
        X_pid = X[mask].copy()
        y_pid = y[mask].copy()

        # Clean NaN/inf
        med = np.nanmedian(X_pid, axis=0)
        X_pid = np.where(np.isnan(X_pid), med[np.newaxis, :], X_pid)
        X_pid = np.where(np.isinf(X_pid), 0, X_pid)

        loo = LeaveOneOut()
        for tr, val in loo.split(X_pid):
            params = XGB_PARAMS.copy()
            m = xgb.XGBRegressor(**params)
            m.fit(X_pid[tr], y_pid[tr])
            oof[np.where(mask)[0][val]] = m.predict(X_pid[val])

    smse = compute_lb_metric(y, oof, target)
    return smse, oof


def loocv_pid_adaptive(X, y, pids, target):
    """Per-PID LOO CV with PID-adaptive hyperparameters."""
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
            params.update(PID_PARAMS.get(pid, {}))
            if target in PID_TARGET_PARAMS and pid in PID_TARGET_PARAMS[target]:
                params.update(PID_TARGET_PARAMS[target][pid])

            m = xgb.XGBRegressor(**params)
            m.fit(X_pid[tr], y_pid[tr])
            oof[np.where(mask)[0][val]] = m.predict(X_pid[val])

    smse = compute_lb_metric(y, oof, target)
    return smse, oof


def apply_optimal_shrinkage(oof, y, pids, target):
    """Find optimal shrinkage alpha toward PID mean."""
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


def shap_analysis(X, y, pids, feat_names, target, top_n=20):
    """Quick SHAP analysis to see which biomechanics features matter."""
    unique_pids = sorted(np.unique(pids))
    all_shap = np.zeros(X.shape[1])

    for pid in unique_pids:
        mask = pids == pid
        X_pid = X[mask].copy()
        y_pid = y[mask].copy()

        med = np.nanmedian(X_pid, axis=0)
        X_pid = np.where(np.isnan(X_pid), med[np.newaxis, :], X_pid)
        X_pid = np.where(np.isinf(X_pid), 0, X_pid)

        params = XGB_PARAMS.copy()
        params.update(PID_PARAMS.get(pid, {}))
        m = xgb.XGBRegressor(**params)
        m.fit(X_pid, y_pid)

        import shap
        explainer = shap.TreeExplainer(m)
        shap_vals = explainer.shap_values(X_pid)
        all_shap += np.abs(shap_vals).mean(axis=0) * mask.sum()

    all_shap /= len(y)  # average importance

    # Rank features
    ranked = sorted(zip(feat_names, all_shap), key=lambda x: -x[1])

    print(f"\n  Top {top_n} features for {target}:")
    biomech_prefixes = ["guide_", "trunk_", "shot_plane_", "elbow_lateral_",
                        "wrist_elbow_", "shoulder_elbow_wrist_", "forearm_",
                        "wrist_snap_", "wrist_angle_", "ft_", "com_",
                        "arm_x_", "body_midline_", "shoulder_center_",
                        "elbow_above_", "wrist_speed_std_", "wrist_speed_cv_",
                        "release_height_std_", "wrist_speed_zscore_"]

    for i, (fname, importance) in enumerate(ranked[:top_n]):
        is_new = any(fname.startswith(p) for p in biomech_prefixes)
        marker = "🆕" if is_new else "  "
        print(f"    {i+1:3d}. {marker} {fname:>45s}: {importance:.6f}")

    # Count biomechanics features in top-50
    top50 = ranked[:50]
    new_in_top50 = sum(1 for f, _ in top50 if any(f.startswith(p) for p in biomech_prefixes))
    print(f"\n  Biomechanics features in top-50: {new_in_top50}/50")

    return ranked


def main():
    t_start = time.time()
    print("=" * 70)
    print("  v13: BIOMECHANICS-DRIVEN FEATURE ENGINEERING")
    print("=" * 70)

    # ── Load data ──
    print("\n[1/5] Loading data...")
    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")
    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}

    # ── Build features using v6 pipeline (now with biomechanics) ──
    print("\n[2/5] Building v13 features (v6 + biomechanics)...")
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

    # Report new biomechanics features
    biomech_prefixes = ["guide_", "trunk_forward_", "trunk_lean_", "trunk_rotation_",
                        "trunk_lateral_", "shot_plane_", "elbow_lateral_",
                        "wrist_elbow_", "shoulder_elbow_wrist_", "forearm_vertical_",
                        "forearm_angle_change", "wrist_snap_", "wrist_angle_at_",
                        "ft_wrist_", "ft_elbow_", "ft_hold_",
                        "com_speed_", "com_peak_", "com_vertical_",
                        "com_lateral_", "arm_x_", "body_midline_",
                        "shoulder_center_", "elbow_above_",
                        "wrist_speed_std_", "wrist_speed_cv_",
                        "release_height_std_", "wrist_speed_zscore_"]
    new_features = [f for f in feat_names if any(f.startswith(p) for p in biomech_prefixes)]
    print(f"  New biomechanics features: {len(new_features)}")

    # ════════════════════════════════════════════════════════════════════════
    #  EXPERIMENTS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [3/5] RUNNING EXPERIMENTS")
    print("=" * 70)

    results = {}

    # ── A: v13 Baseline (same XGB as v6, but with new features) ──
    print("\n  ── A: v13 Baseline ──")
    smses_a = {}
    oof_a = {}
    for target in TARGET_COLS:
        s, o = loocv_standard(X, y_dict[target], pids_tr, target)
        smses_a[target] = s
        oof_a[target] = o
        print(f"    {target:12s}: sMSE = {s:.6f}")
    avg_a = np.mean(list(smses_a.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_a:.6f}")
    results["A: v13 baseline"] = {"avg": avg_a, **smses_a}

    # ── B: v13 + optimal shrinkage ──
    print("\n  ── B: v13 + Optimal Shrinkage ──")
    smses_b = {}
    alphas_b = {}
    for target in TARGET_COLS:
        s, alpha = apply_optimal_shrinkage(oof_a[target], y_dict[target], pids_tr, target)
        smses_b[target] = s
        alphas_b[target] = alpha
        print(f"    {target:12s}: sMSE = {s:.6f} (α={alpha:.2f})")
    avg_b = np.mean(list(smses_b.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_b:.6f}")
    results["B: v13+shrinkage"] = {"avg": avg_b, **smses_b}

    # ── C: v13 + PID-adaptive params ──
    print("\n  ── C: v13 + PID-Adaptive Params ──")
    smses_c = {}
    oof_c = {}
    for target in TARGET_COLS:
        s, o = loocv_pid_adaptive(X, y_dict[target], pids_tr, target)
        smses_c[target] = s
        oof_c[target] = o
        print(f"    {target:12s}: sMSE = {s:.6f}")
    avg_c = np.mean(list(smses_c.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_c:.6f}")
    results["C: v13+pid-adapt"] = {"avg": avg_c, **smses_c}

    # ── D: v13 + PID-adaptive + shrinkage ──
    print("\n  ── D: v13 + PID-Adaptive + Shrinkage ──")
    smses_d = {}
    alphas_d = {}
    for target in TARGET_COLS:
        s, alpha = apply_optimal_shrinkage(oof_c[target], y_dict[target], pids_tr, target)
        smses_d[target] = s
        alphas_d[target] = alpha
        print(f"    {target:12s}: sMSE = {s:.6f} (α={alpha:.2f})")
    avg_d = np.mean(list(smses_d.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_d:.6f}")
    results["D: v13+pid+shrink"] = {"avg": avg_d, **smses_d}

    # ════════════════════════════════════════════════════════════════════════
    #  SUMMARY vs REFERENCES
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [4/5] RESULTS SUMMARY")
    print("=" * 70)

    ref_v6 = 0.008232
    ref_v12 = 0.008138

    print(f"\n  {'Experiment':<25s}  {'sMSE':>10s}  {'vs v6':>10s}  {'angle':>10s}  {'depth':>10s}  {'left_right':>10s}")
    print(f"  {'-'*25}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}")
    print(f"  {'v6 baseline (ref)':<25s}  {ref_v6:10.6f}  {0:+9.2f}%  {'—':>10s}  {'—':>10s}  {'—':>10s}")
    print(f"  {'v12 shrinkage (ref)':<25s}  {ref_v12:10.6f}  {(ref_v12/ref_v6-1)*100:+9.2f}%  {'—':>10s}  {'—':>10s}  {'—':>10s}")

    for name, data in sorted(results.items(), key=lambda x: x[1]["avg"]):
        avg = data["avg"]
        delta = (avg / ref_v6 - 1) * 100
        print(f"  {name:<25s}  {avg:10.6f}  {delta:+9.2f}%  {data.get('angle',0):10.6f}  {data.get('depth',0):10.6f}  {data.get('left_right',0):10.6f}")

    print(f"\n  v3 LB:    0.008124")
    print(f"  Top-3 LB: 0.006774")

    # ── SHAP analysis on best configuration ──
    print("\n" + "=" * 70)
    print("  SHAP ANALYSIS: Which biomechanics features matter?")
    print("=" * 70)
    for target in TARGET_COLS:
        shap_analysis(X, y_dict[target], pids_tr, feat_names, target, top_n=15)

    # ════════════════════════════════════════════════════════════════════════
    #  GENERATE SUBMISSIONS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [5/5] GENERATING SUBMISSIONS")
    print("=" * 70)

    template = pd.read_csv("submission.csv")

    # Find best experiment
    best_key = min(results, key=lambda k: results[k]["avg"])
    print(f"\n  Best approach: {best_key} (sMSE={results[best_key]['avg']:.6f})")

    # Generate submission with PID-adaptive + shrinkage (best approach)
    test_preds = {}
    for target in TARGET_COLS:
        lo, hi = SCALER_INFO[target]
        y = y_dict[target]

        # Get optimal shrinkage alpha from CV
        if "D" in best_key:
            oof = oof_c[target]
            best_alpha = alphas_d[target]
        elif "B" in best_key:
            oof = oof_a[target]
            best_alpha = alphas_b[target]
        else:
            best_alpha = 0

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
            if "D" in best_key or "C" in best_key:
                params.update(PID_PARAMS.get(pid, {}))
                if target in PID_TARGET_PARAMS and pid in PID_TARGET_PARAMS[target]:
                    params.update(PID_TARGET_PARAMS[target][pid])

            m = xgb.XGBRegressor(**params)
            m.fit(X_pid_tr, y_pid_tr)
            raw_preds = m.predict(X_pid_te)
            pid_mean = np.mean(y_pid_tr)
            preds[mask_te] = (1 - best_alpha) * raw_preds + best_alpha * pid_mean

        # Scale to 0-1
        test_preds[target] = np.clip((preds - lo) / (hi - lo), 0, 1)

    sub = pd.DataFrame({
        "id": template["id"].values,
        "scaled_angle": test_preds["angle"],
        "scaled_depth": test_preds["depth"],
        "scaled_left_right": test_preds["left_right"],
    })
    sub.to_csv("submission_v13_biomechanics.csv", index=False)
    print(f"  ✓ submission_v13_biomechanics.csv")
    print(f"    First 3 rows:")
    print(sub.head(3).to_string(index=False))

    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  Completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
