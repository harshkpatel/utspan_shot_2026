#!/usr/bin/env python3
"""
16_v14_advanced.py — SPL × UTSPAN 2026 Data Challenge
=======================================================
v14: Advanced Feature Selection + Target-Specific Optimization

Key improvements over v13:
  1. Per-PID feature selection — select top-N correlated features per PID
     (each shooter's accuracy varies based on DIFFERENT biomechanical aspects)
  2. Target-specific feature prioritization — guide hand features only for LR,
     wrist snap/forearm only for depth, etc.
  3. Blending with v3 (our best previous LB at 0.008124)
  4. Comprehensive shrinkage sweep across all targets

Usage:
  python3 16_v14_advanced.py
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

# Target-specific feature boosting: features known to be relevant per target
# from biomechanics research. These get a bonus in correlation-based selection.
DEPTH_PRIORITY_PREFIXES = [
    "forearm_vertical_angle", "forearm_angle_change", "wrist_snap_",
    "wrist_angle_at_", "ft_wrist_", "ft_elbow_", "ft_hold_",
    "com_speed_", "com_peak_", "com_vertical_", "com_speed_variability",
    "wrist_speed_std_", "wrist_speed_cv_", "release_height_std_",
    "wrist_speed_zscore_", "guide_y_at_release",
    "rw_wrist_speed", "rw_wrist_accel", "rw_wrist_vy",
    "rw_elbow_ext_rate", "rw_elbow_angle_at_release",
]

LR_PRIORITY_PREFIXES = [
    "guide_x_", "guide_z_", "guide_separation_", "guide_departure_",
    "trunk_rotation_", "trunk_lateral_lean",
    "shot_plane_", "elbow_lateral_", "wrist_elbow_x_",
    "shoulder_elbow_wrist_collinearity",
    "arm_x_alignment_", "body_midline_", "shoulder_center_",
    "rw_wrist_vx", "rw_wrist_vz",
]

ANGLE_PRIORITY_PREFIXES = [
    "trunk_forward_lean", "trunk_lean_change",
    "release_height", "release_frame_pct",
    "rw_wrist_vy", "rw_wrist_speed",
    "elbow_above_shoulder",
]


def compute_lb_metric(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


def get_priority_prefixes(target):
    if target == "depth":
        return DEPTH_PRIORITY_PREFIXES
    elif target == "left_right":
        return LR_PRIORITY_PREFIXES
    elif target == "angle":
        return ANGLE_PRIORITY_PREFIXES
    return []


def loocv_baseline(X, y, pids, feat_names, target):
    """v13 baseline: no feature selection, standard XGB."""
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
            m = xgb.XGBRegressor(**XGB_PARAMS)
            m.fit(X_pid[tr], y_pid[tr])
            oof[np.where(mask)[0][val]] = m.predict(X_pid[val])

    return compute_lb_metric(y, oof, target), oof


def loocv_pid_feat_select(X, y, pids, feat_names, target, top_n=100,
                          use_priority=False, use_pid_params=False):
    """Per-PID LOO CV with PID-specific feature selection.

    For each LOO fold within each PID:
      1. Compute |Pearson r| for each feature vs target (train-only)
      2. Optionally boost correlation for target-relevant features
      3. Select top-N features
      4. Train XGB on selected features
    """
    unique_pids = sorted(np.unique(pids))
    oof = np.zeros(len(y))
    priority_prefixes = get_priority_prefixes(target) if use_priority else []

    for pid in unique_pids:
        mask = pids == pid
        X_pid = X[mask].copy()
        y_pid = y[mask].copy()

        med = np.nanmedian(X_pid, axis=0)
        X_pid = np.where(np.isnan(X_pid), med[np.newaxis, :], X_pid)
        X_pid = np.where(np.isinf(X_pid), 0, X_pid)

        loo = LeaveOneOut()
        for tr, val in loo.split(X_pid):
            # Compute per-feature correlation on training fold only
            tr_corrs = []
            for i in range(X_pid.shape[1]):
                col = X_pid[tr, i]
                valid = ~np.isnan(col) & ~np.isinf(col)
                if valid.sum() > 8:
                    r, p = sp_stats.pearsonr(col[valid], y_pid[tr][valid])
                    if not np.isnan(r):
                        score = abs(r)
                        # Boost priority features by 20%
                        if priority_prefixes:
                            fname = feat_names[i]
                            if any(fname.startswith(p) for p in priority_prefixes):
                                score *= 1.2
                        tr_corrs.append((i, score))

            tr_corrs.sort(key=lambda x: -x[1])
            selected = [c[0] for c in tr_corrs[:top_n]]

            if len(selected) < 5:
                selected = list(range(min(top_n, X_pid.shape[1])))

            params = XGB_PARAMS.copy()
            if use_pid_params:
                params.update(PID_PARAMS.get(pid, {}))
                if target in PID_TARGET_PARAMS and pid in PID_TARGET_PARAMS[target]:
                    params.update(PID_TARGET_PARAMS[target][pid])

            m = xgb.XGBRegressor(**params)
            m.fit(X_pid[tr][:, selected], y_pid[tr])
            oof[np.where(mask)[0][val]] = m.predict(X_pid[val][:, selected])

    return compute_lb_metric(y, oof, target), oof


def apply_optimal_shrinkage(oof, y, pids, target):
    """Find optimal shrinkage alpha toward PID mean (LOO-correct)."""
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


def generate_test_predictions(X, y, pids, X_test, pids_te, feat_names,
                              target, top_n, use_priority, use_pid_params,
                              shrinkage_alpha):
    """Generate test predictions using the full training set."""
    lo, hi = SCALER_INFO[target]
    priority_prefixes = get_priority_prefixes(target) if use_priority else []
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

        # Feature selection on full PID training data
        if top_n < X_pid_tr.shape[1]:
            tr_corrs = []
            for i in range(X_pid_tr.shape[1]):
                col = X_pid_tr[:, i]
                valid = ~np.isnan(col) & ~np.isinf(col)
                if valid.sum() > 8:
                    r, p = sp_stats.pearsonr(col[valid], y_pid_tr[valid])
                    if not np.isnan(r):
                        score = abs(r)
                        if priority_prefixes:
                            fname = feat_names[i]
                            if any(fname.startswith(p) for p in priority_prefixes):
                                score *= 1.2
                        tr_corrs.append((i, score))

            tr_corrs.sort(key=lambda x: -x[1])
            selected = [c[0] for c in tr_corrs[:top_n]]
            if len(selected) < 5:
                selected = list(range(min(top_n, X_pid_tr.shape[1])))
        else:
            selected = list(range(X_pid_tr.shape[1]))

        params = XGB_PARAMS.copy()
        if use_pid_params:
            params.update(PID_PARAMS.get(pid, {}))
            if target in PID_TARGET_PARAMS and pid in PID_TARGET_PARAMS[target]:
                params.update(PID_TARGET_PARAMS[target][pid])

        m = xgb.XGBRegressor(**params)
        m.fit(X_pid_tr[:, selected], y_pid_tr)
        raw_preds = m.predict(X_pid_te[:, selected])
        pid_mean = np.mean(y_pid_tr)
        preds[mask_te] = (1 - shrinkage_alpha) * raw_preds + shrinkage_alpha * pid_mean

    # Scale to 0-1
    return np.clip((preds - lo) / (hi - lo), 0, 1)


def main():
    t_start = time.time()
    print("=" * 70)
    print("  v14: ADVANCED FEATURE SELECTION + TARGET-SPECIFIC OPTIMIZATION")
    print("=" * 70)

    # ── Load data ──
    print("\n[1/6] Loading data...")
    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")
    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}

    # ── Build features using v6 pipeline (with biomechanics) ──
    print("\n[2/6] Building v13+ features (v6 + biomechanics)...")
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
    X_test_vals = X_test_df.values.astype(np.float64)
    feat_names = list(X_train_df.columns)
    print(f"  Features: {len(feat_names)}")

    # ════════════════════════════════════════════════════════════════════════
    #  EXPERIMENTS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [3/6] RUNNING EXPERIMENTS")
    print("=" * 70)

    results = {}

    # ── A: v13 baseline (confirm) ──
    print("\n  ── A: v13 Baseline (no selection) ──")
    smses_a = {}
    oof_a = {}
    for target in TARGET_COLS:
        s, o = loocv_baseline(X, y_dict[target], pids_tr, feat_names, target)
        smses_a[target] = s
        oof_a[target] = o
        print(f"    {target:12s}: sMSE = {s:.6f}")
    avg_a = np.mean(list(smses_a.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_a:.6f}")
    results["A: v13 baseline"] = {"avg": avg_a, **smses_a}

    # ── A2: v13 baseline + shrinkage ──
    print("\n  ── A2: v13 + Shrinkage ──")
    smses_a2 = {}
    alphas_a2 = {}
    for target in TARGET_COLS:
        s, alpha = apply_optimal_shrinkage(oof_a[target], y_dict[target], pids_tr, target)
        smses_a2[target] = s
        alphas_a2[target] = alpha
        print(f"    {target:12s}: sMSE = {s:.6f} (α={alpha:.2f})")
    avg_a2 = np.mean(list(smses_a2.values()))
    print(f"    {'AVERAGE':12s}: sMSE = {avg_a2:.6f}")
    results["A2: v13+shrink"] = {"avg": avg_a2, **smses_a2}

    # ── B: Per-PID feature selection (various top_n) ──
    for top_n in [30, 50, 75, 100, 150]:
        label = f"B{top_n}: pid-feat-{top_n}"
        print(f"\n  ── B: Per-PID Feature Selection (top {top_n}) ──")
        smses_b = {}
        oof_b = {}
        for target in TARGET_COLS:
            s, o = loocv_pid_feat_select(X, y_dict[target], pids_tr, feat_names,
                                         target, top_n=top_n, use_priority=False,
                                         use_pid_params=False)
            smses_b[target] = s
            oof_b[target] = o
            print(f"    {target:12s}: sMSE = {s:.6f}")
        avg_b = np.mean(list(smses_b.values()))
        print(f"    {'AVERAGE':12s}: sMSE = {avg_b:.6f}")
        results[label] = {"avg": avg_b, **smses_b}

        # + shrinkage
        smses_b2 = {}
        for target in TARGET_COLS:
            s2, alpha = apply_optimal_shrinkage(oof_b[target], y_dict[target], pids_tr, target)
            smses_b2[target] = s2
        avg_b2 = np.mean(list(smses_b2.values()))
        results[f"B{top_n}s: pid-feat-{top_n}+shrink"] = {"avg": avg_b2, **smses_b2}
        print(f"    + shrinkage: sMSE = {avg_b2:.6f}")

    # ── C: Per-PID feat select + target priority boost ──
    for top_n in [50, 75, 100]:
        label = f"C{top_n}: priority-{top_n}"
        print(f"\n  ── C: Per-PID + Target Priority (top {top_n}) ──")
        smses_c = {}
        oof_c = {}
        for target in TARGET_COLS:
            s, o = loocv_pid_feat_select(X, y_dict[target], pids_tr, feat_names,
                                         target, top_n=top_n, use_priority=True,
                                         use_pid_params=False)
            smses_c[target] = s
            oof_c[target] = o
            print(f"    {target:12s}: sMSE = {s:.6f}")
        avg_c = np.mean(list(smses_c.values()))
        print(f"    {'AVERAGE':12s}: sMSE = {avg_c:.6f}")
        results[label] = {"avg": avg_c, **smses_c}

        # + shrinkage
        smses_c2 = {}
        for target in TARGET_COLS:
            s2, alpha = apply_optimal_shrinkage(oof_c[target], y_dict[target], pids_tr, target)
            smses_c2[target] = s2
        avg_c2 = np.mean(list(smses_c2.values()))
        results[f"C{top_n}s: priority-{top_n}+shrink"] = {"avg": avg_c2, **smses_c2}
        print(f"    + shrinkage: sMSE = {avg_c2:.6f}")

    # ── D: Priority + PID-adaptive params ──
    for top_n in [50, 75, 100]:
        label = f"D{top_n}: full-{top_n}"
        print(f"\n  ── D: Priority + PID-Adaptive (top {top_n}) ──")
        smses_d = {}
        oof_d = {}
        for target in TARGET_COLS:
            s, o = loocv_pid_feat_select(X, y_dict[target], pids_tr, feat_names,
                                         target, top_n=top_n, use_priority=True,
                                         use_pid_params=True)
            smses_d[target] = s
            oof_d[target] = o
            print(f"    {target:12s}: sMSE = {s:.6f}")
        avg_d = np.mean(list(smses_d.values()))
        print(f"    {'AVERAGE':12s}: sMSE = {avg_d:.6f}")
        results[label] = {"avg": avg_d, **smses_d}

        # + shrinkage
        smses_d2 = {}
        alphas_d2 = {}
        for target in TARGET_COLS:
            s2, alpha = apply_optimal_shrinkage(oof_d[target], y_dict[target], pids_tr, target)
            smses_d2[target] = s2
            alphas_d2[target] = alpha
        avg_d2 = np.mean(list(smses_d2.values()))
        results[f"D{top_n}s: full-{top_n}+shrink"] = {"avg": avg_d2, **smses_d2,
                                                       "alphas": alphas_d2,
                                                       "top_n": top_n}
        print(f"    + shrinkage: sMSE = {avg_d2:.6f}")

    # ════════════════════════════════════════════════════════════════════════
    #  SUMMARY
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [4/6] RESULTS SUMMARY")
    print("=" * 70)

    ref_v6 = 0.008232
    ref_v13_lb = 0.008043

    print(f"\n  {'Experiment':<30s}  {'sMSE':>10s}  {'vs v6':>10s}  {'angle':>10s}  {'depth':>10s}  {'left_right':>10s}")
    print(f"  {'-'*30}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}")
    for name, data in sorted(results.items(), key=lambda x: x[1]["avg"]):
        avg = data["avg"]
        delta = (avg / ref_v6 - 1) * 100
        marker = " 🏆" if avg == min(v["avg"] for v in results.values()) else ""
        print(f"  {name:<30s}  {avg:10.6f}  {delta:+9.2f}%  {data.get('angle',0):10.6f}  {data.get('depth',0):10.6f}  {data.get('left_right',0):10.6f}{marker}")

    print(f"\n  v13 LB:   {ref_v13_lb}")
    print(f"  Top-3 LB: 0.006774")

    # ════════════════════════════════════════════════════════════════════════
    #  GENERATE SUBMISSIONS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [5/6] GENERATING SUBMISSIONS")
    print("=" * 70)

    template = pd.read_csv("submission.csv")

    # Find best experiment (must have alphas for submission)
    best_with_shrink = {k: v for k, v in results.items() if "shrink" in k.lower() and "alphas" in v}
    if best_with_shrink:
        best_key = min(best_with_shrink, key=lambda k: best_with_shrink[k]["avg"])
        best_data = results[best_key]
    else:
        # Fallback to A2 (v13+shrinkage)
        best_key = "A2: v13+shrink"
        best_data = results[best_key]
        best_data["alphas"] = alphas_a2
        best_data["top_n"] = 99999  # no selection

    print(f"\n  Best: {best_key} (sMSE={best_data['avg']:.6f})")

    # Generate submission for best approach
    test_preds = {}
    for target in TARGET_COLS:
        top_n = best_data.get("top_n", 99999)
        use_priority = "priority" in best_key.lower() or "full" in best_key.lower()
        use_pid_params = "full" in best_key.lower()
        shrinkage_alpha = best_data.get("alphas", {}).get(target, 0)

        test_preds[target] = generate_test_predictions(
            X, y_dict[target], pids_tr, X_test_vals, pids_te, feat_names,
            target, top_n=top_n, use_priority=use_priority,
            use_pid_params=use_pid_params, shrinkage_alpha=shrinkage_alpha
        )
        print(f"  {target}: α={shrinkage_alpha:.2f}, top_n={top_n}")

    sub = pd.DataFrame({
        "id": template["id"].values,
        "scaled_angle": test_preds["angle"],
        "scaled_depth": test_preds["depth"],
        "scaled_left_right": test_preds["left_right"],
    })
    sub.to_csv("submission_v14_advanced.csv", index=False)
    print(f"\n  ✓ submission_v14_advanced.csv")

    # Also generate v13+shrinkage submission (A2)
    for target in TARGET_COLS:
        test_preds[target] = generate_test_predictions(
            X, y_dict[target], pids_tr, X_test_vals, pids_te, feat_names,
            target, top_n=99999, use_priority=False,
            use_pid_params=False, shrinkage_alpha=alphas_a2[target]
        )
    sub_a2 = pd.DataFrame({
        "id": template["id"].values,
        "scaled_angle": test_preds["angle"],
        "scaled_depth": test_preds["depth"],
        "scaled_left_right": test_preds["left_right"],
    })
    sub_a2.to_csv("submission_v14_a2_baseline.csv", index=False)
    print(f"  ✓ submission_v14_a2_baseline.csv")

    # ════════════════════════════════════════════════════════════════════════
    #  BLENDING
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [6/6] BLENDING WITH v3")
    print("=" * 70)

    v3_path = "submission_v3_fixed_final.csv"
    try:
        v3 = pd.read_csv(v3_path)
        v14 = pd.read_csv("submission_v14_advanced.csv")

        for pct in [0.3, 0.4, 0.5, 0.6, 0.7]:
            blend = pd.DataFrame({"id": template["id"].values})
            for col in ["scaled_angle", "scaled_depth", "scaled_left_right"]:
                blend[col] = pct * v14[col] + (1 - pct) * v3[col]
            fname = f"submission_v14_blend{int(pct*100)}.csv"
            blend.to_csv(fname, index=False)
            print(f"  ✓ {fname} (v14={pct:.0%}, v3={1-pct:.0%})")

        # Also blend v13 LB winner with v14
        v13 = pd.read_csv("submission_v13_biomechanics.csv")
        for pct in [0.4, 0.5, 0.6]:
            blend = pd.DataFrame({"id": template["id"].values})
            for col in ["scaled_angle", "scaled_depth", "scaled_left_right"]:
                blend[col] = pct * v14[col] + (1 - pct) * v13[col]
            fname = f"submission_v14_v13blend{int(pct*100)}.csv"
            blend.to_csv(fname, index=False)
            print(f"  ✓ {fname} (v14={pct:.0%}, v13={1-pct:.0%})")

    except FileNotFoundError:
        print("  ⚠ v3 submission not found, skipping blends")

    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  Completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
