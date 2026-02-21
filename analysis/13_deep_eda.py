#!/usr/bin/env python3
"""
13_deep_eda.py — SPL × UTSPAN 2026: Deep Diagnostic EDA
=========================================================
We've thrown 5 model architectures at this problem. Time to actually
understand the DATA. Looking for:

1. Target distributions per PID (outliers? skew? bimodality?)
2. Train vs Test distribution shift (are we predicting a different population?)
3. Feature-target correlations (which features ACTUALLY matter?)
4. Residual analysis from v3 (WHERE is our model failing?)
5. Shot-to-shot consistency (how much natural variance is there?)
6. Simple post-processing opportunities (clipping, rounding)
7. PID-specific analysis (does one PID drag us down?)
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


def compute_lb_metric(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


def main():
    t_start = time.time()
    print("=" * 70)
    print("  SPL × UTSPAN 2026 — DEEP DIAGNOSTIC EDA")
    print("=" * 70)

    # ── Load data ──
    print("\n[1/8] Loading data...")
    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")
    print(f"  Train: {len(train_df)} shots, Test: {len(test_df)} shots")

    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}

    # ════════════════════════════════════════════════════════════════════════
    #  ANALYSIS 1: TARGET DISTRIBUTIONS PER PID
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [2/8] TARGET DISTRIBUTIONS PER PID")
    print("=" * 70)

    unique_pids = sorted(np.unique(pids_tr))

    for target in TARGET_COLS:
        lo, hi = SCALER_INFO[target]
        print(f"\n  ── {target.upper()} (range: {lo} to {hi}) ──")
        print(f"  {'PID':>4s}  {'N':>4s}  {'Mean':>8s}  {'Std':>8s}  {'Min':>8s}  {'Max':>8s}  "
              f"{'Skew':>7s}  {'Kurt':>7s}  {'IQR':>8s}  {'Outliers':>8s}")

        for pid in unique_pids:
            mask = pids_tr == pid
            vals = y_dict[target][mask]
            n = len(vals)
            q1, q3 = np.percentile(vals, [25, 75])
            iqr = q3 - q1
            outlier_lo = q1 - 1.5 * iqr
            outlier_hi = q3 + 1.5 * iqr
            n_outliers = np.sum((vals < outlier_lo) | (vals > outlier_hi))

            print(f"  {pid:4d}  {n:4d}  {np.mean(vals):8.3f}  {np.std(vals):8.3f}  "
                  f"{np.min(vals):8.3f}  {np.max(vals):8.3f}  "
                  f"{sp_stats.skew(vals):7.3f}  {sp_stats.kurtosis(vals):7.3f}  "
                  f"{iqr:8.3f}  {n_outliers:8d}")

        # Overall
        vals = y_dict[target]
        q1, q3 = np.percentile(vals, [25, 75])
        iqr = q3 - q1
        n_outliers = np.sum((vals < q1-1.5*iqr) | (vals > q3+1.5*iqr))
        print(f"  {'ALL':>4s}  {len(vals):4d}  {np.mean(vals):8.3f}  {np.std(vals):8.3f}  "
              f"{np.min(vals):8.3f}  {np.max(vals):8.3f}  "
              f"{sp_stats.skew(vals):7.3f}  {sp_stats.kurtosis(vals):7.3f}  "
              f"{iqr:8.3f}  {n_outliers:8d}")

    # ════════════════════════════════════════════════════════════════════════
    #  ANALYSIS 2: TRAIN vs TEST PID DISTRIBUTION
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [3/8] TRAIN vs TEST PID DISTRIBUTION")
    print("=" * 70)

    print(f"\n  {'PID':>4s}  {'Train N':>8s}  {'Train %':>8s}  {'Test N':>8s}  {'Test %':>8s}  {'Ratio':>8s}")
    for pid in unique_pids:
        n_tr = np.sum(pids_tr == pid)
        n_te = np.sum(pids_te == pid)
        pct_tr = n_tr / len(pids_tr) * 100
        pct_te = n_te / len(pids_te) * 100
        ratio = pct_te / pct_tr if pct_tr > 0 else 0
        print(f"  {pid:4d}  {n_tr:8d}  {pct_tr:7.1f}%  {n_te:8d}  {pct_te:7.1f}%  {ratio:8.2f}")

    # ════════════════════════════════════════════════════════════════════════
    #  ANALYSIS 3: TARGET CORRELATIONS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [4/8] TARGET CORRELATIONS")
    print("=" * 70)

    target_df = train_df[TARGET_COLS + ["participant_id"]]
    print("\n  Global correlations:")
    corr = target_df[TARGET_COLS].corr()
    for t1 in TARGET_COLS:
        for t2 in TARGET_COLS:
            if t1 < t2:
                print(f"    {t1:12s} ↔ {t2:12s}: r = {corr.loc[t1, t2]:.4f}")

    print("\n  Per-PID correlations:")
    for pid in unique_pids:
        mask = pids_tr == pid
        sub = target_df[mask]
        print(f"    PID {pid}:")
        for t1 in TARGET_COLS:
            for t2 in TARGET_COLS:
                if t1 < t2:
                    r = sub[t1].corr(sub[t2])
                    sig = "***" if abs(r) > 0.3 else "**" if abs(r) > 0.2 else "*" if abs(r) > 0.1 else ""
                    print(f"      {t1:12s} ↔ {t2:12s}: r = {r:+.4f} {sig}")

    # ════════════════════════════════════════════════════════════════════════
    #  ANALYSIS 4: PER-PID VARIANCE ANALYSIS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [5/8] VARIANCE DECOMPOSITION: How much is PID-level vs shot-level?")
    print("=" * 70)

    for target in TARGET_COLS:
        lo, hi = SCALER_INFO[target]
        total_var = np.var(y_dict[target])
        pid_means = []
        within_vars = []
        for pid in unique_pids:
            mask = pids_tr == pid
            vals = y_dict[target][mask]
            pid_means.append(np.mean(vals))
            within_vars.append(np.var(vals))

        between_var = np.var(pid_means)
        within_var = np.mean(within_vars)

        # Scaled versions
        s_total = total_var / (hi - lo)**2
        s_between = between_var / (hi - lo)**2
        s_within = within_var / (hi - lo)**2

        print(f"\n  {target.upper()}:")
        print(f"    Total variance:   {total_var:.4f}  (scaled: {s_total:.6f})")
        print(f"    Between-PID var:  {between_var:.4f}  (scaled: {s_between:.6f})  "
              f"= {between_var/total_var*100:.1f}% of total")
        print(f"    Within-PID var:   {within_var:.4f}  (scaled: {s_within:.6f})  "
              f"= {within_var/total_var*100:.1f}% of total")
        print(f"    → PID mean explains {between_var/total_var*100:.1f}% of variance")
        print(f"    → Residual (what model must learn): {within_var/total_var*100:.1f}%")

    # ════════════════════════════════════════════════════════════════════════
    #  ANALYSIS 5: NAIVE BASELINE ANALYSIS
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [6/8] NAIVE BASELINES: How hard is this problem?")
    print("=" * 70)

    # Baseline 1: Global mean
    # Baseline 2: PID mean
    # Baseline 3: PID median
    # Baseline 4: PID mean + per-PID std clipping

    baselines = {}

    # Global mean
    preds_global = {t: np.full(len(y_dict[t]), np.mean(y_dict[t])) for t in TARGET_COLS}
    total = sum(compute_lb_metric(y_dict[t], preds_global[t], t) for t in TARGET_COLS) / 3
    baselines["Global mean"] = total
    print(f"\n  Global mean prediction:     sMSE = {total:.6f}")

    # PID mean (LOOCV)
    for label, func in [("PID mean", np.mean), ("PID median", np.median)]:
        preds = {t: np.zeros(len(y_dict[t])) for t in TARGET_COLS}
        for pid in unique_pids:
            mask = pids_tr == pid
            indices = np.where(mask)[0]
            for idx in indices:
                tr_mask = mask.copy()
                tr_mask[idx] = False  # leave this one out
                for t in TARGET_COLS:
                    preds[t][idx] = func(y_dict[t][tr_mask & (pids_tr == pid)])
        total = sum(compute_lb_metric(y_dict[t], preds[t], t) for t in TARGET_COLS) / 3
        baselines[label] = total
        print(f"  {label} (LOOCV):            sMSE = {total:.6f}")

    # PID mean + trailing average (sequential prediction)
    preds = {t: np.zeros(len(y_dict[t])) for t in TARGET_COLS}
    for pid in unique_pids:
        mask = pids_tr == pid
        indices = np.where(mask)[0]
        for t in TARGET_COLS:
            vals = y_dict[t][indices]
            # Use expanding mean (all previous shots)
            for k, idx in enumerate(indices):
                if k == 0:
                    # Use global PID mean
                    preds[t][idx] = np.mean(vals)
                else:
                    preds[t][idx] = np.mean(vals[:k])
    total = sum(compute_lb_metric(y_dict[t], preds[t], t) for t in TARGET_COLS) / 3
    baselines["PID expanding mean"] = total
    print(f"  PID expanding mean:         sMSE = {total:.6f}")

    print(f"\n  v3 XGBoost (no-SHAP LOOCV): sMSE = 0.008232")
    print(f"  v3 LB:                      sMSE = 0.008124")
    print(f"  Top-3 LB:                   sMSE = 0.006774")

    for name, val in sorted(baselines.items(), key=lambda x: x[1]):
        improvement = (1 - 0.008232/val) * 100
        print(f"\n  XGBoost improvement over {name}: {improvement:.1f}%")

    # ════════════════════════════════════════════════════════════════════════
    #  ANALYSIS 6: RESIDUAL ANALYSIS (v3 model errors)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [7/8] RESIDUAL ANALYSIS: Where does v3 fail?")
    print("=" * 70)

    # Build v6 features and do LOOCV to get residuals
    print("\n  Building features and computing LOOCV residuals...")

    ESSENTIAL_PARTS = [
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle",
        "left_heel", "right_heel", "left_thumb", "left_pinky",
        "right_thumb", "right_pinky", "mid_hip", "neck", "nose",
    ]
    KEYPOINT_COLS = [f"{p}_{a}" for p in ESSENTIAL_PARTS for a in ["x", "y", "z"]]

    ts = {}
    for col in KEYPOINT_COLS:
        if col in train_df.columns:
            ts[col] = train_df[col].apply(
                lambda v: np.array(json_lib.loads(v.replace("nan", "null")), dtype=float)
            )

    v6 = importlib.util.module_from_spec(
        importlib.util.spec_from_file_location("v6", "07_v6_stacking_pipeline.py"))
    importlib.util.spec_from_file_location("v6", "07_v6_stacking_pipeline.py").loader.exec_module(v6)
    X_train = v6.build_features(train_df, ts, train_df["participant_id"], "train")
    X = X_train.values.astype(np.float64)
    feat_names = list(X_train.columns)

    # LOOCV per-PID to get residuals
    oof = {t: np.zeros(len(train_df)) for t in TARGET_COLS}

    for pid in unique_pids:
        mask = pids_tr == pid
        X_pid = X[mask].copy()
        med = np.nanmedian(X_pid, axis=0)
        X_pid = np.where(np.isnan(X_pid), med[np.newaxis, :], X_pid)
        X_pid = np.where(np.isinf(X_pid), 0, X_pid)

        n = len(X_pid)
        loo = LeaveOneOut()

        for target in TARGET_COLS:
            y_pid = y_dict[target][mask]
            for tr, val in loo.split(X_pid):
                params = XGB_PARAMS.copy()
                m = xgb.XGBRegressor(**params)
                m.fit(X_pid[tr], y_pid[tr])
                oof[target][np.where(mask)[0][val]] = m.predict(X_pid[val])

    print("  LOOCV residuals computed.")

    # Analyze residuals
    for target in TARGET_COLS:
        lo, hi = SCALER_INFO[target]
        resid = y_dict[target] - oof[target]
        s_resid = resid / (hi - lo)

        print(f"\n  ── {target.upper()} Residuals ──")
        print(f"    Mean residual:   {np.mean(resid):+.4f}  (bias)")
        print(f"    Std residual:    {np.std(resid):.4f}")
        print(f"    Max |residual|:  {np.max(np.abs(resid)):.4f}")
        print(f"    Scaled RMSE:     {np.sqrt(np.mean(s_resid**2)):.6f}")

        # Per-PID residual analysis
        print(f"\n    Per-PID residuals:")
        print(f"    {'PID':>4s}  {'Bias':>8s}  {'Std':>8s}  {'Max|r|':>8s}  {'sMSE':>10s}  {'% of total':>10s}")
        total_smse = compute_lb_metric(y_dict[target], oof[target], target)

        for pid in unique_pids:
            mask = pids_tr == pid
            r = resid[mask]
            pid_smse = compute_lb_metric(y_dict[target][mask], oof[target][mask], target)
            pct = pid_smse * np.sum(mask) / (total_smse * len(resid)) * 100
            print(f"    {pid:4d}  {np.mean(r):+8.4f}  {np.std(r):8.4f}  "
                  f"{np.max(np.abs(r)):8.4f}  {pid_smse:10.6f}  {pct:9.1f}%")

        # Identify worst predictions
        abs_resid = np.abs(resid)
        worst_idx = np.argsort(abs_resid)[-5:][::-1]
        print(f"\n    Top 5 worst predictions:")
        print(f"    {'idx':>5s}  {'PID':>4s}  {'True':>8s}  {'Pred':>8s}  {'Resid':>8s}  {'s_Resid':>8s}")
        for idx in worst_idx:
            t_val = y_dict[target][idx]
            p_val = oof[target][idx]
            r_val = resid[idx]
            sr = s_resid[idx]
            print(f"    {idx:5d}  {pids_tr[idx]:4d}  {t_val:8.3f}  {p_val:8.3f}  "
                  f"{r_val:+8.3f}  {sr:+8.4f}")

    # ════════════════════════════════════════════════════════════════════════
    #  ANALYSIS 7: FEATURE IMPORTANCE & TOP CORRELATED FEATURES
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [8/8] TOP FEATURES per target (Pearson correlation)")
    print("=" * 70)

    for target in TARGET_COLS:
        y = y_dict[target]
        correlations = []
        for i, fname in enumerate(feat_names):
            col = X[:, i]
            valid = ~np.isnan(col)
            if valid.sum() > 10:
                r, p = sp_stats.pearsonr(col[valid], y[valid])
                correlations.append((fname, abs(r), r, p))

        correlations.sort(key=lambda x: -x[1])
        print(f"\n  ── {target.upper()} — Top 15 correlated features ──")
        print(f"  {'Rank':>4s}  {'Feature':45s}  {'|r|':>6s}  {'r':>8s}  {'p-value':>10s}")
        for i, (name, absr, r, p) in enumerate(correlations[:15]):
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            print(f"  {i+1:4d}  {name:45s}  {absr:.4f}  {r:+.4f}  {p:.2e} {sig}")

        # Per-PID top features
        print(f"\n  ── {target.upper()} — Top 5 per PID ──")
        for pid in unique_pids:
            mask = pids_tr == pid
            y_pid = y[mask]
            X_pid = X[mask]
            pid_corrs = []
            for i, fname in enumerate(feat_names):
                col = X_pid[:, i]
                valid = ~np.isnan(col)
                if valid.sum() > 10:
                    r, p = sp_stats.pearsonr(col[valid], y_pid[valid])
                    pid_corrs.append((fname, abs(r), r))
            pid_corrs.sort(key=lambda x: -x[1])
            top5 = [f"{n}({r:+.2f})" for n, ar, r in pid_corrs[:5]]
            print(f"    PID {pid}: {', '.join(top5)}")

    # ════════════════════════════════════════════════════════════════════════
    #  ANALYSIS 8: POST-PROCESSING OPPORTUNITIES
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  BONUS: POST-PROCESSING ANALYSIS")
    print("=" * 70)

    # What if we clip predictions to observed PID ranges?
    print("\n  ── Clipping to observed PID ranges ──")
    for target in TARGET_COLS:
        # Standard LOOCV score
        base_smse = compute_lb_metric(y_dict[target], oof[target], target)

        # Clip to PID min/max
        clipped = oof[target].copy()
        for pid in unique_pids:
            mask = pids_tr == pid
            vals = y_dict[target][mask]
            pid_min = np.min(vals)
            pid_max = np.max(vals)
            clipped[mask] = np.clip(clipped[mask], pid_min, pid_max)

        clip_smse = compute_lb_metric(y_dict[target], clipped, target)
        diff = (clip_smse / base_smse - 1) * 100
        print(f"  {target:12s}: base={base_smse:.6f}  clipped={clip_smse:.6f}  ({diff:+.1f}%)")

    # What if we bias-correct per PID?
    print("\n  ── Bias correction per PID ──")
    for target in TARGET_COLS:
        base_smse = compute_lb_metric(y_dict[target], oof[target], target)

        corrected = oof[target].copy()
        for pid in unique_pids:
            mask = pids_tr == pid
            bias = np.mean(y_dict[target][mask] - oof[target][mask])
            corrected[mask] += bias

        corr_smse = compute_lb_metric(y_dict[target], corrected, target)
        diff = (corr_smse / base_smse - 1) * 100
        print(f"  {target:12s}: base={base_smse:.6f}  corrected={corr_smse:.6f}  ({diff:+.1f}%)")

    # What if we shrink predictions toward PID mean?
    print("\n  ── Shrinkage toward PID mean ──")
    for target in TARGET_COLS:
        base_smse = compute_lb_metric(y_dict[target], oof[target], target)
        best_alpha = 0
        best_smse = base_smse

        for alpha in np.arange(0, 0.5, 0.02):
            shrunk = oof[target].copy()
            for pid in unique_pids:
                mask = pids_tr == pid
                pid_mean = np.mean(y_dict[target][mask])
                shrunk[mask] = (1 - alpha) * shrunk[mask] + alpha * pid_mean

            s = compute_lb_metric(y_dict[target], shrunk, target)
            if s < best_smse:
                best_smse = s
                best_alpha = alpha

        diff = (best_smse / base_smse - 1) * 100
        print(f"  {target:12s}: best_α={best_alpha:.2f}  "
              f"base={base_smse:.6f}  shrunk={best_smse:.6f}  ({diff:+.1f}%)")

    # What about just submitting PID means?
    print("\n  ── What if model was perfect? (noise floor) ──")
    for target in TARGET_COLS:
        lo, hi = SCALER_INFO[target]
        # The irreducible error is the within-PID variance
        noise = 0
        total = 0
        for pid in unique_pids:
            mask = pids_tr == pid
            vals = y_dict[target][mask]
            n = len(vals)
            # Best possible prediction = true mean, error = variance
            noise += n * np.var(vals)
            total += n
        noise_mse = noise / total / (hi - lo)**2
        print(f"  {target:12s}: within-PID sMSE (noise floor) = {noise_mse:.6f}")

    noise_floor = 0
    for target in TARGET_COLS:
        lo, hi = SCALER_INFO[target]
        total_noise = 0
        total_n = 0
        for pid in unique_pids:
            mask = pids_tr == pid
            vals = y_dict[target][mask]
            total_noise += len(vals) * np.var(vals)
            total_n += len(vals)
        noise_floor += total_noise / total_n / (hi - lo)**2
    noise_floor /= 3
    print(f"\n  Average noise floor (best possible): {noise_floor:.6f}")
    print(f"  v3 LOOCV:                           0.008232")
    print(f"  How much room above noise:          {((0.008232/noise_floor)-1)*100:.1f}%")
    print(f"  Top-3 LB:                           0.006774")

    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  Completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
