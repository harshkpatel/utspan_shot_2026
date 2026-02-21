#!/usr/bin/env python3
"""
04_v3_optuna.py — SPL × UTSPAN 2026 Data Challenge
====================================================
v3.1 Optuna-tuned Per-Participant XGBoost Pipeline

Reuses all feature engineering from 03_v3_pipeline.py, then runs
Optuna Bayesian optimisation for each participant × target model.

Usage:
  python3 04_v3_optuna.py
"""

import json as json_lib
import warnings
import time

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import optuna
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

# Reuse feature engineering from v3
from importlib.machinery import SourceFileLoader
v3 = SourceFileLoader("v3", "03_v3_pipeline.py").load_module()

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
np.random.seed(SEED)

TARGET_COLS = ["angle", "depth", "left_right"]
N_OPTUNA_TRIALS = 60  # per participant × target
TOP_K_FEATURES = 30

# ════════════════════════════════════════════════════════════════════════════
#  OPTUNA OBJECTIVE
# ════════════════════════════════════════════════════════════════════════════

def create_objective(X_pid, y_pid, n_splits=5):
    """Create an Optuna objective for a single participant × target."""

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 0.9),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.9),
            "min_child_weight": trial.suggest_int("min_child_weight", 5, 30),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.01, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "random_state": SEED,
            "n_jobs": -1,
            "verbosity": 0,
        }

        kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        fold_rmses = []

        for tr_idx, val_idx in kf.split(X_pid):
            X_tr, X_val = X_pid[tr_idx], X_pid[val_idx]
            y_tr, y_val = y_pid[tr_idx], y_pid[val_idx]

            model = xgb.XGBRegressor(**params)
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            preds = model.predict(X_val)
            fold_rmses.append(np.sqrt(mean_squared_error(y_val, preds)))

        return np.mean(fold_rmses)

    return objective


# ════════════════════════════════════════════════════════════════════════════
#  SHAP FEATURE SELECTION (from v3)
# ════════════════════════════════════════════════════════════════════════════

def shap_select_features(X_pid, y_pid, top_k=TOP_K_FEATURES):
    """Select top-k features using a quick XGBoost + SHAP."""
    import shap
    model = xgb.XGBRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.03,
        min_child_weight=10, reg_alpha=1.5, reg_lambda=5.0,
        random_state=SEED, n_jobs=-1, verbosity=0,
    )
    model.fit(X_pid.values.astype(np.float64), y_pid)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_pid.values.astype(np.float64))
    importance = np.abs(shap_values).mean(axis=0)
    indices = np.argsort(importance)[::-1][:top_k]
    return X_pid.columns[indices].tolist()


# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    t_start = time.time()
    print("=" * 70)
    print("  SPL × UTSPAN 2026 — v3.1 Optuna-Tuned Pipeline")
    print("=" * 70)

    # ── Load & Features (reuse v3) ──
    print("\n[1/4] Loading data & building features...")
    train_df, train_ts = v3.load_and_parse("train.csv")
    test_df, test_ts = v3.load_and_parse("test.csv")

    X_train = v3.build_features(train_df, train_ts, "train")
    X_test = v3.build_features(test_df, test_ts, "test")

    y_train = train_df[TARGET_COLS].copy()
    participant_ids = train_df["participant_id"]
    test_pids = test_df["participant_id"]

    print(f"\n  Features: {X_train.shape[1]} columns")

    # ── Optuna tuning ──
    print(f"\n[2/4] Optuna tuning ({N_OPTUNA_TRIALS} trials per model)...")
    pids = sorted(participant_ids.unique())
    all_preds = {t: np.zeros(len(X_test)) for t in TARGET_COLS}
    all_metrics = []
    best_params_all = {}

    for pid in pids:
        pid_mask_train = participant_ids == pid
        pid_mask_test = test_pids == pid

        X_pid = X_train[pid_mask_train].copy()
        X_test_pid = X_test[pid_mask_test].copy()
        n_train = len(X_pid)
        n_test = int(pid_mask_test.sum())

        # Fill NaN
        for col in X_pid.columns:
            med = X_pid[col].median()
            X_pid[col] = X_pid[col].fillna(med)
            X_test_pid[col] = X_test_pid[col].fillna(med)

        print(f"\n{'='*60}")
        print(f"  Participant {pid}: {n_train} train / {n_test} test")
        print(f"{'='*60}")

        for target in TARGET_COLS:
            y_pid_vals = y_train[target][pid_mask_train].values

            # SHAP feature selection
            selected = shap_select_features(X_pid, y_pid_vals, top_k=TOP_K_FEATURES)
            X_pid_sel = X_pid[selected].values.astype(np.float64)
            X_test_pid_sel = X_test_pid[selected].values.astype(np.float64)

            # Optuna study
            study = optuna.create_study(
                direction="minimize",
                sampler=optuna.samplers.TPESampler(seed=SEED),
            )
            study.optimize(
                create_objective(X_pid_sel, y_pid_vals),
                n_trials=N_OPTUNA_TRIALS,
                show_progress_bar=False,
            )

            best_params = study.best_params
            best_params["random_state"] = SEED
            best_params["n_jobs"] = -1
            best_params["verbosity"] = 0
            best_cv_rmse = study.best_value

            best_params_all[(pid, target)] = best_params

            # Retrain with best params on all participant data
            final_model = xgb.XGBRegressor(**best_params)
            final_model.fit(X_pid_sel, y_pid_vals)

            # Predict
            test_preds = final_model.predict(X_test_pid_sel)
            all_preds[target][pid_mask_test] = test_preds

            # Scale for reporting
            scaler_info = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}
            mn, mx = scaler_info[target]
            scaled_mse = (best_cv_rmse / (mx - mn)) ** 2

            all_metrics.append({
                "pid": pid, "target": target,
                "cv_rmse": best_cv_rmse,
                "scaled_mse": scaled_mse,
                "best_depth": best_params["max_depth"],
                "best_lr": best_params["learning_rate"],
                "best_n_est": best_params["n_estimators"],
            })

            print(f"    {target:12s}  CV RMSE = {best_cv_rmse:.4f}  "
                  f"(scaled MSE = {scaled_mse:.6f})  "
                  f"depth={best_params['max_depth']} lr={best_params['learning_rate']:.4f} "
                  f"n_est={best_params['n_estimators']}")

    # ── Results ──
    metrics_df = pd.DataFrame(all_metrics)

    print("\n\n" + "=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)

    summary = metrics_df.groupby("target").agg(
        avg_cv_rmse=("cv_rmse", "mean"),
        avg_scaled_mse=("scaled_mse", "mean"),
    ).reset_index()

    # v3 baseline for comparison
    v3_baselines = {"angle": 0.003751, "depth": 0.005587, "left_right": 0.004813}

    print("\n  Per-target averages (v3 baseline → v3.1 Optuna):")
    for _, row in summary.iterrows():
        baseline = v3_baselines.get(row["target"], 0)
        delta_pct = (row["avg_scaled_mse"] - baseline) / baseline * 100 if baseline else 0
        print(f"    {row['target']:12s}  MSE: {baseline:.6f} → {row['avg_scaled_mse']:.6f}  "
              f"({delta_pct:+.1f}%)")

    overall_mse = summary["avg_scaled_mse"].mean()
    overall_v3 = np.mean(list(v3_baselines.values()))
    delta = (overall_mse - overall_v3) / overall_v3 * 100
    print(f"\n  ★ Overall: {overall_v3:.6f} → {overall_mse:.6f}  ({delta:+.1f}%)")

    # ── Submission ──
    print("\n[3/4] Generating submission...")
    scaler_angle = joblib.load("scaler_angle.pkl")
    scaler_depth = joblib.load("scaler_depth.pkl")
    scaler_lr = joblib.load("scaler_left_right.pkl")

    scaled_angle = np.clip(scaler_angle.transform(all_preds["angle"].reshape(-1, 1)).flatten(), 0, 1)
    scaled_depth = np.clip(scaler_depth.transform(all_preds["depth"].reshape(-1, 1)).flatten(), 0, 1)
    scaled_lr = np.clip(scaler_lr.transform(all_preds["left_right"].reshape(-1, 1)).flatten(), 0, 1)

    submission = pd.DataFrame({
        "id": test_df["id"],
        "scaled_angle": scaled_angle,
        "scaled_depth": scaled_depth,
        "scaled_left_right": scaled_lr,
    })
    submission.to_csv("submission_v3_optuna.csv", index=False)

    # ── Validate ──
    print("\n[4/4] Validation...")
    assert len(submission) == 113
    assert submission[["scaled_angle", "scaled_depth", "scaled_left_right"]].min().min() >= 0
    assert submission[["scaled_angle", "scaled_depth", "scaled_left_right"]].max().max() <= 1
    print(f"  ✓ submission_v3_optuna.csv: {submission.shape}")

    print(f"\n  Raw prediction ranges:")
    for target in TARGET_COLS:
        print(f"    {target:12s}: [{all_preds[target].min():.2f}, {all_preds[target].max():.2f}]")

    # Detailed table
    print("\n  Detailed metrics:")
    print("  " + "-" * 80)
    print(f"  {'PID':>4s}  {'Target':>12s}  {'CV RMSE':>10s}  {'Scaled MSE':>11s}  "
          f"{'depth':>5s}  {'lr':>7s}  {'n_est':>5s}")
    print("  " + "-" * 80)
    for _, row in metrics_df.iterrows():
        print(f"  {int(row['pid']):4d}  {row['target']:>12s}  {row['cv_rmse']:10.4f}  "
              f"{row['scaled_mse']:11.6f}  {int(row['best_depth']):5d}  "
              f"{row['best_lr']:7.4f}  {int(row['best_n_est']):5d}")
    print("  " + "-" * 80)

    elapsed = time.time() - t_start
    print(f"\n  Total runtime: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print("\n  Done! Upload submission_v3_optuna.csv to Kaggle.")


if __name__ == "__main__":
    main()
