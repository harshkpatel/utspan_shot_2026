#!/usr/bin/env python3
"""
23_v20_anti_shrink.py — Anti-Shrinkage + Per-PID Aggressive Models
===================================================================
Based on forensic analysis:
- Predictions are too compressed toward PID means
- Need to INCREASE within-PID spread
- Try aggressive (less regularized) per-PID models
"""
import sys, os, time, json, warnings, importlib.util
import numpy as np
import pandas as pd
import xgboost as xgb
warnings.filterwarnings("ignore")

SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}
TARGET_COLS = ["angle", "depth", "left_right"]
ESSENTIAL_PARTS = [
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_thumb", "left_pinky",
    "right_thumb", "right_pinky", "mid_hip", "neck", "nose",
]
KEYPOINT_COLS = [f"{p}_{a}" for p in ESSENTIAL_PARTS for a in ["x", "y", "z"]]

def compute_lb_metric(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)

print("=" * 70)
print("  v20: ANTI-SHRINKAGE + PER-PID AGGRESSIVE MODELS")
print("=" * 70)

# ════════════════════════════════════════════════════════════════════
#  LOAD DATA & FEATURES
# ════════════════════════════════════════════════════════════════════
print("\n[1/5] Loading data & building features...")

train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

# Parse time series (same as v13)
ts_tr, ts_te = {}, {}
for col in KEYPOINT_COLS:
    if col in train_df.columns:
        ts_tr[col] = train_df[col].apply(
            lambda v: np.array(json.loads(v.replace("nan", "null").replace("NaN", "null")), dtype=float) if isinstance(v, str) else np.array([]))
    if col in test_df.columns:
        ts_te[col] = test_df[col].apply(
            lambda v: np.array(json.loads(v.replace("nan", "null").replace("NaN", "null")), dtype=float) if isinstance(v, str) else np.array([]))

# Load v6 module
v6_spec = importlib.util.spec_from_file_location("v6", "07_v6_stacking_pipeline.py")
v6 = importlib.util.module_from_spec(v6_spec)
v6_spec.loader.exec_module(v6)

t0 = time.time()
X_train_df = v6.build_features(train_df, ts_tr, train_df["participant_id"], "train")
X_test_df = v6.build_features(test_df, ts_te, test_df["participant_id"], "test")
print(f"  Features: {X_train_df.shape[1]} ({time.time()-t0:.1f}s)")

# Align columns
common_cols = sorted(set(X_train_df.columns) & set(X_test_df.columns))
X_train_df = X_train_df[common_cols]
X_test_df = X_test_df[common_cols]

# Clean
X_train_df = X_train_df.replace([np.inf, -np.inf], np.nan).fillna(X_train_df.median())
X_test_df = X_test_df.replace([np.inf, -np.inf], np.nan).fillna(X_train_df.median())

X = X_train_df.values.astype(np.float64)
X_test = X_test_df.values.astype(np.float64)

# Replace remaining NaN with 0
X = np.nan_to_num(X, 0)
X_test = np.nan_to_num(X_test, 0)

y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}
pids_tr = train_df["participant_id"].values
pids_te = test_df["participant_id"].values

# PID means from training
pid_means = {}
for t in TARGET_COLS:
    pid_means[t] = train_df.groupby("participant_id")[t].mean().to_dict()

# Load v13 submission as our base for anti-shrinkage experiments
v13 = pd.read_csv("submission_v13_biomechanics.csv")

print(f"  Clean features: {X.shape[1]}")

# ════════════════════════════════════════════════════════════════════
#  STRATEGY 1: ANTI-SHRINKAGE ON v13 PREDICTIONS
# ════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  [2/5] ANTI-SHRINKAGE ON v13 PREDICTIONS")
print("=" * 70)

# Unscale v13 predictions
v13_preds = {}
for t in TARGET_COLS:
    lo, hi = SCALER_INFO[t]
    v13_preds[t] = v13[f"scaled_{t}"].values * (hi - lo) + lo

# Test PID means
test_pm = {}
for t in TARGET_COLS:
    test_pm[t] = np.array([pid_means[t][p] for p in pids_te])

factors = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.7, 2.0, 2.5, 3.0]

print(f"\n  Anti-shrinkage on v13: push predictions AWAY from PID means")
for factor in factors:
    sub = test_df[["id"]].copy()
    for t in TARGET_COLS:
        lo, hi = SCALER_INFO[t]
        delta = v13_preds[t] - test_pm[t]
        new_pred = test_pm[t] + factor * delta
        sub[f"scaled_{t}"] = np.clip((new_pred - lo) / (hi - lo), 0, 1)
    fname = f"submission_v20_antishrink_{int(factor*10):02d}.csv"
    sub.to_csv(fname, index=False)
    print(f"  ✓ {fname} (factor={factor})")

# ════════════════════════════════════════════════════════════════════
#  STRATEGY 2: PER-PID AGGRESSIVE MODELS + LOOCV
# ════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  [3/5] PER-PID MODELS WITH VARYING AGGRESSION")
print("=" * 70)

# v13's conservative params
v13_params = {
    "n_estimators": 500, "max_depth": 3, "learning_rate": 0.02,
    "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 10,
    "reg_alpha": 1.5, "reg_lambda": 5.0,
}

configs = {
    "v13_std": v13_params,
    "mild": {
        "n_estimators": 400, "max_depth": 4, "learning_rate": 0.03,
        "subsample": 0.8, "colsample_bytree": 0.6, "min_child_weight": 5,
        "reg_alpha": 0.5, "reg_lambda": 2.0,
    },
    "medium": {
        "n_estimators": 300, "max_depth": 5, "learning_rate": 0.05,
        "subsample": 0.85, "colsample_bytree": 0.7, "min_child_weight": 3,
        "reg_alpha": 0.1, "reg_lambda": 1.0,
    },
    "aggressive": {
        "n_estimators": 200, "max_depth": 6, "learning_rate": 0.08,
        "subsample": 0.9, "colsample_bytree": 0.8, "min_child_weight": 1,
        "reg_alpha": 0.01, "reg_lambda": 0.5,
    },
}

def loocv_config(X, y_dict, pids, params, label=""):
    """LOOCV with given params — per-PID."""
    results = {}
    oof = {}
    
    for target in TARGET_COLS:
        y = y_dict[target]
        preds = np.zeros(len(y))
        
        for pid in sorted(np.unique(pids)):
            mask = pids == pid
            X_pid = X[mask]
            y_pid = y[mask]
            n = len(y_pid)
            
            for i in range(n):
                tr_mask = np.ones(n, dtype=bool)
                tr_mask[i] = False
                
                m = xgb.XGBRegressor(**params, random_state=42, 
                                      tree_method="hist", verbosity=0)
                m.fit(X_pid[tr_mask], y_pid[tr_mask])
                preds[np.where(mask)[0][i]] = m.predict(X_pid[i:i+1])[0]
        
        smse = compute_lb_metric(y, preds, target)
        results[target] = smse
        oof[target] = preds
    
    results["average"] = np.mean([results[t] for t in TARGET_COLS])
    return results, oof

all_results = {}
all_oof = {}

for name, params in configs.items():
    t0 = time.time()
    results, oof = loocv_config(X, y_dict, pids_tr, params, name)
    elapsed = time.time() - t0
    all_results[name] = results
    all_oof[name] = oof
    
    print(f"\n  ── {name} ({elapsed:.0f}s) ──")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {results[t]:.6f}")
    print(f"    {'AVERAGE':12s}: sMSE = {results['average']:.6f}")

# ════════════════════════════════════════════════════════════════════
#  STRATEGY 3: ANTI-SHRINK THE OOF PREDICTIONS (per-config)
# ════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  [4/5] ANTI-SHRINK OOF SCAN (per config × per factor)")
print("=" * 70)

best_overall = 999
best_combo = None

# Also find best per-target
best_per_target = {t: (999, None) for t in TARGET_COLS}

as_factors = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0, 2.5, 3.0]

print(f"\n  {'Config':>12s} {'Factor':>8s}", end="")
for t in TARGET_COLS:
    print(f" {t:>10s}", end="")
print(f" {'Average':>10s}")
print(f"  {'-'*12} {'-'*8}", end="")
for t in TARGET_COLS:
    print(f" {'-'*10}", end="")
print(f" {'-'*10}")

for name, oof in all_oof.items():
    for factor in as_factors:
        r = {}
        for t in TARGET_COLS:
            pm = np.array([pid_means[t][p] for p in pids_tr])
            delta = oof[t] - pm
            new_pred = pm + factor * delta
            smse = compute_lb_metric(y_dict[t], new_pred, t)
            r[t] = smse
            
            if smse < best_per_target[t][0]:
                best_per_target[t] = (smse, (name, factor))
        
        avg = np.mean([r[t] for t in TARGET_COLS])
        flag = ""
        if avg < best_overall:
            best_overall = avg
            best_combo = (name, factor)
            flag = " ← BEST"
        
        print(f"  {name:>12s} {factor:8.1f}", end="")
        for t in TARGET_COLS:
            print(f" {r[t]:10.6f}", end="")
        print(f" {avg:10.6f}{flag}")

print(f"\n  🏆 Best overall: {best_overall:.6f} ({best_combo[0]}, factor={best_combo[1]})")
for t in TARGET_COLS:
    s, c = best_per_target[t]
    print(f"  🎯 Best {t:12s}: {s:.6f} ({c[0]}, factor={c[1]})")

# ════════════════════════════════════════════════════════════════════
#  CHERRY-PICK SUBMISSION (best config+factor per target)
# ════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  [5/5] GENERATING SUBMISSIONS")
print("=" * 70)

# Train final models and predict
def train_predict(X_tr, y_dict, pids_tr, X_te, pids_te, params, seeds=[42]):
    """Train and predict, optionally multi-seed."""
    preds_sum = {t: np.zeros(len(X_te)) for t in TARGET_COLS}
    
    for seed in seeds:
        for target in TARGET_COLS:
            y = y_dict[target]
            for pid in sorted(np.unique(pids_tr)):
                tr_mask = pids_tr == pid
                te_mask = pids_te == pid
                if te_mask.sum() == 0:
                    continue
                
                m = xgb.XGBRegressor(**params, random_state=seed,
                                      tree_method="hist", verbosity=0)
                m.fit(X_tr[tr_mask], y[tr_mask])
                preds_sum[target][te_mask] += m.predict(X_te[te_mask])
    
    for t in TARGET_COLS:
        preds_sum[t] /= len(seeds)
    
    return preds_sum

# A) Best overall config + anti-shrink
best_name, best_factor = best_combo
best_params = configs[best_name]

preds = train_predict(X, y_dict, pids_tr, X_test, pids_te, best_params, seeds=[42, 123, 456, 789, 2024])

sub = test_df[["id"]].copy()
for t in TARGET_COLS:
    lo, hi = SCALER_INFO[t]
    pm = np.array([pid_means[t][p] for p in pids_te])
    delta = preds[t] - pm
    new_pred = pm + best_factor * delta
    sub[f"scaled_{t}"] = np.clip((new_pred - lo) / (hi - lo), 0, 1)
fname = f"submission_v20_best_{best_name}_as{int(best_factor*10)}.csv"
sub.to_csv(fname, index=False)
print(f"  ✓ {fname} (LOOCV: {best_overall:.6f})")

# B) Cherry-pick: best config+factor per target
cherry_preds = {}
for t in TARGET_COLS:
    _, (cname, cfactor) = best_per_target[t]
    cparams = configs[cname]
    p = train_predict(X, y_dict, pids_tr, X_test, pids_te, cparams, seeds=[42, 123, 456, 789, 2024])
    
    lo, hi = SCALER_INFO[t]
    pm = np.array([pid_means[t][p_id] for p_id in pids_te])
    delta = p[t] - pm
    cherry_preds[t] = pm + cfactor * delta

sub_cherry = test_df[["id"]].copy()
for t in TARGET_COLS:
    lo, hi = SCALER_INFO[t]
    sub_cherry[f"scaled_{t}"] = np.clip((cherry_preds[t] - lo) / (hi - lo), 0, 1)
sub_cherry.to_csv("submission_v20_cherrypick.csv", index=False)

cherry_loocv = np.mean([best_per_target[t][0] for t in TARGET_COLS])
print(f"  ✓ submission_v20_cherrypick.csv (cherry-pick LOOCV: {cherry_loocv:.6f})")

# C) For each config, also a plain submission (no anti-shrink)
for name, params in configs.items():
    preds = train_predict(X, y_dict, pids_tr, X_test, pids_te, params, seeds=[42, 123, 456, 789, 2024])
    sub = test_df[["id"]].copy()
    for t in TARGET_COLS:
        lo, hi = SCALER_INFO[t]
        sub[f"scaled_{t}"] = np.clip((preds[t] - lo) / (hi - lo), 0, 1)
    fname = f"submission_v20_{name}_5seed.csv"
    sub.to_csv(fname, index=False)
    print(f"  ✓ {fname}")

    # Also anti-shrink at 1.5x
    sub15 = test_df[["id"]].copy()
    for t in TARGET_COLS:
        lo, hi = SCALER_INFO[t]
        pm = np.array([pid_means[t][p] for p in pids_te])
        delta = preds[t] - pm
        new_pred = pm + 1.5 * delta
        sub15[f"scaled_{t}"] = np.clip((new_pred - lo) / (hi - lo), 0, 1)
    fname15 = f"submission_v20_{name}_as15.csv"
    sub15.to_csv(fname15, index=False)
    print(f"  ✓ {fname15}")

print(f"\n{'='*70}")
print(f"  Done!")
print(f"{'='*70}")
