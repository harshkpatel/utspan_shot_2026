#!/usr/bin/env python3
"""
22_forensic_analysis.py — Test Set & Submission Forensic Analysis
================================================================
Compare submissions, analyze test set composition, and reverse-engineer
where we're losing sMSE points.
"""
import numpy as np
import pandas as pd
import json
import warnings
warnings.filterwarnings("ignore")

SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}
TARGET_COLS = ["angle", "depth", "left_right"]

# ════════════════════════════════════════════════════════════════════
#  LOAD DATA
# ════════════════════════════════════════════════════════════════════

print("=" * 70)
print("  FORENSIC ANALYSIS: Test Set & Submissions")
print("=" * 70)

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# Key submissions and their LB scores
submissions = {
    "v13_bio":       ("submission_v13_biomechanics.csv",   0.008043),
    "v19_full":      ("submission_v19_full.csv",           0.008509),
    "v19_5seed":     ("submission_v19_full_5seed.csv",     0.008068),
    "v19_tab_umap":  ("submission_v19_tab_umap.csv",       None),
    "v17_multiseed": ("submission_v17_multiseed.csv",       0.008039),
}

subs = {}
for name, (path, lb) in submissions.items():
    try:
        subs[name] = pd.read_csv(path)
    except:
        pass

print(f"\nLoaded {len(subs)} submissions")

# ════════════════════════════════════════════════════════════════════
#  1. TEST SET COMPOSITION
# ════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  1. TEST SET COMPOSITION")
print("=" * 70)

# PID distribution
train_pids = train["participant_id"].value_counts().sort_index()
test_pids = test["participant_id"].value_counts().sort_index()

print(f"\n  {'PID':>5s} {'Train':>7s} {'Train%':>8s} {'Test':>7s} {'Test%':>8s} {'Ratio':>8s}")
print(f"  {'-'*5} {'-'*7} {'-'*8} {'-'*7} {'-'*8} {'-'*8}")

for pid in sorted(set(train_pids.index) | set(test_pids.index)):
    n_tr = train_pids.get(pid, 0)
    n_te = test_pids.get(pid, 0)
    pct_tr = n_tr / len(train) * 100
    pct_te = n_te / len(test) * 100
    ratio = pct_te / pct_tr if pct_tr > 0 else float('inf')
    flag = " ⚠" if abs(ratio - 1.0) > 0.2 else ""
    print(f"  {pid:5d} {n_tr:7d} {pct_tr:7.1f}% {n_te:7d} {pct_te:7.1f}% {ratio:7.2f}x{flag}")

print(f"  {'Total':>5s} {len(train):7d} {'100.0%':>8s} {len(test):7d} {'100.0%':>8s}")

# ════════════════════════════════════════════════════════════════════
#  2. TRAINING TARGET DISTRIBUTIONS BY PID
# ════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  2. TRAINING TARGET DISTRIBUTIONS BY PID")
print("=" * 70)

for target in TARGET_COLS:
    lo, hi = SCALER_INFO[target]
    print(f"\n  {target.upper()} (range: {lo}-{hi}):")
    print(f"  {'PID':>5s} {'Mean':>8s} {'Std':>8s} {'Min':>8s} {'Max':>8s} {'CV':>8s}")
    print(f"  {'-'*5} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for pid in sorted(train["participant_id"].unique()):
        vals = train[train["participant_id"] == pid][target]
        cv = vals.std() / abs(vals.mean()) if vals.mean() != 0 else 0
        print(f"  {pid:5d} {vals.mean():8.2f} {vals.std():8.2f} {vals.min():8.2f} {vals.max():8.2f} {cv:8.3f}")

# ════════════════════════════════════════════════════════════════════
#  3. SUBMISSION PREDICTION ANALYSIS
# ════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  3. SUBMISSION PREDICTION ANALYSIS")
print("=" * 70)

# Add PID to submissions
test_ids = test[["id", "participant_id"]].copy()

for target_scaled in ["scaled_angle", "scaled_depth", "scaled_left_right"]:
    target = target_scaled.replace("scaled_", "")
    lo, hi = SCALER_INFO[target]
    
    print(f"\n  {target.upper()} predictions (unscaled from [0,1] → original):")
    print(f"  {'Submission':20s} {'Mean':>8s} {'Std':>8s} {'Min':>8s} {'Max':>8s}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    
    for name, sub in subs.items():
        vals_scaled = sub[target_scaled].values
        vals_orig = vals_scaled * (hi - lo) + lo
        print(f"  {name:20s} {vals_orig.mean():8.3f} {vals_orig.std():8.3f} "
              f"{vals_orig.min():8.3f} {vals_orig.max():8.3f}")
    
    # Also show training distribution for comparison
    train_vals = train[target].values
    print(f"  {'TRAIN (actual)':20s} {train_vals.mean():8.3f} {train_vals.std():8.3f} "
          f"{train_vals.min():8.3f} {train_vals.max():8.3f}")

# ════════════════════════════════════════════════════════════════════
#  4. PER-PID PREDICTION DISTRIBUTIONS
# ════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  4. PER-PID PREDICTION DISTRIBUTIONS vs TRAINING TRUTH")
print("=" * 70)

for name in ["v13_bio", "v19_full", "v19_5seed"]:
    if name not in subs:
        continue
    sub = subs[name].merge(test_ids, on="id")
    lb_score = submissions[name][1]
    print(f"\n  === {name} (LB: {lb_score}) ===")
    
    for target in TARGET_COLS:
        lo, hi = SCALER_INFO[target]
        scaled_col = f"scaled_{target}"
        
        print(f"\n  {target.upper()}:")
        print(f"  {'PID':>5s} {'Pred_μ':>8s} {'Pred_σ':>8s} {'Train_μ':>8s} {'Train_σ':>8s} "
              f"{'Δμ':>8s} {'σ_ratio':>8s}")
        print(f"  {'-'*5} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
        
        for pid in sorted(test["participant_id"].unique()):
            pred_scaled = sub[sub["participant_id"] == pid][scaled_col].values
            pred_orig = pred_scaled * (hi - lo) + lo
            
            train_vals = train[train["participant_id"] == pid][target].values
            
            delta_mean = pred_orig.mean() - train_vals.mean()
            sigma_ratio = pred_orig.std() / train_vals.std() if train_vals.std() > 0 else 0
            
            flag = ""
            if abs(delta_mean) > train_vals.std():
                flag += " ⚠Δμ"
            if sigma_ratio < 0.3 or sigma_ratio > 2.0:
                flag += " ⚠σ"
            
            print(f"  {pid:5d} {pred_orig.mean():8.3f} {pred_orig.std():8.3f} "
                  f"{train_vals.mean():8.3f} {train_vals.std():8.3f} "
                  f"{delta_mean:+8.3f} {sigma_ratio:8.3f}{flag}")

# ════════════════════════════════════════════════════════════════════
#  5. PAIRWISE SUBMISSION DIFFERENCES
# ════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  5. v13 vs v19 PREDICTION DIFFERENCES")
print("=" * 70)

if "v13_bio" in subs and "v19_full" in subs:
    v13 = subs["v13_bio"].merge(test_ids, on="id")
    v19 = subs["v19_full"].merge(test_ids, on="id")
    
    for target in TARGET_COLS:
        lo, hi = SCALER_INFO[target]
        sc = f"scaled_{target}"
        
        diff = v19[sc].values - v13[sc].values
        
        # Which shots changed the most?
        abs_diff = np.abs(diff)
        
        print(f"\n  {target.upper()} (scaled [0,1]):")
        print(f"    Mean abs diff:   {abs_diff.mean():.6f}")
        print(f"    Max abs diff:    {abs_diff.max():.6f}")
        print(f"    Std of diff:     {diff.std():.6f}")
        
        # Per-PID analysis
        print(f"    Per-PID breakdown:")
        for pid in sorted(test["participant_id"].unique()):
            pid_mask = v13["participant_id"] == pid
            pid_diff = diff[pid_mask]
            n = pid_mask.sum()
            print(f"      PID {pid} (n={n:2d}): "
                  f"mean_diff={pid_diff.mean():+.6f}  "
                  f"abs_mean={np.abs(pid_diff).mean():.6f}  "
                  f"max_abs={np.abs(pid_diff).max():.6f}")

# ════════════════════════════════════════════════════════════════════
#  6. WHAT IF WE JUST PREDICTED PID MEANS?
# ════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  6. HYPOTHETICAL: PID-MEAN BASELINE + BLENDS")
print("=" * 70)

# Construct a 'PID mean' submission
pid_mean_sub = test[["id", "participant_id"]].copy()
for target in TARGET_COLS:
    lo, hi = SCALER_INFO[target]
    pid_means = train.groupby("participant_id")[target].mean()
    pid_mean_sub[f"scaled_{target}"] = pid_mean_sub["participant_id"].map(pid_means)
    pid_mean_sub[f"scaled_{target}"] = (pid_mean_sub[f"scaled_{target}"] - lo) / (hi - lo)
    pid_mean_sub[f"scaled_{target}"] = pid_mean_sub[f"scaled_{target}"].clip(0, 1)

pid_mean_sub.drop(columns=["participant_id"]).to_csv("submission_pid_mean.csv", index=False)
print("  ✓ submission_pid_mean.csv (pure PID mean)")

# Blend v13 with PID mean at various ratios
if "v13_bio" in subs:
    print("\n  Blends of v13 with PID-mean:")
    print(f"  {'Blend':>20s} → would need to submit to check")
    
    for alpha in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        blend = test[["id"]].copy()
        for target in TARGET_COLS:
            sc = f"scaled_{target}"
            blend[sc] = (1-alpha) * subs["v13_bio"][sc] + alpha * pid_mean_sub[sc]
        
        fname = f"submission_v13_pidmean_blend{int(alpha*100):02d}.csv"
        blend.to_csv(fname, index=False)
    
    print("  ✓ Generated 11 blend files (submission_v13_pidmean_blend00..100.csv)")

# ════════════════════════════════════════════════════════════════════
#  7. PREDICTION SPREAD ANALYSIS (KEY DIAGNOSTIC)
# ════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  7. PREDICTION SPREAD ANALYSIS")
print("=" * 70)

print("\n  How much are predictions spread vs training truth?")
print("  (σ_ratio < 1 means predictions under-spread → shrinkage helps)")
print("  (σ_ratio > 1 means over-spread → shrinkage hurts)")

for name in ["v13_bio", "v19_full", "v19_5seed", "v17_multiseed"]:
    if name not in subs:
        continue
    sub = subs[name].merge(test_ids, on="id")
    lb_score = submissions[name][1]
    
    print(f"\n  {name} (LB: {lb_score}):")
    for target in TARGET_COLS:
        lo, hi = SCALER_INFO[target]
        sc = f"scaled_{target}"
        
        pred_orig = sub[sc].values * (hi - lo) + lo
        
        overall_pred_std = pred_orig.std()
        overall_train_std = train[target].std()
        
        print(f"    {target:12s}: pred_σ={overall_pred_std:.3f}  train_σ={overall_train_std:.3f}  "
              f"ratio={overall_pred_std/overall_train_std:.3f}")

# ════════════════════════════════════════════════════════════════════
#  8. WHICH SHOTS ARE WE WORST AT? (inferred from submission diffs)
# ════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  8. MOST VOLATILE SHOTS (biggest prediction changes)")
print("=" * 70)

if "v13_bio" in subs and "v19_full" in subs:
    v13 = subs["v13_bio"].merge(test_ids, on="id")
    v19 = subs["v19_full"].merge(test_ids, on="id")
    
    # Total absolute difference across all targets
    total_diff = np.zeros(len(v13))
    for target in TARGET_COLS:
        sc = f"scaled_{target}"
        total_diff += (v19[sc].values - v13[sc].values) ** 2
    
    # Top 15 most changed predictions
    top_idx = np.argsort(total_diff)[-15:][::-1]
    
    print(f"\n  {'ID':>5s} {'PID':>5s} {'Total_Δ²':>10s}", end="")
    for t in TARGET_COLS:
        print(f" {'v13_'+t[:3]:>10s} {'v19_'+t[:3]:>10s} {'Δ':>8s}", end="")
    print()
    
    for idx in top_idx:
        row = v13.iloc[idx]
        id_val = str(row["id"])[:8]
        pid = int(row["participant_id"])
        
        print(f"  {id_val:>8s} {pid:5d} {total_diff[idx]:10.6f}", end="")
        for t in TARGET_COLS:
            lo, hi = SCALER_INFO[t]
            sc = f"scaled_{t}"
            v13_val = v13.iloc[idx][sc] * (hi - lo) + lo
            v19_val = v19.iloc[idx][sc] * (hi - lo) + lo
            delta = v19_val - v13_val
            print(f" {v13_val:10.2f} {v19_val:10.2f} {delta:+8.2f}", end="")
        print()

# ════════════════════════════════════════════════════════════════════
#  9. OPTIMAL SHRINKAGE FORENSICS
# ════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  9. SHRINKAGE ANALYSIS")
print("=" * 70)

print("\n  If we shrink test predictions toward PID mean, what's the relative sMSE?")
print("  (We can't compute absolute sMSE without true labels, but we can compute")
print("   the sMSE between different submissions as a proxy)")

if "v13_bio" in subs:
    v13_sub = subs["v13_bio"]
    
    # Compute sMSE between v13 and PID-mean at various alphas
    # This tells us how far v13 predictions are from the PID mean
    for target in TARGET_COLS:
        sc = f"scaled_{target}"
        
        v13_vals = v13_sub[sc].values
        pm_vals = pid_mean_sub[sc].values
        
        diff_sq = np.mean((v13_vals - pm_vals) ** 2)
        
        print(f"\n  {target}: v13 ↔ PID-mean sMSE = {diff_sq:.6f}")
        print(f"    This means v13 is {'close to' if diff_sq < 0.001 else 'far from'} PID means")
        print(f"    v13 prediction range: [{v13_vals.min():.4f}, {v13_vals.max():.4f}]")
        print(f"    PID mean range:       [{pm_vals.min():.4f}, {pm_vals.max():.4f}]")

# ════════════════════════════════════════════════════════════════════
#  10. SUBMISSION CORRELATION MATRIX
# ════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  10. SUBMISSION CORRELATION")
print("=" * 70)

for target in TARGET_COLS:
    sc = f"scaled_{target}"
    print(f"\n  Pearson correlation for {target}:")
    names = list(subs.keys())
    
    print(f"  {'':15s}", end="")
    for n in names:
        print(f" {n[:10]:>10s}", end="")
    print()
    
    for n1 in names:
        print(f"  {n1:15s}", end="")
        for n2 in names:
            corr = np.corrcoef(subs[n1][sc], subs[n2][sc])[0, 1]
            print(f" {corr:10.4f}", end="")
        print()

print(f"\n{'='*70}")
print(f"  Analysis complete")
print(f"{'='*70}")
