#!/usr/bin/env python3
"""
v24b Add-On Cells
=================
Copy-paste each CELL block into new Colab cells AFTER the ablation study.
All variables from the earlier cells are assumed available:
  X_v6_train, X_bio_train, X_fda_train, X_dtw_train, X_tmp_train,
  X_rocket_train, X_manifold_train, X_emb_train, X_all_hc_train,
  X_v6_test, X_bio_test, X_fda_test, X_dtw_test, X_tmp_test,
  X_rocket_test, X_manifold_test, X_emb_test, X_all_hc_test,
  y_dict, pids_tr, pids_te, test_ids, TARGET_COLS, SCALER_INFO, SEED
"""

# ═══════════════════════════════════════════════════════════════════════
# CELL 1: PCA on handcrafted + optimal embedding dimensionality
# ═══════════════════════════════════════════════════════════════════════
CELL_1 = """
# ============================================================
#  CELL 1: PCA Compression — Handcrafted + Embeddings
# ============================================================
print("=" * 60)
print("  PCA Compression")
print("=" * 60)

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# --- PCA on ALL handcrafted features ---
sc_hc = StandardScaler()
hc_tr_s = np.nan_to_num(sc_hc.fit_transform(X_all_hc_train), nan=0, posinf=0, neginf=0)
hc_te_s = np.nan_to_num(sc_hc.transform(X_all_hc_test), nan=0, posinf=0, neginf=0)

hc_pca = {}
for nc in [100, 200, 300]:
    pca = PCA(n_components=nc, random_state=SEED)
    hc_pca[nc] = (pca.fit_transform(hc_tr_s), pca.transform(hc_te_s))
    print(f"  HC PCA({nc}): {pca.explained_variance_ratio_.sum():.1%} variance retained")

# --- PCA on embeddings (we already have 50, 100, 200) ---
# Add PCA(150) since G (PCA100) was best — might be sweet spot between 100 and 200
sc_emb = StandardScaler()
emb_tr_s = np.nan_to_num(sc_emb.fit_transform(X_emb_train), nan=0, posinf=0, neginf=0)
emb_te_s = np.nan_to_num(sc_emb.transform(X_emb_test), nan=0, posinf=0, neginf=0)
for nc in [75, 150, 250]:
    pca = PCA(n_components=nc, random_state=SEED)
    pca_results[nc] = (pca.fit_transform(emb_tr_s), pca.transform(emb_te_s))
    print(f"  Emb PCA({nc}): {pca.explained_variance_ratio_.sum():.1%} variance retained")

# --- Build candidate feature sets ---
combos = {}
for hc_n in [0, 100, 200, 300]:  # 0 = raw handcrafted
    for emb_n in [0, 50, 75, 100, 150, 200]:  # 0 = no embeddings
        if hc_n == 0 and emb_n == 0:
            continue
        parts_tr, parts_te = [], []
        label_parts = []
        if hc_n == 0:
            parts_tr.append(X_all_hc_train); parts_te.append(X_all_hc_test)
            label_parts.append(f"HC_raw({X_all_hc_train.shape[1]})")
        else:
            parts_tr.append(hc_pca[hc_n][0]); parts_te.append(hc_pca[hc_n][1])
            label_parts.append(f"HC_pca({hc_n})")
        if emb_n > 0:
            parts_tr.append(pca_results[emb_n][0]); parts_te.append(pca_results[emb_n][1])
            label_parts.append(f"Emb_pca({emb_n})")
        name = " + ".join(label_parts)
        Xtr = np.hstack(parts_tr); Xte = np.hstack(parts_te)
        combos[name] = (Xtr, Xte)
        
print(f"\\nBuilt {len(combos)} feature combinations")
for name, (tr, te) in sorted(combos.items(), key=lambda x: x[1][0].shape[1]):
    print(f"  {name:40s} → {tr.shape[1]:5d} features")
"""

# ═══════════════════════════════════════════════════════════════════════
# CELL 2: Per-PID LOOCV with feature selection + shrinkage
# ═══════════════════════════════════════════════════════════════════════
CELL_2 = """
# ============================================================
#  CELL 2: Per-PID LOOCV Engine + Shrinkage + Feature Selection
# ============================================================

def pid_loocv(X, y, pids, target, top_k=None, verbose=True):
    \"\"\"
    Per-PID Leave-One-Out CV (like v13/v14 that scored 0.008043).
    
    For each PID:
      - Optionally select top_k features by |Pearson r| on training fold
      - Train XGBoost on N-1 shots, predict the held-out shot
    
    Returns: (oof_predictions, smse_score)
    \"\"\"
    unique_pids = sorted(np.unique(pids))
    oof = np.zeros(len(y))
    
    for pid in unique_pids:
        mask = pids == pid
        X_pid = X[mask].copy()
        y_pid = y[mask].copy()
        n_pid = len(y_pid)
        pid_indices = np.where(mask)[0]
        
        # Clean
        med = np.nanmedian(X_pid, axis=0)
        X_pid = np.where(np.isnan(X_pid), med[np.newaxis, :], X_pid)
        X_pid = np.where(np.isinf(X_pid), 0, X_pid)
        X_pid = np.nan_to_num(X_pid, nan=0, posinf=0, neginf=0)
        
        for i in range(n_pid):
            tr_mask = np.ones(n_pid, dtype=bool)
            tr_mask[i] = False
            
            X_tr_fold = X_pid[tr_mask]
            y_tr_fold = y_pid[tr_mask]
            X_va_fold = X_pid[i:i+1]
            
            # Feature selection
            if top_k is not None and top_k < X_pid.shape[1]:
                corrs = []
                for j in range(X_pid.shape[1]):
                    col = X_tr_fold[:, j]
                    if np.std(col) > 1e-10:
                        r = np.corrcoef(col, y_tr_fold)[0, 1]
                        corrs.append((j, abs(r) if not np.isnan(r) else 0))
                    else:
                        corrs.append((j, 0))
                corrs.sort(key=lambda x: -x[1])
                sel = [c[0] for c in corrs[:top_k]]
                X_tr_fold = X_tr_fold[:, sel]
                X_va_fold = X_va_fold[:, sel]
            
            params = XGB_PARAMS.copy()
            params.pop("device", None)  # per-PID is small, CPU is fine
            params["tree_method"] = "hist"
            
            m = xgb.XGBRegressor(**params)
            m.fit(X_tr_fold, y_tr_fold)
            oof[pid_indices[i]] = m.predict(X_va_fold)[0]
    
    smse = compute_smse(y, oof, target)
    if verbose:
        print(f"  {target:12s}: sMSE = {smse:.6f}")
    return oof, smse


def shrinkage_sweep(oof, y, pids, target):
    \"\"\"Find optimal shrinkage alpha toward PID mean (LOO-correct).\"\"\"
    unique_pids = sorted(np.unique(pids))
    base_smse = compute_smse(y, oof, target)
    best_alpha, best_smse = 0, base_smse
    
    for alpha in np.arange(-0.5, 1.01, 0.02):  # negative = anti-shrinkage
        shrunk = oof.copy()
        for pid in unique_pids:
            mask = pids == pid
            indices = np.where(mask)[0]
            for idx in indices:
                # LOO-correct PID mean: exclude held-out sample
                others = y[mask & (np.arange(len(y)) != idx)]
                pid_mean = np.mean(others)
                shrunk[idx] = (1 - alpha) * oof[idx] + alpha * pid_mean
        s = compute_smse(y, shrunk, target)
        if s < best_smse:
            best_smse = s
            best_alpha = alpha
    
    return best_smse, best_alpha


def run_pid_exp(name, X, y_dict, pids, top_k=None):
    \"\"\"Run per-PID LOOCV + shrinkage sweep for all targets.\"\"\"
    print(f"\\n{'='*60}")
    print(f"  {name}  ({X.shape[1]} features, top_k={top_k})")
    print(f"{'='*60}")
    
    raw = {}
    shrunk = {}
    alphas = {}
    oofs = {}
    
    for t in TARGET_COLS:
        oof, smse = pid_loocv(X, y_dict[t], pids, t, top_k=top_k)
        raw[t] = smse
        oofs[t] = oof
        
        s_smse, s_alpha = shrinkage_sweep(oof, y_dict[t], pids, t)
        shrunk[t] = s_smse
        alphas[t] = s_alpha
        print(f"    + shrinkage: {s_smse:.6f} (α={s_alpha:.2f})")
    
    raw_avg = np.mean([raw[t] for t in TARGET_COLS])
    shrunk_avg = np.mean([shrunk[t] for t in TARGET_COLS])
    print(f"  ★ Raw AVG: {raw_avg:.6f}")
    print(f"  ★ Shrunk AVG: {shrunk_avg:.6f}")
    
    return {
        "raw": raw, "shrunk": shrunk, "alphas": alphas,
        "raw_avg": raw_avg, "shrunk_avg": shrunk_avg, "oofs": oofs,
        "X_tr": X, "top_k": top_k
    }

print("Per-PID LOOCV engine ready ✓")
"""

# ═══════════════════════════════════════════════════════════════════════
# CELL 3: Run per-PID experiments on best feature combos
# ═══════════════════════════════════════════════════════════════════════
CELL_3 = """
# ============================================================
#  CELL 3: Per-PID Experiments — Find the Best Combo
# ============================================================
import time

pid_results = {}
t0 = time.time()

# --- Key combos to test (based on ablation: G was best) ---

# 1. HC_raw + Emb PCA(100) — this was G, the winner
pid_results["HC_raw+Emb100"] = run_pid_exp(
    "HC_raw + Emb_PCA(100)", 
    np.hstack([X_all_hc_train, pca_results[100][0]]),
    y_dict, pids_tr, top_k=None
)

# 2. HC_raw + Emb PCA(150) — slightly more embedding info
pid_results["HC_raw+Emb150"] = run_pid_exp(
    "HC_raw + Emb_PCA(150)",
    np.hstack([X_all_hc_train, pca_results[150][0]]),
    y_dict, pids_tr, top_k=None
)

# 3. HC_PCA(200) + Emb PCA(100) — compressed HC
pid_results["HC200+Emb100"] = run_pid_exp(
    "HC_PCA(200) + Emb_PCA(100)",
    np.hstack([hc_pca[200][0], pca_results[100][0]]),
    y_dict, pids_tr, top_k=None
)

# 4. HC_PCA(300) + Emb PCA(100) — less compressed HC
pid_results["HC300+Emb100"] = run_pid_exp(
    "HC_PCA(300) + Emb_PCA(100)",
    np.hstack([hc_pca[300][0], pca_results[100][0]]),
    y_dict, pids_tr, top_k=None
)

# 5. HC_raw + Emb PCA(100) + top-100 feature selection per PID
pid_results["HC_raw+Emb100_top100"] = run_pid_exp(
    "HC_raw + Emb_PCA(100) [top-100 per PID]",
    np.hstack([X_all_hc_train, pca_results[100][0]]),
    y_dict, pids_tr, top_k=100
)

# 6. HC_raw + Emb PCA(100) + top-150 feature selection
pid_results["HC_raw+Emb100_top150"] = run_pid_exp(
    "HC_raw + Emb_PCA(100) [top-150 per PID]",
    np.hstack([X_all_hc_train, pca_results[100][0]]),
    y_dict, pids_tr, top_k=150
)

# 7. HC_raw only (to compare with/without embeddings)
pid_results["HC_raw_only"] = run_pid_exp(
    "HC_raw only (no embeddings)",
    X_all_hc_train,
    y_dict, pids_tr, top_k=None
)

# 8. v6 only (classic, matches v13)
pid_results["v6_only"] = run_pid_exp(
    "v6 only (matches v13 pipeline)",
    X_v6_train,
    y_dict, pids_tr, top_k=None
)

# 9. HC_PCA(200) + Emb PCA(150) — both compressed
pid_results["HC200+Emb150"] = run_pid_exp(
    "HC_PCA(200) + Emb_PCA(150)",
    np.hstack([hc_pca[200][0], pca_results[150][0]]),
    y_dict, pids_tr, top_k=None
)

# 10. Everything raw + top-100
pid_results["everything_top100"] = run_pid_exp(
    "EVERYTHING [top-100 per PID]",
    X_everything_train,
    y_dict, pids_tr, top_k=100
)

elapsed = time.time() - t0
print(f"\\nTotal per-PID experiment time: {elapsed:.0f}s ({elapsed/60:.1f}m)")

# ── Summary Table ──
print(f"\\n{'='*80}")
print(f"  {'Experiment':<40s} {'Raw AVG':>8s} {'Shrunk AVG':>10s} {'Best Per-Target':>15s}")
print(f"{'='*80}")
for name, res in sorted(pid_results.items(), key=lambda x: x[1]["shrunk_avg"]):
    # Per-target best (cherry-pick from shrunk)
    best_pt = np.mean([res["shrunk"][t] for t in TARGET_COLS])
    print(f"  {name:<40s} {res['raw_avg']:8.6f} {res['shrunk_avg']:10.6f} {best_pt:15.6f}")
"""

# ═══════════════════════════════════════════════════════════════════════
# CELL 4: Cherry-pick best per-target + generate submissions
# ═══════════════════════════════════════════════════════════════════════
CELL_4 = """
# ============================================================
#  CELL 4: Cherry-Pick Best Per-Target + Generate Submissions
# ============================================================

# --- Find best config per target ---
best_per_target = {}
for t in TARGET_COLS:
    best_score = 999
    best_name = None
    for name, res in pid_results.items():
        if res["shrunk"][t] < best_score:
            best_score = res["shrunk"][t]
            best_name = name
    best_per_target[t] = (best_name, best_score)
    print(f"  Best for {t:12s}: {best_name} → {best_score:.6f} (α={pid_results[best_name]['alphas'][t]:.2f})")

cherry_avg = np.mean([best_per_target[t][1] for t in TARGET_COLS])
print(f"  ★ Cherry-pick AVG: {cherry_avg:.6f}")

# --- Also find single best overall ---
overall_best_name = min(pid_results, key=lambda x: pid_results[x]["shrunk_avg"])
overall_best = pid_results[overall_best_name]
print(f"  ★ Overall best:    {overall_best_name} → {overall_best['shrunk_avg']:.6f}")


# --- Submission generation ---
def train_predict_pid(X_tr, y, pids_tr, X_te, pids_te, shrinkage_alpha, 
                      top_k=None, seeds=[42, 7, 2025, 123, 999]):
    \"\"\"Train per-PID models and predict test, with multi-seed averaging.\"\"\"
    unique_pids = sorted(np.unique(pids_tr))
    all_preds = []
    
    for seed in seeds:
        preds = np.zeros(len(X_te))
        for pid in unique_pids:
            tr_mask = pids_tr == pid
            te_mask = pids_te == pid
            if te_mask.sum() == 0:
                continue
            
            X_pid_tr = X_tr[tr_mask].copy()
            y_pid_tr = y[tr_mask].copy()
            X_pid_te = X_te[te_mask].copy()
            
            # Clean
            med = np.nanmedian(X_pid_tr, axis=0)
            X_pid_tr = np.where(np.isnan(X_pid_tr), med[np.newaxis, :], X_pid_tr)
            X_pid_tr = np.where(np.isinf(X_pid_tr), 0, X_pid_tr)
            X_pid_te = np.where(np.isnan(X_pid_te), med[np.newaxis, :], X_pid_te)
            X_pid_te = np.where(np.isinf(X_pid_te), 0, X_pid_te)
            X_pid_tr = np.nan_to_num(X_pid_tr, nan=0, posinf=0, neginf=0)
            X_pid_te = np.nan_to_num(X_pid_te, nan=0, posinf=0, neginf=0)
            
            # Feature selection on full PID training data
            sel = None
            if top_k is not None and top_k < X_pid_tr.shape[1]:
                corrs = []
                for j in range(X_pid_tr.shape[1]):
                    col = X_pid_tr[:, j]
                    if np.std(col) > 1e-10:
                        r = np.corrcoef(col, y_pid_tr)[0, 1]
                        corrs.append((j, abs(r) if not np.isnan(r) else 0))
                    else:
                        corrs.append((j, 0))
                corrs.sort(key=lambda x: -x[1])
                sel = [c[0] for c in corrs[:top_k]]
                X_pid_tr = X_pid_tr[:, sel]
                X_pid_te = X_pid_te[:, sel]
            
            params = XGB_PARAMS.copy()
            params.pop("device", None)
            params["tree_method"] = "hist"
            params["random_state"] = seed
            
            m = xgb.XGBRegressor(**params)
            m.fit(X_pid_tr, y_pid_tr)
            raw_preds = m.predict(X_pid_te)
            
            # Apply shrinkage
            pid_mean = np.mean(y_pid_tr)
            preds[te_mask] = (1 - shrinkage_alpha) * raw_preds + shrinkage_alpha * pid_mean
        
        all_preds.append(preds)
    
    return np.mean(all_preds, axis=0)


# --- Test data feature combos (need to build matching test arrays) ---
feature_configs = {
    "HC_raw+Emb100": (
        np.hstack([X_all_hc_train, pca_results[100][0]]),
        np.hstack([X_all_hc_test, pca_results[100][1]]),
        None
    ),
    "HC_raw+Emb150": (
        np.hstack([X_all_hc_train, pca_results[150][0]]),
        np.hstack([X_all_hc_test, pca_results[150][1]]),
        None
    ),
    "HC200+Emb100": (
        np.hstack([hc_pca[200][0], pca_results[100][0]]),
        np.hstack([hc_pca[200][1], pca_results[100][1]]),
        None
    ),
    "HC300+Emb100": (
        np.hstack([hc_pca[300][0], pca_results[100][0]]),
        np.hstack([hc_pca[300][1], pca_results[100][1]]),
        None
    ),
    "HC_raw+Emb100_top100": (
        np.hstack([X_all_hc_train, pca_results[100][0]]),
        np.hstack([X_all_hc_test, pca_results[100][1]]),
        100
    ),
    "HC_raw+Emb100_top150": (
        np.hstack([X_all_hc_train, pca_results[100][0]]),
        np.hstack([X_all_hc_test, pca_results[100][1]]),
        150
    ),
    "HC_raw_only": (X_all_hc_train, X_all_hc_test, None),
    "v6_only": (X_v6_train, X_v6_test, None),
    "HC200+Emb150": (
        np.hstack([hc_pca[200][0], pca_results[150][0]]),
        np.hstack([hc_pca[200][1], pca_results[150][1]]),
        None
    ),
    "everything_top100": (X_everything_train, X_everything_test, 100),
}


# ── A) Overall best submission ──
ob = pid_results[overall_best_name]
ob_tr, ob_te, ob_topk = feature_configs[overall_best_name]

sub_overall = pd.DataFrame({"id": test_ids})
for t in TARGET_COLS:
    lo, hi = SCALER_INFO[t]
    preds = train_predict_pid(ob_tr, y_dict[t], pids_tr, ob_te, pids_te,
                               shrinkage_alpha=ob["alphas"][t], top_k=ob_topk)
    sub_overall[f"scaled_{t}"] = np.clip((preds - lo) / (hi - lo), 0, 1)
sub_overall.to_csv("v24b_pid_best.csv", index=False)
print(f"\\n✓ v24b_pid_best.csv (config={overall_best_name}, LOOCV={overall_best['shrunk_avg']:.6f})")


# ── B) Cherry-pick submission (best config per target) ──
sub_cherry = pd.DataFrame({"id": test_ids})
for t in TARGET_COLS:
    lo, hi = SCALER_INFO[t]
    best_name = best_per_target[t][0]
    best_res = pid_results[best_name]
    c_tr, c_te, c_topk = feature_configs[best_name]
    
    preds = train_predict_pid(c_tr, y_dict[t], pids_tr, c_te, pids_te,
                               shrinkage_alpha=best_res["alphas"][t], top_k=c_topk)
    sub_cherry[f"scaled_{t}"] = np.clip((preds - lo) / (hi - lo), 0, 1)
    print(f"  {t}: using {best_name} (α={best_res['alphas'][t]:.2f})")

sub_cherry.to_csv("v24b_pid_cherry.csv", index=False)
print(f"✓ v24b_pid_cherry.csv (cherry-pick LOOCV={cherry_avg:.6f})")


# ── C) Also re-do the old ablation winner with correct column names ──
# G was the ablation winner (HC + PCA100), make a proper submission
X_g_tr = np.hstack([X_all_hc_train, pca_results[100][0]])
X_g_te = np.hstack([X_all_hc_test, pca_results[100][1]])
sub_g = pd.DataFrame({"id": test_ids})
for t in TARGET_COLS:
    lo, hi = SCALER_INFO[t]
    y = y_dict[t]
    all_p = []
    for seed in [42, 7, 2025, 123, 999, 314, 2718, 1618, 8675, 309]:
        sc = StandardScaler()
        Xtr = np.nan_to_num(sc.fit_transform(X_g_tr), nan=0, posinf=0, neginf=0)
        Xte = np.nan_to_num(sc.transform(X_g_te), nan=0, posinf=0, neginf=0)
        p = XGB_PARAMS.copy(); p["random_state"] = seed
        pm = {pid: np.mean(y[pids_tr==pid]) for pid in np.unique(pids_tr)}
        gm = np.mean(y)
        m = xgb.XGBRegressor(**p)
        m.fit(Xtr, y, base_margin=np.array([pm[pid] for pid in pids_tr]))
        all_p.append(m.predict(Xte, base_margin=np.array([pm.get(pid,gm) for pid in pids_te])))
    pred = np.mean(all_p, axis=0)
    sub_g[f"scaled_{t}"] = np.clip((pred - lo) / (hi - lo), 0, 1)
sub_g.to_csv("v24b_g_fixed.csv", index=False)
print(f"✓ v24b_g_fixed.csv (G: global model, fixed column names)")

print(f"\\n{'='*60}")
print(f"  DONE — 3 submissions generated")
print(f"{'='*60}")
"""

# ═══════════════════════════════════════════════════════════════════════
# CELL 5: Download
# ═══════════════════════════════════════════════════════════════════════
CELL_5 = """
# ============================================================
#  CELL 5: Download Submissions
# ============================================================
from google.colab import files
for f in ["v24b_pid_best.csv", "v24b_pid_cherry.csv", "v24b_g_fixed.csv"]:
    if os.path.exists(f): files.download(f)
"""

# ═══════════════════════════════════════════════════════════════════════
# Print all cells for easy copy-paste
# ═══════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 70)
    print("  v24b ADD-ON CELLS — Copy each block into a new Colab cell")
    print("=" * 70)
    
    for i, (name, cell) in enumerate([
        ("PCA Compression", CELL_1),
        ("Per-PID LOOCV Engine", CELL_2),
        ("Run Per-PID Experiments", CELL_3),
        ("Cherry-Pick + Submissions", CELL_4),
        ("Download", CELL_5),
    ], 1):
        print(f"\n{'─' * 70}")
        print(f"  CELL {i}: {name}")
        print(f"{'─' * 70}")
        print(cell)
