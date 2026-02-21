"""Part 6: Per-PID × Per-Target block selection — 15 independent models"""

def get_part6_cells(md, code):
    cells = []

    cells.append(md("## 🎯 Per-PID × Per-Target Feature Block Selection\n\n"
        "**15 independent models** (5 PIDs × 3 targets), each selects its own best feature blocks.\n"
        "For each PID+target combo, we test every block individually via LOOCV, keep blocks that beat baseline."))

    cells.append(code("""# ═══════════════════════════════════════════════════════════════════
#  PER-PID × PER-TARGET BLOCK SELECTION
# ═══════════════════════════════════════════════════════════════════

# All feature blocks (already computed above)
block_registry = OrderedDict({
    "stats":       (stat_tr, stat_te),
    "angles":      (angle_tr, angle_te),
    "kinematics":  (kin_tr, kin_te),
    "spatial_rim": (spatial_tr, spatial_te),
    "chain_phase": (chain_tr, chain_te),
    "stability":   (stab_tr, stab_te),
    "guide_trunk": (guide_tr, guide_te),
    "snap_ft_com": (snap_tr, snap_te),
    "alignment":   (align_tr, align_te),
    "physics":     (phys_tr, phys_te),
    "head_gaze":   (head_tr, head_te),
    "fingers":     (finger_tr, finger_te),
    "feet":        (foot_tr, foot_te),
    "fda":         (fda_tr, fda_te),
    "dtw":         (dtw_tr, dtw_te),
    "temporal":    (temp_tr, temp_te),
    "research":    (research_tr, research_te),
})

# Add MotionBERT PCA(100) as a block
emb100_tr_df = pd.DataFrame(pca_variants[100]["tr"], columns=[f"emb_pca_{i}" for i in range(100)])
emb100_te_df = pd.DataFrame(pca_variants[100]["te"], columns=[f"emb_pca_{i}" for i in range(100)])
block_registry["motionbert"] = (emb100_tr_df, emb100_te_df)

block_names = list(block_registry.keys())
print(f"Block registry: {len(block_names)} blocks")
for name, (tr, _) in block_registry.items():
    print(f"  {name:20s}: {tr.shape[1]:4d} features")
print()

def loocv_single_pid(X_pid, y_pid, params=None):
    \"\"\"LOOCV within a single PID's data. Returns OOF predictions.\"\"\"
    if params is None: params = XGB_PARAMS.copy()
    n = len(X_pid)
    if n < 3: return np.full(n, np.mean(y_pid)), np.inf
    oof = np.zeros(n)
    X_clean = np.nan_to_num(X_pid, nan=0.0, posinf=0.0, neginf=0.0)
    for tr_idx, val_idx in LeaveOneOut().split(X_clean):
        m = xgb.XGBRegressor(**params)
        m.fit(X_clean[tr_idx], y_pid[tr_idx])
        oof[val_idx] = m.predict(X_clean[val_idx])
    return oof

unique_pids = sorted(np.unique(pids_tr))
print(f"PIDs: {unique_pids}")
print(f"Targets: {TARGET_COLS}")
print(f"Total models to evaluate: {len(unique_pids)} × {len(TARGET_COLS)} × {len(block_names)} = {len(unique_pids)*len(TARGET_COLS)*len(block_names)}")
print()

# ── Phase 1: Score each block individually per PID × target ──
print("=" * 70)
print("  PHASE 1: Individual block scoring per PID × target")
print("=" * 70)

block_scores = {}  # {(pid, target): {block_name: smse}}
t0_total = time.time()

for pid in unique_pids:
    pid_mask_tr = pids_tr == pid
    n_pid = pid_mask_tr.sum()
    print(f"\\nPID {pid} ({n_pid} samples):")

    for target in TARGET_COLS:
        y_pid = y_dict[target][pid_mask_tr]
        key = (pid, target)
        block_scores[key] = {}

        # Baseline: PID mean (predict mean for everyone)
        baseline_smse = compute_smse(y_pid, np.full(n_pid, np.mean(y_pid)), target)
        block_scores[key]["_baseline_mean"] = baseline_smse

        for bname, (btr, _) in block_registry.items():
            X_block = btr.iloc[pid_mask_tr].values if hasattr(btr, 'iloc') else btr[pid_mask_tr]
            # Skip if all NaN
            if np.all(np.isnan(X_block)): 
                block_scores[key][bname] = np.inf
                continue
            oof = loocv_single_pid(X_block, y_pid)
            smse = compute_smse(y_pid, oof, target)
            block_scores[key][bname] = smse

        # Sort and print best blocks for this PID×target
        sorted_blocks = sorted([(k,v) for k,v in block_scores[key].items() if k != "_baseline_mean"],
                               key=lambda x: x[1])
        best3 = sorted_blocks[:3]
        print(f"  {target:10s}: baseline={baseline_smse:.6f}  best={best3[0][0]}({best3[0][1]:.6f})  "
              f"2nd={best3[1][0]}({best3[1][1]:.6f})  3rd={best3[2][0]}({best3[2][1]:.6f})")

print(f"\\nPhase 1 complete ({time.time()-t0_total:.0f}s)")"""))

    cells.append(code("""# ── Phase 2: Greedy forward selection per PID × target ──
print("\\n" + "=" * 70)
print("  PHASE 2: Greedy forward block selection per PID × target")
print("=" * 70)

best_configs = {}  # {(pid, target): [list of selected block names]}

for pid in unique_pids:
    pid_mask_tr = pids_tr == pid
    n_pid = pid_mask_tr.sum()
    print(f"\\nPID {pid} ({n_pid} samples):")

    for target in TARGET_COLS:
        y_pid = y_dict[target][pid_mask_tr]
        key = (pid, target)

        # Sort blocks by individual score
        individual = [(k,v) for k,v in block_scores[key].items() if k != "_baseline_mean" and v < np.inf]
        individual.sort(key=lambda x: x[1])

        # Start with best single block
        selected = [individual[0][0]]
        remaining = [b[0] for b in individual[1:]]

        # Build combined feature matrix for selected blocks
        def build_X(blocks, mask):
            parts = []
            for bname in blocks:
                btr = block_registry[bname][0]
                X_b = btr.iloc[mask].values if hasattr(btr, 'iloc') else btr[mask]
                parts.append(X_b)
            return np.hstack(parts)

        current_X = build_X(selected, pid_mask_tr)
        current_oof = loocv_single_pid(current_X, y_pid)
        current_smse = compute_smse(y_pid, current_oof, target)

        # Greedy: try adding each remaining block, keep if it improves
        improved = True
        while improved and remaining:
            improved = False
            best_gain = 0
            best_block = None

            for candidate in remaining:
                trial_blocks = selected + [candidate]
                trial_X = build_X(trial_blocks, pid_mask_tr)
                trial_oof = loocv_single_pid(trial_X, y_pid)
                trial_smse = compute_smse(y_pid, trial_oof, target)
                gain = current_smse - trial_smse
                if gain > best_gain:
                    best_gain = gain
                    best_block = candidate
                    best_smse = trial_smse

            if best_block is not None and best_gain > 0:
                selected.append(best_block)
                remaining.remove(best_block)
                current_smse = best_smse
                current_X = build_X(selected, pid_mask_tr)
                improved = True

        best_configs[key] = selected
        n_feats = build_X(selected, pid_mask_tr).shape[1]
        print(f"  {target:10s}: {len(selected):2d} blocks, {n_feats:4d} feats, sMSE={current_smse:.6f}  "
              f"blocks={selected}")

# Summary
print("\\n" + "=" * 70)
print("  SUMMARY: Best feature blocks per PID × target")
print("=" * 70)
for pid in unique_pids:
    for target in TARGET_COLS:
        key = (pid, target)
        blocks = best_configs[key]
        print(f"  PID {pid} / {target:10s}: {blocks}")"""))

    cells.append(code("""# ── Phase 3: Full LOOCV with optimized per-PID×target configs ──
print("\\n" + "=" * 70)
print("  PHASE 3: Full LOOCV with per-PID×target optimized blocks")
print("=" * 70)

oof_all = {t: np.zeros(n_train) for t in TARGET_COLS}

for target in TARGET_COLS:
    for pid in unique_pids:
        pid_mask = pids_tr == pid
        key = (pid, target)
        selected_blocks = best_configs[key]
        y_pid = y_dict[target][pid_mask]

        # Build X from selected blocks
        parts = []
        for bname in selected_blocks:
            btr = block_registry[bname][0]
            X_b = btr.iloc[pid_mask].values if hasattr(btr, 'iloc') else btr[pid_mask]
            parts.append(X_b)
        X_pid = np.hstack(parts)

        oof = loocv_single_pid(X_pid, y_pid)
        oof_all[target][pid_mask] = oof

# Compute overall scores
print("\\n  Per-target results (optimized per-PID blocks):")
total = 0
for target in TARGET_COLS:
    smse = compute_smse(y_dict[target], oof_all[target], target)
    total += smse
    print(f"  {target:10s}: sMSE = {smse:.6f}")
avg_optimized = total / 3
print(f"  ★ AVERAGE:   {avg_optimized:.6f}")
print(f"\\n  vs uniform best (HC+Emb100): {list(all_results.values())[0]['avg']:.6f}")
print(f"  Improvement: {((list(all_results.values())[0]['avg'] / avg_optimized) - 1) * 100:.2f}%")"""))

    cells.append(code("""# ── Phase 4: Generate submission with per-PID×target configs ──
print("\\n" + "=" * 70)
print("  PHASE 4: Generating submission with 15 specialized models")
print("=" * 70)

seeds = [42, 7, 2025, 123, 999, 314, 2718, 1618, 8675, 309]
preds = {}

for target in TARGET_COLS:
    target_preds = np.zeros(n_test)
    for pid in unique_pids:
        tr_mask = pids_tr == pid
        te_mask = pids_te == pid
        if te_mask.sum() == 0: continue

        key = (pid, target)
        selected_blocks = best_configs[key]
        y_pid = y_dict[target][tr_mask]

        # Build X from selected blocks
        parts_tr, parts_te = [], []
        for bname in selected_blocks:
            btr, bte = block_registry[bname]
            parts_tr.append(btr.iloc[tr_mask].values if hasattr(btr, 'iloc') else btr[tr_mask])
            parts_te.append(bte.iloc[te_mask].values if hasattr(bte, 'iloc') else bte[te_mask])
        X_tr = np.hstack(parts_tr)
        X_te = np.hstack(parts_te)

        # Clean
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
        X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)

        # PID base margin
        pid_mean = np.mean(y_pid)

        # 10-seed ensemble
        all_preds = []
        for seed in seeds:
            params = XGB_PARAMS.copy(); params['random_state'] = seed
            m = xgb.XGBRegressor(**params)
            bm_tr = np.full(len(X_tr), pid_mean)
            bm_te = np.full(len(X_te), pid_mean)
            m.fit(X_tr, y_pid, base_margin=bm_tr)
            all_preds.append(m.predict(X_te, base_margin=bm_te))
        target_preds[te_mask] = np.mean(all_preds, axis=0)
        print(f"  PID {pid} / {target:10s}: {len(selected_blocks)} blocks, "
              f"{X_tr.shape[1]} feats, {te_mask.sum()} test samples")
    preds[target] = target_preds

sub = pd.DataFrame({"id": test_ids})
for t in TARGET_COLS:
    lo, hi = SCALER_INFO[t]
    sub[t] = np.clip((preds[t] - lo) / (hi - lo), 0, 1)
sub.to_csv("submission_v25_15models.csv", index=False)
print(f"\\n  ✅ Saved: submission_v25_15models.csv")
print(sub.describe())"""))

    return cells
