#!/usr/bin/env python3
"""
21_v19_manifold_features.py — SPL × UTSPAN 2026 Data Challenge
================================================================
v19: UMAP Manifold Features + CNN Autoencoder Embeddings → XGBoost

Strategy:
  1. UMAP: Project flattened trajectories onto nonlinear manifold (10-20 dims)
  2. CNN Autoencoder: Train unsupervised on ALL data (train+test) to learn
     latent representations, extract bottleneck features (32 dims)
  3. Combine new features with existing v13 tabular features → XGBoost LOO-CV

Key insight: aggregate features (mean, std) lose temporal dynamics.
UMAP and autoencoders capture the "shape" of the trajectory in a way that
statistical summaries cannot.
"""

import sys, os, time, json
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

import umap
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
import importlib.util

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Import v6 for base features
spec = importlib.util.spec_from_file_location("v6", "07_v6_stacking_pipeline.py")
v6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v6)

TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# 21 essential body parts
ESSENTIAL_PARTS = [
    "nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index", "left_pinky", "right_pinky",
    "left_index", "right_index",
]


def compute_lb_metric(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


# ════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ════════════════════════════════════════════════════════════════════════════

def load_sequences(csv_path, max_frames=240):
    """Load raw trajectory sequences: (N, max_frames, n_channels)."""
    df = pd.read_csv(csv_path)
    n_channels = len(ESSENTIAL_PARTS) * 3
    sequences = []

    for _, row in df.iterrows():
        seq = np.zeros((max_frames, n_channels), dtype=np.float32)
        ch = 0
        for part in ESSENTIAL_PARTS:
            for axis in ["x", "y", "z"]:
                col = f"{part}_{axis}"
                if col in df.columns:
                    raw = row[col]
                    vals = []
                    if isinstance(raw, str):
                        try:
                            # Handle NaN in JSON strings
                            cleaned = raw.replace("NaN", "null").replace("nan", "null")
                            vals = json.loads(cleaned)
                        except (json.JSONDecodeError, ValueError):
                            vals = []
                    n = min(len(vals), max_frames)
                    for i in range(n):
                        v = vals[i]
                        try:
                            fv = float(v) if v is not None else 0.0
                            seq[i, ch] = fv if not np.isnan(fv) else 0.0
                        except (TypeError, ValueError):
                            seq[i, ch] = 0.0
                ch += 1
        sequences.append(seq)
    
    return df, np.array(sequences)


# ════════════════════════════════════════════════════════════════════════════
#  STRATEGY 1: UMAP MANIFOLD FEATURES
# ════════════════════════════════════════════════════════════════════════════

def build_umap_features(train_seqs, test_seqs, train_pids, test_pids, 
                        n_components_list=[5, 10, 15]):
    """
    Build UMAP features from flattened trajectory data.
    
    Approach: 
    - Subsample frames (every 4th frame → 60 frames) to reduce dimensionality
    - Normalize per-PID before projection
    - Fit UMAP on train only, transform both train and test
    - Also try PCA for baseline comparison
    """
    print("\n  ── Building UMAP manifold features ──")
    
    # Subsample to reduce dimensionality: 240 frames → 60 (every 4th)
    train_sub = train_seqs[:, ::4, :]  # (N, 60, 63)
    test_sub = test_seqs[:, ::4, :]
    
    # Flatten: (N, 60*63) = (N, 3780)
    n_train = len(train_sub)
    n_test = len(test_sub)
    train_flat = train_sub.reshape(n_train, -1)
    test_flat = test_sub.reshape(n_test, -1)
    
    # Replace NaN/inf
    train_flat = np.nan_to_num(train_flat, nan=0.0, posinf=0.0, neginf=0.0)
    test_flat = np.nan_to_num(test_flat, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Standardize
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_flat)
    test_scaled = scaler.transform(test_flat)
    
    all_features_train = {}
    all_features_test = {}
    
    # PCA baseline
    for n_comp in [10, 20]:
        print(f"    PCA (n={n_comp})...", end=" ", flush=True)
        t0 = time.time()
        pca = PCA(n_components=n_comp, random_state=42)
        train_pca = pca.fit_transform(train_scaled)
        test_pca = pca.transform(test_scaled)
        var_explained = pca.explained_variance_ratio_.sum()
        print(f"{time.time()-t0:.1f}s (variance: {var_explained:.1%})")
        
        for i in range(n_comp):
            all_features_train[f"pca_{n_comp}_{i}"] = train_pca[:, i]
            all_features_test[f"pca_{n_comp}_{i}"] = test_pca[:, i]
    
    # UMAP with different n_components
    for n_comp in n_components_list:
        print(f"    UMAP (n={n_comp})...", end=" ", flush=True)
        t0 = time.time()
        reducer = umap.UMAP(
            n_components=n_comp,
            n_neighbors=15,
            min_dist=0.1,
            metric='euclidean',
            random_state=42,
        )
        train_umap = reducer.fit_transform(train_scaled)
        test_umap = reducer.transform(test_scaled)
        print(f"{time.time()-t0:.1f}s")
        
        for i in range(n_comp):
            all_features_train[f"umap_{n_comp}_{i}"] = train_umap[:, i]
            all_features_test[f"umap_{n_comp}_{i}"] = test_umap[:, i]
    
    # Isomap alternative
    for n_comp in [10]:
        print(f"    Isomap (n={n_comp})...", end=" ", flush=True)
        t0 = time.time()
        iso = Isomap(n_components=n_comp, n_neighbors=10)
        train_iso = iso.fit_transform(train_scaled)
        test_iso = iso.transform(test_scaled)
        print(f"{time.time()-t0:.1f}s")
        
        for i in range(n_comp):
            all_features_train[f"isomap_{n_comp}_{i}"] = train_iso[:, i]
            all_features_test[f"isomap_{n_comp}_{i}"] = test_iso[:, i]
    
    train_df = pd.DataFrame(all_features_train)
    test_df = pd.DataFrame(all_features_test)
    
    print(f"    Total manifold features: {train_df.shape[1]}")
    return train_df, test_df


# ════════════════════════════════════════════════════════════════════════════
#  STRATEGY 2: CNN AUTOENCODER EMBEDDINGS
# ════════════════════════════════════════════════════════════════════════════

class TrajectoryAutoencoder(nn.Module):
    """
    1D-CNN Autoencoder for trajectory sequences.
    Trained unsupervised (reconstruct input).
    Bottleneck = learned embedding of each shot's motion.
    """
    def __init__(self, n_channels=63, bottleneck_dim=32):
        super().__init__()
        
        # Encoder: (batch, channels, time) → (batch, bottleneck_dim)
        self.enc_conv1 = nn.Conv1d(n_channels, 64, kernel_size=7, padding=3)
        self.enc_bn1 = nn.BatchNorm1d(64)
        self.enc_conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.enc_bn2 = nn.BatchNorm1d(128)
        self.enc_conv3 = nn.Conv1d(128, 64, kernel_size=3, padding=1)
        self.enc_bn3 = nn.BatchNorm1d(64)
        
        self.enc_pool = nn.AdaptiveAvgPool1d(1)  # → (batch, 64, 1)
        self.enc_fc = nn.Linear(64, bottleneck_dim)
        
        # Decoder: (batch, bottleneck_dim) → (batch, channels, time)
        self.dec_fc = nn.Linear(bottleneck_dim, 64)
        self.dec_conv1 = nn.ConvTranspose1d(64, 128, kernel_size=3, padding=1)
        self.dec_bn1 = nn.BatchNorm1d(128)
        self.dec_conv2 = nn.ConvTranspose1d(128, 64, kernel_size=5, padding=2)
        self.dec_bn2 = nn.BatchNorm1d(64)
        self.dec_conv3 = nn.ConvTranspose1d(64, n_channels, kernel_size=7, padding=3)
        
        self.bottleneck_dim = bottleneck_dim
    
    def encode(self, x):
        """x: (batch, time, channels) → embedding: (batch, bottleneck_dim)"""
        x = x.permute(0, 2, 1)  # → (batch, channels, time)
        
        x = F.gelu(self.enc_bn1(self.enc_conv1(x)))
        x = F.max_pool1d(x, 2)  # T/2
        x = F.gelu(self.enc_bn2(self.enc_conv2(x)))
        x = F.max_pool1d(x, 2)  # T/4
        x = F.gelu(self.enc_bn3(self.enc_conv3(x)))
        
        x = self.enc_pool(x).squeeze(-1)  # → (batch, 64)
        z = self.enc_fc(x)  # → (batch, bottleneck_dim)
        return z
    
    def decode(self, z, target_len=240):
        """z: (batch, bottleneck_dim) → reconstruction: (batch, time, channels)"""
        x = F.gelu(self.dec_fc(z))  # → (batch, 64)
        x = x.unsqueeze(-1).expand(-1, -1, target_len // 4)  # → (batch, 64, T/4)
        
        x = F.interpolate(x, scale_factor=2, mode='linear', align_corners=False)  # T/2
        x = F.gelu(self.dec_bn1(self.dec_conv1(x)))
        x = F.interpolate(x, scale_factor=2, mode='linear', align_corners=False)  # T
        x = F.gelu(self.dec_bn2(self.dec_conv2(x)))
        x = self.dec_conv3(x)  # → (batch, channels, T)
        
        x = x.permute(0, 2, 1)  # → (batch, T, channels)
        return x
    
    def forward(self, x):
        z = self.encode(x)
        recon = self.decode(z, target_len=x.shape[1])
        return recon, z


def train_autoencoder(sequences, n_epochs=100, bottleneck_dim=32, lr=1e-3,
                      batch_size=32, verbose=True):
    """
    Train autoencoder on ALL sequences (unsupervised — no label leakage).
    Returns trained model.
    """
    if verbose:
        print(f"\n  ── Training CNN Autoencoder ──")
        print(f"    Sequences: {sequences.shape}")
        print(f"    Bottleneck: {bottleneck_dim} dims")
        print(f"    Device: {DEVICE}")
    
    # Normalize per-channel
    flat = sequences.reshape(-1, sequences.shape[-1])
    means = flat.mean(axis=0)
    stds = flat.std(axis=0)
    stds[stds < 1e-8] = 1.0
    normed = (sequences - means) / stds
    
    # Create dataset
    tensor_data = torch.FloatTensor(normed)
    dataset = torch.utils.data.TensorDataset(tensor_data)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    
    model = TrajectoryAutoencoder(
        n_channels=sequences.shape[2],
        bottleneck_dim=bottleneck_dim
    ).to(DEVICE)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    
    t0 = time.time()
    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0
        n_batches = 0
        
        for (batch_x,) in loader:
            batch_x = batch_x.to(DEVICE)
            recon, z = model(batch_x)
            
            # Reconstruction loss
            loss = F.mse_loss(recon, batch_x)
            
            # Optional: L2 regularization on bottleneck
            loss += 1e-4 * z.pow(2).mean()
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        scheduler.step()
        
        if verbose and (epoch + 1) % 20 == 0:
            avg_loss = epoch_loss / n_batches
            print(f"    Epoch {epoch+1:3d}/{n_epochs}: loss = {avg_loss:.6f}")
    
    elapsed = time.time() - t0
    if verbose:
        print(f"    Training complete ({elapsed:.1f}s)")
    
    return model, means, stds


def extract_autoencoder_features(model, sequences, means, stds, 
                                  prefix="ae", bottleneck_dim=32):
    """Extract bottleneck embeddings from trained autoencoder."""
    normed = (sequences - means) / stds
    tensor_data = torch.FloatTensor(normed)
    
    model.eval()
    all_embeddings = []
    
    with torch.no_grad():
        # Process in batches
        bs = 64
        for i in range(0, len(tensor_data), bs):
            batch = tensor_data[i:i+bs].to(DEVICE)
            z = model.encode(batch)
            all_embeddings.append(z.cpu().numpy())
    
    embeddings = np.concatenate(all_embeddings, axis=0)
    
    feature_dict = {}
    for j in range(embeddings.shape[1]):
        feature_dict[f"{prefix}_{j}"] = embeddings[:, j]
    
    return pd.DataFrame(feature_dict)


# ════════════════════════════════════════════════════════════════════════════
#  LOO-CV ENGINE (reused from v17)
# ════════════════════════════════════════════════════════════════════════════

XGB_BASE = {
    "n_estimators": 300, "max_depth": 3, "learning_rate": 0.05,
    "subsample": 0.8, "colsample_bytree": 0.5, "reg_alpha": 1.0,
    "reg_lambda": 5.0, "min_child_weight": 5, "random_state": 42,
}


def loocv_xgb(X, y_all, pids, label="Experiment", params=None):
    """LOO-CV with shrinkage, exactly like v13/v17."""
    if params is None:
        params = XGB_BASE
    
    oof_preds = {t: np.full(len(X), np.nan) for t in TARGET_COLS}
    pid_means = {t: {} for t in TARGET_COLS}
    
    for pid in sorted(pids.unique()):
        mask = pids == pid
        for t in TARGET_COLS:
            pid_means[t][pid] = y_all[t][mask].mean()
    
    for pid in sorted(pids.unique()):
        pid_mask = pids == pid
        X_pid = X[pid_mask].copy()
        n_pid = len(X_pid)
        
        # Fill NaN
        for col in X_pid.columns:
            med = X_pid[col].median()
            X_pid[col] = X_pid[col].fillna(med)
        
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
    
    # Compute metrics + find optimal shrinkage
    results = {}
    best_alphas = {}
    for t in TARGET_COLS:
        valid = ~np.isnan(oof_preds[t])
        y_true = y_all[t].values[valid]
        y_pred = oof_preds[t][valid]
        
        base_smse = compute_lb_metric(y_true, y_pred, t)
        
        pid_mean_arr = np.array([
            pid_means[t][pids.iloc[idx]] for idx in range(len(pids)) if valid[idx]
        ])
        
        best_smse = base_smse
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
    return results, best_alphas, oof_preds


def multi_seed_loocv(X, y_all, pids, seeds=[42, 123, 456, 789, 2026]):
    """5-seed averaged LOO-CV."""
    all_oof = {t: [] for t in TARGET_COLS}
    
    for seed in seeds:
        params = {**XGB_BASE, "random_state": seed}
        oof = {t: np.full(len(X), np.nan) for t in TARGET_COLS}
        
        for pid in sorted(pids.unique()):
            pid_mask = pids == pid
            X_pid = X[pid_mask].copy()
            n_pid = len(X_pid)
            
            for col in X_pid.columns:
                X_pid[col] = X_pid[col].fillna(X_pid[col].median())
            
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
    
    avg_oof = {t: np.mean(all_oof[t], axis=0) for t in TARGET_COLS}
    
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


# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  v19: UMAP MANIFOLD + CNN AUTOENCODER → XGBoost")
    print("=" * 70)
    
    # ── Load data ──
    print("\n[1/5] Loading data...")
    print("  Loading tabular features (v6)...")
    train_df, train_ts = v6.load_and_parse("train.csv")
    test_df, test_ts = v6.load_and_parse("test.csv")
    
    pids = train_df["participant_id"]
    test_pids = test_df["participant_id"]
    y_all = train_df[TARGET_COLS]
    
    print("  Loading raw sequences...")
    _, train_seqs = load_sequences("train.csv")
    _, test_seqs = load_sequences("test.csv")
    print(f"  Train sequences: {train_seqs.shape}")
    print(f"  Test sequences:  {test_seqs.shape}")
    
    # ── Build base features (v6/v13) ──
    print("\n[2/5] Building base features...")
    X_base_train = v6.build_features(train_df, train_ts, participant_ids=pids, label="train")
    X_base_test = v6.build_features(test_df, test_ts, participant_ids=test_pids, label="test")
    X_base_train.replace([np.inf, -np.inf], np.nan, inplace=True)
    X_base_test.replace([np.inf, -np.inf], np.nan, inplace=True)
    print(f"  Base features: {X_base_train.shape[1]}")
    
    # ── Build UMAP/manifold features ──
    print("\n[3/5] Building manifold features...")
    t0 = time.time()
    X_umap_train, X_umap_test = build_umap_features(
        train_seqs, test_seqs, pids.values, test_pids.values,
        n_components_list=[5, 10, 15]
    )
    # Reset index to match
    X_umap_train.index = X_base_train.index
    X_umap_test.index = X_base_test.index
    print(f"  Manifold features: {X_umap_train.shape[1]} ({time.time()-t0:.1f}s)")
    
    # ── Build autoencoder features ──
    print("\n[4/5] Training CNN autoencoder & extracting features...")
    
    # Train on ALL data (unsupervised — no leakage!)
    all_seqs = np.concatenate([train_seqs, test_seqs], axis=0)
    
    all_ae_train = {}
    all_ae_test = {}
    
    for bdim in [16, 32]:
        print(f"\n  == Bottleneck dim = {bdim} ==")
        ae_model, ae_means, ae_stds = train_autoencoder(
            all_seqs, n_epochs=100, bottleneck_dim=bdim, lr=1e-3, batch_size=32
        )
        
        # Extract features
        ae_train = extract_autoencoder_features(
            ae_model, train_seqs, ae_means, ae_stds, 
            prefix=f"ae{bdim}", bottleneck_dim=bdim
        )
        ae_test = extract_autoencoder_features(
            ae_model, test_seqs, ae_means, ae_stds,
            prefix=f"ae{bdim}", bottleneck_dim=bdim
        )
        
        ae_train.index = X_base_train.index
        ae_test.index = X_base_test.index
        
        for col in ae_train.columns:
            all_ae_train[col] = ae_train[col]
            all_ae_test[col] = ae_test[col]
    
    X_ae_train = pd.DataFrame(all_ae_train)
    X_ae_test = pd.DataFrame(all_ae_test)
    print(f"\n  Autoencoder features: {X_ae_train.shape[1]}")
    
    # ── Run experiments ──
    print("\n" + "=" * 70)
    print("  [5/5] RUNNING EXPERIMENTS")
    print("=" * 70)
    
    results_table = []
    all_alphas = {}
    all_oof = {}
    
    # A: v13 baseline (tabular only)
    print("\n  ── A: v13 Baseline (tabular only) ──")
    t0 = time.time()
    res_a, alphas_a, oof_a = loocv_xgb(X_base_train, y_all, pids, "v13 baseline")
    print(f"    Time: {time.time()-t0:.0f}s")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_a[t]:.6f} (α={alphas_a[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_a['AVERAGE']:.6f}")
    results_table.append(("A: v13 baseline", res_a["AVERAGE"]))
    all_alphas["A"] = alphas_a
    
    # B: UMAP features only
    print("\n  ── B: UMAP/Manifold features only ──")
    t0 = time.time()
    res_b, alphas_b, oof_b = loocv_xgb(X_umap_train, y_all, pids, "UMAP only")
    print(f"    Time: {time.time()-t0:.0f}s")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_b[t]:.6f} (α={alphas_b[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_b['AVERAGE']:.6f}")
    results_table.append(("B: UMAP only", res_b["AVERAGE"]))
    all_alphas["B"] = alphas_b
    
    # C: Autoencoder features only
    print("\n  ── C: Autoencoder features only ──")
    t0 = time.time()
    res_c, alphas_c, oof_c = loocv_xgb(X_ae_train, y_all, pids, "AE only")
    print(f"    Time: {time.time()-t0:.0f}s")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_c[t]:.6f} (α={alphas_c[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_c['AVERAGE']:.6f}")
    results_table.append(("C: AE only", res_c["AVERAGE"]))
    all_alphas["C"] = alphas_c
    
    # D: Tabular + UMAP
    print("\n  ── D: Tabular + UMAP ──")
    X_d_train = pd.concat([X_base_train, X_umap_train], axis=1)
    X_d_test = pd.concat([X_base_test, X_umap_test], axis=1)
    t0 = time.time()
    res_d, alphas_d, oof_d = loocv_xgb(X_d_train, y_all, pids, "tabular+UMAP")
    print(f"    Time: {time.time()-t0:.0f}s")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_d[t]:.6f} (α={alphas_d[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_d['AVERAGE']:.6f}")
    results_table.append(("D: tabular+UMAP", res_d["AVERAGE"]))
    all_alphas["D"] = alphas_d
    
    # E: Tabular + AE
    print("\n  ── E: Tabular + AE ──")
    X_e_train = pd.concat([X_base_train, X_ae_train], axis=1)
    X_e_test = pd.concat([X_base_test, X_ae_test], axis=1)
    t0 = time.time()
    res_e, alphas_e, oof_e = loocv_xgb(X_e_train, y_all, pids, "tabular+AE")
    print(f"    Time: {time.time()-t0:.0f}s")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_e[t]:.6f} (α={alphas_e[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_e['AVERAGE']:.6f}")
    results_table.append(("E: tabular+AE", res_e["AVERAGE"]))
    all_alphas["E"] = alphas_e
    
    # F: Tabular + UMAP + AE (full combo)
    print("\n  ── F: Tabular + UMAP + AE (full combo) ──")
    X_f_train = pd.concat([X_base_train, X_umap_train, X_ae_train], axis=1)
    X_f_test = pd.concat([X_base_test, X_umap_test, X_ae_test], axis=1)
    t0 = time.time()
    res_f, alphas_f, oof_f = loocv_xgb(X_f_train, y_all, pids, "tabular+UMAP+AE")
    print(f"    Time: {time.time()-t0:.0f}s")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_f[t]:.6f} (α={alphas_f[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_f['AVERAGE']:.6f}")
    results_table.append(("F: tabular+UMAP+AE", res_f["AVERAGE"]))
    all_alphas["F"] = alphas_f
    
    # G: Full combo + multi-seed (5 seeds)
    print("\n  ── G: Full combo + 5-seed ensemble ──")
    t0 = time.time()
    res_g, alphas_g, oof_g = multi_seed_loocv(X_f_train, y_all, pids)
    print(f"    Time: {time.time()-t0:.0f}s")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_g[t]:.6f} (α={alphas_g[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_g['AVERAGE']:.6f}")
    results_table.append(("G: full+5seed", res_g["AVERAGE"]))
    all_alphas["G"] = alphas_g
    
    # ── Results summary ──
    print("\n" + "=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)
    
    results_table.sort(key=lambda x: x[1])
    ref = 0.008043
    
    print(f"\n  {'Experiment':30s} {'sMSE':>10s} {'vs v13 LB':>10s}")
    print(f"  {'-'*30} {'-'*10} {'-'*10}")
    for name, smse in results_table:
        delta = (smse - ref) / ref * 100
        flag = " 🏆" if smse == results_table[0][1] else ""
        print(f"  {name:30s} {smse:10.6f} {delta:+9.2f}%{flag}")
    
    print(f"\n  v13 LB:    0.008043")
    print(f"  Top-3 LB:  0.006774")
    
    # ── Generate submissions for best configs ──
    print("\n" + "=" * 70)
    print("  GENERATING SUBMISSIONS")
    print("=" * 70)
    
    pid_means_train = {t: {} for t in TARGET_COLS}
    for pid in sorted(pids.unique()):
        mask = pids == pid
        for t in TARGET_COLS:
            pid_means_train[t][pid] = y_all[t][mask].mean()
    
    # Map experiment letters to feature sets
    feature_configs = {
        "A": (X_base_train, X_base_test, "v19_baseline"),
        "B": (X_umap_train, X_umap_test, "v19_umap"),
        "C": (X_ae_train, X_ae_test, "v19_ae"),
        "D": (X_d_train, X_d_test, "v19_tab_umap"),
        "E": (X_e_train, X_e_test, "v19_tab_ae"),
        "F": (X_f_train, X_f_test, "v19_full"),
    }
    
    # Generate submission for top 3
    for name, smse in results_table[:3]:
        letter = name.split(":")[0].strip()
        
        if letter == "G":
            # Multi-seed needs special handling
            continue
        
        if letter not in feature_configs:
            continue
        
        X_tr, X_te, sub_name = feature_configs[letter]
        alphas = all_alphas[letter]
        
        test_preds = {t: np.zeros(len(test_df)) for t in TARGET_COLS}
        
        for pid in sorted(pids.unique()):
            pid_train_mask = pids == pid
            pid_test_mask = test_pids == pid
            
            X_pid_tr = X_tr[pid_train_mask].copy()
            X_pid_te = X_te[pid_test_mask].copy()
            
            for col in X_pid_tr.columns:
                med = X_pid_tr[col].median()
                X_pid_tr[col] = X_pid_tr[col].fillna(med)
                X_pid_te[col] = X_pid_te[col].fillna(med)
            
            for target in TARGET_COLS:
                y_pid = y_all[target][pid_train_mask].values
                model = XGBRegressor(**XGB_BASE)
                model.fit(X_pid_tr.values.astype(np.float64), y_pid, verbose=False)
                preds = model.predict(X_pid_te.values.astype(np.float64))
                test_preds[target][pid_test_mask] = preds
        
        # Apply shrinkage
        for t in TARGET_COLS:
            for pid in sorted(pids.unique()):
                mask = test_pids == pid
                test_preds[t][mask] = (
                    (1 - alphas[t]) * test_preds[t][mask] +
                    alphas[t] * pid_means_train[t][pid]
                )
        
        # Scale to [0,1]
        sub = test_df[["id"]].copy()
        for t in TARGET_COLS:
            lo, hi = SCALER_INFO[t]
            sub[f"scaled_{t}"] = np.clip((test_preds[t] - lo) / (hi - lo), 0, 1)
        
        fname = f"submission_{sub_name}.csv"
        sub.to_csv(fname, index=False)
        print(f"  ✓ {fname} (LOOCV: {smse:.6f})")
    
    # Multi-seed for full combo
    if "G" in [name.split(":")[0].strip() for name, _ in results_table[:3]]:
        print("\n  Generating multi-seed submission for full combo...")
        seed_preds = {t: [] for t in TARGET_COLS}
        for seed in [42, 123, 456, 789, 2026]:
            params = {**XGB_BASE, "random_state": seed}
            test_preds_seed = {t: np.zeros(len(test_df)) for t in TARGET_COLS}
            
            for pid in sorted(pids.unique()):
                pid_train_mask = pids == pid
                pid_test_mask = test_pids == pid
                
                X_pid_tr = X_f_train[pid_train_mask].copy()
                X_pid_te = X_f_test[pid_test_mask].copy()
                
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
        
        sub = test_df[["id"]].copy()
        for t in TARGET_COLS:
            avg_pred = np.mean(seed_preds[t], axis=0)
            for pid in sorted(pids.unique()):
                mask = test_pids == pid
                avg_pred[mask] = (1 - alphas_g[t]) * avg_pred[mask] + alphas_g[t] * pid_means_train[t][pid]
            lo, hi = SCALER_INFO[t]
            sub[f"scaled_{t}"] = np.clip((avg_pred - lo) / (hi - lo), 0, 1)
        
        sub.to_csv("submission_v19_full_5seed.csv", index=False)
        print("  ✓ submission_v19_full_5seed.csv")


t_start = time.time()
main()
elapsed = time.time() - t_start
print(f"\n{'='*70}")
print(f"  Completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
print(f"{'='*70}")
