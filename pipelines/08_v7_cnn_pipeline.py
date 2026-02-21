#!/usr/bin/env python3
"""
08_v7_cnn_pipeline.py — SPL × UTSPAN 2026 Data Challenge
=========================================================
v7: 1D-CNN on Raw Skeleton Sequences + Data Augmentation

Architecture:
  - Input: (240, 63) = 240 frames × 21 joints × 3 axes
  - 1D-CNN with BatchNorm, Dropout, GlobalAvgPool
  - Multi-target head: predicts angle, depth, left_right simultaneously
  - Per-participant models
  - 5-fold CV with data augmentation (noise, time warp, scaling)

Usage:
  python3 08_v7_cnn_pipeline.py
"""

import json as json_lib
import warnings
import time
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ════════════════════════════════════════════════════════════════════════════
#  1. CONFIG
# ════════════════════════════════════════════════════════════════════════════
TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}

# Key joints for the CNN (most biomechanically relevant)
KEY_JOINTS = [
    "right_wrist", "right_elbow", "right_shoulder",
    "left_wrist", "left_elbow", "left_shoulder",
    "right_hip", "left_hip", "mid_hip",
    "right_knee", "left_knee",
    "right_ankle", "left_ankle",
    "right_heel", "left_heel",
    "right_thumb", "right_pinky",
    "left_thumb", "left_pinky",
    "neck", "nose",
]

AXES = ["x", "y", "z"]
N_JOINTS = len(KEY_JOINTS)  # 21
N_CHANNELS = N_JOINTS * len(AXES)  # 63
SEQ_LEN = 240  # frames per shot (resampled if different)

# Training hyperparameters
EPOCHS = 300
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
PATIENCE = 40  # early stopping patience
N_SEEDS = 5  # multi-seed averaging

# Augmentation parameters
AUG_NOISE_STD = 0.01
AUG_SCALE_RANGE = (0.95, 1.05)
AUG_SHIFT_MAX = 5  # frames
AUG_WARP_RANGE = (0.9, 1.1)


# ════════════════════════════════════════════════════════════════════════════
#  2. DATA LOADING
# ════════════════════════════════════════════════════════════════════════════
def load_raw_sequences(csv_path):
    """Load CSV and extract raw time series as 3D arrays.
    
    Returns:
        sequences: np.array of shape (n_shots, SEQ_LEN, N_CHANNELS)
        df: original DataFrame with metadata/targets
    """
    print(f"  Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    n = len(df)
    
    sequences = np.zeros((n, SEQ_LEN, N_CHANNELS), dtype=np.float32)
    
    for i in range(n):
        ch = 0
        for joint in KEY_JOINTS:
            for axis in AXES:
                col = f"{joint}_{axis}"
                if col in df.columns:
                    raw = df[col].iloc[i]
                    arr = np.array(json_lib.loads(raw.replace("nan", "null")), dtype=float)
                    
                    # Resample to SEQ_LEN if needed
                    if len(arr) != SEQ_LEN:
                        indices = np.linspace(0, len(arr) - 1, SEQ_LEN).astype(int)
                        arr = arr[indices]
                    
                    # Handle NaN: interpolate
                    nans = np.isnan(arr)
                    if nans.any():
                        if nans.all():
                            arr = np.zeros(SEQ_LEN)
                        else:
                            valid = np.where(~nans)[0]
                            arr[nans] = np.interp(
                                np.where(nans)[0], valid, arr[valid]
                            )
                    
                    sequences[i, :, ch] = arr
                ch += 1
    
    print(f"  → {n} shots, shape: {sequences.shape}")
    return sequences, df


def normalize_sequences(train_seq, test_seq=None):
    """Per-channel z-score normalization using training statistics."""
    mean = train_seq.mean(axis=(0, 1), keepdims=True)  # (1, 1, C)
    std = train_seq.std(axis=(0, 1), keepdims=True) + 1e-8
    
    train_norm = (train_seq - mean) / std
    if test_seq is not None:
        test_norm = (test_seq - mean) / std
        return train_norm, test_norm, mean, std
    return train_norm, mean, std


# ════════════════════════════════════════════════════════════════════════════
#  3. DATA AUGMENTATION
# ════════════════════════════════════════════════════════════════════════════
class ShotDataset(Dataset):
    """Dataset for skeleton sequences with optional augmentation."""
    
    def __init__(self, sequences, targets=None, augment=False):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32) if targets is not None else None
        self.augment = augment
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        x = self.sequences[idx].clone()  # (SEQ_LEN, N_CHANNELS)
        
        if self.augment:
            x = self._augment(x)
        
        # Transpose to (N_CHANNELS, SEQ_LEN) for Conv1d
        x = x.permute(1, 0)
        
        if self.targets is not None:
            return x, self.targets[idx]
        return x
    
    def _augment(self, x):
        """Apply random augmentations."""
        # 1. Gaussian noise
        if np.random.random() < 0.5:
            noise = torch.randn_like(x) * AUG_NOISE_STD
            x = x + noise
        
        # 2. Temporal scaling (speed up / slow down)
        if np.random.random() < 0.3:
            scale = np.random.uniform(*AUG_WARP_RANGE)
            new_len = int(SEQ_LEN * scale)
            # Resample using linear interpolation
            indices = torch.linspace(0, SEQ_LEN - 1, new_len)
            indices = indices.long().clamp(0, SEQ_LEN - 1)
            x_warped = x[indices]
            # Resample back to SEQ_LEN
            final_indices = torch.linspace(0, len(x_warped) - 1, SEQ_LEN).long()
            x = x_warped[final_indices]
        
        # 3. Amplitude scaling
        if np.random.random() < 0.3:
            scale = np.random.uniform(*AUG_SCALE_RANGE)
            x = x * scale
        
        # 4. Temporal shift
        if np.random.random() < 0.3:
            shift = np.random.randint(-AUG_SHIFT_MAX, AUG_SHIFT_MAX + 1)
            if shift != 0:
                x = torch.roll(x, shift, dims=0)
                if shift > 0:
                    x[:shift] = x[shift]  # pad with first valid
                else:
                    x[shift:] = x[shift - 1]  # pad with last valid
        
        # 5. Channel-wise dropout (zero out random joints)
        if np.random.random() < 0.2:
            # Zero out 1-2 random joints (3 channels each)
            n_drop = np.random.randint(1, 3)
            for _ in range(n_drop):
                joint_idx = np.random.randint(0, N_JOINTS)
                ch_start = joint_idx * 3
                x[:, ch_start:ch_start + 3] = 0
        
        return x


# ════════════════════════════════════════════════════════════════════════════
#  4. CNN MODEL
# ════════════════════════════════════════════════════════════════════════════
class ShotCNN(nn.Module):
    """Lightweight 1D-CNN for skeleton sequence regression.
    
    Architecture designed for small datasets:
    - 3 conv blocks with increasing filters
    - BatchNorm + Dropout for regularization
    - GlobalAveragePooling to avoid overfitting from Flatten
    - Multi-target output (angle, depth, left_right)
    """
    
    def __init__(self, n_channels=N_CHANNELS, n_targets=3):
        super().__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.MaxPool1d(2),  # 240 → 120
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.MaxPool1d(2),  # 120 → 60
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        # Global Average Pooling → (batch, 64)
        self.gap = nn.AdaptiveAvgPool1d(1)
        
        self.head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(32, n_targets),
        )
    
    def forward(self, x):
        # x shape: (batch, n_channels, seq_len)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.gap(x).squeeze(-1)  # (batch, 64)
        return self.head(x)


class ResBlock1D(nn.Module):
    """Residual block for deeper architecture."""
    def __init__(self, channels, kernel_size=3, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size//2)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = out + residual
        return self.relu(out)


class ShotResNet(nn.Module):
    """ResNet-style 1D-CNN for skeleton sequences.
    
    Slightly deeper than ShotCNN with residual connections
    to enable better gradient flow. Still lightweight (~25K params).
    """
    
    def __init__(self, n_channels=N_CHANNELS, n_targets=3):
        super().__init__()
        
        self.stem = nn.Sequential(
            nn.Conv1d(n_channels, 48, kernel_size=7, padding=3),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.MaxPool1d(2),  # 240 → 120
        )
        
        self.res1 = ResBlock1D(48, kernel_size=5, dropout=0.2)
        self.pool1 = nn.MaxPool1d(2)  # 120 → 60
        
        self.expand = nn.Sequential(
            nn.Conv1d(48, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        
        self.res2 = ResBlock1D(64, kernel_size=3, dropout=0.2)
        
        self.gap = nn.AdaptiveAvgPool1d(1)
        
        self.head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(32, n_targets),
        )
    
    def forward(self, x):
        x = self.stem(x)
        x = self.res1(x)
        x = self.pool1(x)
        x = self.expand(x)
        x = self.res2(x)
        x = self.gap(x).squeeze(-1)
        return self.head(x)


# ════════════════════════════════════════════════════════════════════════════
#  5. TRAINING LOOP
# ════════════════════════════════════════════════════════════════════════════
def train_epoch(model, loader, optimizer, criterion, device):
    """Train one epoch."""
    model.train()
    total_loss = 0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(x)
        n += len(x)
    return total_loss / n


def eval_model(model, loader, criterion, device):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    n = 0
    all_preds = []
    with torch.no_grad():
        for x_batch in loader:
            if isinstance(x_batch, (list, tuple)):
                x, y = x_batch
                x, y = x.to(device), y.to(device)
                pred = model(x)
                loss = criterion(pred, y)
                total_loss += loss.item() * len(x)
                n += len(x)
            else:
                x = x_batch.to(device)
                pred = model(x)
            all_preds.append(pred.cpu().numpy())
    avg_loss = total_loss / n if n > 0 else 0
    return avg_loss, np.concatenate(all_preds, axis=0)


def train_model_cv(sequences, targets, pid_mask, pid, seed, device,
                   model_class=ShotResNet, n_splits=5):
    """Train a per-PID model with k-fold CV, return OOF predictions and test preds."""
    X = sequences[pid_mask]
    y = targets[pid_mask]
    n = len(X)
    
    kf = KFold(n_splits=min(n_splits, n), shuffle=True, random_state=seed)
    oof_preds = np.zeros((n, len(TARGET_COLS)))
    
    # Track best fold models for later inference
    fold_models = []
    fold_norms = []  # store per-fold normalization params
    
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X)):
        torch.manual_seed(seed + fold)
        np.random.seed(seed + fold)
        
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]
        
        # Per-fold normalization
        X_tr_norm, X_val_norm, mean, std = normalize_sequences(X_tr, X_val)
        fold_norms.append((mean, std))
        
        # Datasets
        train_ds = ShotDataset(X_tr_norm, y_tr, augment=True)
        val_ds = ShotDataset(X_val_norm, y_val, augment=False)
        
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=len(val_ds), shuffle=False)
        
        # Model
        model = model_class(n_channels=N_CHANNELS, n_targets=len(TARGET_COLS)).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
        criterion = nn.MSELoss()
        
        best_val_loss = float('inf')
        best_state = None
        patience_counter = 0
        
        for epoch in range(EPOCHS):
            train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_preds = eval_model(model, val_loader, criterion, device)
            scheduler.step()
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= PATIENCE:
                break
        
        # Restore best model
        model.load_state_dict(best_state)
        model.eval()
        
        # Get OOF predictions
        with torch.no_grad():
            val_tensor = torch.tensor(X_val_norm, dtype=torch.float32).permute(0, 2, 1).to(device)
            oof_preds[val_idx] = model(val_tensor).cpu().numpy()
        
        fold_models.append(model)
        
        # Per-fold RMSE
        fold_rmses = []
        for t_idx, target in enumerate(TARGET_COLS):
            rmse = np.sqrt(mean_squared_error(y_val[:, t_idx], oof_preds[val_idx, t_idx]))
            fold_rmses.append(rmse)
    
    # Overall CV RMSE
    cv_rmses = {}
    for t_idx, target in enumerate(TARGET_COLS):
        cv_rmses[target] = np.sqrt(mean_squared_error(y[:, t_idx], oof_preds[:, t_idx]))
    
    return oof_preds, fold_models, fold_norms, cv_rmses


def predict_test(fold_models, fold_norms, X_test_pid, device):
    """Average predictions across fold models."""
    preds = []
    for model, (mean, std) in zip(fold_models, fold_norms):
        model.eval()
        X_norm = (X_test_pid - mean) / std
        with torch.no_grad():
            x_tensor = torch.tensor(X_norm, dtype=torch.float32).permute(0, 2, 1).to(device)
            pred = model(x_tensor).cpu().numpy()
        preds.append(pred)
    return np.mean(preds, axis=0)


# ════════════════════════════════════════════════════════════════════════════
#  6. MAIN
# ════════════════════════════════════════════════════════════════════════════
def main():
    t_start = time.time()
    print("=" * 70)
    print("  SPL × UTSPAN 2026 — v7 1D-CNN Pipeline")
    print("=" * 70)
    
    # ── Load raw sequences ──
    print("\n[1/5] Loading raw skeleton sequences...")
    train_seqs, train_df = load_raw_sequences("train.csv")
    test_seqs, test_df = load_raw_sequences("test.csv")
    
    # Prepare targets
    y_train = train_df[TARGET_COLS].values.astype(np.float32)
    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    
    # ── Train per-PID models ──
    print(f"\n[2/5] Training per-PID CNN models ({N_SEEDS} seeds)...")
    
    all_test_preds = []
    all_cv_results = []
    
    for seed_idx, seed in enumerate([42, 7, 2025, 123, 999][:N_SEEDS]):
        print(f"\n{'─'*60}")
        print(f"  SEED {seed} ({seed_idx+1}/{N_SEEDS})")
        print(f"{'─'*60}")
        
        test_preds_seed = np.zeros((len(test_df), len(TARGET_COLS)))
        
        for pid in sorted(np.unique(pids_tr)):
            tr_mask = pids_tr == pid
            te_mask = pids_te == pid
            n_tr = tr_mask.sum()
            n_te = te_mask.sum()
            
            print(f"\n  PID {pid}: {n_tr} train / {n_te} test")
            
            oof_preds, fold_models, fold_norms, cv_rmses = train_model_cv(
                train_seqs, y_train, tr_mask, pid, seed, DEVICE,
                model_class=ShotResNet, n_splits=5
            )
            
            rmse_str = "  ".join([f"{t}={cv_rmses[t]:.4f}" for t in TARGET_COLS])
            print(f"    CV RMSE: {rmse_str}")
            
            if seed_idx == 0:
                all_cv_results.append({"pid": pid, **cv_rmses})
            
            # Test predictions
            test_pred = predict_test(fold_models, fold_norms, test_seqs[te_mask], DEVICE)
            test_preds_seed[te_mask] = test_pred
        
        all_test_preds.append(test_preds_seed)
    
    # ── Average across seeds ──
    print(f"\n[3/5] Averaging {N_SEEDS} seeds...")
    avg_preds = np.mean(all_test_preds, axis=0)
    per_seed_std = np.std([p for p in all_test_preds], axis=0).mean(axis=0)
    for t_idx, target in enumerate(TARGET_COLS):
        print(f"  {target}: per-seed std = {per_seed_std[t_idx]:.4f}")
    
    # ── Generate submissions ──
    print("\n[4/5] Generating submissions...")
    
    sub_cnn = pd.DataFrame({"id": test_df["id"]})
    for t_idx, target in enumerate(TARGET_COLS):
        lo, hi = SCALER_INFO[target]
        scaled = np.clip((avg_preds[:, t_idx] - lo) / (hi - lo), 0, 1)
        sub_cnn[f"scaled_{target}"] = scaled
    
    sub_cnn.to_csv("submission_v7_cnn.csv", index=False)
    print(f"  ✓ submission_v7_cnn.csv ({len(sub_cnn)} rows)")
    
    # ── Hybrid: blend CNN with best XGBoost ──
    print("\n[5/5] Creating hybrid CNN+XGBoost blends...")
    
    try:
        v3_sub = pd.read_csv("submission_v3_fixed_final.csv")
        
        for alpha in [0.5, 0.6, 0.7]:
            blend = v3_sub.copy()
            for col in ["scaled_angle", "scaled_depth", "scaled_left_right"]:
                blend[col] = np.clip(alpha * v3_sub[col] + (1 - alpha) * sub_cnn[col], 0, 1)
            fname = f"submission_v7_hybrid_{int(alpha*100)}xgb_{int((1-alpha)*100)}cnn.csv"
            blend.to_csv(fname, index=False)
            print(f"  ✓ {fname}")
    except FileNotFoundError:
        print("  ⚠ No v3 submission found for blending")
    
    # ── Summary ──
    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  Completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")
    
    if all_cv_results:
        print("\n  Per-PID CV RMSE (seed 1):")
        print(f"  {'PID':>4s}  {'angle':>8s}  {'depth':>8s}  {'left_right':>10s}")
        for r in all_cv_results:
            print(f"  {r['pid']:4d}  {r['angle']:8.4f}  {r['depth']:8.4f}  {r['left_right']:10.4f}")
        
        # Overall weighted average
        total_rmse = {t: 0 for t in TARGET_COLS}
        total_n = 0
        for r in all_cv_results:
            pid = r["pid"]
            n_pid = (pids_tr == pid).sum()
            for t in TARGET_COLS:
                total_rmse[t] += r[t]**2 * n_pid
            total_n += n_pid
        
        print(f"\n  Overall CV RMSE (weighted):")
        overall_mse = 0
        for t in TARGET_COLS:
            rmse = np.sqrt(total_rmse[t] / total_n)
            lo, hi = SCALER_INFO[t]
            smse = (rmse / (hi - lo))**2
            overall_mse += smse
            print(f"    {t:12s}: RMSE={rmse:.4f}  sMSE={smse:.6f}")
        
        avg_smse = overall_mse / 3
        print(f"\n  ➜ Average scaled MSE: {avg_smse:.6f}")
        print(f"  ➜ Target: < 0.006774 (top 3)")


if __name__ == "__main__":
    main()
