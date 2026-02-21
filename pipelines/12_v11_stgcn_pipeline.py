#!/usr/bin/env python3
"""
12_v11_stgcn_pipeline.py — SPL × UTSPAN 2026 Data Challenge
================================================================
v11: Spatial-Temporal Graph Convolutional Network (ST-GCN)

Why ST-GCN vs previous CNN:
  - The CNN treated all 63 channels independently
  - ST-GCN knows the skeleton IS a graph (wrist→elbow→shoulder)
  - Graph structure acts as a free regularizer
  - Temporal convolutions on the graph capture physical motion patterns

Architecture decisions for 345 samples:
  - Global model (not per-PID) — maximizes training data
  - PID as a learnable embedding (5→8 dims)
  - Very lightweight: ~3K params to prevent overfitting
  - Heavy data augmentation (temporal, spatial, noise)
  - Multi-seed averaging for stability
  - Hybrid: ST-GCN features → XGBoost

Evaluation: no-SHAP LOOCV (calibrated: LOOCV 0.008232 ≈ LB 0.008124)
"""

import json as json_lib
import warnings
import time
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import xgboost as xgb
from sklearn.model_selection import LeaveOneOut, KFold
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# ════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ════════════════════════════════════════════════════════════════════════════
TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}
SEQ_LEN = 120  # Downsample to 120 frames (from ~240) for speed

# The 21 joints form a tree/graph — define the skeleton adjacency
JOINTS = [
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_thumb", "left_pinky",
    "right_thumb", "right_pinky", "mid_hip", "neck", "nose",
]
N_JOINTS = len(JOINTS)  # 21
AXES = ["x", "y", "z"]
N_AXES = 3
KEYPOINT_COLS = [f"{j}_{a}" for j in JOINTS for a in AXES]

# Skeleton edges (joint index pairs) — the body's physical wiring
# mid_hip(18) is the root
SKELETON_EDGES = [
    (18, 6),   # mid_hip → left_hip
    (18, 7),   # mid_hip → right_hip
    (6, 8),    # left_hip → left_knee
    (7, 9),    # right_hip → right_knee
    (8, 10),   # left_knee → left_ankle
    (9, 11),   # right_knee → right_ankle
    (10, 12),  # left_ankle → left_heel
    (11, 13),  # right_ankle → right_heel
    (18, 19),  # mid_hip → neck
    (19, 0),   # neck → left_shoulder
    (19, 1),   # neck → right_shoulder
    (19, 20),  # neck → nose
    (0, 2),    # left_shoulder → left_elbow
    (1, 3),    # right_shoulder → right_elbow
    (2, 4),    # left_elbow → left_wrist
    (3, 5),    # right_elbow → right_wrist
    (4, 14),   # left_wrist → left_thumb
    (4, 15),   # left_wrist → left_pinky
    (5, 16),   # right_wrist → right_thumb
    (5, 17),   # right_wrist → right_pinky
]

# XGBoost params for hybrid approach
XGB_PARAMS = {
    "n_estimators": 500, "max_depth": 2, "learning_rate": 0.02,
    "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 8,
    "reg_alpha": 1.5, "reg_lambda": 3.0,
    "random_state": SEED, "n_jobs": -1, "verbosity": 0,
}


# ════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ════════════════════════════════════════════════════════════════════════════
def load_skeleton_data(csv_path):
    """Load CSV and extract skeleton sequences as (N, T, J, 3) arrays."""
    print(f"  Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    n = len(df)
    
    sequences = np.zeros((n, SEQ_LEN, N_JOINTS, N_AXES), dtype=np.float32)
    
    for i in range(n):
        for j, joint in enumerate(JOINTS):
            for a, axis in enumerate(AXES):
                col = f"{joint}_{axis}"
                if col in df.columns:
                    raw = df[col].iloc[i]
                    arr = np.array(json_lib.loads(raw.replace("nan", "null")), dtype=float)
                    
                    # Resample to SEQ_LEN
                    if len(arr) != SEQ_LEN:
                        indices = np.linspace(0, len(arr) - 1, SEQ_LEN)
                        int_indices = indices.astype(int)
                        int_indices = np.clip(int_indices, 0, len(arr) - 1)
                        arr = arr[int_indices]
                    
                    # Interpolate NaN
                    nans = np.isnan(arr)
                    if nans.any():
                        if nans.all():
                            arr = np.zeros(SEQ_LEN)
                        else:
                            valid = np.where(~nans)[0]
                            arr[nans] = np.interp(np.where(nans)[0], valid, arr[valid])
                    
                    sequences[i, :, j, a] = arr
    
    print(f"  → {n} shots, shape: {sequences.shape}")
    return sequences, df


def build_adjacency_matrix():
    """Build the normalized adjacency matrix for the skeleton graph."""
    A = np.eye(N_JOINTS, dtype=np.float32)  # self-loops
    for i, j in SKELETON_EDGES:
        A[i, j] = 1.0
        A[j, i] = 1.0  # undirected
    
    # Normalize: D^{-1/2} A D^{-1/2}
    D = np.sum(A, axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(D))
    A_norm = D_inv_sqrt @ A @ D_inv_sqrt
    
    return torch.tensor(A_norm, dtype=torch.float32)


# ════════════════════════════════════════════════════════════════════════════
#  DATA AUGMENTATION
# ════════════════════════════════════════════════════════════════════════════
class SkeletonDataset(Dataset):
    def __init__(self, sequences, pids=None, targets=None, augment=False):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.pids = torch.tensor(pids, dtype=torch.long) if pids is not None else None
        self.targets = torch.tensor(targets, dtype=torch.float32) if targets is not None else None
        self.augment = augment
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        x = self.sequences[idx].clone()  # (T, J, 3)
        
        if self.augment:
            x = self._augment(x)
        
        items = [x]
        if self.pids is not None:
            items.append(self.pids[idx])
        if self.targets is not None:
            items.append(self.targets[idx])
        return tuple(items) if len(items) > 1 else items[0]
    
    def _augment(self, x):
        # 1. Gaussian noise
        if np.random.random() < 0.5:
            x = x + torch.randn_like(x) * 0.02
        
        # 2. Temporal shift
        if np.random.random() < 0.3:
            shift = np.random.randint(-5, 6)
            if shift != 0:
                x = torch.roll(x, shift, dims=0)
                if shift > 0:
                    x[:shift] = x[shift]
                else:
                    x[shift:] = x[shift - 1]
        
        # 3. Scale jitter
        if np.random.random() < 0.3:
            scale = np.random.uniform(0.95, 1.05)
            x = x * scale
        
        # 4. Joint dropout (zero out 1-2 random joints)
        if np.random.random() < 0.2:
            n_drop = np.random.randint(1, 3)
            drop_joints = np.random.choice(N_JOINTS, n_drop, replace=False)
            x[:, drop_joints, :] = 0
        
        # 5. Mirror augmentation (flip left/right in Z axis)
        if np.random.random() < 0.2:
            x[:, :, 2] = -x[:, :, 2]  # flip Z
        
        return x


# ════════════════════════════════════════════════════════════════════════════
#  ST-GCN MODEL
# ════════════════════════════════════════════════════════════════════════════
class SpatialGraphConv(nn.Module):
    """Spatial graph convolution: multiply features by adjacency, then linear."""
    def __init__(self, in_ch, out_ch, A):
        super().__init__()
        self.register_buffer('A', A)  # (J, J)
        self.linear = nn.Linear(in_ch, out_ch, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
    
    def forward(self, x):
        # x: (B, T, J, C)
        B, T, J, C = x.shape
        
        # Graph convolution: aggregate neighbor features
        # x_agg[b,t,j,:] = sum_k A[j,k] * x[b,t,k,:]
        x_agg = torch.einsum('btjc,jk->btkc', x, self.A)  # (B, T, J, C)
        
        # Linear transform
        out = self.linear(x_agg)  # (B, T, J, out_ch)
        
        # BatchNorm (reshape for BN)
        B, T, J, C2 = out.shape
        out = out.reshape(B * T * J, C2)
        out = self.bn(out)
        out = out.reshape(B, T, J, C2)
        
        return F.relu(out)


class TemporalConv(nn.Module):
    """Temporal convolution across the time dimension."""
    def __init__(self, channels, kernel_size=5):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.bn = nn.BatchNorm1d(channels)
    
    def forward(self, x):
        # x: (B, T, J, C)
        B, T, J, C = x.shape
        
        # Reshape: treat each joint independently, conv over time
        x = x.permute(0, 2, 3, 1).reshape(B * J, C, T)  # (B*J, C, T)
        x = self.conv(x)  # (B*J, C, T)
        x = self.bn(x)
        x = F.relu(x)
        x = x.reshape(B, J, C, T).permute(0, 3, 1, 2)  # (B, T, J, C)
        
        return x


class STGCNBlock(nn.Module):
    """One ST-GCN block: spatial graph conv → temporal conv → residual."""
    def __init__(self, in_ch, out_ch, A, kernel_size=5):
        super().__init__()
        self.sgc = SpatialGraphConv(in_ch, out_ch, A)
        self.tc = TemporalConv(out_ch, kernel_size)
        self.residual = nn.Linear(in_ch, out_ch) if in_ch != out_ch else nn.Identity()
        self.dropout = nn.Dropout(0.15)
    
    def forward(self, x):
        # x: (B, T, J, C)
        res = self.residual(x)
        out = self.sgc(x)
        out = self.tc(out)
        out = self.dropout(out + res)
        return out


class STGCN(nn.Module):
    """Lightweight ST-GCN for free throw prediction.
    
    Architecture: 2 ST-GCN blocks + global pooling + PID embedding + head
    ~3K parameters — designed for 345 training samples.
    """
    def __init__(self, A, n_pids=5, in_ch=3, n_targets=3):
        super().__init__()
        
        # PID embedding
        self.pid_embed = nn.Embedding(n_pids, 8)
        
        # ST-GCN blocks (very lightweight)
        self.block1 = STGCNBlock(in_ch, 16, A, kernel_size=7)
        self.pool1 = nn.MaxPool1d(2)  # T: 120→60
        self.block2 = STGCNBlock(16, 16, A, kernel_size=5)
        
        # Global average pooling over time and joints
        # After pooling: 16 features
        
        # Prediction head
        self.head = nn.Sequential(
            nn.Linear(16 + 8, 16),  # 16 (graph) + 8 (PID embed)
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(16, n_targets),
        )
    
    def forward(self, x, pid):
        # x: (B, T, J, 3)
        B = x.shape[0]
        
        out = self.block1(x)  # (B, T, J, 16)
        
        # Pool over time
        B2, T2, J2, C2 = out.shape
        out = out.permute(0, 2, 3, 1).reshape(B2 * J2, C2, T2)
        out = self.pool1(out)
        T3 = out.shape[2]
        out = out.reshape(B2, J2, C2, T3).permute(0, 3, 1, 2)  # (B, T/2, J, 16)
        
        out = self.block2(out)  # (B, T/2, J, 16)
        
        # Global average pooling over time and joints
        graph_feat = out.mean(dim=(1, 2))  # (B, 16)
        
        # PID embedding
        pid_feat = self.pid_embed(pid)  # (B, 8)
        
        # Combine and predict
        combined = torch.cat([graph_feat, pid_feat], dim=1)  # (B, 24)
        return self.head(combined)
    
    def extract_features(self, x, pid):
        """Extract learned features for hybrid XGBoost approach."""
        B = x.shape[0]
        
        out = self.block1(x)
        B2, T2, J2, C2 = out.shape
        out = out.permute(0, 2, 3, 1).reshape(B2 * J2, C2, T2)
        out = self.pool1(out)
        T3 = out.shape[2]
        out = out.reshape(B2, J2, C2, T3).permute(0, 3, 1, 2)
        
        out = self.block2(out)
        
        # Multiple pooling strategies for richer features
        graph_mean = out.mean(dim=(1, 2))  # (B, 16)
        graph_max = out.amax(dim=(1, 2))   # (B, 16) — use amax for max over multiple dims
        graph_std = out.std(dim=(1, 2))     # (B, 16)
        
        # Per-joint features for key joints (wrist, elbow, shoulder)
        key_joint_ids = [5, 3, 1]  # right_wrist, right_elbow, right_shoulder
        key_feats = []
        for jid in key_joint_ids:
            key_feats.append(out[:, :, jid, :].mean(dim=1))  # (B, 16)
        
        pid_feat = self.pid_embed(pid)
        
        all_feats = [graph_mean, graph_max, graph_std] + key_feats + [pid_feat]
        return torch.cat(all_feats, dim=1)  # (B, 16*6 + 8 = 104)


# ════════════════════════════════════════════════════════════════════════════
#  TRAINING
# ════════════════════════════════════════════════════════════════════════════
def normalize_sequences(seqs, means=None, stds=None):
    """Per-channel normalization."""
    if means is None:
        means = seqs.reshape(-1, N_JOINTS, N_AXES).mean(axis=0)
        stds = seqs.reshape(-1, N_JOINTS, N_AXES).std(axis=0) + 1e-6
    normed = (seqs - means[np.newaxis, np.newaxis, :, :]) / stds[np.newaxis, np.newaxis, :, :]
    return normed, means, stds


def train_stgcn(sequences, targets, pids, A,
                n_epochs=200, lr=0.005, batch_size=32, seed=42,
                val_sequences=None, val_targets=None, val_pids=None):
    """Train a global ST-GCN model."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    device = torch.device("cpu")  # Small model, CPU is fine
    
    # Normalize
    seqs_norm, means, stds = normalize_sequences(sequences)
    
    # Remap PIDs to 0-indexed
    unique_pids = sorted(np.unique(pids))
    pid_map = {p: i for i, p in enumerate(unique_pids)}
    pids_mapped = np.array([pid_map[p] for p in pids])
    
    # Dataset
    ds = SkeletonDataset(seqs_norm, pids_mapped, targets, augment=True)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    
    # Model
    model = STGCN(A, n_pids=len(unique_pids)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_epochs)
    
    best_loss = float('inf')
    best_state = None
    patience = 30
    no_improve = 0
    
    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0
        n_batches = 0
        
        for batch in dl:
            x, pid, y = batch
            x, pid, y = x.to(device), pid.to(device), y.to(device)
            
            pred = model(x, pid)
            loss = F.mse_loss(pred, y)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        scheduler.step()
        avg_loss = epoch_loss / n_batches
        
        # Validation
        if val_sequences is not None:
            model.eval()
            with torch.no_grad():
                val_norm, _, _ = normalize_sequences(val_sequences, means, stds)
                val_pids_mapped = np.array([pid_map.get(p, 0) for p in val_pids])
                vx = torch.tensor(val_norm, dtype=torch.float32).to(device)
                vp = torch.tensor(val_pids_mapped, dtype=torch.long).to(device)
                vy = torch.tensor(val_targets, dtype=torch.float32).to(device)
                vpred = model(vx, vp)
                val_loss = F.mse_loss(vpred, vy).item()
            
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            
            if no_improve >= patience:
                break
        else:
            if avg_loss < best_loss:
                best_loss = avg_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model, means, stds, pid_map, n_params


def predict_stgcn(model, sequences, pids, means, stds, pid_map):
    """Predict with trained ST-GCN."""
    model.eval()
    device = next(model.parameters()).device
    
    seqs_norm, _, _ = normalize_sequences(sequences, means, stds)
    pids_mapped = np.array([pid_map.get(p, 0) for p in pids])
    
    with torch.no_grad():
        x = torch.tensor(seqs_norm, dtype=torch.float32).to(device)
        p = torch.tensor(pids_mapped, dtype=torch.long).to(device)
        preds = model(x, p).cpu().numpy()
    
    return preds


def extract_stgcn_features(model, sequences, pids, means, stds, pid_map):
    """Extract learned features from ST-GCN for hybrid XGBoost."""
    model.eval()
    device = next(model.parameters()).device
    
    seqs_norm, _, _ = normalize_sequences(sequences, means, stds)
    pids_mapped = np.array([pid_map.get(p, 0) for p in pids])
    
    with torch.no_grad():
        x = torch.tensor(seqs_norm, dtype=torch.float32).to(device)
        p = torch.tensor(pids_mapped, dtype=torch.long).to(device)
        feats = model.extract_features(x, p).cpu().numpy()
    
    return feats


# ════════════════════════════════════════════════════════════════════════════
#  EVALUATION
# ════════════════════════════════════════════════════════════════════════════
def compute_lb_metric(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


def loocv_stgcn(sequences, targets_dict, pids, A, n_seeds=3, label=""):
    """LOOCV for ST-GCN (leave-one-out per PID, like v3)."""
    n = len(sequences)
    unique_pids = sorted(np.unique(pids))
    oof_preds = {t: np.zeros(n) for t in TARGET_COLS}
    
    targets_all = np.column_stack([targets_dict[t] for t in TARGET_COLS])
    
    for pid in unique_pids:
        mask = pids == pid
        indices = np.where(mask)[0]
        n_pid = len(indices)
        
        print(f"    PID {pid} ({n_pid} shots): ", end="", flush=True)
        
        for fold_i, val_idx_local in enumerate(range(n_pid)):
            val_idx_global = indices[val_idx_local]
            tr_idx_global = np.delete(indices, val_idx_local)
            
            # Use all data from other PIDs + n-1 from this PID as training
            other_idx = np.where(~mask)[0]
            all_tr_idx = np.concatenate([other_idx, tr_idx_global])
            
            # Multi-seed predictions
            seed_preds = []
            for seed in range(n_seeds):
                model, means, stds, pid_map, _ = train_stgcn(
                    sequences[all_tr_idx], targets_all[all_tr_idx], pids[all_tr_idx], A,
                    n_epochs=150, lr=0.005, seed=seed*111+42,
                    val_sequences=sequences[[val_idx_global]],
                    val_targets=targets_all[[val_idx_global]],
                    val_pids=pids[[val_idx_global]])
                
                pred = predict_stgcn(model, sequences[[val_idx_global]], 
                                     pids[[val_idx_global]], means, stds, pid_map)
                seed_preds.append(pred[0])
            
            avg_pred = np.mean(seed_preds, axis=0)
            for ti, t in enumerate(TARGET_COLS):
                oof_preds[t][val_idx_global] = avg_pred[ti]
            
            if fold_i % 10 == 0:
                print(".", end="", flush=True)
        print(f" done")
    
    # Score
    total_smse = 0
    for t in TARGET_COLS:
        smse = compute_lb_metric(targets_dict[t], oof_preds[t], t)
        rmse = np.sqrt(mean_squared_error(targets_dict[t], oof_preds[t]))
        total_smse += smse
        print(f"      {t:12s}: sMSE={smse:.6f}  RMSE={rmse:.4f}")
    avg = total_smse / 3
    print(f"      {'AVERAGE':12s}: sMSE={avg:.6f}")
    if label:
        print(f"  {label}: avg_sMSE={avg:.6f}")
    return avg, oof_preds


def loocv_hybrid(sequences, targets_dict, pids, A,
                 handcrafted_features=None, n_seeds=3, label=""):
    """LOOCV for hybrid: ST-GCN features → XGBoost."""
    n = len(sequences)
    unique_pids = sorted(np.unique(pids))
    oof_preds = {t: np.zeros(n) for t in TARGET_COLS}
    
    targets_all = np.column_stack([targets_dict[t] for t in TARGET_COLS])
    
    for pid in unique_pids:
        mask = pids == pid
        indices = np.where(mask)[0]
        n_pid = len(indices)
        
        print(f"    PID {pid} ({n_pid} shots): ", end="", flush=True)
        
        for fold_i, val_idx_local in enumerate(range(n_pid)):
            val_idx_global = indices[val_idx_local]
            tr_idx_global = np.delete(indices, val_idx_local)
            
            other_idx = np.where(~mask)[0]
            all_tr_idx = np.concatenate([other_idx, tr_idx_global])
            
            # Train ST-GCN and extract features (multi-seed)
            all_tr_feats = []
            all_val_feats = []
            
            for seed in range(n_seeds):
                model, means, stds, pid_map, _ = train_stgcn(
                    sequences[all_tr_idx], targets_all[all_tr_idx], pids[all_tr_idx], A,
                    n_epochs=150, lr=0.005, seed=seed*111+42)
                
                tr_feat = extract_stgcn_features(
                    model, sequences[all_tr_idx], pids[all_tr_idx], means, stds, pid_map)
                val_feat = extract_stgcn_features(
                    model, sequences[[val_idx_global]], pids[[val_idx_global]], 
                    means, stds, pid_map)
                
                all_tr_feats.append(tr_feat)
                all_val_feats.append(val_feat)
            
            # Average features across seeds
            tr_feat_avg = np.mean(all_tr_feats, axis=0)
            val_feat_avg = np.mean(all_val_feats, axis=0)
            
            # Optionally combine with handcrafted features
            if handcrafted_features is not None:
                hc_tr = handcrafted_features[all_tr_idx]
                hc_val = handcrafted_features[[val_idx_global]]
                tr_feat_avg = np.hstack([tr_feat_avg, hc_tr])
                val_feat_avg = np.hstack([val_feat_avg, hc_val])
            
            # Handle NaN/Inf
            tr_feat_avg = np.nan_to_num(tr_feat_avg, nan=0, posinf=0, neginf=0)
            val_feat_avg = np.nan_to_num(val_feat_avg, nan=0, posinf=0, neginf=0)
            
            # Per-PID XGBoost: only use this PID's data from training
            pid_tr_mask = pids[all_tr_idx] == pid
            X_pid_tr = tr_feat_avg[pid_tr_mask]
            
            for ti, target in enumerate(TARGET_COLS):
                y_pid_tr = targets_all[all_tr_idx, ti][pid_tr_mask]
                
                params = XGB_PARAMS.copy()
                m = xgb.XGBRegressor(**params)
                m.fit(X_pid_tr, y_pid_tr)
                oof_preds[target][val_idx_global] = m.predict(val_feat_avg)[0]
            
            if fold_i % 10 == 0:
                print(".", end="", flush=True)
        print(f" done")
    
    # Score
    total_smse = 0
    for t in TARGET_COLS:
        smse = compute_lb_metric(targets_dict[t], oof_preds[t], t)
        rmse = np.sqrt(mean_squared_error(targets_dict[t], oof_preds[t]))
        total_smse += smse
        print(f"      {t:12s}: sMSE={smse:.6f}  RMSE={rmse:.4f}")
    avg = total_smse / 3
    print(f"      {'AVERAGE':12s}: sMSE={avg:.6f}")
    if label:
        print(f"  {label}: avg_sMSE={avg:.6f}")
    return avg, oof_preds


# ════════════════════════════════════════════════════════════════════════════
#  SUBMISSION GENERATION
# ════════════════════════════════════════════════════════════════════════════
def gen_submission_stgcn(train_seqs, train_targets, train_pids,
                         test_seqs, test_pids, test_ids, A, filename,
                         n_seeds=5):
    """Generate submission from pure ST-GCN predictions."""
    targets_all = np.column_stack([train_targets[t] for t in TARGET_COLS])
    
    all_preds = []
    for seed in range(n_seeds):
        model, means, stds, pid_map, _ = train_stgcn(
            train_seqs, targets_all, train_pids, A,
            n_epochs=200, lr=0.005, seed=seed*111+42)
        preds = predict_stgcn(model, test_seqs, test_pids, means, stds, pid_map)
        all_preds.append(preds)
    
    avg_preds = np.mean(all_preds, axis=0)
    
    sub = pd.DataFrame({"id": test_ids})
    for ti, target in enumerate(TARGET_COLS):
        lo, hi = SCALER_INFO[target]
        sub[f"scaled_{target}"] = np.clip((avg_preds[:, ti] - lo) / (hi - lo), 0, 1)
    
    sub.to_csv(filename, index=False)
    return sub


def gen_submission_hybrid(train_seqs, train_targets, train_pids,
                          test_seqs, test_pids, test_ids, A, filename,
                          handcrafted_train=None, handcrafted_test=None,
                          n_seeds=5):
    """Generate submission from hybrid ST-GCN features → XGBoost."""
    targets_all = np.column_stack([train_targets[t] for t in TARGET_COLS])
    
    # Extract features from multiple seeds
    all_tr_feats = []
    all_te_feats = []
    
    for seed in range(n_seeds):
        model, means, stds, pid_map, _ = train_stgcn(
            train_seqs, targets_all, train_pids, A,
            n_epochs=200, lr=0.005, seed=seed*111+42)
        
        tr_feat = extract_stgcn_features(model, train_seqs, train_pids, means, stds, pid_map)
        te_feat = extract_stgcn_features(model, test_seqs, test_pids, means, stds, pid_map)
        all_tr_feats.append(tr_feat)
        all_te_feats.append(te_feat)
    
    tr_feat_avg = np.mean(all_tr_feats, axis=0)
    te_feat_avg = np.mean(all_te_feats, axis=0)
    
    # Add handcrafted features if available
    if handcrafted_train is not None:
        tr_feat_avg = np.hstack([tr_feat_avg, handcrafted_train])
        te_feat_avg = np.hstack([te_feat_avg, handcrafted_test])
    
    tr_feat_avg = np.nan_to_num(tr_feat_avg, nan=0, posinf=0, neginf=0)
    te_feat_avg = np.nan_to_num(te_feat_avg, nan=0, posinf=0, neginf=0)
    
    # Per-PID XGBoost
    preds = {t: np.zeros(len(test_seqs)) for t in TARGET_COLS}
    
    for pid in sorted(np.unique(train_pids)):
        tr_mask = train_pids == pid
        te_mask = test_pids == pid
        
        X_tr = tr_feat_avg[tr_mask]
        X_te = te_feat_avg[te_mask]
        
        for ti, target in enumerate(TARGET_COLS):
            y_tr = train_targets[target][tr_mask]
            m = xgb.XGBRegressor(**XGB_PARAMS)
            m.fit(X_tr, y_tr)
            preds[target][te_mask] = m.predict(X_te)
    
    sub = pd.DataFrame({"id": test_ids})
    for target in TARGET_COLS:
        lo, hi = SCALER_INFO[target]
        sub[f"scaled_{target}"] = np.clip((preds[target] - lo) / (hi - lo), 0, 1)
    
    sub.to_csv(filename, index=False)
    return sub


# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════
def main():
    t_start = time.time()
    print("=" * 70)
    print("  SPL × UTSPAN 2026 — v11 ST-GCN Pipeline")
    print("=" * 70)
    
    # ── Load data ──
    print("\n[1/5] Loading skeleton data...")
    train_seqs, train_df = load_skeleton_data("train.csv")
    test_seqs, test_df = load_skeleton_data("test.csv")
    
    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}
    
    # ── Build adjacency matrix ──
    print("\n[2/5] Building skeleton graph...")
    A = build_adjacency_matrix()
    print(f"  Joints: {N_JOINTS}")
    print(f"  Edges: {len(SKELETON_EDGES)}")
    print(f"  Adjacency matrix shape: {A.shape}")
    
    # Quick test: train on all data to check model size
    targets_all = np.column_stack([y_dict[t] for t in TARGET_COLS])
    model_test, _, _, _, n_params = train_stgcn(
        train_seqs, targets_all, pids_tr, A, n_epochs=5, seed=42)
    print(f"  Model parameters: {n_params:,}")
    
    # ── Load handcrafted features for hybrid approach ──
    print("\n[3/5] Loading handcrafted features for hybrid...")
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("v6", "07_v6_stacking_pipeline.py")
        v6 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(v6)
        
        X_v6_train = v6.build_features(train_df, None, train_df["participant_id"], "train")
        X_v6_test = v6.build_features(test_df, None, test_df["participant_id"], "test")
        hc_train = X_v6_train.values.astype(np.float64)
        hc_test = X_v6_test.values.astype(np.float64)
        print(f"  Loaded {hc_train.shape[1]} handcrafted features")
        has_hc = True
    except Exception as e:
        print(f"  ⚠ Could not load handcrafted features: {e}")
        print(f"  Will run without hybrid handcrafted features")
        hc_train = None
        hc_test = None
        has_hc = False
    
    # ════════════════════════════════════════════════════════════════════════
    #  QUICK CV EVALUATION (5-fold, faster than LOO)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  [4/5] QUICK 5-FOLD CV EVALUATION")
    print("  (Full LOOCV would take hours — use 5-fold as proxy first)")
    print("=" * 70)
    
    # 5-fold per-PID CV for pure ST-GCN
    unique_pids = sorted(np.unique(pids_tr))
    oof_stgcn = {t: np.zeros(len(train_seqs)) for t in TARGET_COLS}
    oof_hybrid = {t: np.zeros(len(train_seqs)) for t in TARGET_COLS}
    oof_hybrid_hc = {t: np.zeros(len(train_seqs)) for t in TARGET_COLS}
    
    for pid in unique_pids:
        mask = pids_tr == pid
        indices = np.where(mask)[0]
        n_pid = len(indices)
        
        print(f"\n  PID {pid} ({n_pid} shots):")
        
        kf = KFold(n_splits=min(5, n_pid), shuffle=True, random_state=SEED)
        
        for fold, (tr_local, val_local) in enumerate(kf.split(indices)):
            tr_global = indices[tr_local]
            val_global = indices[val_local]
            
            # Use ALL other PIDs + this PID's train fold
            other_idx = np.where(~mask)[0]
            all_tr = np.concatenate([other_idx, tr_global])
            
            # Train ST-GCN (2 seeds for speed)
            seed_preds = []
            seed_tr_feats = []
            seed_val_feats = []
            
            for seed in range(2):
                model, means, stds, pid_map, _ = train_stgcn(
                    train_seqs[all_tr], targets_all[all_tr], pids_tr[all_tr], A,
                    n_epochs=150, lr=0.005, seed=seed*111+42,
                    val_sequences=train_seqs[val_global],
                    val_targets=targets_all[val_global],
                    val_pids=pids_tr[val_global])
                
                pred = predict_stgcn(model, train_seqs[val_global],
                                     pids_tr[val_global], means, stds, pid_map)
                seed_preds.append(pred)
                
                # Extract features for hybrid
                tr_feat = extract_stgcn_features(
                    model, train_seqs[all_tr], pids_tr[all_tr], means, stds, pid_map)
                val_feat = extract_stgcn_features(
                    model, train_seqs[val_global], pids_tr[val_global], means, stds, pid_map)
                seed_tr_feats.append(tr_feat)
                seed_val_feats.append(val_feat)
            
            # Pure ST-GCN predictions
            avg_pred = np.mean(seed_preds, axis=0)
            for ti, t in enumerate(TARGET_COLS):
                oof_stgcn[t][val_global] = avg_pred[:, ti]
            
            # Hybrid: ST-GCN features → XGBoost
            tr_feat_avg = np.mean(seed_tr_feats, axis=0)
            val_feat_avg = np.mean(seed_val_feats, axis=0)
            
            # Per-PID XGBoost on ST-GCN features
            pid_tr_mask = pids_tr[all_tr] == pid
            X_pid_tr = tr_feat_avg[pid_tr_mask]
            X_pid_val = val_feat_avg
            
            for ti, target in enumerate(TARGET_COLS):
                y_pid_tr = targets_all[all_tr, ti][pid_tr_mask]
                m = xgb.XGBRegressor(**XGB_PARAMS)
                m.fit(X_pid_tr, y_pid_tr)
                oof_hybrid[target][val_global] = m.predict(X_pid_val)
            
            # Hybrid with handcrafted features
            if has_hc:
                tr_hc = np.hstack([tr_feat_avg, hc_train[all_tr]])
                val_hc = np.hstack([val_feat_avg, hc_train[val_global]])
                tr_hc = np.nan_to_num(tr_hc, nan=0, posinf=0, neginf=0)
                val_hc = np.nan_to_num(val_hc, nan=0, posinf=0, neginf=0)
                
                pid_tr_hc = tr_hc[pid_tr_mask]
                pid_val_hc = val_hc
                
                for ti, target in enumerate(TARGET_COLS):
                    y_pid_tr = targets_all[all_tr, ti][pid_tr_mask]
                    m = xgb.XGBRegressor(**XGB_PARAMS)
                    m.fit(pid_tr_hc, y_pid_tr)
                    oof_hybrid_hc[target][val_global] = m.predict(pid_val_hc)
            
            print(f"    Fold {fold+1}: done")
    
    # Score all approaches
    print("\n" + "-" * 50)
    print("  5-Fold CV Results:")
    print("-" * 50)
    
    for name, oof in [("Pure ST-GCN", oof_stgcn), 
                       ("Hybrid (GCN→XGB)", oof_hybrid),
                       ("Hybrid+HC (GCN+v6→XGB)", oof_hybrid_hc)]:
        total = 0
        for t in TARGET_COLS:
            smse = compute_lb_metric(y_dict[t], oof[t], t)
            total += smse
        avg = total / 3
        print(f"  {name:30s}: avg_sMSE = {avg:.6f}")
    
    print(f"\n  Baseline (v6 no-SHAP LOOCV): 0.008232")
    print(f"  v3 LB:                       0.008124")
    
    # ════════════════════════════════════════════════════════════════════════
    #  GENERATE SUBMISSIONS
    # ════════════════════════════════════════════════════════════════════════
    print("\n\n" + "=" * 70)
    print("  [5/5] GENERATING SUBMISSIONS")
    print("=" * 70)
    
    # Pure ST-GCN (5-seed)
    print("\n  Generating pure ST-GCN submission...")
    gen_submission_stgcn(
        train_seqs, y_dict, pids_tr,
        test_seqs, pids_te, test_df["id"], A,
        "submission_v11_stgcn_pure.csv", n_seeds=5)
    print("  ✓ submission_v11_stgcn_pure.csv")
    
    # Hybrid: ST-GCN features → XGBoost (5-seed)
    print("\n  Generating hybrid (GCN→XGB) submission...")
    gen_submission_hybrid(
        train_seqs, y_dict, pids_tr,
        test_seqs, pids_te, test_df["id"], A,
        "submission_v11_hybrid_gcn_xgb.csv",
        n_seeds=5)
    print("  ✓ submission_v11_hybrid_gcn_xgb.csv")
    
    # Hybrid + handcrafted features
    if has_hc:
        print("\n  Generating hybrid + handcrafted submission...")
        gen_submission_hybrid(
            train_seqs, y_dict, pids_tr,
            test_seqs, pids_te, test_df["id"], A,
            "submission_v11_hybrid_gcn_hc_xgb.csv",
            handcrafted_train=hc_train, handcrafted_test=hc_test,
            n_seeds=5)
        print("  ✓ submission_v11_hybrid_gcn_hc_xgb.csv")
    
    # Blend with v3
    try:
        v3_sub = pd.read_csv("submission_v3_fixed_final.csv")
        for sub_name in ["submission_v11_stgcn_pure.csv", 
                          "submission_v11_hybrid_gcn_xgb.csv"]:
            new_sub = pd.read_csv(sub_name)
            for alpha in [0.7, 0.5]:
                blend = v3_sub.copy()
                for col in ["scaled_angle", "scaled_depth", "scaled_left_right"]:
                    blend[col] = np.clip(
                        alpha * v3_sub[col] + (1-alpha) * new_sub[col], 0, 1)
                bname = sub_name.replace(".csv", f"_blend{int(alpha*100)}v3.csv")
                blend.to_csv(bname, index=False)
                print(f"  ✓ {bname}")
    except FileNotFoundError:
        pass
    
    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  Completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
