#!/usr/bin/env python3
"""
20_v18_temporal_model.py — SPL × UTSPAN 2026 Data Challenge
=============================================================
v18: Temporal Sequence Model

Instead of aggregating 240 frames into scalar features, this model
processes the raw time-series trajectories directly using a 1D-CNN.

Architecture:
  - Input: (N_frames, N_channels) per shot
  - PID embedding concatenated after CNN backbone
  - Separate prediction heads for angle, depth, left_right
  
Key insight: our aggregate features (mean, std, range over 240 frames)
lose temporal dynamics. The top teams likely use sequence models that
capture the frame-by-frame evolution of the shooting motion.
"""

import sys, os, time, json
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}
TARGET_COLS = ["angle", "depth", "left_right"]
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ════════════════════════════════════════════════════════════════════════════
#  DATA LOADING — raw sequences
# ════════════════════════════════════════════════════════════════════════════

# 21 essential body parts (same as v6)
ESSENTIAL_PARTS = [
    "nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index", "left_pinky", "right_pinky",
    "left_index", "right_index",
]

def load_sequences(csv_path, max_frames=240):
    """
    Load raw trajectory sequences.
    Returns: df, sequences (N, max_frames, n_channels), lengths
    """
    df = pd.read_csv(csv_path)
    n_channels = len(ESSENTIAL_PARTS) * 3  # x, y, z per joint
    sequences = []
    lengths = []
    
    for idx, row in df.iterrows():
        seq = np.zeros((max_frames, n_channels), dtype=np.float32)
        ch = 0
        max_len = 0
        
        for part in ESSENTIAL_PARTS:
            for axis in ["x", "y", "z"]:
                col = f"{part}_{axis}"
                if col in df.columns:
                    vals = json.loads(row[col]) if isinstance(row[col], str) else []
                    n = min(len(vals), max_frames)
                    if n > max_len:
                        max_len = n
                    for i in range(n):
                        v = vals[i]
                        seq[i, ch] = v if v is not None and not np.isnan(v) else 0.0
                ch += 1
        
        sequences.append(seq)
        lengths.append(max_len if max_len > 0 else max_frames)
    
    return df, np.array(sequences), np.array(lengths)


def normalize_sequences(sequences, pids, fit_stats=None):
    """
    Per-channel normalization (zero mean, unit variance).
    Normalize per PID to handle different shooting styles.
    """
    if fit_stats is None:
        fit_stats = {}
        for pid in np.unique(pids):
            mask = pids == pid
            pid_seqs = sequences[mask]
            # Compute stats across all frames and shots for this PID
            means = pid_seqs.reshape(-1, pid_seqs.shape[-1]).mean(axis=0)
            stds = pid_seqs.reshape(-1, pid_seqs.shape[-1]).std(axis=0)
            stds[stds < 1e-8] = 1.0  # avoid division by zero
            fit_stats[pid] = (means, stds)
    
    normed = sequences.copy()
    for pid in np.unique(pids):
        mask = pids == pid
        means, stds = fit_stats[pid]
        normed[mask] = (normed[mask] - means) / stds
    
    return normed, fit_stats


# ════════════════════════════════════════════════════════════════════════════
#  DATASET
# ════════════════════════════════════════════════════════════════════════════

class ShotDataset(Dataset):
    def __init__(self, sequences, pids, targets=None):
        self.sequences = torch.FloatTensor(sequences)  # (N, T, C)
        self.pids = torch.LongTensor(pids)
        if targets is not None:
            self.targets = {t: torch.FloatTensor(targets[t]) for t in TARGET_COLS}
        else:
            self.targets = None
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        x = self.sequences[idx]  # (T, C)
        pid = self.pids[idx]
        
        if self.targets is not None:
            y = torch.stack([self.targets[t][idx] for t in TARGET_COLS])
            return x, pid, y
        return x, pid


# ════════════════════════════════════════════════════════════════════════════
#  MODEL — 1D CNN with PID conditioning
# ════════════════════════════════════════════════════════════════════════════

class TemporalCNN(nn.Module):
    def __init__(self, n_channels=63, n_pids=5, hidden_dim=128, n_targets=3):
        super().__init__()
        
        self.pid_embed = nn.Embedding(n_pids + 1, 16)  # +1 for safety
        
        # 1D CNN backbone — processes (batch, channels, time)
        self.conv1 = nn.Conv1d(n_channels, 64, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.conv4 = nn.Conv1d(128, 64, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm1d(64)
        
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(0.3)
        
        # Merge CNN output (64) + PID embed (16) → prediction heads
        merge_dim = 64 + 16
        
        self.fc1 = nn.Linear(merge_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.head = nn.Linear(hidden_dim // 2, n_targets)
    
    def forward(self, x, pid):
        # x: (batch, time, channels) → (batch, channels, time)
        x = x.permute(0, 2, 1)
        
        x = F.gelu(self.bn1(self.conv1(x)))
        x = F.max_pool1d(x, 2)
        x = F.gelu(self.bn2(self.conv2(x)))
        x = F.max_pool1d(x, 2)
        x = F.gelu(self.bn3(self.conv3(x)))
        x = F.max_pool1d(x, 2)
        x = F.gelu(self.bn4(self.conv4(x)))
        
        x = self.pool(x).squeeze(-1)  # (batch, 64)
        x = self.dropout(x)
        
        # PID embedding
        pid_emb = self.pid_embed(pid)  # (batch, 16)
        x = torch.cat([x, pid_emb], dim=1)  # (batch, 80)
        
        x = F.gelu(self.fc1(x))
        x = self.dropout(x)
        x = F.gelu(self.fc2(x))
        out = self.head(x)  # (batch, 3)
        
        return out


# ════════════════════════════════════════════════════════════════════════════
#  TRAINING
# ════════════════════════════════════════════════════════════════════════════

def compute_lb_metric(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


def train_model(model, train_loader, val_data, epochs=200, lr=1e-3, patience=30):
    """
    Train with early stopping.
    val_data: (val_seqs, val_pids, val_targets) or None
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        n_batches = 0
        
        for batch in train_loader:
            x, pid, y = batch
            x, pid, y = x.to(DEVICE), pid.to(DEVICE), y.to(DEVICE)
            
            pred = model(x, pid)
            
            # Weighted MSE loss — normalize each target to [0,1] scale
            loss = 0
            for i, t in enumerate(TARGET_COLS):
                lo, hi = SCALER_INFO[t]
                pred_s = (pred[:, i] - lo) / (hi - lo)
                true_s = (y[:, i] - lo) / (hi - lo)
                loss += F.mse_loss(pred_s, true_s)
            loss /= len(TARGET_COLS)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        scheduler.step()
        
        # Validate
        if val_data is not None:
            model.eval()
            with torch.no_grad():
                vx, vpid, vy = val_data
                vx, vpid = vx.to(DEVICE), vpid.to(DEVICE)
                vpred = model(vx, vpid).cpu().numpy()
                
                val_loss = 0
                for i, t in enumerate(TARGET_COLS):
                    val_loss += compute_lb_metric(vy[:, i], vpred[:, i], t)
                val_loss /= len(TARGET_COLS)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                break
    
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return best_val_loss


# ════════════════════════════════════════════════════════════════════════════
#  LOO-CV FOR TEMPORAL MODEL
# ════════════════════════════════════════════════════════════════════════════

def loocv_temporal(sequences, pids, y_all, n_seeds=3, epochs=150, lr=1e-3):
    """
    LOO-CV per PID for the temporal model.
    Average predictions across multiple seeds.
    """
    n_channels = sequences.shape[2]
    oof_preds = {t: np.full(len(sequences), np.nan) for t in TARGET_COLS}
    
    pid_unique = sorted(np.unique(pids))
    pid_map = {p: i for i, p in enumerate(pid_unique)}
    pids_mapped = np.array([pid_map[p] for p in pids])
    
    for pid in pid_unique:
        pid_mask = pids == pid
        pid_indices = np.where(pid_mask)[0]
        n_pid = len(pid_indices)
        
        print(f"    PID {pid} ({n_pid} shots)...", end=" ", flush=True)
        
        # Normalize using only this PID's data
        pid_seqs = sequences[pid_mask].copy()
        means = pid_seqs.reshape(-1, n_channels).mean(axis=0)
        stds = pid_seqs.reshape(-1, n_channels).std(axis=0)
        stds[stds < 1e-8] = 1.0
        pid_seqs = (pid_seqs - means) / stds
        
        pid_pids_mapped = pids_mapped[pid_mask]
        pid_targets = np.column_stack([y_all[t].values[pid_mask] for t in TARGET_COLS])
        
        t0 = time.time()
        for loo_idx in range(n_pid):
            # Train on all except loo_idx
            train_mask = np.ones(n_pid, dtype=bool)
            train_mask[loo_idx] = False
            
            train_seqs = pid_seqs[train_mask]
            train_pids = pid_pids_mapped[train_mask]
            train_targets = pid_targets[train_mask]
            
            val_seq = pid_seqs[loo_idx:loo_idx+1]
            val_pid = pid_pids_mapped[loo_idx:loo_idx+1]
            val_target = pid_targets[loo_idx:loo_idx+1]
            
            seed_preds = []
            for seed in range(n_seeds):
                torch.manual_seed(seed * 42)
                np.random.seed(seed * 42)
                
                model = TemporalCNN(
                    n_channels=n_channels,
                    n_pids=len(pid_unique),
                    hidden_dim=64,
                    n_targets=3
                ).to(DEVICE)
                
                train_ds = ShotDataset(train_seqs, train_pids, 
                                       {t: train_targets[:, i] for i, t in enumerate(TARGET_COLS)})
                train_loader = DataLoader(train_ds, batch_size=min(32, n_pid-1), shuffle=True)
                
                val_data = (
                    torch.FloatTensor(val_seq),
                    torch.LongTensor(val_pid),
                    val_target
                )
                
                train_model(model, train_loader, val_data, epochs=epochs, lr=lr, patience=40)
                
                model.eval()
                with torch.no_grad():
                    vx = torch.FloatTensor(val_seq).to(DEVICE)
                    vpid = torch.LongTensor(val_pid).to(DEVICE)
                    pred = model(vx, vpid).cpu().numpy()[0]
                    seed_preds.append(pred)
            
            avg_pred = np.mean(seed_preds, axis=0)
            global_idx = pid_indices[loo_idx]
            for i, t in enumerate(TARGET_COLS):
                oof_preds[t][global_idx] = avg_pred[i]
        
        elapsed = time.time() - t0
        print(f"{elapsed:.0f}s")
    
    # Compute metrics
    results = {}
    for t in TARGET_COLS:
        valid = ~np.isnan(oof_preds[t])
        results[t] = compute_lb_metric(y_all[t].values[valid], oof_preds[t][valid], t)
    results["AVERAGE"] = np.mean([results[t] for t in TARGET_COLS])
    
    return results, oof_preds


# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  v18: TEMPORAL SEQUENCE MODEL")
    print("=" * 70)
    
    # Load sequences
    print("\n[1/3] Loading raw sequences...")
    train_df, train_seqs, train_lens = load_sequences("train.csv")
    test_df, test_seqs, test_lens = load_sequences("test.csv")
    
    pids = train_df["participant_id"].values
    test_pids = test_df["participant_id"].values
    y_all = train_df[TARGET_COLS]
    
    print(f"  Train: {train_seqs.shape} ({train_seqs.shape[1]} frames × {train_seqs.shape[2]} channels)")
    print(f"  Test:  {test_seqs.shape}")
    print(f"  Avg sequence length: {train_lens.mean():.0f} frames")
    
    # Run LOO-CV
    print("\n[2/3] Running LOO-CV...")
    t0 = time.time()
    results, oof_preds = loocv_temporal(train_seqs, pids, y_all, n_seeds=3, epochs=150, lr=5e-4)
    elapsed = time.time() - t0
    
    print(f"\n  Results (took {elapsed:.0f}s):")
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {results[t]:.6f}")
    print(f"    {'AVERAGE':12s}: sMSE = {results['AVERAGE']:.6f}")
    
    print(f"\n  Comparison:")
    print(f"    v13 XGB LB:     0.008043")
    print(f"    v18 1D-CNN:     {results['AVERAGE']:.6f}")
    print(f"    Top-3 LB:       0.006774")
    
    # Blend CNN with XGB predictions
    print("\n[3/3] Generating submissions...")
    
    # Train final models on full data per PID
    pid_unique = sorted(np.unique(pids))
    pid_map = {p: i for i, p in enumerate(pid_unique)}
    
    test_preds = {t: np.zeros(len(test_df)) for t in TARGET_COLS}
    n_channels = train_seqs.shape[2]
    
    for pid in pid_unique:
        train_mask = pids == pid
        test_mask = test_pids == pid
        
        if not np.any(test_mask):
            continue
        
        # Normalize
        pid_train = train_seqs[train_mask].copy()
        pid_test = test_seqs[test_mask].copy()
        
        means = pid_train.reshape(-1, n_channels).mean(axis=0)
        stds = pid_train.reshape(-1, n_channels).std(axis=0)
        stds[stds < 1e-8] = 1.0
        pid_train = (pid_train - means) / stds
        pid_test = (pid_test - means) / stds
        
        pids_mapped_train = np.array([pid_map[p] for p in pids[train_mask]])
        pids_mapped_test = np.array([pid_map[p] for p in test_pids[test_mask]])
        
        train_targets = np.column_stack([y_all[t].values[train_mask] for t in TARGET_COLS])
        
        # Train multiple seeds and average
        test_seed_preds = []
        for seed in range(5):
            torch.manual_seed(seed * 42)
            np.random.seed(seed * 42)
            
            model = TemporalCNN(
                n_channels=n_channels, n_pids=len(pid_unique),
                hidden_dim=64, n_targets=3
            ).to(DEVICE)
            
            train_ds = ShotDataset(pid_train, pids_mapped_train,
                                   {t: train_targets[:, i] for i, t in enumerate(TARGET_COLS)})
            train_loader = DataLoader(train_ds, batch_size=min(32, len(pid_train)), shuffle=True)
            
            train_model(model, train_loader, None, epochs=200, lr=5e-4, patience=999)
            
            model.eval()
            with torch.no_grad():
                tx = torch.FloatTensor(pid_test).to(DEVICE)
                tpid = torch.LongTensor(pids_mapped_test).to(DEVICE)
                pred = model(tx, tpid).cpu().numpy()
                test_seed_preds.append(pred)
        
        avg = np.mean(test_seed_preds, axis=0)
        for i, t in enumerate(TARGET_COLS):
            test_preds[t][test_mask] = avg[:, i]
    
    # Save CNN-only submission
    sub = test_df[["id"]].copy()
    for t in TARGET_COLS:
        lo, hi = SCALER_INFO[t]
        sub[f"scaled_{t}"] = np.clip((test_preds[t] - lo) / (hi - lo), 0, 1)
    sub.to_csv("submission_v18_cnn.csv", index=False)
    print("  ✓ submission_v18_cnn.csv")
    
    # Blend with v13
    v13_path = "submission_v13_biomechanics.csv"
    if os.path.exists(v13_path):
        v13_sub = pd.read_csv(v13_path)
        for w in [0.2, 0.3, 0.5]:
            blend = v13_sub.copy()
            for t in ["scaled_angle", "scaled_depth", "scaled_left_right"]:
                blend[t] = w * sub[t] + (1-w) * v13_sub[t]
            fname = f"submission_v18_v13blend{int(w*100)}.csv"
            blend.to_csv(fname, index=False)
            print(f"  ✓ {fname}")


t_start = time.time()
main()
elapsed = time.time() - t_start
print(f"\n{'='*70}")
print(f"  Completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
print(f"{'='*70}")
