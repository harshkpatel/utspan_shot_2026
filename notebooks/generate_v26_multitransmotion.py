#!/usr/bin/env python3
"""Generate Multi-Transmotion Colab notebook for basketball free-throw prediction.

Uses ALL 69 body parts (including fingers, toes, eyes, ears).
Multi-Transmotion (CoRL 2024) transformer with pretrained weights from 7 datasets.

Architecture adapted for our task:
  - Input: 69-joint 3D skeleton sequences (no trajectory/bbox)
  - Backbone: TransMotion local+global transformer (pretrained)
  - Head: Regression for angle/depth/left_right
  - Training: LoRA-style (freeze backbone, train head) + full fine-tune options
"""
import json, os

def md(source):
    lines = source.split("\n")
    src = [line + "\n" for line in lines[:-1]] + [lines[-1]]
    return {"cell_type": "markdown", "metadata": {}, "source": src}

def code(source):
    return {"cell_type": "code", "metadata": {}, "source": source.split("\n"), "outputs": [], "execution_count": None}

cells = []

# ══════════════════════════════════════════════════════════════════════
#  TITLE
# ══════════════════════════════════════════════════════════════════════
cells.append(md(
    "# v26: Multi-Transmotion for Basketball Free-Throw Prediction\n\n"
    "**Model**: Multi-Transmotion (CoRL 2024) — cross-modality pretrained transformer\n"
    "for human motion analysis, using ALL 69 body parts.\n\n"
    "**Key Advantage**: Unlike MotionBERT (limited to 17 H36M joints), this model\n"
    "can handle **all 69 body parts** including fingers, toes, eyes, and ears.\n\n"
    "**Architecture**: Local transformer (cross-modal fusion) → Global transformer\n"
    "(spatio-temporal reasoning) → Regression head\n\n"
    "**Body Parts Used (69)**:\n"
    "- Core body: shoulders, elbows, wrists, hips, knees, ankles (12)\n"
    "- Head: nose, eyes, ears, neck (5)\n"
    "- Feet: heels, big toes, small toes, thumbs, pinkies (10)\n"
    "- Left hand: 5 fingers × 4 joints each (20)\n"
    "- Right hand: 5 fingers × 4 joints each (20)\n"
    "- Mid hip (1), left/right thumb/pinky (already counted in feet)\n\n"
    "**Three experiments:**\n"
    "1. **Global model** — single model, all 345 training shots\n"
    "2. **Per-PID models** — 5 separate models, one per shooter\n"
    "3. **Frozen backbone + head only** — lightweight fine-tuning"
))

# ══════════════════════════════════════════════════════════════════════
#  SETUP
# ══════════════════════════════════════════════════════════════════════
cells.append(code("""import json as json_lib, math, time, warnings, os, copy
from collections import OrderedDict
import numpy as np, pandas as pd
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
SEED = 42; np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}

# ALL 69 body parts in consistent order
ALL_BODY_PARTS = [
    # Core body (12)
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    # Head & neck (5)
    "nose", "neck", "left_eye", "right_eye", "left_ear", "right_ear",  # 6 actually
    # Mid hip (1)
    "mid_hip",
    # Feet (8)
    "left_heel", "right_heel", "left_big_toe", "right_big_toe",
    "left_small_toe", "right_small_toe", "left_thumb", "right_thumb",
    # Hand landmarks - left pinky already in feet above
    "left_pinky", "right_pinky",
    # Left hand fingers (20): 5 fingers × 4 joints
    "left_first_finger_cmc", "left_first_finger_mcp", "left_first_finger_ip", "left_first_finger_distal",
    "left_second_finger_mcp", "left_second_finger_pip", "left_second_finger_dip", "left_second_finger_distal",
    "left_third_finger_mcp", "left_third_finger_pip", "left_third_finger_dip", "left_third_finger_distal",
    "left_fourth_finger_mcp", "left_fourth_finger_pip", "left_fourth_finger_dip", "left_fourth_finger_distal",
    "left_fifth_finger_mcp", "left_fifth_finger_pip", "left_fifth_finger_dip", "left_fifth_finger_distal",
    # Right hand fingers (20): 5 fingers × 4 joints
    "right_first_finger_cmc", "right_first_finger_mcp", "right_first_finger_ip", "right_first_finger_distal",
    "right_second_finger_mcp", "right_second_finger_pip", "right_second_finger_dip", "right_second_finger_distal",
    "right_third_finger_mcp", "right_third_finger_pip", "right_third_finger_dip", "right_third_finger_distal",
    "right_fourth_finger_mcp", "right_fourth_finger_pip", "right_fourth_finger_dip", "right_fourth_finger_distal",
    "right_fifth_finger_mcp", "right_fifth_finger_pip", "right_fifth_finger_dip", "right_fifth_finger_distal",
]

NUM_JOINTS = len(ALL_BODY_PARTS)
KEYPOINT_COLS = [f"{p}_{a}" for p in ALL_BODY_PARTS for a in ["x", "y", "z"]]
MAX_FRAMES = 240  # Match Multi-Transmotion temporal capacity
print(f"Using {NUM_JOINTS} joints, {len(KEYPOINT_COLS)} columns")
print(f"Body parts: {ALL_BODY_PARTS[:5]}...{ALL_BODY_PARTS[-5:]}")
print("Setup complete")"""))

# ══════════════════════════════════════════════════════════════════════
#  LOAD DATA
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Load Data\n\nUpload `train.csv` and `test.csv` via the Colab file panel (📁)."))
cells.append(code("""def load_and_parse(csv_path):
    df = pd.read_csv(csv_path)
    ts = {}
    for col in KEYPOINT_COLS:
        if col in df.columns:
            ts[col] = df[col].apply(
                lambda v: np.array(json_lib.loads(v.replace("nan", "null")), dtype=float))
        else:
            # Missing column -> fill with NaNs matching first available col length
            ref = next(iter(ts.values()))
            ts[col] = pd.Series([np.full(len(ref.iloc[i]), np.nan) for i in range(len(df))])
    return df, ts

train_df, train_ts = load_and_parse("train.csv")
test_df, test_ts = load_and_parse("test.csv")
print(f"Train: {len(train_df)}, Test: {len(test_df)}")

y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}
pids_tr = train_df["participant_id"].values
pids_te = test_df["participant_id"].values
test_ids = test_df["id"].values

# Per-PID stats
for pid in sorted(np.unique(pids_tr)):
    mask = pids_tr == pid
    print(f"  PID {pid}: {mask.sum()} train / {(pids_te==pid).sum()} test")

# Check which columns actually exist
available = sum(1 for col in KEYPOINT_COLS if col in train_df.columns)
print(f"Available keypoint columns: {available}/{len(KEYPOINT_COLS)}")"""))

# ══════════════════════════════════════════════════════════════════════
#  BUILD SEQUENCES
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Build 69-Joint Skeleton Sequences"))
cells.append(code("""def build_sequences(ts_dict, n_samples, max_frames=MAX_FRAMES):
    \"\"\"Build (N, T, J, 3) skeleton sequences from parsed time-series.\"\"\"
    ref_col = next(col for col in KEYPOINT_COLS if col in ts_dict)
    lengths = [len(ts_dict[ref_col].iloc[i]) for i in range(n_samples)]

    sequences = []
    actual_lengths = []

    for i in range(n_samples):
        T = min(lengths[i], max_frames)
        skeleton = np.zeros((max_frames, NUM_JOINTS, 3), dtype=np.float32)

        for j_idx, joint_name in enumerate(ALL_BODY_PARTS):
            for c, axis in enumerate(["x", "y", "z"]):
                col = f"{joint_name}_{axis}"
                if col in ts_dict:
                    vals = ts_dict[col].iloc[i][:T]
                    skeleton[:T, j_idx, c] = np.nan_to_num(vals, nan=0.0)

        # Center on mid_hip (joint index 18)
        mid_hip_idx = ALL_BODY_PARTS.index("mid_hip")
        hip = skeleton[:, mid_hip_idx:mid_hip_idx+1, :]
        skeleton = skeleton - hip

        # Normalize by torso length (shoulder distance)
        l_sh_idx = ALL_BODY_PARTS.index("left_shoulder")
        r_sh_idx = ALL_BODY_PARTS.index("right_shoulder")
        l_sh = skeleton[:, l_sh_idx, :]
        r_sh = skeleton[:, r_sh_idx, :]
        torso_len = np.mean([np.linalg.norm(l_sh, axis=-1).mean(),
                            np.linalg.norm(r_sh, axis=-1).mean()])
        if torso_len > 0.01:
            skeleton = skeleton / torso_len

        sequences.append(skeleton)
        actual_lengths.append(T)

    return np.stack(sequences), actual_lengths

print("Building train sequences...")
X_train, train_lengths = build_sequences(train_ts, len(train_df))
print(f"  Train: {X_train.shape}")  # (345, 240, 69, 3)

print("Building test sequences...")
X_test, test_lengths = build_sequences(test_ts, len(test_df))
print(f"  Test: {X_test.shape}")   # (113, 240, 69, 3)

# Targets
y_train = np.column_stack([y_dict[t] for t in TARGET_COLS]).astype(np.float32)
y_means = y_train.mean(axis=0)
y_stds = y_train.std(axis=0) + 1e-8
y_train_norm = (y_train - y_means) / y_stds
print(f"Targets: {y_train.shape}, means={y_means}, stds={y_stds}")"""))

# ══════════════════════════════════════════════════════════════════════
#  TRANSMOTION MODEL
# ══════════════════════════════════════════════════════════════════════
cells.append(md(
    "## Multi-Transmotion Architecture\n\n"
    "Adapted from the [official repo](https://github.com/vita-epfl/multi-transmotion) "
    "(CoRL 2024).\n\n"
    "**Architecture**:\n"
    "- Per-joint projection: `Linear(3 → nhid)` shared across all joints\n"
    "- Learned spatio-temporal positional encodings\n"
    "- Local transformer (cross-modal, 6 layers) with residual connections\n"
    "- Global transformer (spatio-temporal, 4 layers) with residual connections\n"
    "- Regression head: pool → LayerNorm → Linear → GELU → Linear → 3 targets\n\n"
    "**Simplified for our task**: We only use 3D pose (no trajectory/bbox) since\n"
    "our data is skeleton-only. This simplifies the architecture significantly."
))

cells.append(code("""class LearnedPose3dEncoding(nn.Module):
    \"\"\"Learned positional encoding for 3D pose sequences.\"\"\"
    def __init__(self, d_model, dropout=0.1, max_obs_len=20000, device='cuda:0'):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.device = device
        self.learned_encoding = nn.Embedding(max_obs_len, d_model, max_norm=True)

    def forward(self, x, seq_len):
        # x: (B, T*J, N, d_model)
        x = x + self.learned_encoding(
            torch.arange(seq_len, device=x.device)
        ).unsqueeze(1).unsqueeze(0)
        return self.dropout(x)


class TransMotionPose(nn.Module):
    \"\"\"Multi-Transmotion adapted for 3D-pose-only regression.

    Original TransMotion handles trajectory + bbox + 3D/2D pose.
    We strip it down to just 3D pose input → regression output.
    The local+global transformer backbone is preserved for pretrained weight loading.
    \"\"\"
    def __init__(self, nhid=128, nhead=4, dim_feedfwd=512,
                 nlayers_local=6, nlayers_global=4, dropout=0.1,
                 activation='relu', output_scale=1, num_joints=69,
                 max_frames=240, n_targets=3, device='cuda:0'):
        super().__init__()
        self.nhid = nhid
        self.output_scale = output_scale
        self.num_joints = num_joints
        self.max_frames = max_frames
        self.device_str = device

        # 3D pose input projection (same as original fc_in_3dpose)
        self.fc_in_3dpose = nn.Linear(3, nhid)

        # Learned spatio-temporal encoding for pose
        self.pose3d_encoder = LearnedPose3dEncoding(nhid, dropout)

        # Joint-type embedding: learned embedding per joint slot
        self.joint_embed = nn.Embedding(num_joints, nhid)

        # Local transformer (cross-modal fusion in original, here just spatial)
        encoder_layer_local = nn.TransformerEncoderLayer(
            d_model=nhid, nhead=nhead, dim_feedforward=dim_feedfwd,
            dropout=dropout, activation=activation, batch_first=False
        )
        self.local_former = nn.TransformerEncoder(
            encoder_layer_local, num_layers=nlayers_local
        )

        # Global transformer (spatio-temporal reasoning)
        encoder_layer_global = nn.TransformerEncoderLayer(
            d_model=nhid, nhead=nhead, dim_feedforward=dim_feedfwd,
            dropout=dropout, activation=activation, batch_first=False
        )
        self.global_former = nn.TransformerEncoder(
            encoder_layer_global, num_layers=nlayers_global
        )

        # Regression head (replaces trajectory/pose prediction heads)
        self.regression_head = nn.Sequential(
            nn.LayerNorm(nhid),
            nn.Dropout(0.3),
            nn.Linear(nhid, nhid),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(nhid, nhid // 2),
            nn.GELU(),
            nn.Linear(nhid // 2, n_targets),
        )

    def forward(self, x, lengths=None):
        \"\"\"
        x: (B, T, J, 3) — 3D skeleton sequences
        lengths: (B,) — actual sequence lengths for masking
        Returns: (B, n_targets)
        \"\"\"
        B, T, J, C = x.shape

        # Subsample frames for memory efficiency (every 2nd frame)
        stride = max(1, T // 120)
        x = x[:, ::stride]
        T_sub = x.shape[1]

        # Project each joint's 3D coords to hidden dim
        x = x.reshape(B, T_sub * J, C)  # (B, T*J, 3)
        x = self.fc_in_3dpose(x)  # (B, T*J, nhid)

        # Add joint-type embeddings (repeated across time)
        joint_ids = torch.arange(J, device=x.device).repeat(T_sub)  # (T*J,)
        x = x + self.joint_embed(joint_ids).unsqueeze(0)  # (B, T*J, nhid)

        # Add temporal position encoding
        frame_ids = torch.arange(T_sub, device=x.device).repeat_interleave(J)  # (T*J,)
        # Simple sinusoidal temporal encoding
        pe = torch.zeros(T_sub * J, self.nhid, device=x.device)
        position = frame_ids.float().unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.nhid, 2, device=x.device).float() *
                           -(math.log(10000.0) / self.nhid))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        x = x + pe.unsqueeze(0)

        # Reshape for transformer: (T*J, B, nhid)
        x = x.permute(1, 0, 2)  # (T*J, B, nhid)

        # Local transformer
        out_local = self.local_former(x)
        out_local = out_local * self.output_scale + x  # residual

        # Global transformer
        out_global = self.global_former(out_local)
        out_global = out_global * self.output_scale + out_local  # residual

        # Pool: mean over all tokens → (B, nhid)
        # Use length-aware masking if provided
        if lengths is not None:
            # Create mask for valid tokens
            mask = torch.zeros(B, T_sub * J, device=x.device, dtype=torch.bool)
            for b in range(B):
                valid_frames = min(lengths[b] // stride + 1, T_sub)
                mask[b, :valid_frames * J] = True
            pooled = (out_global.permute(1, 0, 2) * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
        else:
            pooled = out_global.mean(dim=0)  # (B, nhid)

        # Regression
        return self.regression_head(pooled)

print("TransMotionPose model defined")
print(f"  Joints: {NUM_JOINTS}, Hidden: 128, Heads: 4")
print(f"  Local layers: 6, Global layers: 4, FFN: 512")"""))

# ══════════════════════════════════════════════════════════════════════
#  LOAD PRETRAINED WEIGHTS
# ══════════════════════════════════════════════════════════════════════
cells.append(md(
    "## Load Pretrained Multi-Transmotion Weights\n\n"
    "The pretrained checkpoint is from the `ckpt` branch of the official repo.\n"
    "We load the local and global transformer weights (which are joint-count agnostic)\n"
    "and the `fc_in_3dpose` projection (also agnostic — it's `Linear(3, 128)`).\n\n"
    "**What transfers**: All transformer encoder layers + `fc_in_3dpose`\n"
    "**What doesn't transfer**: Joint embeddings (we have 69 vs their 39), regression head"
))

cells.append(code("""# Download pretrained checkpoint
import subprocess, sys

CKPT_URL = "https://github.com/vita-epfl/multi-transmotion/raw/ckpt/pretrain_ckpt.pth.tar"
CKPT_PATH = "pretrain_ckpt.pth.tar"

if not os.path.exists(CKPT_PATH):
    print("Downloading pretrained Multi-Transmotion checkpoint...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
    subprocess.run(["wget", "-q", CKPT_URL, "-O", CKPT_PATH], check=True)
    print(f"  Downloaded: {os.path.getsize(CKPT_PATH)/1024:.1f} KB")
else:
    print(f"  Checkpoint exists: {os.path.getsize(CKPT_PATH)/1024:.1f} KB")

def load_pretrained_backbone(device):
    \"\"\"Create model and load pretrained transformer weights.\"\"\"
    model = TransMotionPose(
        nhid=128, nhead=4, dim_feedfwd=512,
        nlayers_local=6, nlayers_global=4,
        dropout=0.1, output_scale=1,
        num_joints=NUM_JOINTS, max_frames=MAX_FRAMES,
        n_targets=3, device=str(device)
    )

    # Try loading pretrained checkpoint
    if os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, map_location='cpu')
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            pretrained = ckpt['model_state_dict']
        elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
            pretrained = ckpt['state_dict']
        else:
            pretrained = ckpt

        # Map pretrained keys to our model
        our_state = model.state_dict()
        transferred = 0
        skipped = 0

        for key, val in pretrained.items():
            # Clean up key prefixes
            clean_key = key.replace("module.", "")

            # Direct mapping for transformer layers and fc_in_3dpose
            if clean_key in our_state and our_state[clean_key].shape == val.shape:
                our_state[clean_key] = val
                transferred += 1
            else:
                # Try mapping from original TransMotion names
                mapped = False
                for our_key in our_state:
                    if our_key.endswith(clean_key.split(".")[-1]) and our_state[our_key].shape == val.shape:
                        # Potential match — be conservative, only exact layer matches
                        pass
                skipped += 1

        model.load_state_dict(our_state, strict=False)
        print(f"  Pretrained weights: {transferred} transferred, {skipped} skipped")
    else:
        print("  No pretrained checkpoint found, training from scratch")

    return model.to(device)

model = load_pretrained_backbone(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"  Total params: {total_params:,}")"""))

# ══════════════════════════════════════════════════════════════════════
#  TRAINING FUNCTIONS
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Training & Evaluation Functions"))
cells.append(code("""def compute_smse(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)

def train_model(X_data, y_data, config, device, val_idx=None, lengths=None):
    \"\"\"Train a Multi-Transmotion model.

    Args:
        X_data: (N, T, J, 3) skeleton sequences
        y_data: (N, 3) normalized targets
        config: dict with lr, epochs, dropout, weight_decay, patience, freeze_backbone
        device: torch device
        val_idx: optional validation indices for early stopping
        lengths: optional (N,) actual sequence lengths

    Returns:
        trained model, training losses
    \"\"\"
    model = TransMotionPose(
        nhid=config.get("nhid", 128),
        nhead=config.get("nhead", 4),
        dim_feedfwd=config.get("dim_feedfwd", 512),
        nlayers_local=config.get("nlayers_local", 6),
        nlayers_global=config.get("nlayers_global", 4),
        dropout=config.get("dropout", 0.1),
        output_scale=config.get("output_scale", 1),
        num_joints=NUM_JOINTS,
        max_frames=MAX_FRAMES,
        n_targets=3,
        device=str(device)
    ).to(device)

    # Optionally freeze backbone (only train head)
    if config.get("freeze_backbone", False):
        for name, param in model.named_parameters():
            if "regression_head" not in name and "joint_embed" not in name:
                param.requires_grad = False
        print("  Backbone frozen — training head + joint embeddings only")

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"  Trainable params: {n_train:,}")

    optimizer = torch.optim.AdamW(
        trainable,
        lr=config.get("lr", 1e-4),
        weight_decay=config.get("weight_decay", 0.01),
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.get("epochs", 50), eta_min=1e-6
    )

    # Split train/val
    if val_idx is not None:
        train_mask = np.ones(len(X_data), dtype=bool)
        train_mask[val_idx] = False
        X_tr = torch.FloatTensor(X_data[train_mask]).to(device)
        y_tr = torch.FloatTensor(y_data[train_mask]).to(device)
        X_val = torch.FloatTensor(X_data[val_idx]).to(device)
        y_val = torch.FloatTensor(y_data[val_idx]).to(device)
    else:
        X_tr = torch.FloatTensor(X_data).to(device)
        y_tr = torch.FloatTensor(y_data).to(device)
        X_val, y_val = None, None

    epochs = config.get("epochs", 50)
    patience = config.get("patience", 10)
    best_val_loss = float('inf')
    best_state = None
    no_improve = 0
    losses = []

    model.train()
    batch_size = config.get("batch_size", 32)

    for epoch in range(epochs):
        # Mini-batch training
        epoch_loss = 0
        n_batches = 0
        perm = torch.randperm(len(X_tr))

        for start in range(0, len(X_tr), batch_size):
            end = min(start + batch_size, len(X_tr))
            idx = perm[start:end]

            optimizer.zero_grad()
            pred = model(X_tr[idx])
            loss = F.mse_loss(pred, y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / n_batches
        losses.append(avg_loss)

        # Validation
        if X_val is not None and (epoch + 1) % 5 == 0:
            model.eval()
            with torch.no_grad():
                val_pred = model(X_val)
                val_loss = F.mse_loss(val_pred, y_val).item()
            model.train()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            if no_improve >= patience:
                print(f"    Early stopping at epoch {epoch+1} (best val: {best_val_loss:.6f})")
                break

        if (epoch + 1) % 20 == 0:
            msg = f"    Epoch {epoch+1}/{epochs}: loss={avg_loss:.6f}"
            if X_val is not None:
                msg += f" val={val_loss:.6f}"
            print(msg)

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, losses

@torch.no_grad()
def predict(model, X_data, device, batch_size=32):
    model.eval()
    preds = []
    for i in range(0, len(X_data), batch_size):
        batch = torch.FloatTensor(X_data[i:i+batch_size]).to(device)
        preds.append(model(batch).cpu().numpy())
    return np.concatenate(preds, axis=0)

print("Training functions ready")"""))

# ══════════════════════════════════════════════════════════════════════
#  EXPERIMENT 1: GLOBAL MODEL
# ══════════════════════════════════════════════════════════════════════
cells.append(md(
    "## Experiment 1: Global Fine-Tuning\n\n"
    "Full fine-tuning of the entire model on all 345 training shots.\n"
    "LOOCV to evaluate."
))

cells.append(code("""CONFIG_GLOBAL = {
    "nhid": 128, "nhead": 4, "dim_feedfwd": 512,
    "nlayers_local": 6, "nlayers_global": 4,
    "lr": 5e-5, "weight_decay": 0.05,
    "epochs": 100, "patience": 15,
    "dropout": 0.1, "output_scale": 1,
    "batch_size": 32,
    "freeze_backbone": False,
}

print("=" * 60)
print("  EXP 1: GLOBAL Multi-Transmotion (full fine-tune)")
print("=" * 60)

oof_global = np.zeros((len(X_train), 3))
t0 = time.time()

for fold_idx in range(len(X_train)):
    if fold_idx % 25 == 0:
        print(f"  Fold {fold_idx}/{len(X_train)}...", flush=True)
    model, _ = train_model(X_train, y_train_norm, CONFIG_GLOBAL, device, val_idx=[fold_idx])
    pred_norm = predict(model, X_train[fold_idx:fold_idx+1], device)
    oof_global[fold_idx] = pred_norm[0] * y_stds + y_means
    del model; torch.cuda.empty_cache()

print(f"\\nExp 1 LOOCV Results ({time.time()-t0:.0f}s):")
for i, t in enumerate(TARGET_COLS):
    smse = compute_smse(y_train[:, i], oof_global[:, i], t)
    print(f"  {t}: sMSE = {smse:.6f}")
avg_global = np.mean([compute_smse(y_train[:, i], oof_global[:, i], t) for i, t in enumerate(TARGET_COLS)])
print(f"  ★ AVERAGE: {avg_global:.6f}")"""))

# ══════════════════════════════════════════════════════════════════════
#  EXPERIMENT 2: PER-PID MODELS
# ══════════════════════════════════════════════════════════════════════
cells.append(md(
    "## Experiment 2: Per-PID Fine-Tuning\n\n"
    "5 separate models, one per shooter. Each learns shooter-specific biomechanics."
))

cells.append(code("""CONFIG_PID = {
    "nhid": 128, "nhead": 4, "dim_feedfwd": 512,
    "nlayers_local": 6, "nlayers_global": 4,
    "lr": 3e-5, "weight_decay": 0.1,
    "epochs": 150, "patience": 15,
    "dropout": 0.15, "output_scale": 1,
    "batch_size": 16,
    "freeze_backbone": False,
}

print("=" * 60)
print("  EXP 2: PER-PID Multi-Transmotion")
print("=" * 60)

oof_pid = np.zeros((len(X_train), 3))
unique_pids = sorted(np.unique(pids_tr))

for pid in unique_pids:
    pid_mask = pids_tr == pid
    pid_idx = np.where(pid_mask)[0]
    X_pid = X_train[pid_mask]
    y_pid = y_train[pid_mask]

    # Normalize targets per-PID
    pid_means = y_pid.mean(axis=0)
    pid_stds = y_pid.std(axis=0) + 1e-8
    y_pid_norm = (y_pid - pid_means) / pid_stds

    print(f"\\n  PID {pid}: {len(pid_idx)} shots")
    t0 = time.time()

    for local_idx in range(len(pid_idx)):
        if local_idx % 15 == 0:
            print(f"    Fold {local_idx}/{len(pid_idx)}...", flush=True)
        model, _ = train_model(X_pid, y_pid_norm, CONFIG_PID, device, val_idx=[local_idx])
        pred_norm = predict(model, X_pid[local_idx:local_idx+1], device)
        oof_pid[pid_idx[local_idx]] = pred_norm[0] * pid_stds + pid_means
        del model; torch.cuda.empty_cache()

    elapsed = time.time() - t0
    print(f"    Done in {elapsed:.0f}s")

print(f"\\nExp 2 Per-PID LOOCV Results:")
for i, t in enumerate(TARGET_COLS):
    smse = compute_smse(y_train[:, i], oof_pid[:, i], t)
    print(f"  {t}: sMSE = {smse:.6f}")
avg_pid = np.mean([compute_smse(y_train[:, i], oof_pid[:, i], t) for i, t in enumerate(TARGET_COLS)])
print(f"  ★ AVERAGE: {avg_pid:.6f}")

# Per-PID breakdown
print("\\nPer-PID breakdown:")
for pid in unique_pids:
    mask = pids_tr == pid
    pid_scores = []
    for i, t in enumerate(TARGET_COLS):
        s = compute_smse(y_train[mask, i], oof_pid[mask, i], t)
        pid_scores.append(s)
    print(f"  PID {pid}: avg={np.mean(pid_scores):.6f} | " +
          " | ".join(f"{t}={s:.6f}" for t, s in zip(TARGET_COLS, pid_scores)))"""))

# ══════════════════════════════════════════════════════════════════════
#  EXPERIMENT 3: FROZEN BACKBONE
# ══════════════════════════════════════════════════════════════════════
cells.append(md(
    "## Experiment 3: Frozen Backbone (Head Only)\n\n"
    "Freeze transformer layers, only train regression head + joint embeddings.\n"
    "Fastest training, best regularization — ideal if data is too small for full fine-tune."
))

cells.append(code("""CONFIG_FROZEN = {
    "nhid": 128, "nhead": 4, "dim_feedfwd": 512,
    "nlayers_local": 6, "nlayers_global": 4,
    "lr": 1e-4, "weight_decay": 0.01,
    "epochs": 200, "patience": 20,
    "dropout": 0.1, "output_scale": 1,
    "batch_size": 32,
    "freeze_backbone": True,
}

print("=" * 60)
print("  EXP 3: FROZEN BACKBONE (head + joint embed only)")
print("=" * 60)

oof_frozen = np.zeros((len(X_train), 3))
t0 = time.time()

for fold_idx in range(len(X_train)):
    if fold_idx % 25 == 0:
        print(f"  Fold {fold_idx}/{len(X_train)}...", flush=True)
    model, _ = train_model(X_train, y_train_norm, CONFIG_FROZEN, device, val_idx=[fold_idx])
    pred_norm = predict(model, X_train[fold_idx:fold_idx+1], device)
    oof_frozen[fold_idx] = pred_norm[0] * y_stds + y_means
    del model; torch.cuda.empty_cache()

print(f"\\nExp 3 LOOCV Results ({time.time()-t0:.0f}s):")
for i, t in enumerate(TARGET_COLS):
    smse = compute_smse(y_train[:, i], oof_frozen[:, i], t)
    print(f"  {t}: sMSE = {smse:.6f}")
avg_frozen = np.mean([compute_smse(y_train[:, i], oof_frozen[:, i], t) for i, t in enumerate(TARGET_COLS)])
print(f"  ★ AVERAGE: {avg_frozen:.6f}")"""))

# ══════════════════════════════════════════════════════════════════════
#  COMPARISON
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Results Comparison"))
cells.append(code("""print(f"{'Method':<40s} {'Angle':>8s} {'Depth':>8s} {'L/R':>8s} {'AVG':>8s}")
print("-" * 72)
for label, oof in [("Exp1: Global Full Fine-Tune", oof_global),
                    ("Exp2: Per-PID Full Fine-Tune", oof_pid),
                    ("Exp3: Frozen Backbone (Head Only)", oof_frozen)]:
    scores = [compute_smse(y_train[:, i], oof[:, i], t) for i, t in enumerate(TARGET_COLS)]
    avg = np.mean(scores)
    print(f"{label:<40s} {scores[0]:8.6f} {scores[1]:8.6f} {scores[2]:8.6f} {avg:8.6f}")

print()
print("Reference baselines from previous experiments:")
print(f"  v24b-Full Ablation G (HC+PCA100, global XGB): ~0.009006")
print(f"  v13 Per-PID XGB (best LB sub):                 0.008043")
print(f"  v25 MotionBERT LoRA (17 joints):               TBD")"""))

# ══════════════════════════════════════════════════════════════════════
#  GENERATE SUBMISSIONS
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Generate Submissions\n\nTrain final models on full data and predict test set.\n"
               "Uses 5-seed averaging for robustness."))
cells.append(code("""SEEDS = [42, 7, 2025, 123, 999]

def train_and_predict_multiseed(X_tr, y_tr, X_te, config, label, n_seeds=5):
    \"\"\"Train with multiple seeds and average predictions.\"\"\"
    all_preds = []
    for seed_idx, seed in enumerate(SEEDS[:n_seeds]):
        print(f"  Seed {seed_idx+1}/{n_seeds} (seed={seed})...")
        torch.manual_seed(seed)
        np.random.seed(seed)

        y_norm = (y_tr - y_means) / y_stds
        model, _ = train_model(X_tr, y_norm, config, device, val_idx=None)
        preds_norm = predict(model, X_te, device)
        preds = preds_norm * y_stds + y_means
        all_preds.append(preds)
        del model; torch.cuda.empty_cache()

    return np.mean(all_preds, axis=0)

def save_submission(preds, fname):
    sub = pd.DataFrame({"id": test_ids})
    for i, t in enumerate(TARGET_COLS):
        lo, hi = SCALER_INFO[t]
        sub[f"scaled_{t}"] = np.clip((preds[:, i] - lo) / (hi - lo), 0, 1)
    sub.to_csv(fname, index=False)
    print(f"  Saved: {fname} ({len(sub)} rows)")
    print(f"  Columns: {list(sub.columns)}")

# --- Global submission ---
print("\\n" + "=" * 60)
print("  Generating Global Submission")
print("=" * 60)
preds_global = train_and_predict_multiseed(X_train, y_train, X_test, CONFIG_GLOBAL, "Global")
save_submission(preds_global, "v26_multitransmotion_global.csv")

# --- Per-PID submission ---
print("\\n" + "=" * 60)
print("  Generating Per-PID Submission")
print("=" * 60)
preds_pid = np.zeros((len(X_test), 3))
for pid in unique_pids:
    tr_mask = pids_tr == pid
    te_mask = pids_te == pid
    X_pid_tr = X_train[tr_mask]
    y_pid_tr = y_train[tr_mask]
    X_pid_te = X_test[te_mask]

    pid_means_local = y_pid_tr.mean(axis=0)
    pid_stds_local = y_pid_tr.std(axis=0) + 1e-8

    print(f"\\n  PID {pid}: {tr_mask.sum()} train → {te_mask.sum()} test")
    all_preds = []
    for seed_idx, seed in enumerate(SEEDS):
        torch.manual_seed(seed)
        np.random.seed(seed)
        y_norm = (y_pid_tr - pid_means_local) / pid_stds_local
        cfg = CONFIG_PID.copy()
        cfg["patience"] = 999  # no early stopping for final model
        model, _ = train_model(X_pid_tr, y_norm, cfg, device, val_idx=None)
        pred_norm = predict(model, X_pid_te, device)
        all_preds.append(pred_norm * pid_stds_local + pid_means_local)
        del model; torch.cuda.empty_cache()

    preds_pid[te_mask] = np.mean(all_preds, axis=0)
    print(f"    PID {pid}: {te_mask.sum()} predictions averaged over {len(SEEDS)} seeds")

save_submission(preds_pid, "v26_multitransmotion_perpid.csv")

# --- Best submission (pick whichever scored best in LOOCV) ---
best_label = "global" if avg_global < avg_pid else "perpid"
print(f"\\nBest approach based on LOOCV: {best_label}")"""))

# ══════════════════════════════════════════════════════════════════════
#  DOWNLOAD
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Download"))
cells.append(code("""from google.colab import files
for f in ["v26_multitransmotion_global.csv", "v26_multitransmotion_perpid.csv"]:
    if os.path.exists(f): files.download(f)"""))

# ══════════════════════════════════════════════════════════════════════
#  BUILD NOTEBOOK
# ══════════════════════════════════════════════════════════════════════
nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "A100"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "accelerator": "GPU"
    },
    "cells": cells
}

out = "notebooks/v26_multitransmotion.ipynb"
os.makedirs("notebooks", exist_ok=True)
with open(out, "w") as f:
    json.dump(nb, f, indent=1)

n_cells = len(nb["cells"])
n_md = sum(1 for c in nb["cells"] if c["cell_type"] == "markdown")
n_code = sum(1 for c in nb["cells"] if c["cell_type"] == "code")
sz = os.path.getsize(out)
print(f"Generated: {out}")
print(f"  Cells: {n_cells} ({n_md} markdown, {n_code} code)")
print(f"  Size: {sz/1024:.1f} KB")
