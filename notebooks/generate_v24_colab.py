#!/usr/bin/env python3
"""Generate a SELF-CONTAINED Colab notebook for v24 MotionBERT pipeline.
No need to clone the MotionBERT repo — model code is inlined."""
import json, os

def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": [source]}

def code(source):
    return {"cell_type": "code", "metadata": {}, "source": [source],
            "execution_count": None, "outputs": []}

cells = []

# ── Title ──
cells.append(md("""# 🏀 v24: MotionBERT Fine-Tuning for Basketball Free-Throw Prediction

**SPL × UTSPAN 2026 Data Challenge**

Fine-tunes [MotionBERT](https://github.com/Walter0807/MotionBERT) (ICCV 2023, MIT License) on 3D skeleton trajectories.

**Stages:**
1. Frozen backbone → extract embeddings → XGBoost LOOCV
2. End-to-end fine-tuning with regression head + LOOCV
3. Combined (embeddings + handcrafted) + XGBoost LOOCV

**Runtime:** GPU → A100 recommended (Edit → Notebook settings)"""))

# ── Cell 1: Setup ──
cells.append(md("## 1. Setup"))
cells.append(code("""!pip install -q xgboost huggingface_hub

import os, time, json as json_lib, warnings, math, random
from collections import OrderedDict
from functools import partial

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut
import xgboost as xgb

warnings.filterwarnings('ignore')
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ Device: {device}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name()}")
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
print("✅ Setup complete")"""))

# ── Cell 2: Download checkpoint ──
cells.append(md("## 2. Download Pretrained MotionBERT Checkpoint"))
cells.append(code("""from huggingface_hub import hf_hub_download

CKPT_PATH = 'motionbert_pretrain.bin'
if not os.path.exists(CKPT_PATH):
    CKPT_PATH = hf_hub_download(
        repo_id="walterzhu/MotionBERT",
        filename="checkpoint/pretrain/MB_release/latest_epoch.bin",
    )
    print(f"Downloaded to: {CKPT_PATH}")
else:
    print(f"Already exists: {CKPT_PATH}")

print(f"Size: {os.path.getsize(CKPT_PATH) / 1e6:.0f} MB")
print("✅ Checkpoint ready")"""))

# ── Cell 3: Upload data ──
cells.append(md("## 3. Upload Data"))
cells.append(code("""from google.colab import files

DATA_DIR = 'data'
os.makedirs(DATA_DIR, exist_ok=True)

if not os.path.exists(f'{DATA_DIR}/train.csv'):
    print("📁 Upload train.csv and test.csv")
    uploaded = files.upload()
    for fn, content in uploaded.items():
        with open(os.path.join(DATA_DIR, fn), 'wb') as f:
            f.write(content)
        print(f"  Saved {fn}")
else:
    print("✅ Data already present")

!ls -la {DATA_DIR}/*.csv"""))

# ── Cell 4: DSTformer model (inlined from MotionBERT) ──
cells.append(md("""## 4. MotionBERT Model Architecture (Inlined)

DSTformer (Dual-stream Spatio-temporal Transformer) from [MotionBERT](https://github.com/Walter0807/MotionBERT). MIT License."""))

cells.append(code("""# ══════════════════════════════════════════════════════════════════
# MotionBERT DSTformer — inlined from Walter0807/MotionBERT (MIT)
# ══════════════════════════════════════════════════════════════════

def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob
    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x):
        return (1. + math.erf(x / math.sqrt(2.))) / 2.
    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor

def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)

class MLP_Block(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
    def forward(self, x):
        x = self.fc1(x); x = self.act(x); x = self.drop(x)
        x = self.fc2(x); x = self.drop(x)
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., st_mode='vanilla'):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.mode = st_mode
        if self.mode == 'parallel':
            self.ts_attn = nn.Linear(dim*2, dim*2)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, seqlen=1):
        B, N, C = x.shape
        if self.mode == 'series':
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            x = self.forward_spatial(q, k, v)
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            x = self.forward_temporal(q, k, v, seqlen=seqlen)
        elif self.mode == 'parallel':
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            x_t = self.forward_temporal(q, k, v, seqlen=seqlen)
            x_s = self.forward_spatial(q, k, v)
            alpha = torch.cat([x_s, x_t], dim=-1)
            alpha = alpha.mean(dim=1, keepdim=True)
            alpha = self.ts_attn(alpha).reshape(B, 1, C, 2)
            alpha = alpha.softmax(dim=-1)
            x = x_t * alpha[:,:,:,1] + x_s * alpha[:,:,:,0]
        elif self.mode == 'spatial':
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            x = self.forward_spatial(q, k, v)
        elif self.mode == 'temporal':
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            x = self.forward_temporal(q, k, v, seqlen=seqlen)
        else:
            raise NotImplementedError(self.mode)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def forward_spatial(self, q, k, v):
        B, _, N, C = q.shape
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = attn @ v
        x = x.transpose(1,2).reshape(B, N, C*self.num_heads)
        return x

    def forward_temporal(self, q, k, v, seqlen=8):
        B, _, N, C = q.shape
        qt = q.reshape(-1, seqlen, self.num_heads, N, C).permute(0, 2, 3, 1, 4)
        kt = k.reshape(-1, seqlen, self.num_heads, N, C).permute(0, 2, 3, 1, 4)
        vt = v.reshape(-1, seqlen, self.num_heads, N, C).permute(0, 2, 3, 1, 4)
        attn = (qt @ kt.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = attn @ vt
        x = x.permute(0, 3, 2, 1, 4).reshape(B, N, C*self.num_heads)
        return x

class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., mlp_out_ratio=1., qkv_bias=True, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                 st_mode='stage_st', att_fuse=False):
        super().__init__()
        self.st_mode = st_mode
        self.norm1_s = norm_layer(dim)
        self.norm1_t = norm_layer(dim)
        self.attn_s = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                                attn_drop=attn_drop, proj_drop=drop, st_mode="spatial")
        self.attn_t = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                                attn_drop=attn_drop, proj_drop=drop, st_mode="temporal")
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2_s = norm_layer(dim)
        self.norm2_t = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        mlp_out_dim = int(dim * mlp_out_ratio)
        self.mlp_s = MLP_Block(in_features=dim, hidden_features=mlp_hidden_dim, out_features=mlp_out_dim, act_layer=act_layer, drop=drop)
        self.mlp_t = MLP_Block(in_features=dim, hidden_features=mlp_hidden_dim, out_features=mlp_out_dim, act_layer=act_layer, drop=drop)
        self.att_fuse = att_fuse
        if self.att_fuse:
            self.ts_attn = nn.Linear(dim*2, dim*2)

    def forward(self, x, seqlen=1):
        if self.st_mode == 'stage_st':
            x = x + self.drop_path(self.attn_s(self.norm1_s(x), seqlen))
            x = x + self.drop_path(self.mlp_s(self.norm2_s(x)))
            x = x + self.drop_path(self.attn_t(self.norm1_t(x), seqlen))
            x = x + self.drop_path(self.mlp_t(self.norm2_t(x)))
        elif self.st_mode == 'stage_ts':
            x = x + self.drop_path(self.attn_t(self.norm1_t(x), seqlen))
            x = x + self.drop_path(self.mlp_t(self.norm2_t(x)))
            x = x + self.drop_path(self.attn_s(self.norm1_s(x), seqlen))
            x = x + self.drop_path(self.mlp_s(self.norm2_s(x)))
        elif self.st_mode == 'stage_para':
            x_t = x + self.drop_path(self.attn_t(self.norm1_t(x), seqlen))
            x_t = x_t + self.drop_path(self.mlp_t(self.norm2_t(x_t)))
            x_s = x + self.drop_path(self.attn_s(self.norm1_s(x), seqlen))
            x_s = x_s + self.drop_path(self.mlp_s(self.norm2_s(x_s)))
            if self.att_fuse:
                alpha = torch.cat([x_s, x_t], dim=-1)
                BF, J = alpha.shape[:2]
                alpha = self.ts_attn(alpha).reshape(BF, J, -1, 2)
                alpha = alpha.softmax(dim=-1)
                x = x_t * alpha[:,:,:,1] + x_s * alpha[:,:,:,0]
            else:
                x = (x_s + x_t) * 0.5
        return x

class DSTformer(nn.Module):
    def __init__(self, dim_in=3, dim_out=3, dim_feat=256, dim_rep=512,
                 depth=5, num_heads=8, mlp_ratio=4,
                 num_joints=17, maxlen=243,
                 qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm, att_fuse=True):
        super().__init__()
        self.dim_out = dim_out
        self.dim_feat = dim_feat
        self.joints_embed = nn.Linear(dim_in, dim_feat)
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks_st = nn.ModuleList([
            Block(dim=dim_feat, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                  qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i],
                  norm_layer=norm_layer, st_mode="stage_st")
            for i in range(depth)])
        self.blocks_ts = nn.ModuleList([
            Block(dim=dim_feat, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                  qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i],
                  norm_layer=norm_layer, st_mode="stage_ts")
            for i in range(depth)])
        self.norm = norm_layer(dim_feat)
        if dim_rep:
            self.pre_logits = nn.Sequential(OrderedDict([
                ('fc', nn.Linear(dim_feat, dim_rep)),
                ('act', nn.Tanh())
            ]))
        else:
            self.pre_logits = nn.Identity()
        self.head = nn.Linear(dim_rep, dim_out) if dim_out > 0 else nn.Identity()
        self.temp_embed = nn.Parameter(torch.zeros(1, maxlen, 1, dim_feat))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_joints, dim_feat))
        trunc_normal_(self.temp_embed, std=.02)
        trunc_normal_(self.pos_embed, std=.02)
        self.apply(self._init_weights)
        self.att_fuse = att_fuse
        if self.att_fuse:
            self.ts_attn = nn.ModuleList([nn.Linear(dim_feat*2, 2) for i in range(depth)])
            for i in range(depth):
                self.ts_attn[i].weight.data.fill_(0)
                self.ts_attn[i].bias.data.fill_(0.5)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, return_rep=False):
        B, F, J, C = x.shape
        x = x.reshape(-1, J, C)
        BF = x.shape[0]
        x = self.joints_embed(x)
        x = x + self.pos_embed
        _, J, C = x.shape
        x = x.reshape(-1, F, J, C) + self.temp_embed[:,:F,:,:]
        x = x.reshape(BF, J, C)
        x = self.pos_drop(x)
        for idx, (blk_st, blk_ts) in enumerate(zip(self.blocks_st, self.blocks_ts)):
            x_st = blk_st(x, F)
            x_ts = blk_ts(x, F)
            if self.att_fuse:
                att = self.ts_attn[idx]
                alpha = torch.cat([x_st, x_ts], dim=-1)
                BF_a, J_a = alpha.shape[:2]
                alpha = att(alpha)
                alpha = alpha.softmax(dim=-1)
                x = x_st * alpha[:,:,0:1] + x_ts * alpha[:,:,1:2]
            else:
                x = (x_st + x_ts) * 0.5
        x = self.norm(x)
        x = x.reshape(B, F, J, -1)
        x = self.pre_logits(x)
        if return_rep:
            return x
        x = self.head(x)
        return x

    def get_representation(self, x):
        return self.forward(x, return_rep=True)

print(f"✅ DSTformer model defined ({sum(p.numel() for p in DSTformer().parameters())/1e6:.1f}M params)")"""))

# ── Cell 5: Load checkpoint ──
cells.append(md("## 5. Load Pretrained Weights"))
cells.append(code("""def load_motionbert(checkpoint_path):
    model = DSTformer(dim_in=3, dim_out=3, dim_feat=256, dim_rep=512,
                      depth=5, num_heads=8, mlp_ratio=4,
                      norm_layer=nn.LayerNorm, maxlen=243, num_joints=17)
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    if 'model' in ckpt:
        state = ckpt['model']
    elif 'model_pos' in ckpt:
        state = ckpt['model_pos']
    else:
        state = ckpt

    new_state = {}
    for k, v in state.items():
        new_key = k.replace('module.', '').replace('backbone.', '')
        new_state[new_key] = v

    missing, unexpected = model.load_state_dict(new_state, strict=False)
    print(f"  Loaded: {checkpoint_path}")
    print(f"  Missing: {len(missing)}, Unexpected: {len(unexpected)}")
    if missing and len(missing) < 10:
        print(f"  Missing keys: {missing}")
    return model

motionbert = load_motionbert(CKPT_PATH).to(device)
motionbert.eval()

# Quick test
with torch.no_grad():
    test_in = torch.randn(2, 64, 17, 3).to(device)
    test_out = motionbert.get_representation(test_in)
    print(f"  Test: {test_in.shape} → {test_out.shape}")
print("✅ MotionBERT loaded")"""))

# ── Cell 6: Data Loading ──
cells.append(md("## 6. Load & Parse Data"))
cells.append(code("""TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}

ESSENTIAL_PARTS = [
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_thumb", "left_pinky",
    "right_thumb", "right_pinky", "mid_hip", "neck", "nose",
]
KEYPOINT_COLS = [f"{p}_{a}" for p in ESSENTIAL_PARTS for a in ["x", "y", "z"]]

def load_and_parse(csv_path):
    df = pd.read_csv(csv_path)
    ts = {}
    for col in KEYPOINT_COLS:
        if col in df.columns:
            ts[col] = df[col].apply(
                lambda v: np.array(json_lib.loads(v.replace("nan", "null")), dtype=float))
    return df, ts

print("Loading data...")
train_df, train_ts = load_and_parse(f'{DATA_DIR}/train.csv')
test_df, test_ts = load_and_parse(f'{DATA_DIR}/test.csv')
print(f"  Train: {len(train_df)} shots, Test: {len(test_df)} shots")

y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}
pids_tr = train_df["participant_id"].values
pids_te = test_df["participant_id"].values"""))

# ── Cell 7: Joint Remapping ──
cells.append(md("## 7. Joint Remapping (21 → H36M 17) & Preprocessing"))
cells.append(code("""H36M_DIRECT_MAP = {
    0: "mid_hip", 1: "right_hip", 2: "right_knee", 3: "right_ankle",
    4: "left_hip", 5: "left_knee", 6: "left_ankle",
    8: "neck", 9: "nose",
    10: "right_wrist", 11: "right_elbow", 12: "right_shoulder",
    13: "left_shoulder", 14: "left_elbow", 15: "left_wrist",
}

MAX_FRAMES = 243

def build_h36m_sequences(ts_dict, n_samples):
    ref_col = "mid_hip_x"
    lengths = [len(ts_dict[ref_col].iloc[i]) for i in range(n_samples)]
    sequences = []
    for i in range(n_samples):
        T = min(lengths[i], MAX_FRAMES)
        skeleton = np.zeros((T, 17, 3), dtype=np.float32)
        for h36m_idx, our_joint in H36M_DIRECT_MAP.items():
            for c, axis in enumerate(["x", "y", "z"]):
                col = f"{our_joint}_{axis}"
                if col in ts_dict:
                    vals = ts_dict[col].iloc[i][:T]
                    skeleton[:T, h36m_idx, c] = np.nan_to_num(vals, nan=0.0)
        skeleton[:, 7, :] = (skeleton[:, 0, :] + skeleton[:, 8, :]) / 2.0  # Spine
        skeleton[:, 16, :] = (skeleton[:, 12, :] + skeleton[:, 13, :]) / 2.0  # Thorax
        sequences.append(skeleton)
    return sequences, lengths

def preprocess_skeleton(seq):
    hip = seq[:, 0:1, :]
    centered = seq - hip
    r_sh = centered[:, 12, :]
    l_sh = centered[:, 13, :]
    torso_len = np.mean([np.linalg.norm(r_sh, axis=-1).mean(),
                         np.linalg.norm(l_sh, axis=-1).mean()])
    if torso_len > 0.01:
        centered = centered / torso_len
    return centered.astype(np.float32)

def pad_sequence(seq, max_len=MAX_FRAMES):
    T, J, C = seq.shape
    if T >= max_len:
        return seq[:max_len]
    padded = np.zeros((max_len, J, C), dtype=np.float32)
    padded[:T] = seq
    return padded

print("Building H36M sequences...")
train_seqs, train_lengths = build_h36m_sequences(train_ts, len(train_df))
test_seqs, test_lengths = build_h36m_sequences(test_ts, len(test_df))
train_lengths = [min(l, MAX_FRAMES) for l in train_lengths]
test_lengths = [min(l, MAX_FRAMES) for l in test_lengths]

print("Preprocessing...")
train_processed = [preprocess_skeleton(s) for s in train_seqs]
test_processed = [preprocess_skeleton(s) for s in test_seqs]
train_padded = np.stack([pad_sequence(s) for s in train_processed])
test_padded = np.stack([pad_sequence(s) for s in test_processed])
print(f"  Train: {train_padded.shape}, Test: {test_padded.shape}")
print("✅ Data ready")"""))

# ── Cell 8: Extract Embeddings ──
cells.append(md("## 8. Stage 1: Extract Frozen Embeddings"))
cells.append(code("""@torch.no_grad()
def extract_embeddings(model, sequences, batch_size=32):
    model.eval()
    X_tensor = torch.FloatTensor(sequences).to(device)
    all_emb = []
    for i in range(0, len(sequences), batch_size):
        batch = X_tensor[i:i+batch_size]
        feat = model.get_representation(batch)  # (B, T, 17, 512)
        feat = feat.mean(dim=1)                  # (B, 17, 512)
        feat = feat.reshape(feat.shape[0], -1)   # (B, 8704)
        all_emb.append(feat.cpu().numpy())
    return np.concatenate(all_emb, axis=0)

print("Extracting MotionBERT embeddings...")
t0 = time.time()
X_emb_train = extract_embeddings(motionbert, train_padded)
X_emb_test = extract_embeddings(motionbert, test_padded)
print(f"  Train: {X_emb_train.shape}, Test: {X_emb_test.shape}")
print(f"  Done in {time.time()-t0:.1f}s")"""))

# ── Cell 9: XGBoost LOOCV ──
cells.append(md("## 9. XGBoost LOOCV with MotionBERT Embeddings"))
cells.append(code("""def compute_smse(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)

XGB_PARAMS = {
    "max_depth": 3, "learning_rate": 0.02, "n_estimators": 500,
    "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 10,
    "reg_alpha": 1.5, "reg_lambda": 5.0,
    "random_state": SEED, "n_jobs": -1, "verbosity": 0,
    "tree_method": "hist",
}

def xgb_loocv(X, y, pids, target, use_bm=True):
    loo = LeaveOneOut()
    oof = np.zeros(len(y))
    for train_idx, val_idx in loo.split(X):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr = y[train_idx]
        pids_tr_f, pids_val_f = pids[train_idx], pids[val_idx]

        scaler = StandardScaler()
        X_tr_s = np.nan_to_num(scaler.fit_transform(X_tr), nan=0, posinf=0, neginf=0)
        X_val_s = np.nan_to_num(scaler.transform(X_val), nan=0, posinf=0, neginf=0)

        model = xgb.XGBRegressor(**XGB_PARAMS)
        if use_bm:
            pid_means = {pid: np.mean(y_tr[pids_tr_f == pid]) for pid in np.unique(pids_tr_f)}
            gm = np.mean(y_tr)
            bm_tr = np.array([pid_means[p] for p in pids_tr_f])
            bm_val = np.array([pid_means.get(p, gm) for p in pids_val_f])
            model.fit(X_tr_s, y_tr, base_margin=bm_tr)
            oof[val_idx] = model.predict(X_val_s, base_margin=bm_val)
        else:
            model.fit(X_tr_s, y_tr)
            oof[val_idx] = model.predict(X_val_s)
    return oof, compute_smse(y, oof, target)

print("=" * 60)
print("  STAGE 1: MotionBERT Embeddings + XGBoost LOOCV")
print("=" * 60)

results_s1 = {}
t0 = time.time()
for target in TARGET_COLS:
    print(f"  {target}...", end=" ")
    _, smse = xgb_loocv(X_emb_train, y_dict[target], pids_tr, target)
    results_s1[target] = smse
    print(f"sMSE = {smse:.6f}")

avg_s1 = np.mean(list(results_s1.values()))
print(f"\\n  ★ AVERAGE sMSE = {avg_s1:.6f}  ({time.time()-t0:.0f}s)")"""))

# ── Cell 10: End-to-end fine-tuning ──
cells.append(md("""## 10. Stage 2: End-to-End Fine-Tuning + LOOCV

Fine-tune MotionBERT backbone + regression head. This is where the A100 matters."""))

cells.append(code("""class MotionBERTRegressor(nn.Module):
    def __init__(self, backbone, num_targets=3, dim_rep=512, num_joints=17,
                 hidden_dim=1024, dropout=0.3):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim_rep * num_joints, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Linear(256, num_targets),
        )

    def forward(self, x):
        feat = self.backbone.get_representation(x)
        feat = feat.mean(dim=1)
        feat = feat.reshape(feat.shape[0], -1)
        return self.head(feat)

y_matrix = np.column_stack([y_dict[t] for t in TARGET_COLS])
y_scaler = StandardScaler()
y_scaled = y_scaler.fit_transform(y_matrix)

def finetune_loocv(train_data, y_scaled, y_raw, pids, epochs=30, lr=1e-4, batch_size=16):
    loo = LeaveOneOut()
    n = len(train_data)
    oof = np.zeros((n, 3))
    t0 = time.time()

    for fold_idx, (train_idx, val_idx) in enumerate(loo.split(train_data)):
        if fold_idx % 50 == 0:
            elapsed = time.time() - t0
            eta = (elapsed / max(fold_idx, 1)) * (n - fold_idx)
            print(f"  Fold {fold_idx+1}/{n} ({elapsed:.0f}s elapsed, ~{eta:.0f}s ETA)")

        X_tr = torch.FloatTensor(train_data[train_idx]).to(device)
        X_val = torch.FloatTensor(train_data[val_idx]).to(device)
        y_tr = torch.FloatTensor(y_scaled[train_idx]).to(device)

        model = MotionBERTRegressor(
            backbone=load_motionbert(CKPT_PATH).to(device)
        ).to(device)

        # Phase 1: Head only (5 epochs)
        for p in model.backbone.parameters(): p.requires_grad = False
        opt = torch.optim.AdamW(model.head.parameters(), lr=lr*10, weight_decay=1e-4)
        ds = TensorDataset(X_tr, y_tr)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
        model.train()
        for ep in range(min(5, epochs)):
            for xb, yb in dl:
                pred = model(xb)
                loss = F.mse_loss(pred, yb) + 0.1 * F.l1_loss(pred, yb)
                opt.zero_grad(); loss.backward(); opt.step()

        # Phase 2: Full fine-tune
        for p in model.backbone.parameters(): p.requires_grad = True
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs-5)
        for ep in range(5, epochs):
            for xb, yb in dl:
                pred = model(xb)
                loss = F.mse_loss(pred, yb) + 0.1 * F.l1_loss(pred, yb)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            pred_s = model(X_val).cpu().numpy()
            oof[val_idx] = y_scaler.inverse_transform(pred_s)

    results = {t: compute_smse(y_raw[:, i], oof[:, i], t) for i, t in enumerate(TARGET_COLS)}
    return oof, results

print("=" * 60)
print("  STAGE 2: End-to-End Fine-Tuning LOOCV")
print("=" * 60)
t0 = time.time()
oof_ft, results_ft = finetune_loocv(train_padded, y_scaled, y_matrix, pids_tr, epochs=30)
print(f"\\n  Done in {time.time()-t0:.0f}s")
for t in TARGET_COLS:
    print(f"  {t:12s}: sMSE = {results_ft[t]:.6f}")
avg_ft = np.mean(list(results_ft.values()))
print(f"  {'AVERAGE':12s}: sMSE = {avg_ft:.6f} ★")"""))

# ── Cell 11: Combined features ──
cells.append(md("## 11. Bonus: Combined (Embeddings + Handcrafted) LOOCV"))
cells.append(code("""def extract_simple_features(sequences, lengths):
    feats = []
    for seq, T in zip(sequences, lengths):
        s = seq[:T]
        f = []
        for j in range(17):
            for c in range(3):
                vals = s[:, j, c]
                f.extend([np.mean(vals), np.std(vals), np.max(vals) - np.min(vals)])
        for j in [10, 11, 15, 14]:  # wrists, elbows
            vel = np.diff(s[:, j, :], axis=0)
            speed = np.linalg.norm(vel, axis=1)
            f.extend([np.mean(speed), np.max(speed), np.std(speed)])
        feats.append(f)
    return np.array(feats, dtype=np.float64)

X_simple_tr = extract_simple_features(train_padded, train_lengths)
X_simple_te = extract_simple_features(test_padded, test_lengths)
X_combined_tr = np.hstack([X_emb_train, X_simple_tr])
X_combined_te = np.hstack([X_emb_test, X_simple_te])
print(f"Combined: {X_combined_tr.shape[1]} features")

results_combined = {}
for target in TARGET_COLS:
    print(f"  {target}...", end=" ")
    _, smse = xgb_loocv(X_combined_tr, y_dict[target], pids_tr, target)
    results_combined[target] = smse
    print(f"sMSE = {smse:.6f}")
avg_combined = np.mean(list(results_combined.values()))
print(f"\\n  ★ Combined AVERAGE sMSE = {avg_combined:.6f}")"""))

# ── Cell 12: Comparison ──
cells.append(md("## 12. Results Summary"))
cells.append(code("""print("=" * 60)
print("  FINAL RESULTS")
print("=" * 60)
print(f"  {'Experiment':<40s} {'sMSE':>10s}")
print(f"  {'-'*50}")
print(f"  {'Stage 1: Frozen Emb + XGBoost':<40s} {avg_s1:10.6f}")
print(f"  {'Stage 2: Fine-tuned E2E':<40s} {avg_ft:10.6f}")
print(f"  {'Stage 3: Combined + XGBoost':<40s} {avg_combined:10.6f}")
best = min(avg_s1, avg_ft, avg_combined)
print(f"\\n  ★ Best: {best:.6f}")"""))

# ── Cell 13: Submissions ──
cells.append(md("## 13. Generate Submissions"))
cells.append(code("""SUB_DIR = 'submissions'
os.makedirs(SUB_DIR, exist_ok=True)

def generate_submission(X_train, y_dict, pids_tr, X_test, pids_te,
                        template_ids, fname, seeds=None):
    if seeds is None:
        seeds = [42, 7, 2025, 123, 999, 314, 2718, 1618, 8675, 309]
    preds = {}
    X_cas_tr, X_cas_te = X_train.copy(), X_test.copy()

    for target in TARGET_COLS:
        y = y_dict[target]
        all_preds = []
        for seed in seeds:
            scaler = StandardScaler()
            Xtr = np.nan_to_num(scaler.fit_transform(X_cas_tr), nan=0, posinf=0, neginf=0)
            Xte = np.nan_to_num(scaler.transform(X_cas_te), nan=0, posinf=0, neginf=0)
            params = XGB_PARAMS.copy(); params['random_state'] = seed
            pm = {pid: np.mean(y[pids_tr == pid]) for pid in np.unique(pids_tr)}
            gm = np.mean(y)
            bm_tr = np.array([pm[p] for p in pids_tr])
            bm_te = np.array([pm.get(p, gm) for p in pids_te])
            m = xgb.XGBRegressor(**params)
            m.fit(Xtr, y, base_margin=bm_tr)
            all_preds.append(m.predict(Xte, base_margin=bm_te))
        preds[target] = np.mean(all_preds, axis=0)
        X_cas_tr = np.column_stack([X_cas_tr, np.zeros(len(X_train))])
        X_cas_te = np.column_stack([X_cas_te, preds[target]])

    sub = pd.DataFrame({"id": template_ids})
    for t in TARGET_COLS:
        lo, hi = SCALER_INFO[t]
        sub[t] = np.clip((preds[t] - lo) / (hi - lo), 0, 1)
    sub.to_csv(fname, index=False)
    print(f"  Saved: {fname}")

ids = test_df["id"].values
generate_submission(X_emb_train, y_dict, pids_tr, X_emb_test, pids_te, ids, f'{SUB_DIR}/v24_emb.csv')
generate_submission(X_combined_tr, y_dict, pids_tr, X_combined_te, pids_te, ids, f'{SUB_DIR}/v24_combined.csv')
print("✅ Done!")"""))

# ── Cell 14: Download ──
cells.append(md("## 14. Download Results"))
cells.append(code("""from google.colab import files
import json

results = {"s1_emb": {"avg": avg_s1, "per_target": results_s1},
           "s2_finetune": {"avg": avg_ft, "per_target": results_ft},
           "s3_combined": {"avg": avg_combined, "per_target": results_combined}}
with open('v24_results.json', 'w') as f:
    json.dump(results, f, indent=2, default=str)

for fn in os.listdir(SUB_DIR):
    if fn.endswith('.csv'):
        files.download(os.path.join(SUB_DIR, fn))
files.download('v24_results.json')
print("✅ Downloaded!")"""))

# ═══ Build Notebook ═══
notebook = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "A100"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU"
    },
    "cells": cells
}

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "v24_motionbert_finetune.ipynb")
with open(out_path, "w") as f:
    json.dump(notebook, f, indent=1)

print(f"✅ Notebook: {out_path}")
print(f"   Cells: {len(cells)} ({sum(1 for c in cells if c['cell_type']=='code')} code, "
      f"{sum(1 for c in cells if c['cell_type']=='markdown')} markdown)")
