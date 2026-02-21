#!/usr/bin/env python3
"""
v24b: MotionBERT Embeddings + Biomechanical Features + Ablation Study
=====================================================================
Runs ENTIRELY locally (CPU). No GPU needed.

Usage:
  python3 pipelines/29_v24b_motionbert_biomech.py

Features:
  - MotionBERT frozen embeddings (downloaded from HuggingFace, extracted on CPU)
  - Literature-driven biomechanical features (~100)
  - Feature reduction (PCA, SHAP)
  - Systematic ablation study with LOOCV
"""

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
os.environ["PYTORCH_MPS_DISABLE"] = "1"
# Force CPU-only — disable Metal/MPS to prevent segfault on Mac
os.environ["DISABLE_MPS"] = "1"

import json as json_lib
import math
import time
import warnings
from collections import OrderedDict

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

# ════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ════════════════════════════════════════════════════════════════════════════

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
SUB_DIR = os.path.join(BASE_DIR, "submissions")
os.makedirs(SUB_DIR, exist_ok=True)

TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}

ESSENTIAL_PARTS = [
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_thumb", "left_pinky",
    "right_thumb", "right_pinky", "mid_hip", "neck", "nose",
]
KEYPOINT_COLS = [f"{p}_{a}" for p in ESSENTIAL_PARTS for a in ["x", "y", "z"]]

MAX_FRAMES = 243

XGB_PARAMS = {
    "max_depth": 3, "learning_rate": 0.02, "n_estimators": 500,
    "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 10,
    "reg_alpha": 1.5, "reg_lambda": 5.0,
    "random_state": SEED, "n_jobs": -1, "verbosity": 0,
    "tree_method": "hist",
}

# H36M joint mapping
H36M_NAMES = ["Hip", "R_Hip", "R_Knee", "R_Ankle", "L_Hip", "L_Knee", "L_Ankle",
              "Spine", "Neck", "Nose", "R_Wrist", "R_Elbow", "R_Shoulder",
              "L_Shoulder", "L_Elbow", "L_Wrist", "Thorax"]
H36M = {name: idx for idx, name in enumerate(H36M_NAMES)}

H36M_DIRECT_MAP = {
    0: "mid_hip", 1: "right_hip", 2: "right_knee", 3: "right_ankle",
    4: "left_hip", 5: "left_knee", 6: "left_ankle",
    8: "neck", 9: "nose",
    10: "right_wrist", 11: "right_elbow", 12: "right_shoulder",
    13: "left_shoulder", 14: "left_elbow", 15: "left_wrist",
}

device = torch.device("cpu")  # CPU only for Mac stability


# ════════════════════════════════════════════════════════════════════════════
#  MOTIONBERT DSTFORMER (inlined from Walter0807/MotionBERT, MIT License)
# ════════════════════════════════════════════════════════════════════════════

def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor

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
        self.norm1_s = norm_layer(dim); self.norm1_t = norm_layer(dim)
        self.attn_s = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                                attn_drop=attn_drop, proj_drop=drop, st_mode="spatial")
        self.attn_t = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                                attn_drop=attn_drop, proj_drop=drop, st_mode="temporal")
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2_s = norm_layer(dim); self.norm2_t = norm_layer(dim)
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
        self.dim_out = dim_out; self.dim_feat = dim_feat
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
                ('fc', nn.Linear(dim_feat, dim_rep)), ('act', nn.Tanh())]))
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
            self.ts_attn = nn.ModuleList([nn.Linear(dim_feat*2, 2) for _ in range(depth)])
            for i in range(depth):
                self.ts_attn[i].weight.data.fill_(0)
                self.ts_attn[i].bias.data.fill_(0.5)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None: nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0); nn.init.constant_(m.weight, 1.0)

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


# ════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ════════════════════════════════════════════════════════════════════════════

def load_and_parse(csv_path):
    df = pd.read_csv(csv_path)
    ts = {}
    for col in KEYPOINT_COLS:
        if col in df.columns:
            ts[col] = df[col].apply(
                lambda v: np.array(json_lib.loads(v.replace("nan", "null")), dtype=float))
    return df, ts


# ════════════════════════════════════════════════════════════════════════════
#  H36M JOINT REMAPPING & PREPROCESSING
# ════════════════════════════════════════════════════════════════════════════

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
    r_sh = centered[:, 12, :]; l_sh = centered[:, 13, :]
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


# ════════════════════════════════════════════════════════════════════════════
#  MOTIONBERT EMBEDDING EXTRACTION
# ════════════════════════════════════════════════════════════════════════════

def load_motionbert_model():
    """Download checkpoint from HuggingFace and load model."""
    from huggingface_hub import hf_hub_download

    ckpt_path = hf_hub_download(
        repo_id="walterzhu/MotionBERT",
        filename="checkpoint/pretrain/MB_release/latest_epoch.bin",
    )
    print(f"  Checkpoint: {ckpt_path}")

    model = DSTformer(dim_in=3, dim_out=3, dim_feat=512, dim_rep=512,
                      depth=5, num_heads=8, mlp_ratio=2,
                      norm_layer=nn.LayerNorm, maxlen=243, num_joints=17)

    ckpt = torch.load(ckpt_path, map_location='cpu')
    if 'model' in ckpt: state = ckpt['model']
    elif 'model_pos' in ckpt: state = ckpt['model_pos']
    else: state = ckpt

    new_state = {k.replace('module.', '').replace('backbone.', ''): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(new_state, strict=False)
    print(f"  Missing: {len(missing)}, Unexpected: {len(unexpected)}")
    return model


@torch.no_grad()
def extract_embeddings(model, sequences, batch_size=8):
    """Extract frozen MotionBERT embeddings. Returns (N, 8704) array."""
    model.eval()
    all_emb = []
    for i in range(0, len(sequences), batch_size):
        batch = torch.FloatTensor(sequences[i:i+batch_size]).to(device)
        feat = model.get_representation(batch)  # (B, T, 17, 512)
        feat = feat.mean(dim=1)                  # (B, 17, 512)
        feat = feat.reshape(feat.shape[0], -1)   # (B, 8704)
        all_emb.append(feat.cpu().numpy())
        if (i // batch_size) % 10 == 0:
            print(f"    batch {i//batch_size + 1}/{(len(sequences) + batch_size - 1)//batch_size}", end="\r")
    print()
    return np.concatenate(all_emb, axis=0)


# ════════════════════════════════════════════════════════════════════════════
#  BIOMECHANICAL FEATURE ENGINEERING (literature-driven)
# ════════════════════════════════════════════════════════════════════════════

def joint_angle_3d(a, b, c):
    """Angle at joint b, formed by segments b→a and b→c, in degrees."""
    ba = a - b; bc = c - b
    cos_a = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-10)
    return np.degrees(np.arccos(np.clip(cos_a, -1, 1)))


def release_frame_h36m(seq, length):
    """Detect release frame from H36M skeleton using wrist velocity peak.
    H36M joint 10 = R_Wrist."""
    T = min(length, seq.shape[0])
    wrist = seq[:T, H36M["R_Wrist"], :]  # (T, 3)
    vel = np.diff(wrist, axis=0)
    speed = np.linalg.norm(vel, axis=1)
    speed_smooth = np.convolve(speed, np.ones(5)/5, mode='same')
    ss, se = int(T * 0.15), int(T * 0.95)
    if se <= ss + 1:
        return T // 2
    rf_speed = ss + int(np.argmax(speed_smooth[ss:se]))

    # Also check wrist Y peak
    wy = wrist[:, 1]
    rf_y = ss + int(np.argmax(wy[ss:se]))

    y_range = np.max(wy) - np.min(wy)
    if y_range > 0.5:
        rf = int(0.4 * rf_speed + 0.6 * rf_y)
    else:
        rf = rf_speed
    return max(3, min(rf, T - 3))


def compute_biomechanical_features(sequences, lengths):
    """Compute ~100 literature-driven biomechanical features from H36M skeletons.

    Features:
    1. Release mechanics (angles, positions at release)
    2. Release velocities & accelerations
    3. Kinetic chain timing (proximal-to-distal peak velocity order)
    4. Phase segmentation (prep/ascent/release/follow-through)
    5. Trajectory & consistency
    """
    feature_data = []

    for idx, (seq, length) in enumerate(zip(sequences, lengths)):
        T = min(length, seq.shape[0])
        row = {}
        rf = release_frame_h36m(seq, length)
        row["bio_release_frame"] = rf
        row["bio_release_frame_ratio"] = rf / T

        # ── 1. AT-RELEASE ANGLES ──
        def jpos(joint_name, frame):
            f = max(0, min(frame, T - 1))
            return seq[f, H36M[joint_name], :]

        # Right arm
        r_wrist_rf = jpos("R_Wrist", rf)
        r_elbow_rf = jpos("R_Elbow", rf)
        r_shoulder_rf = jpos("R_Shoulder", rf)
        r_hip_rf = jpos("R_Hip", rf)
        r_knee_rf = jpos("R_Knee", rf)
        r_ankle_rf = jpos("R_Ankle", rf)
        # Left arm
        l_wrist_rf = jpos("L_Wrist", rf)
        l_shoulder_rf = jpos("L_Shoulder", rf)
        l_elbow_rf = jpos("L_Elbow", rf)
        # Center
        hip_rf = jpos("Hip", rf)
        neck_rf = jpos("Neck", rf)
        l_hip_rf = jpos("L_Hip", rf)
        l_knee_rf = jpos("L_Knee", rf)
        l_ankle_rf = jpos("L_Ankle", rf)

        row["bio_elbow_angle"] = joint_angle_3d(r_wrist_rf, r_elbow_rf, r_shoulder_rf)
        row["bio_shoulder_angle"] = joint_angle_3d(r_elbow_rf, r_shoulder_rf, r_hip_rf)
        row["bio_r_knee_angle"] = joint_angle_3d(r_hip_rf, r_knee_rf, r_ankle_rf)
        row["bio_l_knee_angle"] = joint_angle_3d(l_hip_rf, l_knee_rf, l_ankle_rf)

        # Trunk lean
        trunk = neck_rf - hip_rf
        trunk_len = np.linalg.norm(trunk)
        row["bio_trunk_forward_lean"] = np.degrees(np.arctan2(trunk[0], trunk[1])) if trunk_len > 1e-6 else 0
        row["bio_trunk_lateral_lean"] = np.degrees(np.arctan2(trunk[2], trunk[1])) if trunk_len > 1e-6 else 0

        # Release height
        row["bio_release_height"] = r_wrist_rf[1]
        row["bio_release_height_above_hip"] = r_wrist_rf[1] - hip_rf[1]

        # Shoulder elevation
        arm_vec = r_elbow_rf - r_shoulder_rf
        row["bio_shoulder_elevation"] = np.degrees(np.arctan2(arm_vec[1], np.sqrt(arm_vec[0]**2 + arm_vec[2]**2) + 1e-10))

        # Guide hand
        row["bio_guide_hand_sep"] = np.linalg.norm(l_wrist_rf - r_wrist_rf)
        row["bio_guide_hand_lateral"] = l_wrist_rf[2] - r_wrist_rf[2]
        row["bio_guide_hand_height"] = l_wrist_rf[1] - r_wrist_rf[1]

        # Left arm angle at release
        row["bio_l_elbow_angle"] = joint_angle_3d(l_wrist_rf, l_elbow_rf, l_shoulder_rf)

        # Shoulder symmetry
        row["bio_shoulder_height_asym"] = r_shoulder_rf[1] - l_shoulder_rf[1]
        row["bio_hip_alignment"] = r_hip_rf[2] - l_hip_rf[2]

        # ── 2. RELEASE VELOCITIES ──
        window = 3
        def joint_velocity(joint_name, frame):
            f = max(window, min(frame, T - window - 1))
            before = seq[f - window, H36M[joint_name], :]
            after = seq[f + window, H36M[joint_name], :]
            return (after - before) / (2 * window)

        v_wrist = joint_velocity("R_Wrist", rf)
        v_elbow = joint_velocity("R_Elbow", rf)
        v_shoulder = joint_velocity("R_Shoulder", rf)

        wrist_speed = np.linalg.norm(v_wrist)
        row["bio_wrist_speed"] = wrist_speed
        row["bio_wrist_vy"] = v_wrist[1]
        row["bio_wrist_vx"] = v_wrist[0]
        row["bio_wrist_vz"] = v_wrist[2]
        horiz_speed = np.sqrt(v_wrist[0]**2 + v_wrist[2]**2)
        row["bio_release_elevation_angle"] = np.degrees(np.arctan2(v_wrist[1], horiz_speed)) if horiz_speed > 1e-6 else 0
        row["bio_release_lateral_angle"] = np.degrees(np.arctan2(v_wrist[2], v_wrist[0])) if abs(v_wrist[0]) + abs(v_wrist[2]) > 1e-6 else 0
        row["bio_wrist_v_squared"] = wrist_speed ** 2
        row["bio_elbow_speed"] = np.linalg.norm(v_elbow)
        row["bio_shoulder_speed"] = np.linalg.norm(v_shoulder)

        # Wrist acceleration
        def joint_acceleration(joint_name, frame):
            f = max(window+1, min(frame, T - window - 2))
            v1 = joint_velocity(joint_name, f - 1)
            v2 = joint_velocity(joint_name, f + 1)
            return (v2 - v1) / 2
        acc_wrist = joint_acceleration("R_Wrist", rf)
        row["bio_wrist_acc"] = np.linalg.norm(acc_wrist)

        # ── 3. KINETIC CHAIN TIMING ──
        chain_joints = ["Hip", "R_Knee", "R_Shoulder", "R_Elbow", "R_Wrist"]
        peak_frames = {}
        for jname in chain_joints:
            j_idx = H36M[jname]
            joint_pos = seq[:T, j_idx, :]
            vel = np.diff(joint_pos, axis=0)
            speed = np.linalg.norm(vel, axis=1)
            speed_smooth = np.convolve(speed, np.ones(3)/3, mode='same')
            peak_frames[jname] = int(np.argmax(speed_smooth))

        # Timing gaps (proximal-to-distal)
        chain_order = chain_joints
        for k in range(len(chain_order) - 1):
            gap = peak_frames[chain_order[k+1]] - peak_frames[chain_order[k]]
            row[f"bio_chain_{chain_order[k]}_{chain_order[k+1]}_gap"] = gap

        # Kinetic chain quality: are peaks in correct order?
        correct = sum(1 for k in range(len(chain_order)-1)
                      if peak_frames[chain_order[k]] <= peak_frames[chain_order[k+1]])
        row["bio_chain_quality"] = correct / (len(chain_order) - 1)
        row["bio_chain_total_span"] = peak_frames["R_Wrist"] - peak_frames["Hip"]

        # ── 4. PHASE SEGMENTATION ──
        # Phase 1: Preparation (start to max knee flexion)
        r_knee_angles = []
        for t in range(T):
            a = joint_angle_3d(seq[t, H36M["R_Hip"]], seq[t, H36M["R_Knee"]], seq[t, H36M["R_Ankle"]])
            r_knee_angles.append(a)
        r_knee_angles = np.array(r_knee_angles)
        # Max flexion = minimum knee angle
        search_end = min(rf, T)
        if search_end > 5:
            prep_end = int(np.argmin(r_knee_angles[:search_end]))
        else:
            prep_end = 0

        row["bio_prep_duration"] = prep_end
        row["bio_prep_ratio"] = prep_end / T
        row["bio_ascent_duration"] = rf - prep_end
        row["bio_ascent_ratio"] = (rf - prep_end) / T
        row["bio_follow_duration"] = T - rf
        row["bio_follow_ratio"] = (T - rf) / T

        # Max knee flexion angle
        row["bio_max_knee_flexion"] = np.min(r_knee_angles[:search_end]) if search_end > 0 else 180
        row["bio_knee_at_release"] = r_knee_angles[min(rf, T-1)]

        # Knee extension velocity during ascent
        if rf > prep_end + 2:
            knee_ext_rate = (r_knee_angles[rf] - r_knee_angles[prep_end]) / (rf - prep_end)
            row["bio_knee_ext_rate"] = knee_ext_rate
        else:
            row["bio_knee_ext_rate"] = 0

        # Hip vertical velocity during ascent
        hip_y = seq[:T, H36M["Hip"], 1]
        if rf > prep_end + 2:
            row["bio_hip_rise_speed"] = (hip_y[rf] - hip_y[prep_end]) / (rf - prep_end)
        else:
            row["bio_hip_rise_speed"] = 0

        # ── 5. FOLLOW-THROUGH ──
        ft_len = min(30, T - rf)
        if ft_len > 3:
            ft_wrist = seq[rf:rf+ft_len, H36M["R_Wrist"], :]
            # Trajectory straightness
            if ft_len > 1:
                start_to_end = ft_wrist[-1] - ft_wrist[0]
                path_length = np.sum(np.linalg.norm(np.diff(ft_wrist, axis=0), axis=1))
                straight_dist = np.linalg.norm(start_to_end)
                row["bio_ft_straightness"] = straight_dist / (path_length + 1e-10)
            else:
                row["bio_ft_straightness"] = 1.0

            # Wrist deceleration after release
            ft_vel = np.diff(ft_wrist, axis=0)
            ft_speed = np.linalg.norm(ft_vel, axis=1)
            if len(ft_speed) > 2:
                row["bio_ft_decel"] = ft_speed[0] - ft_speed[-1]
                row["bio_ft_speed_mean"] = np.mean(ft_speed)
                row["bio_ft_speed_std"] = np.std(ft_speed)
            else:
                row["bio_ft_decel"] = 0; row["bio_ft_speed_mean"] = 0; row["bio_ft_speed_std"] = 0

            # Arm extension consistency (elbow angle stability post-release)
            ft_elbow_angles = []
            for t in range(rf, min(rf + ft_len, T)):
                a = joint_angle_3d(seq[t, H36M["R_Wrist"]], seq[t, H36M["R_Elbow"]], seq[t, H36M["R_Shoulder"]])
                ft_elbow_angles.append(a)
            row["bio_ft_elbow_angle_mean"] = np.mean(ft_elbow_angles)
            row["bio_ft_elbow_angle_std"] = np.std(ft_elbow_angles)
        else:
            row["bio_ft_straightness"] = 0; row["bio_ft_decel"] = 0
            row["bio_ft_speed_mean"] = 0; row["bio_ft_speed_std"] = 0
            row["bio_ft_elbow_angle_mean"] = 0; row["bio_ft_elbow_angle_std"] = 0

        # ── 6. SIMPLE TRAJECTORY STATS ──
        for jname in ["R_Wrist", "R_Elbow", "R_Shoulder", "Hip", "Neck"]:
            j_idx = H36M[jname]
            for c_idx, c_name in enumerate(["x", "y", "z"]):
                vals = seq[:T, j_idx, c_idx]
                row[f"stat_{jname}_{c_name}_mean"] = np.mean(vals)
                row[f"stat_{jname}_{c_name}_std"] = np.std(vals)
                row[f"stat_{jname}_{c_name}_range"] = np.max(vals) - np.min(vals)

        # Wrist/elbow speed stats
        for jname in ["R_Wrist", "R_Elbow", "L_Wrist", "L_Elbow"]:
            j_idx = H36M[jname]
            vel = np.diff(seq[:T, j_idx, :], axis=0)
            speed = np.linalg.norm(vel, axis=1)
            row[f"stat_{jname}_speed_mean"] = np.mean(speed)
            row[f"stat_{jname}_speed_max"] = np.max(speed)
            row[f"stat_{jname}_speed_std"] = np.std(speed)

        feature_data.append(row)

    df = pd.DataFrame(feature_data).fillna(0)
    print(f"  Biomechanical features: {df.shape[1]}")
    return df


# ════════════════════════════════════════════════════════════════════════════
#  EVALUATION
# ════════════════════════════════════════════════════════════════════════════

def compute_smse(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


def xgb_loocv(X, y, pids, target, use_bm=True, verbose=True):
    loo = LeaveOneOut()
    n = len(y)
    oof = np.zeros(n)
    for fold_i, (train_idx, val_idx) in enumerate(loo.split(X)):
        if verbose and fold_i % 50 == 0:
            print(f"    {fold_i}/{n}", end=" ", flush=True)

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
    if verbose:
        print()
    return oof, compute_smse(y, oof, target)


def run_experiment(name, X_train, y_dict, pids):
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"  Features: {X_train.shape[1]}")
    print(f"{'='*60}")
    results = {}
    for target in TARGET_COLS:
        print(f"  {target}:", end=" ")
        _, smse = xgb_loocv(X_train, y_dict[target], pids, target)
        results[target] = smse
        print(f"→ sMSE = {smse:.6f}")
    avg = np.mean(list(results.values()))
    print(f"  ★ AVERAGE: {avg:.6f}")
    return results, avg


# ════════════════════════════════════════════════════════════════════════════
#  SUBMISSION
# ════════════════════════════════════════════════════════════════════════════

def generate_submission(X_train, y_dict, pids_tr, X_test, pids_te, test_ids, fname):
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

    sub = pd.DataFrame({"id": test_ids})
    for t in TARGET_COLS:
        lo, hi = SCALER_INFO[t]
        sub[t] = np.clip((preds[t] - lo) / (hi - lo), 0, 1)
    sub.to_csv(fname, index=False)
    print(f"  Saved: {fname}")


# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════

def try_extract_embeddings_subprocess():
    """Try to extract MotionBERT embeddings in a subprocess (avoids Mac segfault)."""
    import subprocess
    script = os.path.join(BASE_DIR, "pipelines", "extract_motionbert_embeddings.py")
    if not os.path.exists(script):
        print("  ⚠ Extraction script not found")
        return False
    print("  Running extraction in subprocess...")
    result = subprocess.run([sys.executable, script], capture_output=True, text=True, timeout=600)
    if result.returncode == 0:
        print("  ✅ Subprocess extraction succeeded")
        return True
    else:
        print(f"  ⚠ Subprocess extraction failed (exit code {result.returncode})")
        if result.stderr:
            print(f"    {result.stderr[-200:]}")
        return False


def main():
    t_start = time.time()

    # ── Load data ──
    print("\n📁 Loading data...")
    train_df, train_ts = load_and_parse(os.path.join(DATA_DIR, "train.csv"))
    test_df, test_ts = load_and_parse(os.path.join(DATA_DIR, "test.csv"))
    print(f"  Train: {len(train_df)}, Test: {len(test_df)}")

    y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}
    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    test_ids = test_df["id"].values

    # ── Build H36M sequences ──
    print("\n🦴 Building H36M sequences...")
    train_seqs, train_lengths = build_h36m_sequences(train_ts, len(train_df))
    test_seqs, test_lengths = build_h36m_sequences(test_ts, len(test_df))
    train_lengths = [min(l, MAX_FRAMES) for l in train_lengths]
    test_lengths = [min(l, MAX_FRAMES) for l in test_lengths]

    # ── Biomechanical features (always works, no PyTorch needed) ──
    print("\n🏀 Computing biomechanical features...")
    bio_train = compute_biomechanical_features(train_seqs, train_lengths)
    bio_test = compute_biomechanical_features(test_seqs, test_lengths)
    X_bio_train = bio_train.values
    X_bio_test = bio_test.values
    bio_names = list(bio_train.columns)

    # ── MotionBERT embeddings (may segfault on Mac → subprocess fallback) ──
    emb_cache_tr = os.path.join(BASE_DIR, "cache", "motionbert_emb_train.npy")
    emb_cache_te = os.path.join(BASE_DIR, "cache", "motionbert_emb_test.npy")
    os.makedirs(os.path.join(BASE_DIR, "cache"), exist_ok=True)

    have_embeddings = False

    if os.path.exists(emb_cache_tr) and os.path.exists(emb_cache_te):
        print("\n🧠 Loading cached MotionBERT embeddings...")
        X_emb_train = np.load(emb_cache_tr)
        X_emb_test = np.load(emb_cache_te)
        have_embeddings = True
        print(f"  Embeddings: train={X_emb_train.shape}, test={X_emb_test.shape}")
    else:
        print("\n🧠 MotionBERT embeddings not cached, trying subprocess extraction...")
        try:
            success = try_extract_embeddings_subprocess()
            if success and os.path.exists(emb_cache_tr) and os.path.exists(emb_cache_te):
                X_emb_train = np.load(emb_cache_tr)
                X_emb_test = np.load(emb_cache_te)
                have_embeddings = True
                print(f"  Embeddings: train={X_emb_train.shape}, test={X_emb_test.shape}")
            else:
                print("  ⚠ MotionBERT embeddings unavailable — running bio-only experiments")
                print("    To get embeddings, either:")
                print("    1) Run extract_motionbert_embeddings.py separately")
                print("    2) Export from Colab: np.save('motionbert_emb_train.npy', X_emb_train)")
                print("       Then copy to cache/ directory")
        except Exception as e:
            print(f"  ⚠ Extraction failed: {e}")
            print("  Running bio-only experiments")

    # ════════════════════════════════════════════════════════════════════════
    #  ABLATION STUDY
    # ════════════════════════════════════════════════════════════════════════

    print("\n" + "═"*60)
    print("  ABLATION STUDY: v24b")
    print("═"*60)

    all_results = {}

    # Exp B: Biomechanical features only (always runs)
    r, avg = run_experiment(f"B: Biomechanical Only ({X_bio_train.shape[1]})", X_bio_train, y_dict, pids_tr)
    all_results["B_bio_only"] = {"per_target": r, "avg": avg}

    if have_embeddings:
        # ── PCA on embeddings ──
        print("\n📊 PCA on MotionBERT embeddings...")
        pca_results = {}
        for n_comp in [50, 100, 200]:
            pca = PCA(n_components=n_comp, random_state=SEED)
            X_pca_tr = pca.fit_transform(X_emb_train)
            X_pca_te = pca.transform(X_emb_test)
            pca_results[n_comp] = (X_pca_tr, X_pca_te)
            print(f"  PCA({n_comp}): {pca.explained_variance_ratio_.sum():.1%} variance")

        # Exp A: MotionBERT embeddings only
        r, avg = run_experiment("A: MotionBERT Embeddings Only (8704)", X_emb_train, y_dict, pids_tr)
        all_results["A_emb_only"] = {"per_target": r, "avg": avg}

        # Exp C: Embeddings + Biomechanical
        X_c_tr = np.hstack([X_emb_train, X_bio_train])
        X_c_te = np.hstack([X_emb_test, X_bio_test])
        r, avg = run_experiment(f"C: Embeddings + Biomechanical ({X_c_tr.shape[1]})", X_c_tr, y_dict, pids_tr)
        all_results["C_emb_bio"] = {"per_target": r, "avg": avg}

        # Exp D: PCA(100) Embeddings + Biomechanical
        X_d_tr = np.hstack([pca_results[100][0], X_bio_train])
        X_d_te = np.hstack([pca_results[100][1], X_bio_test])
        r, avg = run_experiment(f"D: PCA(100) + Biomechanical ({X_d_tr.shape[1]})", X_d_tr, y_dict, pids_tr)
        all_results["D_pca100_bio"] = {"per_target": r, "avg": avg}

        # Exp E: PCA(200) Embeddings + Biomechanical
        X_e_tr = np.hstack([pca_results[200][0], X_bio_train])
        X_e_te = np.hstack([pca_results[200][1], X_bio_test])
        r, avg = run_experiment(f"E: PCA(200) + Biomechanical ({X_e_tr.shape[1]})", X_e_tr, y_dict, pids_tr)
        all_results["E_pca200_bio"] = {"per_target": r, "avg": avg}

        # Exp F: PCA(50) Embeddings + Biomechanical
        X_f_tr = np.hstack([pca_results[50][0], X_bio_train])
        X_f_te = np.hstack([pca_results[50][1], X_bio_test])
        r, avg = run_experiment(f"F: PCA(50) + Biomechanical ({X_f_tr.shape[1]})", X_f_tr, y_dict, pids_tr)
        all_results["F_pca50_bio"] = {"per_target": r, "avg": avg}

    # ════════════════════════════════════════════════════════════════════════
    #  RESULTS SUMMARY
    # ════════════════════════════════════════════════════════════════════════

    print("\n" + "═"*60)
    print("  FINAL RESULTS SUMMARY")
    print("═"*60)
    print(f"  {'Experiment':<45s} {'Angle':>8s} {'Depth':>8s} {'L/R':>8s} {'AVG':>8s}")
    print(f"  {'-'*77}")
    best_name, best_avg = None, 1.0
    for name, res in all_results.items():
        pt = res["per_target"]
        avg = res["avg"]
        label = name.replace("_", " ")
        print(f"  {label:<45s} {pt.get('angle',0):8.6f} {pt.get('depth',0):8.6f} {pt.get('left_right',0):8.6f} {avg:8.6f}")
        if avg < best_avg:
            best_avg = avg; best_name = name
    print(f"\n  ★ Best: {best_name} → {best_avg:.6f}")

    # ── Generate submissions ──
    print("\n📤 Generating submissions...")

    generate_submission(X_bio_train, y_dict, pids_tr, X_bio_test, pids_te, test_ids,
                        os.path.join(SUB_DIR, "v24b_bio_only.csv"))

    if have_embeddings:
        generate_submission(X_emb_train, y_dict, pids_tr, X_emb_test, pids_te, test_ids,
                            os.path.join(SUB_DIR, "v24b_emb_only.csv"))

        best_configs = {
            "A": (X_emb_train, X_emb_test),
            "B": (X_bio_train, X_bio_test),
            "C": (X_c_tr, X_c_te),
            "D": (X_d_tr, X_d_te),
            "E": (X_e_tr, X_e_te),
            "F": (X_f_tr, X_f_te),
        }
        for key, (Xtr, Xte) in best_configs.items():
            if key in best_name:
                generate_submission(Xtr, y_dict, pids_tr, Xte, pids_te, test_ids,
                                    os.path.join(SUB_DIR, "v24b_best.csv"))
                break

        generate_submission(X_d_tr, y_dict, pids_tr, X_d_te, pids_te, test_ids,
                            os.path.join(SUB_DIR, "v24b_pca100_bio.csv"))

    # Save results
    results_path = os.path.join(BASE_DIR, "results", "v24b_ablation.json")
    os.makedirs(os.path.join(BASE_DIR, "results"), exist_ok=True)
    with open(results_path, "w") as f:
        json_lib.dump(all_results, f, indent=2, default=str)
    print(f"  Results saved: {results_path}")

    print(f"\n✅ Total time: {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    import sys
    main()
