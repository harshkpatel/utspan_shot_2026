#!/usr/bin/env python3
"""Generate LoRA fine-tuning Colab notebook for MotionBERT.

Two training configs:
  V1: Basic LoRA (rank=8, lr=1e-4, no extra regularization)
  V2: Regularized LoRA (rank=4, lr=5e-5, dropout=0.3, weight_decay=0.1, early stopping)

Plus: Per-PID specialized models (5 models, one per participant).
"""
import json, os

def md(source):
    lines = source.split("\n")
    src = [line + "\n" for line in lines[:-1]] + [lines[-1]]
    return {"cell_type": "markdown", "metadata": {}, "source": src}

def code(source):
    return {"cell_type": "code", "metadata": {}, "source": source.split("\n"), "outputs": [], "execution_count": None}

# Read DSTformer from v24b pipeline for reference on architecture
V24B_PATH = os.path.join(os.path.dirname(__file__), "..", "pipelines", "29_v24b_motionbert_biomech.py")
# Read H36M biomech features
with open(V24B_PATH) as f:
    v24b_lines = f.readlines()
bio_start = bio_end = None
for i, line in enumerate(v24b_lines):
    if "def joint_angle_3d" in line and bio_start is None: bio_start = i
    if "def compute_smse" in line and bio_start is not None: bio_end = i; break
bio_code = "".join(v24b_lines[bio_start:bio_end]).rstrip()

cells = []

# ══════════════════════════════════════════════════════════════════════
#  TITLE
# ══════════════════════════════════════════════════════════════════════
cells.append(md(
    "# MotionBERT LoRA Fine-Tuning for Basketball Free-Throw Prediction\n\n"
    "**Strategy**: Fine-tune MotionBERT's DSTformer with Low-Rank Adaptation (LoRA)\n"
    "to learn basketball-specific motion patterns from our 345 training shots.\n\n"
    "**Three approaches:**\n"
    "1. **V1 Basic LoRA**: rank=8, lr=1e-4, minimal regularization\n"
    "2. **V2 Regularized LoRA**: rank=4, lr=5e-5, dropout=0.3, weight_decay=0.1, early stopping\n"
    "3. **Per-PID models**: 5 separate fine-tuned models (one per shooter)\n\n"
    "**Per-PID data distribution:**\n"
    "| PID | Train | Test | Angle | Depth | L/R |\n"
    "|-----|-------|------|-------|-------|-----|\n"
    "| 1 | 70 | 23 | 44.4±1.3 | 11.3±4.5 | -0.8±4.1 |\n"
    "| 2 | 66 | 22 | 42.6±2.1 | 10.9±4.3 | -0.1±3.7 |\n"
    "| 3 | 68 | 22 | 48.0±1.6 | 9.5±2.3 | -1.2±2.9 |\n"
    "| 4 | 67 | 22 | 52.3±2.7 | 9.1±4.9 | -0.6±3.9 |\n"
    "| 5 | 74 | 24 | 40.6±4.1 | 7.6±8.2 | -1.0±4.2 |"
))

# ══════════════════════════════════════════════════════════════════════
#  SETUP
# ══════════════════════════════════════════════════════════════════════
cells.append(code("""!pip install -q huggingface_hub

import json as json_lib, math, time, warnings, os, copy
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
ESSENTIAL_PARTS = [
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_thumb", "left_pinky",
    "right_thumb", "right_pinky", "mid_hip", "neck", "nose",
]
KEYPOINT_COLS = [f"{p}_{a}" for p in ESSENTIAL_PARTS for a in ["x", "y", "z"]]
MAX_FRAMES = 243
H36M_DIRECT_MAP = {0: "mid_hip", 1: "right_hip", 2: "right_knee", 3: "right_ankle",
    4: "left_hip", 5: "left_knee", 6: "left_ankle", 8: "neck", 9: "nose",
    10: "right_wrist", 11: "right_elbow", 12: "right_shoulder",
    13: "left_shoulder", 14: "left_elbow", 15: "left_wrist"}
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
    print(f"  PID {pid}: {mask.sum()} train / {(pids_te==pid).sum()} test")"""))

# ══════════════════════════════════════════════════════════════════════
#  H36M PREPROCESSING
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## H36M Skeleton Preprocessing"))
cells.append(code("""def build_h36m_sequences(ts_dict, n_samples):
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
        skeleton[:, 7, :] = (skeleton[:, 0, :] + skeleton[:, 8, :]) / 2.0
        skeleton[:, 16, :] = (skeleton[:, 12, :] + skeleton[:, 13, :]) / 2.0
        sequences.append(skeleton)
    return sequences, lengths

def preprocess_skeleton(seq):
    hip = seq[:, 0:1, :]
    centered = seq - hip
    r_sh = centered[:, 12, :]; l_sh = centered[:, 13, :]
    torso_len = np.mean([np.linalg.norm(r_sh, axis=-1).mean(),
                         np.linalg.norm(l_sh, axis=-1).mean()])
    if torso_len > 0.01: centered = centered / torso_len
    return centered.astype(np.float32)

def pad_sequence(seq, max_len=MAX_FRAMES):
    T, J, C = seq.shape
    if T >= max_len: return seq[:max_len]
    padded = np.zeros((max_len, J, C), dtype=np.float32)
    padded[:T] = seq
    return padded

train_seqs, train_lengths = build_h36m_sequences(train_ts, len(train_df))
test_seqs, test_lengths = build_h36m_sequences(test_ts, len(test_df))
train_lengths = [min(l, MAX_FRAMES) for l in train_lengths]
test_lengths = [min(l, MAX_FRAMES) for l in test_lengths]

X_train = np.stack([pad_sequence(preprocess_skeleton(s)) for s in train_seqs])
X_test = np.stack([pad_sequence(preprocess_skeleton(s)) for s in test_seqs])
print(f"Padded: train={X_train.shape}, test={X_test.shape}")

# Targets as tensor (multi-target: angle, depth, left_right)
y_train = np.column_stack([y_dict[t] for t in TARGET_COLS]).astype(np.float32)
# Normalize targets for training
y_means = y_train.mean(axis=0)
y_stds = y_train.std(axis=0) + 1e-8
y_train_norm = (y_train - y_means) / y_stds
print(f"Targets: {y_train.shape}, means={y_means}, stds={y_stds}")"""))

# ══════════════════════════════════════════════════════════════════════
#  DSTFORMER + LORA
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## DSTformer Architecture + LoRA Adapters\n\n"
    "LoRA injects low-rank matrices into attention `qkv` and `proj` layers.\n"
    "Only LoRA params + regression head are trained; backbone is frozen."))

cells.append(code("""# ── Full DSTformer (using original names for checkpoint compatibility) ──
def drop_path(x, dp=0., training=False):
    if dp==0. or not training: return x
    k=1-dp; s=(x.shape[0],)+(1,)*(x.ndim-1)
    r=k+torch.rand(s,dtype=x.dtype,device=x.device); r.floor_()
    return x.div(k)*r

class DropPath(nn.Module):
    def __init__(self, dp=None): super().__init__(); self.dp=dp
    def forward(self, x): return drop_path(x, self.dp, self.training)

def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    def _norm_cdf(x): return (1.+math.erf(x/math.sqrt(2.)))/2.
    with torch.no_grad():
        l = _norm_cdf((a-mean)/std); u = _norm_cdf((b-mean)/std)
        tensor.uniform_(2*l-1, 2*u-1); tensor.erfinv_()
        tensor.mul_(std*math.sqrt(2.)); tensor.add_(mean)
        tensor.clamp_(a,b); return tensor

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., st_mode="vanilla"):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.mode = st_mode

    def forward(self, x, seqlen=1):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.mode == "spatial":
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        else:  # temporal
            q = q.reshape(-1, seqlen, self.num_heads, N, C // self.num_heads).permute(0, 2, 3, 1, 4)
            k = k.reshape(-1, seqlen, self.num_heads, N, C // self.num_heads).permute(0, 2, 3, 1, 4)
            v = v.reshape(-1, seqlen, self.num_heads, N, C // self.num_heads).permute(0, 2, 3, 1, 4)
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = (attn @ v).permute(0, 3, 2, 1, 4).reshape(B, N, C)
        return self.proj_drop(self.proj(x))

class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm, st_mode="stage_st"):
        super().__init__()
        self.st_mode = st_mode
        self.norm1_s = norm_layer(dim); self.norm1_t = norm_layer(dim)
        self.attn_s = Attention(dim, num_heads, qkv_bias, qk_scale, attn_drop, drop, st_mode="spatial")
        self.attn_t = Attention(dim, num_heads, qkv_bias, qk_scale, attn_drop, drop, st_mode="temporal")
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2_s = norm_layer(dim); self.norm2_t = norm_layer(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp_s = Mlp(dim, mlp_hidden, dim, nn.GELU, drop)
        self.mlp_t = Mlp(dim, mlp_hidden, dim, nn.GELU, drop)

    def forward(self, x, seqlen=1):
        if self.st_mode == "stage_st":
            x = x + self.drop_path(self.attn_s(self.norm1_s(x), seqlen))
            x = x + self.drop_path(self.mlp_s(self.norm2_s(x)))
            x = x + self.drop_path(self.attn_t(self.norm1_t(x), seqlen))
            x = x + self.drop_path(self.mlp_t(self.norm2_t(x)))
        else:
            x = x + self.drop_path(self.attn_t(self.norm1_t(x), seqlen))
            x = x + self.drop_path(self.mlp_t(self.norm2_t(x)))
            x = x + self.drop_path(self.attn_s(self.norm1_s(x), seqlen))
            x = x + self.drop_path(self.mlp_s(self.norm2_s(x)))
        return x

class DSTformer(nn.Module):
    def __init__(self, dim_in=3, dim_out=3, dim_feat=256, dim_rep=512,
                 depth=5, num_heads=8, mlp_ratio=4,
                 num_joints=17, maxlen=243,
                 qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm, att_fuse=True):
        super().__init__()
        self.dim_feat = dim_feat
        self.joints_embed = nn.Linear(dim_in, dim_feat)
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks_st = nn.ModuleList([
            Block(dim_feat, num_heads, mlp_ratio, qkv_bias, qk_scale,
                  drop_rate, attn_drop_rate, dpr[i], norm_layer, "stage_st")
            for i in range(depth)])
        self.blocks_ts = nn.ModuleList([
            Block(dim_feat, num_heads, mlp_ratio, qkv_bias, qk_scale,
                  drop_rate, attn_drop_rate, dpr[i], norm_layer, "stage_ts")
            for i in range(depth)])
        self.norm = norm_layer(dim_feat)
        self.pre_logits = nn.Sequential(OrderedDict([
            ('fc', nn.Linear(dim_feat, dim_rep)), ('act', nn.Tanh())
        ])) if dim_rep else nn.Identity()
        self.head = nn.Linear(dim_rep, dim_out) if dim_out > 0 else nn.Identity()
        self.temp_embed = nn.Parameter(torch.zeros(1, maxlen, 1, dim_feat))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_joints, dim_feat))
        trunc_normal_(self.temp_embed, std=.02)
        trunc_normal_(self.pos_embed, std=.02)
        self.apply(self._init_weights)
        self.att_fuse = att_fuse
        if att_fuse:
            self.ts_attn = nn.ModuleList([nn.Linear(dim_feat*2, 2) for _ in range(depth)])
            for i in range(depth):
                self.ts_attn[i].weight.data.fill_(0)
                self.ts_attn[i].bias.data.fill_(0.5)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None: nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, return_rep=False):
        B, F, J, C = x.shape
        x = x.reshape(-1, J, C); BF = x.shape[0]
        x = self.joints_embed(x)
        x = x + self.pos_embed
        _, J, C = x.shape
        x = x.reshape(-1, F, J, C) + self.temp_embed[:, :F, :, :]
        x = x.reshape(BF, J, C)
        x = self.pos_drop(x)
        for i, (blk_st, blk_ts) in enumerate(zip(self.blocks_st, self.blocks_ts)):
            x_st = blk_st(x, F); x_ts = blk_ts(x, F)
            if self.att_fuse:
                alpha = self.ts_attn[i](torch.cat([x_st, x_ts], dim=-1)).softmax(-1)
                x = x_st * alpha[:,:,0:1] + x_ts * alpha[:,:,1:2]
            else:
                x = (x_st + x_ts) * 0.5
        x = self.norm(x)
        x = x.reshape(B, F, J, -1)
        x = self.pre_logits(x)
        if return_rep:
            return x
        return self.head(x)

    def get_representation(self, x):
        return self.forward(x, return_rep=True)

print("DSTformer defined (full names for checkpoint compatibility)")"""))

# ══════════════════════════════════════════════════════════════════════
#  LORA MODULE
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## LoRA Adapter Module"))
cells.append(code("""class LoRALinear(nn.Module):
    \"\"\"LoRA adapter wrapping a frozen linear layer.\"\"\"
    def __init__(self, original_linear, rank=8, alpha=16, lora_dropout=0.0):
        super().__init__()
        self.original = original_linear
        in_f = original_linear.in_features
        out_f = original_linear.out_features
        self.rank = rank
        self.scaling = alpha / rank

        # Freeze original
        for p in self.original.parameters():
            p.requires_grad = False

        # LoRA matrices
        self.lora_A = nn.Parameter(torch.zeros(in_f, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, out_f))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        self.lora_dropout = nn.Dropout(lora_dropout) if lora_dropout > 0 else nn.Identity()

    def forward(self, x):
        base = self.original(x)
        lora = self.lora_dropout(x) @ self.lora_A @ self.lora_B * self.scaling
        return base + lora

def inject_lora(model, rank=8, alpha=16, lora_dropout=0.0, target_modules=["qkv", "proj"]):
    \"\"\"Inject LoRA adapters into DSTformer attention layers.\"\"\"
    lora_params = []
    replaced = 0

    for name, module in model.named_modules():
        if isinstance(module, Attention):
            for target in target_modules:
                if hasattr(module, target):
                    original = getattr(module, target)
                    if isinstance(original, nn.Linear):
                        lora_layer = LoRALinear(original, rank, alpha, lora_dropout)
                        setattr(module, target, lora_layer)
                        lora_params.extend([lora_layer.lora_A, lora_layer.lora_B])
                        replaced += 1

    print(f"Injected LoRA into {replaced} layers (rank={rank}, alpha={alpha}, dropout={lora_dropout})")
    n_lora = sum(p.numel() for p in lora_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"LoRA params: {n_lora:,} / {n_total:,} total ({100*n_lora/n_total:.2f}%)")
    return lora_params

class MotionBERTRegressor(nn.Module):
    \"\"\"MotionBERT backbone + regression head for shooting outcome prediction.\"\"\"
    def __init__(self, backbone, hidden_dim=256, n_targets=3, head_dropout=0.3):
        super().__init__()
        self.backbone = backbone
        self.pool = "mean"  # mean pooling over frames and joints
        # Regression head: 512 → hidden → targets
        self.head = nn.Sequential(
            nn.LayerNorm(512),
            nn.Dropout(head_dropout),
            nn.Linear(512, hidden_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, n_targets),
        )

    def forward(self, x):
        # x: (B, F, J, 3)
        rep = self.backbone.get_representation(x)  # (B, F, J, 512)
        pooled = rep.mean(dim=(1, 2))  # (B, 512) — mean over frames & joints
        return self.head(pooled)

print("LoRA + Regressor defined")"""))

# ══════════════════════════════════════════════════════════════════════
#  LOAD PRETRAINED MODEL
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Load Pretrained MotionBERT\n\nUses HF token from Colab Secrets (🔑)."))
cells.append(code("""from huggingface_hub import hf_hub_download
from google.colab import userdata

try:
    hf_token = userdata.get('HF_TOKEN')
    print("Using HF token from Colab Secrets")
except Exception:
    hf_token = None

ckpt_path = hf_hub_download(
    repo_id="walterzhu/MotionBERT",
    filename="checkpoint/pretrain/MB_release/latest_epoch.bin",
    token=hf_token
)

def load_pretrained_backbone():
    model = DSTformer(dim_in=3, dim_out=3, dim_feat=512, dim_rep=512,
                      depth=5, num_heads=8, mlp_ratio=2,
                      norm_layer=nn.LayerNorm, maxlen=243, num_joints=17)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    if 'model' in ckpt: state = ckpt['model']
    elif 'model_pos' in ckpt: state = ckpt['model_pos']
    else: state = ckpt
    state = {k.replace('module.', '').replace('backbone.', ''): v for k, v in state.items()}
    m, u = model.load_state_dict(state, strict=False)
    print(f"  Loaded backbone: Missing={len(m)}, Unexpected={len(u)}")
    return model

backbone = load_pretrained_backbone()
print(f"  Backbone params: {sum(p.numel() for p in backbone.parameters()):,}")"""))

# ══════════════════════════════════════════════════════════════════════
#  TRAINING FUNCTIONS
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Training & Evaluation Functions"))
cells.append(code("""def compute_smse(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)

def train_lora_model(X_data, y_data, config, device, val_idx=None):
    \"\"\"Train a LoRA fine-tuned MotionBERT model.

    Args:
        X_data: (N, 243, 17, 3) skeleton sequences
        y_data: (N, 3) normalized targets
        config: dict with rank, alpha, lr, epochs, dropout, weight_decay, patience
        device: torch device
        val_idx: optional validation indices for early stopping

    Returns:
        trained model, training losses
    \"\"\"
    # Fresh backbone
    backbone = load_pretrained_backbone()

    # Freeze backbone
    for p in backbone.parameters():
        p.requires_grad = False

    # Inject LoRA
    lora_params = inject_lora(
        backbone,
        rank=config.get("rank", 8),
        alpha=config.get("alpha", 16),
        lora_dropout=config.get("lora_dropout", 0.0),
    )

    # Build full model
    model = MotionBERTRegressor(
        backbone,
        hidden_dim=config.get("head_hidden", 256),
        n_targets=3,
        head_dropout=config.get("head_dropout", 0.3),
    ).to(device)

    # Trainable params: LoRA + head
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
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = model(X_tr)
        loss = F.mse_loss(pred, y_tr)

        # L2 on LoRA params specifically
        lora_reg = sum(p.pow(2).sum() for p in lora_params) * config.get("lora_weight_decay", 0.0)
        total_loss = loss + lora_reg

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        losses.append(loss.item())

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
            msg = f"    Epoch {epoch+1}/{epochs}: loss={loss.item():.6f}"
            if X_val is not None: msg += f" val={val_loss:.6f}"
            print(msg)

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, losses

@torch.no_grad()
def predict(model, X_data, device):
    model.eval()
    X = torch.FloatTensor(X_data).to(device)
    # Process in batches to avoid OOM
    preds = []
    for i in range(0, len(X), 32):
        preds.append(model(X[i:i+32]).cpu().numpy())
    return np.concatenate(preds, axis=0)

print("Training functions ready")"""))

# ══════════════════════════════════════════════════════════════════════
#  V1: BASIC LORA
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## V1: Basic LoRA Fine-Tuning\n\n"
    "Higher rank, higher learning rate, no extra regularization.\n"
    "Learns faster but is more prone to overfitting."))

cells.append(code("""CONFIG_V1 = {
    "rank": 8, "alpha": 16, "lora_dropout": 0.0,
    "lr": 1e-4, "weight_decay": 0.01,
    "epochs": 100, "patience": 15,
    "head_hidden": 256, "head_dropout": 0.2,
    "lora_weight_decay": 0.0,
}

print("="*60)
print("  V1: BASIC LoRA (rank=8, lr=1e-4)")
print("="*60)

# LOOCV
oof_v1 = np.zeros((len(X_train), 3))
t0 = time.time()

for fold_idx in range(len(X_train)):
    if fold_idx % 25 == 0:
        print(f"  Fold {fold_idx}/{len(X_train)}...", flush=True)
    model, _ = train_lora_model(X_train, y_train_norm, CONFIG_V1, device, val_idx=[fold_idx])
    pred_norm = predict(model, X_train[fold_idx:fold_idx+1], device)
    oof_v1[fold_idx] = pred_norm[0] * y_stds + y_means
    del model; torch.cuda.empty_cache()

print(f"\\nV1 LOOCV Results ({time.time()-t0:.0f}s):")
for i, t in enumerate(TARGET_COLS):
    smse = compute_smse(y_train[:, i], oof_v1[:, i], t)
    print(f"  {t}: sMSE = {smse:.6f}")
avg_v1 = np.mean([compute_smse(y_train[:, i], oof_v1[:, i], t) for i, t in enumerate(TARGET_COLS)])
print(f"  ★ AVERAGE: {avg_v1:.6f}")"""))

# ══════════════════════════════════════════════════════════════════════
#  V2: REGULARIZED LORA
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## V2: Regularized LoRA Fine-Tuning\n\n"
    "Lower rank, lower LR, more dropout, weight decay, early stopping.\n"
    "Trades learning speed for robustness."))

cells.append(code("""CONFIG_V2 = {
    "rank": 4, "alpha": 8, "lora_dropout": 0.3,
    "lr": 5e-5, "weight_decay": 0.1,
    "epochs": 150, "patience": 10,
    "head_hidden": 128, "head_dropout": 0.4,
    "lora_weight_decay": 0.01,
}

print("="*60)
print("  V2: REGULARIZED LoRA (rank=4, lr=5e-5, dropout=0.3)")
print("="*60)

oof_v2 = np.zeros((len(X_train), 3))
t0 = time.time()

for fold_idx in range(len(X_train)):
    if fold_idx % 25 == 0:
        print(f"  Fold {fold_idx}/{len(X_train)}...", flush=True)
    model, _ = train_lora_model(X_train, y_train_norm, CONFIG_V2, device, val_idx=[fold_idx])
    pred_norm = predict(model, X_train[fold_idx:fold_idx+1], device)
    oof_v2[fold_idx] = pred_norm[0] * y_stds + y_means
    del model; torch.cuda.empty_cache()

print(f"\\nV2 LOOCV Results ({time.time()-t0:.0f}s):")
for i, t in enumerate(TARGET_COLS):
    smse = compute_smse(y_train[:, i], oof_v2[:, i], t)
    print(f"  {t}: sMSE = {smse:.6f}")
avg_v2 = np.mean([compute_smse(y_train[:, i], oof_v2[:, i], t) for i, t in enumerate(TARGET_COLS)])
print(f"  ★ AVERAGE: {avg_v2:.6f}")"""))

# ══════════════════════════════════════════════════════════════════════
#  V3: PER-PID MODELS
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## V3: Per-PID LoRA Models\n\n"
    "5 separate LoRA-tuned models, one per participant.\n"
    "Each model specializes in one shooter's unique biomechanics.\n"
    "Uses the regularized config since per-PID data is even smaller (~70 shots each)."))

cells.append(code("""CONFIG_PID = {
    "rank": 4, "alpha": 8, "lora_dropout": 0.2,
    "lr": 3e-5, "weight_decay": 0.1,
    "epochs": 200, "patience": 15,
    "head_hidden": 64, "head_dropout": 0.3,
    "lora_weight_decay": 0.01,
}

print("="*60)
print("  V3: PER-PID LoRA MODELS")
print("="*60)

oof_pid = np.zeros((len(X_train), 3))
unique_pids = sorted(np.unique(pids_tr))
t0 = time.time()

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

    # LOOCV within this PID
    for local_idx in range(len(pid_idx)):
        if local_idx % 15 == 0:
            print(f"    Fold {local_idx}/{len(pid_idx)}...", flush=True)
        model, _ = train_lora_model(X_pid, y_pid_norm, CONFIG_PID, device, val_idx=[local_idx])
        pred_norm = predict(model, X_pid[local_idx:local_idx+1], device)
        oof_pid[pid_idx[local_idx]] = pred_norm[0] * pid_stds + pid_means
        del model; torch.cuda.empty_cache()

print(f"\\nV3 Per-PID LOOCV Results ({time.time()-t0:.0f}s):")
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
#  COMPARISON TABLE
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Results Comparison"))
cells.append(code("""print(f"{'Method':<35s} {'Angle':>8s} {'Depth':>8s} {'L/R':>8s} {'AVG':>8s}")
print("-"*67)
for label, oof in [("V1: Basic LoRA (rank=8)", oof_v1),
                    ("V2: Regularized LoRA (rank=4)", oof_v2),
                    ("V3: Per-PID LoRA", oof_pid)]:
    scores = [compute_smse(y_train[:, i], oof[:, i], t) for i, t in enumerate(TARGET_COLS)]
    avg = np.mean(scores)
    print(f"{label:<35s} {scores[0]:8.6f} {scores[1]:8.6f} {scores[2]:8.6f} {avg:8.6f}")"""))

# ══════════════════════════════════════════════════════════════════════
#  GENERATE SUBMISSIONS
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Generate Submissions\n\nTrain final models on full data and predict test set."))
cells.append(code("""def train_and_predict(X_tr, y_tr, X_te, config, label):
    \"\"\"Train on full train set, predict test.\"\"\"
    print(f"\\n  Training {label}...")
    y_norm = (y_tr - y_means) / y_stds
    model, losses = train_lora_model(X_tr, y_norm, config, device, val_idx=None)
    preds_norm = predict(model, X_te, device)
    preds = preds_norm * y_stds + y_means
    del model; torch.cuda.empty_cache()
    return preds

def save_submission(preds, fname):
    sub = pd.DataFrame({"id": test_ids})
    for i, t in enumerate(TARGET_COLS):
        lo, hi = SCALER_INFO[t]
        sub[f"scaled_{t}"] = np.clip((preds[:, i] - lo) / (hi - lo), 0, 1)
    sub.to_csv(fname, index=False)
    print(f"  Saved: {fname}")

# V1 submission
preds_v1 = train_and_predict(X_train, y_train, X_test, CONFIG_V1, "V1 Basic LoRA")
save_submission(preds_v1, "lora_v1_basic.csv")

# V2 submission
preds_v2 = train_and_predict(X_train, y_train, X_test, CONFIG_V2, "V2 Regularized LoRA")
save_submission(preds_v2, "lora_v2_regularized.csv")

# V3 Per-PID submission
print("\\n  Training V3 Per-PID models...")
preds_v3 = np.zeros((len(X_test), 3))
for pid in unique_pids:
    tr_mask = pids_tr == pid
    te_mask = pids_te == pid
    X_pid_tr = X_train[tr_mask]
    y_pid_tr = y_train[tr_mask]
    X_pid_te = X_test[te_mask]

    pid_means = y_pid_tr.mean(axis=0)
    pid_stds = y_pid_tr.std(axis=0) + 1e-8
    y_pid_norm = (y_pid_tr - pid_means) / pid_stds

    # Train per-PID config with more epochs (no val split)
    cfg = CONFIG_PID.copy()
    cfg["epochs"] = 200
    cfg["patience"] = 999  # no early stopping for final model

    model, _ = train_lora_model(X_pid_tr, y_pid_norm, cfg, device, val_idx=None)
    pred_norm = predict(model, X_pid_te, device)
    preds_v3[te_mask] = pred_norm * pid_stds + pid_means
    print(f"    PID {pid}: {te_mask.sum()} predictions")
    del model; torch.cuda.empty_cache()

save_submission(preds_v3, "lora_v3_perpid.csv")"""))

# ══════════════════════════════════════════════════════════════════════
#  DOWNLOAD
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Download"))
cells.append(code("""from google.colab import files
for f in ["lora_v1_basic.csv", "lora_v2_regularized.csv", "lora_v3_perpid.csv"]:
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

out = "notebooks/v25_lora_finetune.ipynb"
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
