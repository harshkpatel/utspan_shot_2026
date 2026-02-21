#!/usr/bin/env python3
"""Generate v24b Colab notebook: MotionBERT + Biomechanical Features + Ablation Study."""
import json
import os

def make_md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": [source]}

def make_code(source):
    return {"cell_type": "code", "metadata": {}, "source": source.split("\n"), "outputs": [], "execution_count": None}

cells = []

# ── Cell 0: Title ──
cells.append(make_md("# v24b: MotionBERT + Biomechanical Features + Ablation Study\n\n"
    "Combines MotionBERT frozen embeddings (8,704 dim) with **106 literature-driven biomechanical features** "
    "(release mechanics, kinetic chain timing, phase segmentation, follow-through analysis).\n\n"
    "Runs 6 ablation experiments with LOOCV + GPU-accelerated XGBoost."))

# ── Cell 1: Setup ──
cells.append(make_code("""!pip install -q xgboost huggingface_hub

import json as json_lib, math, time, warnings, os
from collections import OrderedDict
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
import torch, torch.nn as nn, torch.nn.functional as F

warnings.filterwarnings("ignore")
SEED = 42; np.random.seed(SEED); torch.manual_seed(SEED)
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

H36M_NAMES = ["Hip", "R_Hip", "R_Knee", "R_Ankle", "L_Hip", "L_Knee", "L_Ankle",
              "Spine", "Neck", "Nose", "R_Wrist", "R_Elbow", "R_Shoulder",
              "L_Shoulder", "L_Elbow", "L_Wrist", "Thorax"]
H36M = {name: idx for idx, name in enumerate(H36M_NAMES)}
H36M_DIRECT_MAP = {0: "mid_hip", 1: "right_hip", 2: "right_knee", 3: "right_ankle",
    4: "left_hip", 5: "left_knee", 6: "left_ankle", 8: "neck", 9: "nose",
    10: "right_wrist", 11: "right_elbow", 12: "right_shoulder",
    13: "left_shoulder", 14: "left_elbow", 15: "left_wrist"}

XGB_PARAMS = {
    "max_depth": 3, "learning_rate": 0.02, "n_estimators": 500,
    "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 10,
    "reg_alpha": 1.5, "reg_lambda": 5.0,
    "random_state": SEED, "n_jobs": -1, "verbosity": 0,
    "tree_method": "hist", "device": "cuda",
}
print("Setup complete")"""))

# ── Cell 2: Upload Data ──
cells.append(make_md("## Upload Data\nUpload your `train.csv` and `test.csv` files."))
cells.append(make_code("""from google.colab import files
uploaded = files.upload()  # Upload train.csv and test.csv"""))

# ── Cell 3: Load & Parse ──
cells.append(make_code("""def load_and_parse(csv_path):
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
test_ids = test_df["id"].values"""))

# ── Cell 4: H36M Remapping ──
cells.append(make_md("## H36M Joint Remapping & Preprocessing"))
cells.append(make_code("""def build_h36m_sequences(ts_dict, n_samples):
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

train_processed = [preprocess_skeleton(s) for s in train_seqs]
test_processed = [preprocess_skeleton(s) for s in test_seqs]
train_padded = np.stack([pad_sequence(s) for s in train_processed])
test_padded = np.stack([pad_sequence(s) for s in test_processed])
print(f"Train: {train_padded.shape}, Test: {test_padded.shape}")"""))

# ── Cell 5: DSTformer Architecture ──
cells.append(make_md("## MotionBERT DSTformer Architecture (Inlined)"))
cells.append(make_code("""def drop_path(x, drop_prob=0., training=False):
    if drop_prob == 0. or not training: return x
    keep = 1 - drop_prob
    shape = (x.shape[0],) + (1,)*(x.ndim-1)
    r = keep + torch.rand(shape, dtype=x.dtype, device=x.device); r.floor_()
    return x.div(keep)*r

class DropPath(nn.Module):
    def __init__(self, dp=None): super().__init__(); self.drop_prob = dp
    def forward(self, x): return drop_path(x, self.drop_prob, self.training)

def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x): return (1.+math.erf(x/math.sqrt(2.)))/2.
    with torch.no_grad():
        l, u = norm_cdf((a-mean)/std), norm_cdf((b-mean)/std)
        tensor.uniform_(2*l-1, 2*u-1); tensor.erfinv_()
        tensor.mul_(std*math.sqrt(2.)); tensor.add_(mean); tensor.clamp_(min=a, max=b)
        return tensor

def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)

class MLP_Block(nn.Module):
    def __init__(self, inf, hf=None, of=None, act=nn.GELU, drop=0.):
        super().__init__(); of=of or inf; hf=hf or inf
        self.fc1=nn.Linear(inf,hf); self.act=act(); self.fc2=nn.Linear(hf,of); self.drop=nn.Dropout(drop)
    def forward(self, x): return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))

class Attention(nn.Module):
    def __init__(self, dim, nh=8, qkv_bias=False, qk_scale=None, ad=0., pd=0., st_mode="vanilla"):
        super().__init__(); self.num_heads=nh; hd=dim//nh; self.scale=qk_scale or hd**-0.5
        self.attn_drop=nn.Dropout(ad); self.proj=nn.Linear(dim,dim); self.mode=st_mode
        if self.mode=="parallel": self.ts_attn=nn.Linear(dim*2,dim*2)
        self.qkv=nn.Linear(dim,dim*3,bias=qkv_bias); self.proj_drop=nn.Dropout(pd)
    def forward(self, x, seqlen=1):
        B,N,C=x.shape
        qkv=self.qkv(x).reshape(B,N,3,self.num_heads,C//self.num_heads).permute(2,0,3,1,4)
        q,k,v=qkv[0],qkv[1],qkv[2]
        if self.mode=="spatial": x=self._spatial(q,k,v)
        elif self.mode=="temporal": x=self._temporal(q,k,v,seqlen)
        else: raise NotImplementedError(self.mode)
        return self.proj_drop(self.proj(x))
    def _spatial(self, q,k,v):
        B,_,N,C=q.shape; a=(q@k.transpose(-2,-1))*self.scale; a=self.attn_drop(a.softmax(-1))
        return (a@v).transpose(1,2).reshape(B,N,C*self.num_heads)
    def _temporal(self, q,k,v,sl=8):
        B,_,N,C=q.shape
        qt=q.reshape(-1,sl,self.num_heads,N,C).permute(0,2,3,1,4)
        kt=k.reshape(-1,sl,self.num_heads,N,C).permute(0,2,3,1,4)
        vt=v.reshape(-1,sl,self.num_heads,N,C).permute(0,2,3,1,4)
        a=self.attn_drop((qt@kt.transpose(-2,-1)*self.scale).softmax(-1))
        return (a@vt).permute(0,3,2,1,4).reshape(B,N,C*self.num_heads)

class Block(nn.Module):
    def __init__(self, dim, nh, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm, st_mode="stage_st"):
        super().__init__(); self.st_mode=st_mode
        self.norm1_s=norm_layer(dim); self.norm1_t=norm_layer(dim)
        self.attn_s=Attention(dim,nh,qkv_bias,qk_scale,attn_drop,drop,st_mode="spatial")
        self.attn_t=Attention(dim,nh,qkv_bias,qk_scale,attn_drop,drop,st_mode="temporal")
        self.drop_path=DropPath(drop_path) if drop_path>0. else nn.Identity()
        self.norm2_s=norm_layer(dim); self.norm2_t=norm_layer(dim)
        hd=int(dim*mlp_ratio)
        self.mlp_s=MLP_Block(dim,hd,dim,nn.GELU,drop); self.mlp_t=MLP_Block(dim,hd,dim,nn.GELU,drop)
    def forward(self, x, seqlen=1):
        if self.st_mode=="stage_st":
            x=x+self.drop_path(self.attn_s(self.norm1_s(x),seqlen)); x=x+self.drop_path(self.mlp_s(self.norm2_s(x)))
            x=x+self.drop_path(self.attn_t(self.norm1_t(x),seqlen)); x=x+self.drop_path(self.mlp_t(self.norm2_t(x)))
        elif self.st_mode=="stage_ts":
            x=x+self.drop_path(self.attn_t(self.norm1_t(x),seqlen)); x=x+self.drop_path(self.mlp_t(self.norm2_t(x)))
            x=x+self.drop_path(self.attn_s(self.norm1_s(x),seqlen)); x=x+self.drop_path(self.mlp_s(self.norm2_s(x)))
        return x

class DSTformer(nn.Module):
    def __init__(self, dim_in=3, dim_out=3, dim_feat=256, dim_rep=512,
                 depth=5, num_heads=8, mlp_ratio=4, num_joints=17, maxlen=243,
                 qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm, att_fuse=True):
        super().__init__(); self.dim_out=dim_out; self.dim_feat=dim_feat
        self.joints_embed=nn.Linear(dim_in,dim_feat); self.pos_drop=nn.Dropout(p=drop_rate)
        dpr=[x.item() for x in torch.linspace(0,drop_path_rate,depth)]
        self.blocks_st=nn.ModuleList([Block(dim_feat,num_heads,mlp_ratio,qkv_bias,qk_scale,drop_rate,attn_drop_rate,dpr[i],norm_layer,"stage_st") for i in range(depth)])
        self.blocks_ts=nn.ModuleList([Block(dim_feat,num_heads,mlp_ratio,qkv_bias,qk_scale,drop_rate,attn_drop_rate,dpr[i],norm_layer,"stage_ts") for i in range(depth)])
        self.norm=norm_layer(dim_feat)
        self.pre_logits=nn.Sequential(OrderedDict([("fc",nn.Linear(dim_feat,dim_rep)),("act",nn.Tanh())])) if dim_rep else nn.Identity()
        self.head=nn.Linear(dim_rep,dim_out) if dim_out>0 else nn.Identity()
        self.temp_embed=nn.Parameter(torch.zeros(1,maxlen,1,dim_feat))
        self.pos_embed=nn.Parameter(torch.zeros(1,num_joints,dim_feat))
        trunc_normal_(self.temp_embed,std=.02); trunc_normal_(self.pos_embed,std=.02)
        self.apply(self._init_weights)
        self.att_fuse=att_fuse
        if self.att_fuse:
            self.ts_attn=nn.ModuleList([nn.Linear(dim_feat*2,2) for _ in range(depth)])
            for i in range(depth): self.ts_attn[i].weight.data.fill_(0); self.ts_attn[i].bias.data.fill_(0.5)
    def _init_weights(self, m):
        if isinstance(m,nn.Linear):
            trunc_normal_(m.weight,std=.02)
            if m.bias is not None: nn.init.constant_(m.bias,0)
        elif isinstance(m,nn.LayerNorm): nn.init.constant_(m.bias,0); nn.init.constant_(m.weight,1.0)
    def forward(self, x, return_rep=False):
        B,F,J,C=x.shape; x=x.reshape(-1,J,C); BF=x.shape[0]; x=self.joints_embed(x)
        x=x+self.pos_embed; _,J,C=x.shape; x=x.reshape(-1,F,J,C)+self.temp_embed[:,:F,:,:]
        x=x.reshape(BF,J,C); x=self.pos_drop(x)
        for idx,(bs,bt) in enumerate(zip(self.blocks_st,self.blocks_ts)):
            xs=bs(x,F); xt=bt(x,F)
            if self.att_fuse:
                a=self.ts_attn[idx](torch.cat([xs,xt],dim=-1)).softmax(-1)
                x=xs*a[:,:,0:1]+xt*a[:,:,1:2]
            else: x=(xs+xt)*0.5
        x=self.norm(x); x=x.reshape(B,F,J,-1); x=self.pre_logits(x)
        return x if return_rep else self.head(x)
    def get_representation(self, x): return self.forward(x, return_rep=True)

print("DSTformer defined")"""))

# ── Cell 6: Load MotionBERT & Extract Embeddings ──
cells.append(make_md("## Load MotionBERT & Extract Embeddings"))
cells.append(make_code("""from huggingface_hub import hf_hub_download

CKPT_PATH = hf_hub_download(repo_id="walterzhu/MotionBERT",
    filename="checkpoint/pretrain/MB_release/latest_epoch.bin")

model = DSTformer(dim_in=3, dim_out=3, dim_feat=512, dim_rep=512,
    depth=5, num_heads=8, mlp_ratio=2, norm_layer=nn.LayerNorm, maxlen=243, num_joints=17)
ckpt = torch.load(CKPT_PATH, map_location="cpu")
if "model" in ckpt: state = ckpt["model"]
elif "model_pos" in ckpt: state = ckpt["model_pos"]
else: state = ckpt
state = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()}
m, u = model.load_state_dict(state, strict=False)
print(f"Loaded: Missing={len(m)}, Unexpected={len(u)}")

model = model.to(device).eval()

@torch.no_grad()
def extract_embeddings(data, batch_size=16):
    all_emb = []
    for i in range(0, len(data), batch_size):
        batch = torch.FloatTensor(data[i:i+batch_size]).to(device)
        feat = model.get_representation(batch).mean(dim=1).reshape(batch.shape[0], -1)
        all_emb.append(feat.cpu().numpy())
    return np.concatenate(all_emb, axis=0)

t0 = time.time()
X_emb_train = extract_embeddings(train_padded)
X_emb_test = extract_embeddings(test_padded)
print(f"Embeddings: train={X_emb_train.shape}, test={X_emb_test.shape} ({time.time()-t0:.1f}s)")

# Free GPU memory
del model; torch.cuda.empty_cache()"""))

# ── Cell 7: Biomechanical Features ──
cells.append(make_md("## Biomechanical Feature Engineering (Literature-Driven)\n\n"
    "106 features based on:\n"
    "- **Release mechanics**: Joint angles, positions, velocities at the moment of ball release\n"
    "- **Kinetic chain timing**: Proximal-to-distal peak velocity ordering (from AQA literature)\n"
    "- **Phase segmentation**: Preparation, ascent, release, follow-through durations\n"
    "- **Follow-through analysis**: Trajectory straightness, deceleration, arm extension consistency\n"
    "- **SHAP-informed**: R_Wrist dominant for all targets, Head important for left_right"))

cells.append(make_code("""def joint_angle_3d(a, b, c):
    ba = a - b; bc = c - b
    cos_a = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-10)
    return np.degrees(np.arccos(np.clip(cos_a, -1, 1)))

def release_frame_h36m(seq, length):
    T = min(length, seq.shape[0])
    wrist = seq[:T, H36M["R_Wrist"], :]
    vel = np.diff(wrist, axis=0)
    speed = np.linalg.norm(vel, axis=1)
    speed_smooth = np.convolve(speed, np.ones(5)/5, mode="same")
    ss, se = int(T * 0.15), int(T * 0.95)
    if se <= ss + 1: return T // 2
    rf_speed = ss + int(np.argmax(speed_smooth[ss:se]))
    wy = wrist[:, 1]
    rf_y = ss + int(np.argmax(wy[ss:se]))
    y_range = np.max(wy) - np.min(wy)
    if y_range > 0.5: rf = int(0.4 * rf_speed + 0.6 * rf_y)
    else: rf = rf_speed
    return max(3, min(rf, T - 3))

def compute_biomechanical_features(sequences, lengths):
    feature_data = []
    for idx, (seq, length) in enumerate(zip(sequences, lengths)):
        T = min(length, seq.shape[0]); row = {}
        rf = release_frame_h36m(seq, length)
        row["bio_release_frame"] = rf
        row["bio_release_frame_ratio"] = rf / T

        def jpos(jn, frame):
            f = max(0, min(frame, T - 1))
            return seq[f, H36M[jn], :]

        # Joint positions at release
        r_wrist = jpos("R_Wrist", rf); r_elbow = jpos("R_Elbow", rf)
        r_shoulder = jpos("R_Shoulder", rf); r_hip = jpos("R_Hip", rf)
        r_knee = jpos("R_Knee", rf); r_ankle = jpos("R_Ankle", rf)
        l_wrist = jpos("L_Wrist", rf); l_shoulder = jpos("L_Shoulder", rf)
        l_elbow = jpos("L_Elbow", rf); hip = jpos("Hip", rf)
        neck = jpos("Neck", rf); l_hip = jpos("L_Hip", rf)
        l_knee = jpos("L_Knee", rf); l_ankle = jpos("L_Ankle", rf)
        head = jpos("Nose", rf)

        # 1. AT-RELEASE ANGLES
        row["bio_elbow_angle"] = joint_angle_3d(r_wrist, r_elbow, r_shoulder)
        row["bio_shoulder_angle"] = joint_angle_3d(r_elbow, r_shoulder, r_hip)
        row["bio_r_knee_angle"] = joint_angle_3d(r_hip, r_knee, r_ankle)
        row["bio_l_knee_angle"] = joint_angle_3d(l_hip, l_knee, l_ankle)
        trunk = neck - hip; trunk_len = np.linalg.norm(trunk)
        row["bio_trunk_forward_lean"] = np.degrees(np.arctan2(trunk[0], trunk[1])) if trunk_len > 1e-6 else 0
        row["bio_trunk_lateral_lean"] = np.degrees(np.arctan2(trunk[2], trunk[1])) if trunk_len > 1e-6 else 0
        row["bio_release_height"] = r_wrist[1]
        row["bio_release_height_above_hip"] = r_wrist[1] - hip[1]
        arm_vec = r_elbow - r_shoulder
        row["bio_shoulder_elevation"] = np.degrees(np.arctan2(arm_vec[1], np.sqrt(arm_vec[0]**2 + arm_vec[2]**2) + 1e-10))
        row["bio_guide_hand_sep"] = np.linalg.norm(l_wrist - r_wrist)
        row["bio_guide_hand_lateral"] = l_wrist[2] - r_wrist[2]
        row["bio_guide_hand_height"] = l_wrist[1] - r_wrist[1]
        row["bio_l_elbow_angle"] = joint_angle_3d(l_wrist, l_elbow, l_shoulder)
        row["bio_shoulder_height_asym"] = r_shoulder[1] - l_shoulder[1]
        row["bio_hip_alignment"] = r_hip[2] - l_hip[2]
        # Head position (SHAP says Head is important for left_right)
        row["bio_head_x"] = head[0]; row["bio_head_y"] = head[1]; row["bio_head_z"] = head[2]
        row["bio_head_lateral_offset"] = head[2] - hip[2]

        # 2. RELEASE VELOCITIES
        window = 3
        def jvel(jn, frame):
            f = max(window, min(frame, T - window - 1))
            return (seq[f+window, H36M[jn], :] - seq[f-window, H36M[jn], :]) / (2*window)

        v_wrist = jvel("R_Wrist", rf); v_elbow = jvel("R_Elbow", rf)
        v_shoulder = jvel("R_Shoulder", rf)
        wrist_speed = np.linalg.norm(v_wrist)
        row["bio_wrist_speed"] = wrist_speed
        row["bio_wrist_vy"] = v_wrist[1]; row["bio_wrist_vx"] = v_wrist[0]; row["bio_wrist_vz"] = v_wrist[2]
        horiz = np.sqrt(v_wrist[0]**2 + v_wrist[2]**2)
        row["bio_release_elev_angle"] = np.degrees(np.arctan2(v_wrist[1], horiz)) if horiz > 1e-6 else 0
        row["bio_release_lat_angle"] = np.degrees(np.arctan2(v_wrist[2], v_wrist[0])) if abs(v_wrist[0])+abs(v_wrist[2]) > 1e-6 else 0
        row["bio_wrist_v_sq"] = wrist_speed**2
        row["bio_elbow_speed"] = np.linalg.norm(v_elbow)
        row["bio_shoulder_speed"] = np.linalg.norm(v_shoulder)
        def jacc(jn, frame):
            f = max(window+1, min(frame, T-window-2))
            v1 = jvel(jn, f-1); v2 = jvel(jn, f+1)
            return (v2 - v1) / 2
        row["bio_wrist_acc"] = np.linalg.norm(jacc("R_Wrist", rf))

        # 3. KINETIC CHAIN TIMING
        chain = ["Hip", "R_Knee", "R_Shoulder", "R_Elbow", "R_Wrist"]
        peaks = {}
        for jn in chain:
            vel = np.diff(seq[:T, H36M[jn], :], axis=0)
            spd = np.linalg.norm(vel, axis=1)
            spd_s = np.convolve(spd, np.ones(3)/3, mode="same")
            peaks[jn] = int(np.argmax(spd_s))
        for k in range(len(chain)-1):
            row[f"bio_chain_{chain[k]}_{chain[k+1]}_gap"] = peaks[chain[k+1]] - peaks[chain[k]]
        correct = sum(1 for k in range(len(chain)-1) if peaks[chain[k]] <= peaks[chain[k+1]])
        row["bio_chain_quality"] = correct / (len(chain)-1)
        row["bio_chain_total_span"] = peaks["R_Wrist"] - peaks["Hip"]

        # 4. PHASE SEGMENTATION
        knee_angles = [joint_angle_3d(seq[t,H36M["R_Hip"]], seq[t,H36M["R_Knee"]], seq[t,H36M["R_Ankle"]]) for t in range(T)]
        knee_angles = np.array(knee_angles)
        search_end = min(rf, T)
        prep_end = int(np.argmin(knee_angles[:search_end])) if search_end > 5 else 0
        row["bio_prep_duration"] = prep_end; row["bio_prep_ratio"] = prep_end / T
        row["bio_ascent_duration"] = rf - prep_end; row["bio_ascent_ratio"] = (rf - prep_end) / T
        row["bio_follow_duration"] = T - rf; row["bio_follow_ratio"] = (T - rf) / T
        row["bio_max_knee_flexion"] = np.min(knee_angles[:search_end]) if search_end > 0 else 180
        row["bio_knee_at_release"] = knee_angles[min(rf, T-1)]
        row["bio_knee_ext_rate"] = (knee_angles[rf] - knee_angles[prep_end]) / (rf - prep_end) if rf > prep_end + 2 else 0
        hip_y = seq[:T, H36M["Hip"], 1]
        row["bio_hip_rise_speed"] = (hip_y[rf] - hip_y[prep_end]) / (rf - prep_end) if rf > prep_end + 2 else 0

        # 5. FOLLOW-THROUGH
        ft_len = min(30, T - rf)
        if ft_len > 3:
            ft_w = seq[rf:rf+ft_len, H36M["R_Wrist"], :]
            s2e = ft_w[-1] - ft_w[0]; path = np.sum(np.linalg.norm(np.diff(ft_w, axis=0), axis=1))
            row["bio_ft_straightness"] = np.linalg.norm(s2e) / (path + 1e-10)
            ft_vel = np.diff(ft_w, axis=0); ft_spd = np.linalg.norm(ft_vel, axis=1)
            if len(ft_spd) > 2:
                row["bio_ft_decel"] = ft_spd[0] - ft_spd[-1]
                row["bio_ft_speed_mean"] = np.mean(ft_spd); row["bio_ft_speed_std"] = np.std(ft_spd)
            else: row["bio_ft_decel"]=0; row["bio_ft_speed_mean"]=0; row["bio_ft_speed_std"]=0
            ft_ea = [joint_angle_3d(seq[t,H36M["R_Wrist"]], seq[t,H36M["R_Elbow"]], seq[t,H36M["R_Shoulder"]]) for t in range(rf, min(rf+ft_len, T))]
            row["bio_ft_elbow_mean"] = np.mean(ft_ea); row["bio_ft_elbow_std"] = np.std(ft_ea)
        else:
            for k in ["bio_ft_straightness","bio_ft_decel","bio_ft_speed_mean","bio_ft_speed_std","bio_ft_elbow_mean","bio_ft_elbow_std"]: row[k]=0

        # 6. TRAJECTORY STATS
        for jn in ["R_Wrist", "R_Elbow", "R_Shoulder", "Hip", "Neck"]:
            for ci, cn in enumerate(["x","y","z"]):
                vals = seq[:T, H36M[jn], ci]
                row[f"stat_{jn}_{cn}_mean"]=np.mean(vals); row[f"stat_{jn}_{cn}_std"]=np.std(vals)
                row[f"stat_{jn}_{cn}_range"]=np.max(vals)-np.min(vals)
        for jn in ["R_Wrist","R_Elbow","L_Wrist","L_Elbow"]:
            vel = np.diff(seq[:T, H36M[jn], :], axis=0); spd = np.linalg.norm(vel, axis=1)
            row[f"stat_{jn}_speed_mean"]=np.mean(spd); row[f"stat_{jn}_speed_max"]=np.max(spd); row[f"stat_{jn}_speed_std"]=np.std(spd)

        feature_data.append(row)
    return pd.DataFrame(feature_data).fillna(0)

t0 = time.time()
bio_train = compute_biomechanical_features(train_seqs, train_lengths)
bio_test = compute_biomechanical_features(test_seqs, test_lengths)
X_bio_train = bio_train.values; X_bio_test = bio_test.values
print(f"Biomechanical features: {bio_train.shape[1]} ({time.time()-t0:.1f}s)")"""))

# ── Cell 8: Evaluation Functions ──
cells.append(make_md("## LOOCV + XGBoost (GPU)"))
cells.append(make_code("""def compute_smse(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)

def xgb_loocv(X, y, pids, target, verbose=True):
    loo = LeaveOneOut(); n = len(y); oof = np.zeros(n)
    for fi, (tr, va) in enumerate(loo.split(X)):
        if verbose and fi % 50 == 0: print(f"{fi}/{n} ", end="", flush=True)
        scaler = StandardScaler()
        Xtr = np.nan_to_num(scaler.fit_transform(X[tr]), nan=0, posinf=0, neginf=0)
        Xva = np.nan_to_num(scaler.transform(X[va]), nan=0, posinf=0, neginf=0)
        pm = {p: np.mean(y[tr][pids[tr]==p]) for p in np.unique(pids[tr])}
        gm = np.mean(y[tr])
        bm_tr = np.array([pm[p] for p in pids[tr]])
        bm_va = np.array([pm.get(p, gm) for p in pids[va]])
        m = xgb.XGBRegressor(**XGB_PARAMS)
        m.fit(Xtr, y[tr], base_margin=bm_tr)
        oof[va] = m.predict(Xva, base_margin=bm_va)
    if verbose: print()
    return oof, compute_smse(y, oof, target)

def run_exp(name, X, y_dict, pids):
    print(f"\\n{'='*60}\\n  {name}  ({X.shape[1]} features)\\n{'='*60}")
    r = {}
    for t in TARGET_COLS:
        print(f"  {t}: ", end="")
        _, smse = xgb_loocv(X, y_dict[t], pids, t)
        r[t] = smse; print(f"-> sMSE = {smse:.6f}")
    avg = np.mean(list(r.values()))
    print(f"  AVERAGE: {avg:.6f}")
    return r, avg
print("Evaluation functions ready")"""))

# ── Cell 9: PCA ──
cells.append(make_md("## PCA on Embeddings"))
cells.append(make_code("""pca_results = {}
for n_comp in [50, 100, 200]:
    pca = PCA(n_components=n_comp, random_state=SEED)
    pca_results[n_comp] = (pca.fit_transform(X_emb_train), pca.transform(X_emb_test))
    print(f"PCA({n_comp}): {pca.explained_variance_ratio_.sum():.1%} variance")"""))

# ── Cell 10: Ablation Study ──
cells.append(make_md("## Ablation Study"))
cells.append(make_code("""all_results = {}
t0 = time.time()

# A: Embeddings only
r, avg = run_exp("A: MotionBERT Embeddings Only", X_emb_train, y_dict, pids_tr)
all_results["A_emb"] = {"per_target": r, "avg": avg}

# B: Biomechanical only
r, avg = run_exp("B: Biomechanical Only", X_bio_train, y_dict, pids_tr)
all_results["B_bio"] = {"per_target": r, "avg": avg}

# C: Full embeddings + bio
X_c = np.hstack([X_emb_train, X_bio_train])
r, avg = run_exp("C: Embeddings + Biomechanical", X_c, y_dict, pids_tr)
all_results["C_emb_bio"] = {"per_target": r, "avg": avg}

# D: PCA(100) + bio
X_d = np.hstack([pca_results[100][0], X_bio_train])
r, avg = run_exp("D: PCA(100) + Biomechanical", X_d, y_dict, pids_tr)
all_results["D_pca100_bio"] = {"per_target": r, "avg": avg}

# E: PCA(200) + bio
X_e = np.hstack([pca_results[200][0], X_bio_train])
r, avg = run_exp("E: PCA(200) + Biomechanical", X_e, y_dict, pids_tr)
all_results["E_pca200_bio"] = {"per_target": r, "avg": avg}

# F: PCA(50) + bio
X_f = np.hstack([pca_results[50][0], X_bio_train])
r, avg = run_exp("F: PCA(50) + Biomechanical", X_f, y_dict, pids_tr)
all_results["F_pca50_bio"] = {"per_target": r, "avg": avg}

print(f"\\nTotal ablation time: {time.time()-t0:.0f}s")"""))

# ── Cell 11: Results Summary ──
cells.append(make_md("## Results Summary"))
cells.append(make_code("""print(f"{'Experiment':<40s} {'Angle':>8s} {'Depth':>8s} {'L/R':>8s} {'AVG':>8s}")
print("-"*72)
best_name, best_avg = None, 1.0
for name, res in all_results.items():
    pt = res["per_target"]; avg = res["avg"]
    marker = " *" if avg == min(r["avg"] for r in all_results.values()) else ""
    print(f"{name:<40s} {pt.get('angle',0):8.6f} {pt.get('depth',0):8.6f} {pt.get('left_right',0):8.6f} {avg:8.6f}{marker}")
    if avg < best_avg: best_avg = avg; best_name = name
print(f"\\nBest: {best_name} -> {best_avg:.6f}")"""))

# ── Cell 12: Submission ──
cells.append(make_md("## Generate Submissions"))
cells.append(make_code("""def gen_sub(X_tr, X_te, fname):
    seeds = [42, 7, 2025, 123, 999, 314, 2718, 1618, 8675, 309]
    preds = {}; Xc_tr, Xc_te = X_tr.copy(), X_te.copy()
    for target in TARGET_COLS:
        y = y_dict[target]; all_p = []
        for seed in seeds:
            sc = StandardScaler()
            Xtr = np.nan_to_num(sc.fit_transform(Xc_tr), nan=0, posinf=0, neginf=0)
            Xte = np.nan_to_num(sc.transform(Xc_te), nan=0, posinf=0, neginf=0)
            p = XGB_PARAMS.copy(); p["random_state"] = seed
            pm = {pid: np.mean(y[pids_tr==pid]) for pid in np.unique(pids_tr)}
            gm = np.mean(y)
            m = xgb.XGBRegressor(**p)
            m.fit(Xtr, y, base_margin=np.array([pm[p] for p in pids_tr]))
            all_p.append(m.predict(Xte, base_margin=np.array([pm.get(p,gm) for p in pids_te])))
        preds[target] = np.mean(all_p, axis=0)
        Xc_tr = np.column_stack([Xc_tr, np.zeros(len(X_tr))])
        Xc_te = np.column_stack([Xc_te, preds[target]])
    sub = pd.DataFrame({"id": test_ids})
    for t in TARGET_COLS:
        lo, hi = SCALER_INFO[t]
        sub[t] = np.clip((preds[t] - lo) / (hi - lo), 0, 1)
    sub.to_csv(fname, index=False)
    print(f"Saved: {fname}")

# Generate for all experiments
configs = {
    "v24b_emb.csv": (X_emb_train, X_emb_test),
    "v24b_bio.csv": (X_bio_train, X_bio_test),
    "v24b_emb_bio.csv": (X_c, np.hstack([X_emb_test, X_bio_test])),
    "v24b_pca100_bio.csv": (X_d, np.hstack([pca_results[100][1], X_bio_test])),
    "v24b_pca50_bio.csv": (X_f, np.hstack([pca_results[50][1], X_bio_test])),
}
for fname, (Xtr, Xte) in configs.items():
    gen_sub(Xtr, Xte, fname)"""))

# ── Cell 13: Download ──
cells.append(make_md("## Download Results"))
cells.append(make_code("""import json
with open("v24b_results.json", "w") as f:
    json.dump(all_results, f, indent=2, default=str)

from google.colab import files
for f in ["v24b_results.json", "v24b_emb.csv", "v24b_bio.csv", "v24b_emb_bio.csv", "v24b_pca100_bio.csv", "v24b_pca50_bio.csv"]:
    if os.path.exists(f): files.download(f)"""))

# ── Build notebook ──
nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "A100"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "accelerator": "GPU"
    },
    "cells": cells
}

out = "notebooks/v24b_motionbert_biomech.ipynb"
with open(out, "w") as f:
    json.dump(nb, f, indent=1)

# Verify
nb2 = json.load(open(out))
n_cells = len(nb2["cells"])
n_md = sum(1 for c in nb2["cells"] if c["cell_type"] == "markdown")
n_code = sum(1 for c in nb2["cells"] if c["cell_type"] == "code")
sz = os.path.getsize(out)
print(f"Generated: {out}")
print(f"  Cells: {n_cells} ({n_md} markdown, {n_code} code)")
print(f"  Size: {sz/1024:.1f} KB")
