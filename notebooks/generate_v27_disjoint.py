#!/usr/bin/env python3
"""v27: MotionBERT Embeddings + Disjoint Features (ALL 69 body parts).

Complete pipeline: MotionBERT (15 core joints) + 118 disjoint features (48 other joints)
→ PCA → per-PID XGBoost → shrinkage → submission.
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
    "# v27: MotionBERT + Disjoint Features → ALL 69 Body Parts\n\n"
    "**MotionBERT embeddings (15 core joints) + 118 handcrafted features (48 other joints)**\n\n"
    "### Coverage:\n"
    "- 🧠 **MotionBERT DSTformer** (PCA→150): hips, knees, ankles, shoulders, elbows, wrists, neck, nose\n"
    "- 👀 **Head/Gaze** (25): eyes, ears → head tilt, gaze elevation, head-to-rim angles\n"
    "- 🖐️ **Finger Mechanics** (56): 40 finger joints → curl, speed, spread, grip width\n" 
    "- 🖐️ **Finger Extras** (21): fingertip XYZ positions, velocities, extension rates\n"
    "- 🦶 **Foot Balance** (16): toes → splay, stance width, weight shift, heel lift\n\n"
    "**Pipeline**: Parse 69 joints → MotionBERT embeddings + disjoint features → per-PID XGBoost → shrinkage → submit\n\n"
    "**Standalone** — upload train.csv + test.csv and run. Requires GPU for MotionBERT."
))

# ══════════════════════════════════════════════════════════════════════
#  SETUP + IMPORTS
# ══════════════════════════════════════════════════════════════════════
cells.append(code("""!pip install -q xgboost huggingface_hub

import json as json_lib, math, time, warnings, os
from collections import OrderedDict
import numpy as np, pandas as pd
import torch, torch.nn as nn
import xgboost as xgb
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")
SEED = 42; np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}
RIM_CENTER = np.array([5.25, -25.0, 10.0])
MAX_FRAMES = 243

H36M_DIRECT_MAP = {
    0: "mid_hip", 1: "right_hip", 2: "right_knee", 3: "right_ankle",
    4: "left_hip", 5: "left_knee", 6: "left_ankle", 8: "neck", 9: "nose",
    10: "right_wrist", 11: "right_elbow", 12: "right_shoulder",
    13: "left_shoulder", 14: "left_elbow", 15: "left_wrist"
}

XGB_PARAMS = {
    "n_estimators": 500, "max_depth": 3, "learning_rate": 0.02,
    "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 10,
    "reg_alpha": 1.5, "reg_lambda": 5.0,
    "random_state": SEED, "n_jobs": -1, "verbosity": 0,
}
print("Setup complete")"""))

# ══════════════════════════════════════════════════════════════════════
#  LOAD DATA - ALL 69 BODY PARTS
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Load Data — ALL 69 Body Parts\n\nUpload `train.csv` and `test.csv` via the Colab file panel (📁)."))
cells.append(code("""# ALL 69 body parts
ALL_BODY_PARTS = [
    # Core 21
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_thumb", "left_pinky",
    "right_thumb", "right_pinky", "mid_hip", "neck", "nose",
    # Eyes + Ears (4)
    "left_eye", "right_eye", "left_ear", "right_ear",
    # Right hand fingers (20)
    "right_first_finger_cmc", "right_first_finger_mcp", "right_first_finger_ip", "right_first_finger_distal",
    "right_second_finger_mcp", "right_second_finger_pip", "right_second_finger_dip", "right_second_finger_distal",
    "right_third_finger_mcp", "right_third_finger_pip", "right_third_finger_dip", "right_third_finger_distal",
    "right_fourth_finger_mcp", "right_fourth_finger_pip", "right_fourth_finger_dip", "right_fourth_finger_distal",
    "right_fifth_finger_mcp", "right_fifth_finger_pip", "right_fifth_finger_dip", "right_fifth_finger_distal",
    # Left hand fingers (20)
    "left_first_finger_cmc", "left_first_finger_mcp", "left_first_finger_ip", "left_first_finger_distal",
    "left_second_finger_mcp", "left_second_finger_pip", "left_second_finger_dip", "left_second_finger_distal",
    "left_third_finger_mcp", "left_third_finger_pip", "left_third_finger_dip", "left_third_finger_distal",
    "left_fourth_finger_mcp", "left_fourth_finger_pip", "left_fourth_finger_dip", "left_fourth_finger_distal",
    "left_fifth_finger_mcp", "left_fifth_finger_pip", "left_fifth_finger_dip", "left_fifth_finger_distal",
    # Toes (4)
    "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe",
]
ALL_KEYPOINT_COLS = [f"{p}_{a}" for p in ALL_BODY_PARTS for a in ["x", "y", "z"]]

print(f"Parsing ALL {len(ALL_BODY_PARTS)} body parts ({len(ALL_KEYPOINT_COLS)} columns)...")
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

ts_tr, ts_te = {}, {}
parsed = 0
for col in ALL_KEYPOINT_COLS:
    if col in train_df.columns:
        ts_tr[col] = train_df[col].apply(
            lambda v: np.array(json_lib.loads(v.replace("nan", "null")), dtype=float))
        parsed += 1
    if col in test_df.columns:
        ts_te[col] = test_df[col].apply(
            lambda v: np.array(json_lib.loads(v.replace("nan", "null")), dtype=float))

y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}
pids_tr = train_df["participant_id"].values
pids_te = test_df["participant_id"].values
test_ids = test_df["id"].values

print(f"Train: {len(train_df)}, Test: {len(test_df)}")
print(f"Parsed: {parsed}/{len(ALL_KEYPOINT_COLS)} columns")
for pid in sorted(np.unique(pids_tr)):
    mask = pids_tr == pid
    print(f"  PID {pid}: {mask.sum()} train / {(pids_te==pid).sum()} test")"""))

# ══════════════════════════════════════════════════════════════════════
#  MOTIONBERT: H36M + DSTformer + EMBEDDINGS
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## MotionBERT Embeddings (15 core joints)\n\nFrozen DSTformer → mean-pool → 8,704 features → PCA(150)"))
cells.append(code("""# Build H36M skeleton sequences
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
        skeleton[:, 7, :] = (skeleton[:, 0, :] + skeleton[:, 8, :]) / 2.0
        skeleton[:, 16, :] = (skeleton[:, 12, :] + skeleton[:, 13, :]) / 2.0
        sequences.append(skeleton)
    return sequences, lengths

def preprocess_skeleton(seq):
    hip = seq[:, 0:1, :]; centered = seq - hip
    r_sh = centered[:, 12, :]; l_sh = centered[:, 13, :]
    torso_len = np.mean([np.linalg.norm(r_sh, axis=-1).mean(), np.linalg.norm(l_sh, axis=-1).mean()])
    if torso_len > 0.01: centered = centered / torso_len
    return centered.astype(np.float32)

def pad_sequence(seq, max_len=MAX_FRAMES):
    T, J, C = seq.shape
    if T >= max_len: return seq[:max_len]
    padded = np.zeros((max_len, J, C), dtype=np.float32); padded[:T] = seq
    return padded

train_seqs, train_lengths = build_h36m_sequences(ts_tr, len(train_df))
test_seqs, test_lengths = build_h36m_sequences(ts_te, len(test_df))
train_padded = np.stack([pad_sequence(preprocess_skeleton(s)) for s in train_seqs])
test_padded = np.stack([pad_sequence(preprocess_skeleton(s)) for s in test_seqs])
print(f"H36M: train={train_padded.shape}, test={test_padded.shape}")"""))

cells.append(code("""# DSTformer model (compact)
def drop_path(x, dp=0., training=False):
    if dp==0. or not training: return x
    k=1-dp; s=(x.shape[0],)+(1,)*(x.ndim-1); r=k+torch.rand(s,dtype=x.dtype,device=x.device); r.floor_()
    return x.div(k)*r
class DropPath(nn.Module):
    def __init__(self, dp=None): super().__init__(); self.dp=dp
    def forward(self, x): return drop_path(x, self.dp, self.training)
def _tno(t, m, s, a, b):
    def nc(x): return (1.+math.erf(x/math.sqrt(2.)))/2.
    with torch.no_grad():
        l,u=nc((a-m)/s),nc((b-m)/s); t.uniform_(2*l-1,2*u-1); t.erfinv_()
        t.mul_(s*math.sqrt(2.)); t.add_(m); t.clamp_(a,b); return t
def trunc_normal_(t, mean=0., std=1., a=-2., b=2.): return _tno(t,mean,std,a,b)
class MLP_B(nn.Module):
    def __init__(self, i, h=None, o=None, a=nn.GELU, d=0.):
        super().__init__(); o=o or i; h=h or i
        self.f1=nn.Linear(i,h); self.a=a(); self.f2=nn.Linear(h,o); self.d=nn.Dropout(d)
    def forward(self, x): return self.d(self.f2(self.d(self.a(self.f1(x)))))
class Attn(nn.Module):
    def __init__(self, d, nh=8, qb=False, qs=None, ad=0., pd=0., sm="vanilla"):
        super().__init__(); self.nh=nh; hd=d//nh; self.sc=qs or hd**-0.5
        self.ad=nn.Dropout(ad); self.p=nn.Linear(d,d); self.m=sm
        self.qkv=nn.Linear(d,d*3,bias=qb); self.pd=nn.Dropout(pd)
    def forward(self, x, sl=1):
        B,N,C=x.shape; q=self.qkv(x).reshape(B,N,3,self.nh,C//self.nh).permute(2,0,3,1,4)
        if self.m=="spatial": x=self._s(q[0],q[1],q[2])
        else: x=self._t(q[0],q[1],q[2],sl)
        return self.pd(self.p(x))
    def _s(self, q,k,v):
        B,_,N,C=q.shape; a=self.ad((q@k.transpose(-2,-1)*self.sc).softmax(-1))
        return (a@v).transpose(1,2).reshape(B,N,C*self.nh)
    def _t(self, q,k,v,sl):
        B,_,N,C=q.shape
        qt=q.reshape(-1,sl,self.nh,N,C).permute(0,2,3,1,4)
        kt=k.reshape(-1,sl,self.nh,N,C).permute(0,2,3,1,4)
        vt=v.reshape(-1,sl,self.nh,N,C).permute(0,2,3,1,4)
        a=self.ad((qt@kt.transpose(-2,-1)*self.sc).softmax(-1))
        return (a@vt).permute(0,3,2,1,4).reshape(B,N,C*self.nh)
class Blk(nn.Module):
    def __init__(self, d, nh, mr=4., qb=True, qs=None, dr=0., ad=0., dp=0., nl=nn.LayerNorm, sm="stage_st"):
        super().__init__(); self.sm=sm
        self.n1s=nl(d); self.n1t=nl(d); self.as_=Attn(d,nh,qb,qs,ad,dr,sm="spatial")
        self.at=Attn(d,nh,qb,qs,ad,dr,sm="temporal")
        self.dp=DropPath(dp) if dp>0. else nn.Identity()
        self.n2s=nl(d); self.n2t=nl(d); h=int(d*mr)
        self.ms=MLP_B(d,h,d,nn.GELU,dr); self.mt=MLP_B(d,h,d,nn.GELU,dr)
    def forward(self, x, sl=1):
        if self.sm=="stage_st":
            x=x+self.dp(self.as_(self.n1s(x),sl)); x=x+self.dp(self.ms(self.n2s(x)))
            x=x+self.dp(self.at(self.n1t(x),sl)); x=x+self.dp(self.mt(self.n2t(x)))
        else:
            x=x+self.dp(self.at(self.n1t(x),sl)); x=x+self.dp(self.mt(self.n2t(x)))
            x=x+self.dp(self.as_(self.n1s(x),sl)); x=x+self.dp(self.ms(self.n2s(x)))
        return x
class DSTformer(nn.Module):
    def __init__(self, di=3, do=3, df=256, dr=512, depth=5, nh=8, mr=4,
                 nj=17, ml=243, qb=True, qs=None, drr=0., adr=0., dpr=0.,
                 nl=nn.LayerNorm, af=True):
        super().__init__(); self.do=do; self.df=df
        self.je=nn.Linear(di,df); self.pd_=nn.Dropout(p=drr)
        dp=[x.item() for x in torch.linspace(0,dpr,depth)]
        self.bst=nn.ModuleList([Blk(df,nh,mr,qb,qs,drr,adr,dp[i],nl,"stage_st") for i in range(depth)])
        self.bts=nn.ModuleList([Blk(df,nh,mr,qb,qs,drr,adr,dp[i],nl,"stage_ts") for i in range(depth)])
        self.nm=nl(df)
        self.pl=nn.Sequential(OrderedDict([("fc",nn.Linear(df,dr)),("act",nn.Tanh())])) if dr else nn.Identity()
        self.hd=nn.Linear(dr,do) if do>0 else nn.Identity()
        self.te=nn.Parameter(torch.zeros(1,ml,1,df))
        self.pe=nn.Parameter(torch.zeros(1,nj,df))
        trunc_normal_(self.te,std=.02); trunc_normal_(self.pe,std=.02)
        self.apply(self._iw); self.af=af
        if af:
            self.ta=nn.ModuleList([nn.Linear(df*2,2) for _ in range(depth)])
            for i in range(depth): self.ta[i].weight.data.fill_(0); self.ta[i].bias.data.fill_(0.5)
    def _iw(self, m):
        if isinstance(m,nn.Linear):
            trunc_normal_(m.weight,std=.02)
            if m.bias is not None: nn.init.constant_(m.bias,0)
        elif isinstance(m,nn.LayerNorm): nn.init.constant_(m.bias,0); nn.init.constant_(m.weight,1.0)
    def forward(self, x, ret_rep=False):
        B,F,J,C=x.shape; x=x.reshape(-1,J,C); BF=x.shape[0]; x=self.je(x)
        x=x+self.pe; _,J,C=x.shape; x=x.reshape(-1,F,J,C)+self.te[:,:F,:,:]
        x=x.reshape(BF,J,C); x=self.pd_(x)
        for i,(s,t) in enumerate(zip(self.bst,self.bts)):
            xs=s(x,F); xt=t(x,F)
            if self.af:
                a=self.ta[i](torch.cat([xs,xt],dim=-1)).softmax(-1)
                x=xs*a[:,:,0:1]+xt*a[:,:,1:2]
            else: x=(xs+xt)*0.5
        x=self.nm(x); x=x.reshape(B,F,J,-1); x=self.pl(x)
        return x if ret_rep else self.hd(x)
    def get_representation(self, x): return self.forward(x, ret_rep=True)
print("DSTformer defined")"""))

cells.append(code("""# Load checkpoint + extract embeddings
from huggingface_hub import hf_hub_download
from google.colab import userdata

try: hf_token = userdata.get('HF_TOKEN'); print("Using HF token")
except: hf_token = None

ckpt = hf_hub_download(repo_id="walterzhu/MotionBERT",
    filename="checkpoint/pretrain/MB_release/latest_epoch.bin", token=hf_token)
print(f"Checkpoint: {ckpt}")

model = DSTformer(di=3, do=3, df=512, dr=512, depth=5, nh=8, mr=2, nl=nn.LayerNorm, ml=243, nj=17)
st = torch.load(ckpt, map_location="cpu")
if "model" in st: st = st["model"]
elif "model_pos" in st: st = st["model_pos"]

def remap_keys(state):
    mappings = [
        ('joints_embed', 'je'), ('blocks_st', 'bst'), ('blocks_ts', 'bts'),
        ('norm1_s', 'n1s'), ('norm1_t', 'n1t'), ('norm2_s', 'n2s'), ('norm2_t', 'n2t'),
        ('attn_s', 'as_'), ('attn_t', 'at'), ('mlp_s', 'ms'), ('mlp_t', 'mt'),
        ('proj_drop', 'pd'), ('attn_drop', 'ad'), ('proj', 'p'),
        ('pre_logits', 'pl'), ('temp_embed', 'te'), ('pos_embed', 'pe'),
        ('ts_attn', 'ta'), ('pos_drop', 'pd_'), ('head', 'hd'),
        ('.norm.', '.nm.'), ('fc1', 'f1'), ('fc2', 'f2'),
    ]
    new = {}
    for k, v in state.items():
        nk = k.replace('module.', '').replace('backbone.', '')
        for old, repl in mappings: nk = nk.replace(old, repl)
        new[nk] = v
    return new

st = remap_keys(st)
m_info, u_info = model.load_state_dict(st, strict=False)
print(f"Loaded: Missing={len(m_info)}, Unexpected={len(u_info)}")
model = model.to(device).eval()

@torch.no_grad()
def extract_emb(data, bs=16):
    all_e = []
    for i in range(0, len(data), bs):
        b = torch.FloatTensor(data[i:i+bs]).to(device)
        f = model.get_representation(b).mean(dim=1).reshape(b.shape[0], -1)
        all_e.append(f.cpu().numpy())
    return np.concatenate(all_e, axis=0)

t0 = time.time()
X_emb_train = extract_emb(train_padded)
X_emb_test = extract_emb(test_padded)
print(f"Raw embeddings: train={X_emb_train.shape}, test={X_emb_test.shape} ({time.time()-t0:.1f}s)")
del model; torch.cuda.empty_cache()

# PCA variants — don't commit to one size, ablate later
pca100 = PCA(n_components=100, random_state=SEED)
X_emb_pca100_tr = pca100.fit_transform(X_emb_train)
X_emb_pca100_te = pca100.transform(X_emb_test)
print(f"PCA(100): variance = {pca100.explained_variance_ratio_.sum():.3f}")

pca150 = PCA(n_components=150, random_state=SEED)
X_emb_pca150_tr = pca150.fit_transform(X_emb_train)
X_emb_pca150_te = pca150.transform(X_emb_test)
print(f"PCA(150): variance = {pca150.explained_variance_ratio_.sum():.3f}")

pca200 = PCA(n_components=200, random_state=SEED)
X_emb_pca200_tr = pca200.fit_transform(X_emb_train)
X_emb_pca200_te = pca200.transform(X_emb_test)
print(f"PCA(200): variance = {pca200.explained_variance_ratio_.sum():.3f}")

print(f"\\nReady: raw={X_emb_train.shape[1]}, PCA100={X_emb_pca100_tr.shape[1]}, PCA150={X_emb_pca150_tr.shape[1]}, PCA200={X_emb_pca200_tr.shape[1]}")"""))

# ══════════════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Helper Functions"))
cells.append(code("""def _get_3d(ts_dict, joint, i, frame):
    x_key, y_key, z_key = f"{joint}_x", f"{joint}_y", f"{joint}_z"
    gx = ts_dict[x_key].iloc[i] if hasattr(ts_dict[x_key], 'iloc') else ts_dict[x_key][i]
    gy = ts_dict[y_key].iloc[i] if hasattr(ts_dict[y_key], 'iloc') else ts_dict[y_key][i]
    gz = ts_dict[z_key].iloc[i] if hasattr(ts_dict[z_key], 'iloc') else ts_dict[z_key][i]
    return np.array([gx[frame], gy[frame], gz[frame]])

def _speed_3d(ts_dict, joint, i):
    x = ts_dict[f"{joint}_x"].iloc[i] if hasattr(ts_dict[f"{joint}_x"], 'iloc') else ts_dict[f"{joint}_x"][i]
    y = ts_dict[f"{joint}_y"].iloc[i] if hasattr(ts_dict[f"{joint}_y"], 'iloc') else ts_dict[f"{joint}_y"][i]
    z = ts_dict[f"{joint}_z"].iloc[i] if hasattr(ts_dict[f"{joint}_z"], 'iloc') else ts_dict[f"{joint}_z"][i]
    return np.sqrt(np.diff(x)**2 + np.diff(y)**2 + np.diff(z)**2)

def _release_frame(ts_dict, i):
    ws = np.nan_to_num(_speed_3d(ts_dict, "right_wrist", i), nan=0.0)
    n = len(ws)
    s0, s1 = int(n*0.3), int(n*0.85)
    if s1 <= s0: s1 = n
    seg = ws[s0:s1]
    if len(seg) == 0: return n // 2
    rf = s0 + np.argmax(seg)
    wy = ts_dict["right_wrist_y"].iloc[i] if hasattr(ts_dict["right_wrist_y"], 'iloc') else ts_dict["right_wrist_y"][i]
    wy_c = np.nan_to_num(wy, nan=wy[0] if not np.isnan(wy[0]) else 0.0)
    wy_rf = s0 + np.argmax(wy_c[s0:s1])
    return int(0.6*rf + 0.4*wy_rf)

def _ts(ts_dict, key, i):
    s = ts_dict[key]
    return s.iloc[i] if hasattr(s, 'iloc') else s[i]

def joint_angle_3d(a, b, c):
    ba, bc = a - b, c - b
    cos_a = np.dot(ba, bc) / (np.linalg.norm(ba)*np.linalg.norm(bc) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos_a, -1, 1)))

def _get_finger_3d(ts_dict, finger_base, joint, i, frame):
    if "first_finger" in finger_base and joint == "pip": joint = "ip"
    col_x = f"{finger_base}_{joint}_x"
    if col_x not in ts_dict: return np.array([np.nan, np.nan, np.nan])
    vals = ts_dict[col_x].iloc[i] if hasattr(ts_dict[col_x], 'iloc') else ts_dict[col_x][i]
    f = min(frame, len(vals)-1)
    return np.array([
        vals[f],
        (ts_dict[f"{finger_base}_{joint}_y"].iloc[i] if hasattr(ts_dict[f"{finger_base}_{joint}_y"], 'iloc') else ts_dict[f"{finger_base}_{joint}_y"][i])[f],
        (ts_dict[f"{finger_base}_{joint}_z"].iloc[i] if hasattr(ts_dict[f"{finger_base}_{joint}_z"], 'iloc') else ts_dict[f"{finger_base}_{joint}_z"][i])[f],
    ])

def compute_smse(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)

print("Helpers defined")"""))

# ══════════════════════════════════════════════════════════════════════
#  GROUP A: HEAD/GAZE (25 features)
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Feature Group A: Head/Gaze (25 features)\nUses: eyes, ears | Correlations: nose_z→depth r=-0.842"))
cells.append(code("""def compute_head_gaze_features(ts_dict, n_samples):
    features = {k: [] for k in [
        "head_tilt_at_release","head_rotation_at_release","head_forward_lean",
        "gaze_elevation","head_width_proxy","nose_x_at_release","nose_y_at_release",
        "nose_z_at_release","eye_line_angle","head_to_rim_angle_xz","head_to_rim_angle_yz",
        "head_stability_x","head_stability_y","head_stability_z","head_stability_total",
        "head_jerk","head_shoulder_offset_x","head_shoulder_offset_z",
        "head_hip_vertical_align","nose_velocity_at_release",
        "nose_vel_x_at_release","nose_vel_y_at_release","nose_vel_z_at_release",
        "head_tilt_change","head_rotation_change",
    ]}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(_ts(ts_dict, "nose_x", i))
        try:
            nose=_get_3d(ts_dict,"nose",i,rf); le=_get_3d(ts_dict,"left_eye",i,rf)
            re=_get_3d(ts_dict,"right_eye",i,rf); la=_get_3d(ts_dict,"left_ear",i,rf)
            ra=_get_3d(ts_dict,"right_ear",i,rf); ls=_get_3d(ts_dict,"left_shoulder",i,rf)
            rs=_get_3d(ts_dict,"right_shoulder",i,rf); mh=_get_3d(ts_dict,"mid_hip",i,rf)
            sc=(ls+rs)/2; ec=(le+re)/2; ac=(la+ra)/2
            features["head_tilt_at_release"].append(le[1]-re[1])
            features["head_rotation_at_release"].append(la[2]-ra[2])
            features["head_forward_lean"].append(nose[2]-ac[2])
            features["gaze_elevation"].append(ec[1]-nose[1])
            features["head_width_proxy"].append(np.linalg.norm(le-re))
            features["nose_x_at_release"].append(nose[0])
            features["nose_y_at_release"].append(nose[1])
            features["nose_z_at_release"].append(nose[2])
            ed=re-le; features["eye_line_angle"].append(np.degrees(np.arctan2(ed[1],ed[0])))
            tr=RIM_CENTER-nose
            features["head_to_rim_angle_xz"].append(np.degrees(np.arctan2(tr[2],tr[0])))
            features["head_to_rim_angle_yz"].append(np.degrees(np.arctan2(tr[1],tr[2])))
            start=max(0,rf-10)
            nx=_ts(ts_dict,"nose_x",i)[start:rf]; ny=_ts(ts_dict,"nose_y",i)[start:rf]; nz=_ts(ts_dict,"nose_z",i)[start:rf]
            features["head_stability_x"].append(np.nanstd(nx))
            features["head_stability_y"].append(np.nanstd(ny))
            features["head_stability_z"].append(np.nanstd(nz))
            features["head_stability_total"].append(np.nanstd(nx)+np.nanstd(ny)+np.nanstd(nz))
            nose_x=_ts(ts_dict,"nose_x",i); nose_y=_ts(ts_dict,"nose_y",i); nose_z=_ts(ts_dict,"nose_z",i)
            if rf>=2 and rf<nf-1:
                ax=nose_x[rf]-2*nose_x[rf-1]+nose_x[rf-2]; ay=nose_y[rf]-2*nose_y[rf-1]+nose_y[rf-2]; az=nose_z[rf]-2*nose_z[rf-1]+nose_z[rf-2]
                features["head_jerk"].append(np.sqrt(ax**2+ay**2+az**2))
            else: features["head_jerk"].append(np.nan)
            features["head_shoulder_offset_x"].append(nose[0]-sc[0])
            features["head_shoulder_offset_z"].append(nose[2]-sc[2])
            features["head_hip_vertical_align"].append(nose[0]-mh[0])
            if rf>=1:
                vx=nose_x[rf]-nose_x[rf-1]; vy=nose_y[rf]-nose_y[rf-1]; vz=nose_z[rf]-nose_z[rf-1]
                features["nose_velocity_at_release"].append(np.sqrt(vx**2+vy**2+vz**2))
                features["nose_vel_x_at_release"].append(vx); features["nose_vel_y_at_release"].append(vy); features["nose_vel_z_at_release"].append(vz)
            else:
                for k in ["nose_velocity_at_release","nose_vel_x_at_release","nose_vel_y_at_release","nose_vel_z_at_release"]:
                    features[k].append(np.nan)
            if start<rf-2:
                le_e=_get_3d(ts_dict,"left_eye",i,start); re_e=_get_3d(ts_dict,"right_eye",i,start)
                la_e=_get_3d(ts_dict,"left_ear",i,start); ra_e=_get_3d(ts_dict,"right_ear",i,start)
                features["head_tilt_change"].append((le[1]-re[1])-(le_e[1]-re_e[1]))
                features["head_rotation_change"].append((la[2]-ra[2])-(la_e[2]-ra_e[2]))
            else: features["head_tilt_change"].append(np.nan); features["head_rotation_change"].append(np.nan)
        except (IndexError, KeyError, ValueError):
            for k in features:
                if len(features[k])==i: features[k].append(np.nan)
    return pd.DataFrame(features)

t0=time.time()
head_tr = compute_head_gaze_features(ts_tr, len(train_df))
head_te = compute_head_gaze_features(ts_te, len(test_df))
print(f"Head/Gaze: {head_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

# ══════════════════════════════════════════════════════════════════════
#  GROUP B: FINGER MECHANICS (56 features)
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Feature Group B: Finger Mechanics (56 features)\nUses: ALL 40 finger joints — curl angles, tip speeds, spreads, grip width"))
cells.append(code("""def compute_finger_features(ts_dict, n_samples):
    r_fingers = ["first","second","third","fourth","fifth"]
    l_fingers = ["first","second","third","fourth","fifth"]
    fn = []
    for f in r_fingers: fn.extend([f"r_{f}_curl_angle",f"r_{f}_tip_speed",f"r_{f}_tip_height",f"r_{f}_extension"])
    for i in range(4): fn.append(f"r_finger_spread_{i}")
    fn.extend(["r_grip_width","r_avg_curl_angle","r_curl_angle_std","r_avg_tip_speed","r_tip_speed_std","r_max_tip_speed","r_index_middle_speed_diff"])
    for f in l_fingers: fn.extend([f"l_{f}_curl_angle",f"l_{f}_tip_speed",f"l_{f}_extension"])
    fn.extend(["l_grip_width","l_avg_curl_angle","l_avg_tip_speed","l_finger_splay_change","l_departure_speed"])
    features = {k: [] for k in fn}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        try:
            r_curls,r_speeds,r_tips,r_ext = [],[],[],[]
            for fi, f in enumerate(r_fingers):
                pfx = f"right_{f}_finger"
                js = ["cmc","mcp","ip","distal"] if f=="first" else ["mcp","pip","dip","distal"]
                jp = []
                for j in js:
                    try: jp.append(_get_3d(ts_dict,f"{pfx}_{j}",i,rf))
                    except: jp.append(None)
                if len(jp)>=3 and all(p is not None for p in jp[:3]):
                    c=joint_angle_3d(jp[0],jp[1],jp[2]); r_curls.append(c); features[f"r_{f}_curl_angle"].append(c)
                else: r_curls.append(np.nan); features[f"r_{f}_curl_angle"].append(np.nan)
                tk = f"{pfx}_distal"
                if rf>=1:
                    try: tn=_get_3d(ts_dict,tk,i,rf); tp=_get_3d(ts_dict,tk,i,rf-1); s=np.linalg.norm(tn-tp); r_speeds.append(s); features[f"r_{f}_tip_speed"].append(s)
                    except: r_speeds.append(np.nan); features[f"r_{f}_tip_speed"].append(np.nan)
                else: r_speeds.append(np.nan); features[f"r_{f}_tip_speed"].append(np.nan)
                try: tip=_get_3d(ts_dict,tk,i,rf); features[f"r_{f}_tip_height"].append(tip[1]); r_tips.append(tip)
                except: features[f"r_{f}_tip_height"].append(np.nan); r_tips.append(None)
                mk = f"{pfx}_cmc" if f=="first" else f"{pfx}_mcp"
                try: mcp=_get_3d(ts_dict,mk,i,rf); tip=_get_3d(ts_dict,tk,i,rf); e=np.linalg.norm(tip-mcp); r_ext.append(e); features[f"r_{f}_extension"].append(e)
                except: r_ext.append(np.nan); features[f"r_{f}_extension"].append(np.nan)
            for si in range(4):
                if r_tips[si] is not None and r_tips[si+1] is not None: features[f"r_finger_spread_{si}"].append(np.linalg.norm(r_tips[si]-r_tips[si+1]))
                else: features[f"r_finger_spread_{si}"].append(np.nan)
            features["r_grip_width"].append(np.linalg.norm(r_tips[0]-r_tips[4]) if r_tips[0] is not None and r_tips[4] is not None else np.nan)
            vc=[c for c in r_curls if not np.isnan(c)]
            features["r_avg_curl_angle"].append(np.mean(vc) if vc else np.nan)
            features["r_curl_angle_std"].append(np.std(vc) if len(vc)>1 else np.nan)
            vs=[s for s in r_speeds if not np.isnan(s)]
            features["r_avg_tip_speed"].append(np.mean(vs) if vs else np.nan)
            features["r_tip_speed_std"].append(np.std(vs) if len(vs)>1 else np.nan)
            features["r_max_tip_speed"].append(np.max(vs) if vs else np.nan)
            features["r_index_middle_speed_diff"].append(r_speeds[1]-r_speeds[2] if not np.isnan(r_speeds[1]) and not np.isnan(r_speeds[2]) else np.nan)
            l_curls,l_speeds,l_ext,l_te,l_tl = [],[],[],[],[]
            for fi, f in enumerate(l_fingers):
                pfx = f"left_{f}_finger"
                js = ["cmc","mcp","ip","distal"] if f=="first" else ["mcp","pip","dip","distal"]
                jp = []
                for j in js:
                    try: jp.append(_get_3d(ts_dict,f"{pfx}_{j}",i,rf))
                    except: jp.append(None)
                if len(jp)>=3 and all(p is not None for p in jp[:3]):
                    c=joint_angle_3d(jp[0],jp[1],jp[2]); l_curls.append(c); features[f"l_{f}_curl_angle"].append(c)
                else: l_curls.append(np.nan); features[f"l_{f}_curl_angle"].append(np.nan)
                tk = f"{pfx}_distal"
                if rf>=1:
                    try: tn=_get_3d(ts_dict,tk,i,rf); tp=_get_3d(ts_dict,tk,i,rf-1); s=np.linalg.norm(tn-tp); l_speeds.append(s); features[f"l_{f}_tip_speed"].append(s)
                    except: l_speeds.append(np.nan); features[f"l_{f}_tip_speed"].append(np.nan)
                else: l_speeds.append(np.nan); features[f"l_{f}_tip_speed"].append(np.nan)
                try:
                    mk = f"{pfx}_cmc" if f=="first" else f"{pfx}_mcp"
                    mcp=_get_3d(ts_dict,mk,i,rf); tip=_get_3d(ts_dict,tk,i,rf)
                    e=np.linalg.norm(tip-mcp); l_ext.append(e); features[f"l_{f}_extension"].append(e)
                except: l_ext.append(np.nan); features[f"l_{f}_extension"].append(np.nan)
                try:
                    tip_rf=_get_3d(ts_dict,tk,i,rf); l_tl.append(tip_rf)
                    tip_e=_get_3d(ts_dict,tk,i,max(0,rf-15)); l_te.append(tip_e)
                except: l_tl.append(None); l_te.append(None)
            features["l_grip_width"].append(np.linalg.norm(l_tl[0]-l_tl[4]) if l_tl[0] is not None and l_tl[4] is not None else np.nan)
            vlc=[c for c in l_curls if not np.isnan(c)]
            features["l_avg_curl_angle"].append(np.mean(vlc) if vlc else np.nan)
            vls=[s for s in l_speeds if not np.isnan(s)]
            features["l_avg_tip_speed"].append(np.mean(vls) if vls else np.nan)
            es=ls=sc=0
            for si in range(4):
                if all(x is not None for x in [l_te[si],l_te[si+1],l_tl[si],l_tl[si+1]]):
                    es+=np.linalg.norm(l_te[si]-l_te[si+1]); ls+=np.linalg.norm(l_tl[si]-l_tl[si+1]); sc+=1
            features["l_finger_splay_change"].append(ls-es if sc>0 else np.nan)
            features["l_departure_speed"].append(np.mean(vls) if vls else np.nan)
        except (IndexError, KeyError, ValueError):
            for k in features:
                if len(features[k])==i: features[k].append(np.nan)
    return pd.DataFrame(features)

t0=time.time()
finger_tr = compute_finger_features(ts_tr, len(train_df))
finger_te = compute_finger_features(ts_te, len(test_df))
print(f"Fingers: {finger_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

# ══════════════════════════════════════════════════════════════════════
#  GROUP C: FINGER EXTRAS from v15 (21 features)
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Feature Group C: Finger Extras (21 features)\nFingertip XYZ positions, velocities, spreads, extension rates"))
cells.append(code("""RF = {"index":"right_second_finger","middle":"right_third_finger",
     "ring":"right_fourth_finger","pinky":"right_fifth_finger","thumb":"right_first_finger"}
LF = {"index":"left_second_finger","middle":"left_third_finger",
     "ring":"left_fourth_finger","pinky":"left_fifth_finger","thumb":"left_first_finger"}

def compute_finger_extras(ts_dict, n_samples):
    features = {
        "r_idx_tip_x":[],"r_idx_tip_y":[],"r_idx_tip_z":[],
        "r_mid_tip_x":[],"r_mid_tip_y":[],"r_mid_tip_z":[],
        "r_idx_mid_spread":[],"r_thumb_idx_spread":[],"r_ring_pinky_spread":[],
        "r_total_splay":[],"r_idx_tip_vx":[],"r_idx_tip_vy":[],"r_idx_ext_rate":[],
        "r_idx_curl_v15":[],"r_mid_curl_v15":[],
        "r_idx_tip_speed_v15":[],"r_mid_tip_speed_v15":[],
        "l_idx_tip_x":[],"l_total_splay":[],"l_thumb_idx_spread":[],"l_depart_speed":[],
    }
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(_ts(ts_dict, "right_wrist_y", i))
        rit=_get_finger_3d(ts_dict,RF["index"],"distal",i,rf)
        rmt=_get_finger_3d(ts_dict,RF["middle"],"distal",i,rf)
        rrt=_get_finger_3d(ts_dict,RF["ring"],"distal",i,rf)
        rpt=_get_finger_3d(ts_dict,RF["pinky"],"distal",i,rf)
        rtt=_get_finger_3d(ts_dict,RF["thumb"],"distal",i,rf)
        features["r_idx_tip_x"].append(rit[0]); features["r_idx_tip_y"].append(rit[1]); features["r_idx_tip_z"].append(rit[2])
        features["r_mid_tip_x"].append(rmt[0]); features["r_mid_tip_y"].append(rmt[1]); features["r_mid_tip_z"].append(rmt[2])
        if not (np.any(np.isnan(rit)) or np.any(np.isnan(rmt))): d=rit-rmt; features["r_idx_mid_spread"].append(np.sqrt(d[0]**2+d[2]**2))
        else: features["r_idx_mid_spread"].append(np.nan)
        if not (np.any(np.isnan(rtt)) or np.any(np.isnan(rit))): features["r_thumb_idx_spread"].append(np.linalg.norm(rtt-rit))
        else: features["r_thumb_idx_spread"].append(np.nan)
        if not (np.any(np.isnan(rrt)) or np.any(np.isnan(rpt))): features["r_ring_pinky_spread"].append(np.linalg.norm(rrt-rpt))
        else: features["r_ring_pinky_spread"].append(np.nan)
        tips=[rit,rmt,rrt,rpt,rtt]; vt=[t for t in tips if not np.any(np.isnan(t))]
        if len(vt)>=3: features["r_total_splay"].append((max(t[0] for t in vt)-min(t[0] for t in vt))+(max(t[2] for t in vt)-min(t[2] for t in vt)))
        else: features["r_total_splay"].append(np.nan)
        for fn,fb,sk,vxk,vyk in [("idx",RF["index"],"r_idx_tip_speed_v15","r_idx_tip_vx","r_idx_tip_vy"),
                                   ("mid",RF["middle"],"r_mid_tip_speed_v15",None,None)]:
            tp=_get_finger_3d(ts_dict,fb,"distal",i,max(0,rf-2)); tn=_get_finger_3d(ts_dict,fb,"distal",i,min(nf-1,rf+2))
            if not (np.any(np.isnan(tp)) or np.any(np.isnan(tn))):
                vel=(tn-tp)/4.0; features[sk].append(np.linalg.norm(vel))
                if vxk: features[vxk].append(vel[0])
                if vyk: features[vyk].append(vel[1])
            else:
                features[sk].append(np.nan)
                if vxk: features[vxk].append(np.nan)
                if vyk: features[vyk].append(np.nan)
        for fn,fb,ck in [("idx",RF["index"],"r_idx_curl_v15"),("mid",RF["middle"],"r_mid_curl_v15")]:
            mcp=_get_finger_3d(ts_dict,fb,"mcp",i,rf); pip=_get_finger_3d(ts_dict,fb,"pip",i,rf); dip=_get_finger_3d(ts_dict,fb,"dip",i,rf)
            if not (np.any(np.isnan(mcp)) or np.any(np.isnan(pip)) or np.any(np.isnan(dip))):
                v1=mcp-pip; v2=dip-pip; ca=np.dot(v1,v2)/(np.linalg.norm(v1)*np.linalg.norm(v2)+1e-8)
                features[ck].append(np.degrees(np.arccos(np.clip(ca,-1,1))))
            else: features[ck].append(np.nan)
        cp = []
        for t in range(max(0,rf-5),rf):
            mcp=_get_finger_3d(ts_dict,RF["index"],"mcp",i,t); pip=_get_finger_3d(ts_dict,RF["index"],"pip",i,t); dip=_get_finger_3d(ts_dict,RF["index"],"dip",i,t)
            if not (np.any(np.isnan(mcp)) or np.any(np.isnan(pip)) or np.any(np.isnan(dip))):
                v1=mcp-pip; v2=dip-pip; ca=np.dot(v1,v2)/(np.linalg.norm(v1)*np.linalg.norm(v2)+1e-8)
                cp.append(np.degrees(np.arccos(np.clip(ca,-1,1))))
        features["r_idx_ext_rate"].append(cp[-1]-cp[0] if len(cp)>=2 else np.nan)
        lit=_get_finger_3d(ts_dict,LF["index"],"distal",i,rf); ltt=_get_finger_3d(ts_dict,LF["thumb"],"distal",i,rf)
        features["l_idx_tip_x"].append(lit[0])
        ltips=[lit,_get_finger_3d(ts_dict,LF["middle"],"distal",i,rf),_get_finger_3d(ts_dict,LF["ring"],"distal",i,rf),
               _get_finger_3d(ts_dict,LF["pinky"],"distal",i,rf),ltt]
        vlt=[t for t in ltips if not np.any(np.isnan(t))]
        if len(vlt)>=3: features["l_total_splay"].append((max(t[0] for t in vlt)-min(t[0] for t in vlt))+(max(t[2] for t in vlt)-min(t[2] for t in vlt)))
        else: features["l_total_splay"].append(np.nan)
        if not (np.any(np.isnan(ltt)) or np.any(np.isnan(lit))): features["l_thumb_idx_spread"].append(np.linalg.norm(ltt-lit))
        else: features["l_thumb_idx_spread"].append(np.nan)
        lp=_get_finger_3d(ts_dict,LF["index"],"distal",i,max(0,rf-2)); ln=_get_finger_3d(ts_dict,LF["index"],"distal",i,min(nf-1,rf+2))
        if not (np.any(np.isnan(lp)) or np.any(np.isnan(ln))): features["l_depart_speed"].append(np.linalg.norm((ln-lp)/4.0))
        else: features["l_depart_speed"].append(np.nan)
    return pd.DataFrame(features)

t0=time.time()
fextra_tr = compute_finger_extras(ts_tr, len(train_df))
fextra_te = compute_finger_extras(ts_te, len(test_df))
print(f"Finger extras: {fextra_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

# ══════════════════════════════════════════════════════════════════════
#  GROUP D: FOOT BALANCE (16 features)
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Feature Group D: Foot Balance (16 features)\nUses: big_toe, small_toe, heel → splay, stance, weight shift"))
cells.append(code("""def compute_foot_features(ts_dict, n_samples):
    features = {k: [] for k in [
        "left_foot_splay","right_foot_splay","stance_width_x","stance_width_z",
        "stance_asymmetry","left_toe_fwd_shift","right_toe_fwd_shift",
        "left_foot_rotation","right_foot_rotation","com_feet_offset_x",
        "com_feet_offset_z","left_heel_lift","right_heel_lift",
        "foot_base_area","toe_grip_index","weight_shift_index"
    ]}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        try:
            lbt=_get_3d(ts_dict,"left_big_toe",i,rf); rbt=_get_3d(ts_dict,"right_big_toe",i,rf)
            lst=_get_3d(ts_dict,"left_small_toe",i,rf); rst=_get_3d(ts_dict,"right_small_toe",i,rf)
            lh=_get_3d(ts_dict,"left_heel",i,rf); rh=_get_3d(ts_dict,"right_heel",i,rf)
            mh=_get_3d(ts_dict,"mid_hip",i,rf); ls=_get_3d(ts_dict,"left_shoulder",i,rf); rs=_get_3d(ts_dict,"right_shoulder",i,rf)
            lsp=np.linalg.norm(lbt-lst); rsp=np.linalg.norm(rbt-rst)
            features["left_foot_splay"].append(lsp); features["right_foot_splay"].append(rsp)
            features["stance_width_x"].append(abs(lbt[0]-rbt[0])); features["stance_width_z"].append(abs(lbt[2]-rbt[2]))
            features["stance_asymmetry"].append(lsp-rsp)
            pf=max(0,rf-15); lbt_p=_get_3d(ts_dict,"left_big_toe",i,pf); rbt_p=_get_3d(ts_dict,"right_big_toe",i,pf)
            features["left_toe_fwd_shift"].append(lbt[2]-lbt_p[2]); features["right_toe_fwd_shift"].append(rbt[2]-rbt_p[2])
            lfv=lbt-lh; rfv=rbt-rh
            features["left_foot_rotation"].append(np.degrees(np.arctan2(lfv[0],lfv[2])))
            features["right_foot_rotation"].append(np.degrees(np.arctan2(rfv[0],rfv[2])))
            com=(ls+rs+mh)/3; fc=(lbt+rbt+lst+rst)/4
            features["com_feet_offset_x"].append(com[0]-fc[0]); features["com_feet_offset_z"].append(com[2]-fc[2])
            lhp=_get_3d(ts_dict,"left_heel",i,pf); rhp=_get_3d(ts_dict,"right_heel",i,pf)
            features["left_heel_lift"].append(lh[1]-lhp[1]); features["right_heel_lift"].append(rh[1]-rhp[1])
            mnx=min(lbt[0],rbt[0],lst[0],rst[0]); mxx=max(lbt[0],rbt[0],lst[0],rst[0])
            mnz=min(lbt[2],rbt[2],lh[2],rh[2]); mxz=max(lbt[2],rbt[2],lh[2],rh[2])
            features["foot_base_area"].append((mxx-mnx)*(mxz-mnz))
            features["toe_grip_index"].append((np.linalg.norm(lbt-lh)+np.linalg.norm(rbt-rh))/2)
            features["weight_shift_index"].append(np.linalg.norm(lbt-lh)-np.linalg.norm(rbt-rh))
        except (IndexError, KeyError, ValueError):
            for k in features:
                if len(features[k])==i: features[k].append(np.nan)
    return pd.DataFrame(features)

t0=time.time()
foot_tr = compute_foot_features(ts_tr, len(train_df))
foot_te = compute_foot_features(ts_te, len(test_df))
print(f"Feet: {foot_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

# ══════════════════════════════════════════════════════════════════════
#  COMBINE + BUILD FEATURE MATRIX
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Build Feature Matrices for Ablation\n\nPrepare multiple combinations to find the best config"))
cells.append(code("""# Combine all disjoint features
X_disj_tr = pd.concat([head_tr, finger_tr, fextra_tr, foot_tr], axis=1)
X_disj_te = pd.concat([head_te, finger_te, fextra_te, foot_te], axis=1)

# Remove exact duplicate columns
dup = X_disj_tr.columns[X_disj_tr.columns.duplicated()]
if len(dup) > 0:
    print(f"Removing {len(dup)} duplicate columns")
    X_disj_tr = X_disj_tr.loc[:, ~X_disj_tr.columns.duplicated()]
    X_disj_te = X_disj_te.loc[:, ~X_disj_te.columns.duplicated()]

X_disj_tr_np = X_disj_tr.values.astype(np.float64)
X_disj_te_np = X_disj_te.values.astype(np.float64)
disj_names = list(X_disj_tr.columns)

# Build ablation configs
ablation_configs = {
    "A: Disjoint only": {
        "tr": X_disj_tr_np, "te": X_disj_te_np,
        "names": disj_names, "n": X_disj_tr_np.shape[1]},
    "B: Emb_PCA100 + Disjoint": {
        "tr": np.hstack([X_emb_pca100_tr, X_disj_tr_np]),
        "te": np.hstack([X_emb_pca100_te, X_disj_te_np]),
        "names": [f"emb_pca_{i}" for i in range(100)] + disj_names,
        "n": 100 + X_disj_tr_np.shape[1]},
    "C: Emb_PCA150 + Disjoint": {
        "tr": np.hstack([X_emb_pca150_tr, X_disj_tr_np]),
        "te": np.hstack([X_emb_pca150_te, X_disj_te_np]),
        "names": [f"emb_pca_{i}" for i in range(150)] + disj_names,
        "n": 150 + X_disj_tr_np.shape[1]},
    "C2: Emb_PCA200 + Disjoint": {
        "tr": np.hstack([X_emb_pca200_tr, X_disj_tr_np]),
        "te": np.hstack([X_emb_pca200_te, X_disj_te_np]),
        "names": [f"emb_pca_{i}" for i in range(200)] + disj_names,
        "n": 200 + X_disj_tr_np.shape[1]},
    "D: Emb_raw + Disjoint": {
        "tr": np.hstack([X_emb_train, X_disj_tr_np]),
        "te": np.hstack([X_emb_test, X_disj_te_np]),
        "names": [f"emb_{i}" for i in range(X_emb_train.shape[1])] + disj_names,
        "n": X_emb_train.shape[1] + X_disj_tr_np.shape[1]},
    "E: Emb_PCA100 only": {
        "tr": X_emb_pca100_tr, "te": X_emb_pca100_te,
        "names": [f"emb_pca_{i}" for i in range(100)], "n": 100},
    "F: Emb_PCA150 only": {
        "tr": X_emb_pca150_tr, "te": X_emb_pca150_te,
        "names": [f"emb_pca_{i}" for i in range(150)], "n": 150},
    "G: Emb_PCA200 only": {
        "tr": X_emb_pca200_tr, "te": X_emb_pca200_te,
        "names": [f"emb_pca_{i}" for i in range(200)], "n": 200},
}

print("Ablation configs:")
for name, cfg in ablation_configs.items():
    print(f"  {name}: {cfg['n']} features")
print(f"\\nDisjoint features: {X_disj_tr_np.shape[1]}")
print(f"  Head/Gaze:      {head_tr.shape[1]:3d}")
print(f"  Fingers:        {finger_tr.shape[1]:3d}")
print(f"  Finger extras:  {fextra_tr.shape[1]:3d}")
print(f"  Feet:           {foot_tr.shape[1]:3d}")"""))

# ══════════════════════════════════════════════════════════════════════
#  PER-PID XGBOOST + LOOCV
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Ablation: Per-PID XGBoost + LOOCV + Shrinkage\n\nTest all feature combos to find the best config"))
cells.append(code("""def loocv_pid_shrink(X, y, pids, target, params=None):
    if params is None: params = XGB_PARAMS.copy()
    unique_pids = sorted(np.unique(pids))
    oof = np.zeros(len(y))
    for pid in unique_pids:
        mask = pids == pid
        X_p = X[mask].copy(); y_p = y[mask].copy()
        med = np.nanmedian(X_p, axis=0)
        X_p = np.where(np.isnan(X_p), med[np.newaxis,:], X_p)
        X_p = np.where(np.isinf(X_p), 0, X_p)
        for tr, val in LeaveOneOut().split(X_p):
            m = xgb.XGBRegressor(**params)
            m.fit(X_p[tr], y_p[tr])
            oof[np.where(mask)[0][val]] = m.predict(X_p[val])
    # Optimal shrinkage (sweep including anti-shrinkage)
    lo, hi = SCALER_INFO[target]
    best_a, best_s = 0, compute_smse(y, oof, target)
    for a in np.arange(-0.3, 0.7, 0.02):
        shrunk = oof.copy()
        for pid in unique_pids:
            mask = pids == pid; idx = np.where(mask)[0]
            for j in idx:
                others = y[mask & (np.arange(len(y))!=j)]
                shrunk[j] = (1-a)*oof[j] + a*np.mean(others)
        s = compute_smse(y, shrunk, target)
        if s < best_s: best_s = s; best_a = a
    return best_s, best_a, oof

print("="*70)
print("  v27: ABLATION — MotionBERT + Disjoint Features")
print("="*70)

t0_all = time.time()
all_results = {}

for exp_name, cfg in ablation_configs.items():
    print(f"\\n{'='*60}")
    print(f"  {exp_name}  ({cfg['n']} features)")
    print(f"{'='*60}")
    t0_exp = time.time()
    exp_results = {}
    exp_alphas = {}
    for target in TARGET_COLS:
        t0 = time.time()
        smse, alpha, oof = loocv_pid_shrink(cfg['tr'], y_dict[target], pids_tr, target)
        exp_results[target] = smse
        exp_alphas[target] = alpha
        print(f"  {target:12s}: sMSE={smse:.6f}  shrink α={alpha:.2f}  ({time.time()-t0:.0f}s)")
    avg = np.mean(list(exp_results.values()))
    print(f"  {'AVERAGE':12s}: sMSE={avg:.6f}  ({time.time()-t0_exp:.0f}s)")
    all_results[exp_name] = {'scores': exp_results, 'alphas': exp_alphas, 'avg': avg}

# Summary table
print(f"\\n\\n{'='*70}")
print(f"  ABLATION SUMMARY")
print(f"{'='*70}")
print(f"{'Config':<35s} {'Feats':>6s} {'Angle':>10s} {'Depth':>10s} {'L/R':>10s} {'AVG':>10s}")
print(f"{'-'*81}")
best_name, best_avg = None, 1.0
for name, res in all_results.items():
    avg = res['avg']
    s = res['scores']
    marker = ' ★' if avg < best_avg else ''
    if avg < best_avg: best_avg = avg; best_name = name
    n = ablation_configs[name]['n']
    print(f"{name:<35s} {n:>6d} {s['angle']:>10.6f} {s['depth']:>10.6f} {s['left_right']:>10.6f} {avg:>10.6f}{marker}")

print(f"\\n★ Best: {best_name} (sMSE={best_avg:.6f})")
print(f"  Total ablation time: {time.time()-t0_all:.0f}s")
print(f"\\nReference: v24b per-PID+shrink: ~0.008031 (LB 0.007828)")
print(f"           v13 per-PID (old best): ~0.008043 (LB 0.008043)")

# Store best config for submission
best_cfg = ablation_configs[best_name]
best_alphas = all_results[best_name]['alphas']
X = best_cfg['tr']; X_te = best_cfg['te']
feat_names = best_cfg['names']
alphas = best_alphas
print(f"\\nUsing {best_name} for submission ({best_cfg['n']} features)")"""))

# ══════════════════════════════════════════════════════════════════════
#  FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Feature Importance"))
cells.append(code("""# Train one full model per target and show top features
print("Top 15 features per target:\\n")
for target in TARGET_COLS:
    y = y_dict[target]
    X_clean = np.where(np.isnan(X), np.nanmedian(X, axis=0)[np.newaxis,:], X)
    X_clean = np.where(np.isinf(X_clean), 0, X_clean)
    m = xgb.XGBRegressor(**XGB_PARAMS)
    m.fit(X_clean, y)
    imp = m.feature_importances_
    top_idx = np.argsort(imp)[::-1][:15]
    print(f"  {target}:")
    for rank, idx in enumerate(top_idx):
        group = "HEAD" if "head" in feat_names[idx] or "nose" in feat_names[idx] or "eye" in feat_names[idx] or "gaze" in feat_names[idx] else \
                "FINGER" if any(x in feat_names[idx] for x in ["curl","tip","grip","splay","spread","idx","mid","thumb_idx","depart","ext"]) else \
                "FOOT" if any(x in feat_names[idx] for x in ["foot","toe","stance","heel","com_feet","weight"]) else "OTHER"
        print(f"    {rank+1:2d}. [{group:6s}] {feat_names[idx]:35s} imp={imp[idx]:.4f}")
    print()"""))

# ══════════════════════════════════════════════════════════════════════
#  GENERATE SUBMISSION
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Generate Submission"))
cells.append(code("""print("Generating submission...")
sub = pd.DataFrame({"id": test_ids})

for target in TARGET_COLS:
    lo, hi = SCALER_INFO[target]
    y = y_dict[target]
    preds = np.zeros(len(pids_te))
    alpha = alphas[target]

    for pid in sorted(np.unique(pids_te)):
        mask_tr = pids_tr == pid; mask_te = pids_te == pid
        X_p = X[mask_tr].copy(); y_p = y[mask_tr].copy()
        X_p_te = X_te[mask_te].copy()

        med = np.nanmedian(X_p, axis=0)
        X_p = np.where(np.isnan(X_p), med[np.newaxis,:], X_p)
        X_p = np.where(np.isinf(X_p), 0, X_p)
        X_p_te = np.where(np.isnan(X_p_te), med[np.newaxis,:], X_p_te)
        X_p_te = np.where(np.isinf(X_p_te), 0, X_p_te)

        m = xgb.XGBRegressor(**XGB_PARAMS)
        m.fit(X_p, y_p)
        raw = m.predict(X_p_te)
        pid_mean = np.mean(y_p)
        preds[mask_te] = (1 - alpha) * raw + alpha * pid_mean

    sub[f"scaled_{target}"] = np.clip((preds - lo) / (hi - lo), 0, 1)
    print(f"  {target}: range [{sub[f'scaled_{target}'].min():.3f}, {sub[f'scaled_{target}'].max():.3f}]")

fname = "v27_disjoint_features.csv"
sub.to_csv(fname, index=False)
print(f"\\nSaved: {fname} ({len(sub)} rows)")
print(f"Columns: {list(sub.columns)}")"""))

# ══════════════════════════════════════════════════════════════════════
#  DOWNLOAD
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Download"))
cells.append(code("""from google.colab import files
files.download("v27_disjoint_features.csv")"""))

# ══════════════════════════════════════════════════════════════════════
#  BUILD NOTEBOOK
# ══════════════════════════════════════════════════════════════════════
nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "accelerator": "GPU"
    },
    "cells": cells
}

out = "notebooks/v27_disjoint_features.ipynb"
os.makedirs("notebooks", exist_ok=True)
with open(out, "w") as f:
    json.dump(nb, f, indent=1)

print(f"Generated: {out}")
print(f"  Cells: {len(nb['cells'])} ({sum(1 for c in nb['cells'] if c['cell_type']=='markdown')} MD, {sum(1 for c in nb['cells'] if c['cell_type']=='code')} code)")
print(f"  Size: {os.path.getsize(out)/1024:.1f} KB")
