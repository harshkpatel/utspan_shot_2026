#!/usr/bin/env python3
"""Generate v24b-Full Colab notebook: MotionBERT + ALL features + Ablation.

Kitchen sink: v6 (~500) + H36M bio (106) + FDA spline (~47) + MiniRocket (100) +
              DTW (~17) + temporal (~22) + UMAP/Isomap (~60) + MotionBERT (8704)
"""
import json, os

def md(source):
    # Split into proper lines so Colab renders markdown headers correctly
    lines = source.split("\n")
    src = [line + "\n" for line in lines[:-1]] + [lines[-1]]
    return {"cell_type": "markdown", "metadata": {}, "source": src}

def code(source):
    return {"cell_type": "code", "metadata": {}, "source": source.split("\n"), "outputs": [], "execution_count": None}

# ── Read v6 feature code ──
V6_PATH = os.path.join(os.path.dirname(__file__), "..", "pipelines", "07_v6_stacking_pipeline.py")
with open(V6_PATH) as f:
    v6_lines = f.readlines()
v6_feature_code = "".join(v6_lines[113:1098])  # lines 114–1098

# ── Read v22b feature code (FDA, DTW, temporal) ──
V22B_PATH = os.path.join(os.path.dirname(__file__), "..", "pipelines", "27_v22b_paradigm_xgboost.py")
with open(V22B_PATH) as f:
    v22b_lines = f.readlines()
# Extract lines 172–417 (FDA spline + MiniRocket + DTW + temporal)
v22b_feature_code = "".join(v22b_lines[171:417])

# ── Read H36M biomechanical features from v24b ──
V24B_PATH = os.path.join(os.path.dirname(__file__), "..", "pipelines", "29_v24b_motionbert_biomech.py")
with open(V24B_PATH) as f:
    v24b_lines = f.readlines()
bio_start = bio_end = None
for i, line in enumerate(v24b_lines):
    if "def joint_angle_3d" in line and bio_start is None:
        bio_start = i
    if "def compute_smse" in line and bio_start is not None:
        bio_end = i
        break
bio_code = "".join(v24b_lines[bio_start:bio_end]).rstrip()

cells = []

# ══════════════════════════════════════════════════════════════════════
#  TITLE
# ══════════════════════════════════════════════════════════════════════
cells.append(md(
    "# v24b-Full: Kitchen Sink Feature Stack + MotionBERT + Ablation\n\n"
    "**9,500+ features** from 8 different sources:\n"
    "1. **v6 handcrafted** (~500) — statistical, kinematic, biomechanical, rim geometry, etc.\n"
    "2. **H36M biomechanical** (106) — release mechanics, kinetic chain, phase segmentation\n"
    "3. **FDA spline** (~47) — smooth derivatives at release via UnivariateSpline\n"
    "4. **MiniRocket** (100) — random convolutional kernels (PCA from 9,996)\n"
    "5. **DTW consistency** (~17) — per-PID Dynamic Time Warping deviation\n"
    "6. **Temporal post-release** (~22) — gooseneck hold, head tracking, hip shift\n"
    "7. **UMAP/Isomap manifold** (~60) — nonlinear trajectory projections\n"
    "8. **MotionBERT embeddings** (8,704) — DSTformer frozen representations\n\n"
    "Ablation experiments compare different feature combinations + PCA variants."
))

# ══════════════════════════════════════════════════════════════════════
#  SETUP
# ══════════════════════════════════════════════════════════════════════
cells.append(code("""!pip install -q xgboost huggingface_hub umap-learn sktime dtaidistance

import json as json_lib, math, time, warnings, os
from collections import OrderedDict
import numpy as np, pandas as pd, xgboost as xgb
from scipy import stats as sp_stats
from scipy.interpolate import UnivariateSpline
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
import umap
import torch, torch.nn as nn, torch.nn.functional as F

warnings.filterwarnings("ignore")
SEED = 42; np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}
RIM_CENTER = np.array([5.25, -25.0, 10.0])

ESSENTIAL_PARTS = [
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_thumb", "left_pinky",
    "right_thumb", "right_pinky", "mid_hip", "neck", "nose",
]
KEYPOINT_COLS = [f"{p}_{a}" for p in ESSENTIAL_PARTS for a in ["x", "y", "z"]]
MAX_FRAMES = 243

# For MiniRocket / 3D arrays
ROCKET_JOINTS = [
    "right_wrist", "right_elbow", "right_shoulder",
    "left_wrist", "left_shoulder",
    "right_hip", "left_hip", "mid_hip",
    "right_knee", "left_knee", "neck", "nose",
]
ROCKET_COLS = [f"{p}_{a}" for p in ROCKET_JOINTS for a in ["x", "y", "z"]]
DTW_JOINTS = ["right_wrist", "right_elbow", "right_shoulder", "right_knee"]
SPLINE_SMOOTHING = 0.5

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

# ══════════════════════════════════════════════════════════════════════
#  LOAD DATA
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Load Data\n\nUpload `train.csv` and `test.csv` via the Colab file panel on the left (📁 icon).\nThey will be available at `/content/train.csv` and `/content/test.csv`."))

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

# Build 3D arrays for MiniRocket / UMAP
def build_3d_arrays(ts_dict, n_samples, joint_cols=None):
    if joint_cols is None: joint_cols = ROCKET_COLS
    first_col = joint_cols[0]
    lengths = [len(ts_dict[first_col].iloc[i]) for i in range(n_samples)]
    max_len = max(lengths)
    n_channels = len(joint_cols)
    arr = np.zeros((n_samples, max_len, n_channels), dtype=np.float64)
    for i in range(n_samples):
        for j, col in enumerate(joint_cols):
            series = ts_dict[col].iloc[i]
            arr[i, :len(series), j] = np.nan_to_num(series, nan=0.0)
    return arr

arr_train = build_3d_arrays(train_ts, len(train_df))
arr_test = build_3d_arrays(test_ts, len(test_df))
print(f"3D arrays: train={arr_train.shape}, test={arr_test.shape}")"""))

# ══════════════════════════════════════════════════════════════════════
#  FEATURE BLOCK 1: v6 Feature Stack
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Feature Block 1: v6 Handcrafted Features (~500)\n\n"
    "17 modules: statistical (189), joint angles (27), kinematics (70), "
    "spatial/phase (18), rim geometry (8), chain timing (8), phase stats (108), "
    "stability (9), release window (9), guide hand (8), trunk (5), "
    "shot plane (4), wrist snap (4), follow-through (6), CoM (6), "
    "body alignment (4), consistency (8)"))

cells.append(code(v6_feature_code.rstrip()))

cells.append(code("""def build_v6_features(df, ts_dict, participant_ids=None, label="train"):
    n = len(df)
    print(f"Building v6 features for {label} ({n} shots)...")
    t0 = time.time()
    parts = []
    for fn, name in [
        (compute_stat_features, "Statistical"), (compute_angle_features, "Joint angles"),
        (compute_kinematic_features, "Kinematics"), (compute_spatial_phase_features, "Spatial/phase"),
        (compute_rim_geometry_features, "Rim geometry"), (compute_kinematic_chain_timing, "Chain timing"),
        (compute_phase_specific_stats, "Phase stats"), (compute_stability_features, "Stability"),
        (compute_release_window_features, "Release window"), (compute_guide_hand_features, "Guide hand"),
        (compute_trunk_features, "Trunk"), (compute_shot_plane_features, "Shot plane"),
        (compute_wrist_snap_features, "Wrist snap"), (compute_followthrough_features, "Follow-through"),
        (compute_com_features, "CoM"), (compute_body_alignment_features, "Body alignment"),
    ]:
        df_f = fn(ts_dict, n)
        parts.append(df_f); print(f"  {name:20s} {df_f.shape[1]:4d}")
    if participant_ids is not None:
        for fn, name in [(compute_consistency_features, "Consistency"),
                         (compute_release_consistency_features, "Release consist")]:
            df_f = fn(ts_dict, n, participant_ids)
            parts.append(df_f); print(f"  {name:20s} {df_f.shape[1]:4d}")
    X = pd.concat(parts, axis=1)
    if X.columns.duplicated().any(): X = X.loc[:, ~X.columns.duplicated()]
    X = X.replace([np.inf, -np.inf], np.nan)
    print(f"  TOTAL: {X.shape[1]:4d} features ({time.time()-t0:.1f}s)")
    return X

t0 = time.time()
X_v6_train = build_v6_features(train_df, train_ts, train_df["participant_id"], "train")
v6_cols = X_v6_train.columns.tolist()
X_v6_train = X_v6_train.values
X_v6_test = build_v6_features(test_df, test_ts, test_df["participant_id"], "test").values
print(f"v6: train={X_v6_train.shape}, test={X_v6_test.shape} ({time.time()-t0:.1f}s)")"""))

# ══════════════════════════════════════════════════════════════════════
#  FEATURE BLOCK 2: FDA Spline + DTW + Temporal (from v22b)
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Feature Block 2: FDA Spline + DTW + Temporal Features (~86)\n\n"
    "- **FDA spline** (~47): Smooth velocity/acceleration at release via cubic splines\n"
    "- **DTW consistency** (~17): Per-PID Dynamic Time Warping template deviation\n"
    "- **Temporal post-release** (~22): Gooseneck hold, head tracking, hip shift"))

cells.append(code(v22b_feature_code.rstrip()))

cells.append(code("""t0 = time.time()
print("Computing FDA spline features...")
fda_tr = compute_fda_features(train_ts, len(train_df))
fda_te = compute_fda_features(test_ts, len(test_df))
X_fda_train = fda_tr.values; X_fda_test = fda_te.values
print(f"  FDA: {fda_tr.shape[1]} features")

print("Computing DTW consistency features...")
from dtaidistance import dtw as dtw_lib
dtw_tr = compute_dtw_features(train_ts, len(train_df), pids_tr)
dtw_te = compute_dtw_features(test_ts, len(test_df), pids_te)
X_dtw_train = dtw_tr.values; X_dtw_test = dtw_te.values
print(f"  DTW: {dtw_tr.shape[1]} features")

print("Computing temporal post-release features...")
tmp_tr = compute_temporal_features(train_ts, len(train_df))
tmp_te = compute_temporal_features(test_ts, len(test_df))
X_tmp_train = tmp_tr.values; X_tmp_test = tmp_te.values
print(f"  Temporal: {tmp_tr.shape[1]} features")

# Stack all v22b features
X_v22b_train = np.hstack([X_fda_train, X_dtw_train, X_tmp_train])
X_v22b_test = np.hstack([X_fda_test, X_dtw_test, X_tmp_test])
print(f"v22b total: {X_v22b_train.shape[1]} features ({time.time()-t0:.1f}s)")"""))

# ══════════════════════════════════════════════════════════════════════
#  FEATURE BLOCK 3: MiniRocket
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Feature Block 3: MiniRocket (100 PCA)\n\n"
    "10,000 random convolutional kernels → PCA to 100 dimensions.\n"
    "Captures temporal patterns that handcrafted features might miss."))

cells.append(code("""t0 = time.time()
print("Computing MiniRocket features...")
from sktime.transformations.panel.rocket import MiniRocket

X_train_3d = np.transpose(arr_train, (0, 2, 1))
X_test_3d = np.transpose(arr_test, (0, 2, 1))
rocket = MiniRocket(num_kernels=10000, random_state=SEED)
rocket.fit(X_train_3d)
X_tr_raw = rocket.transform(X_train_3d).values.astype(np.float64)
X_te_raw = rocket.transform(X_test_3d).values.astype(np.float64)
scaler_rk = StandardScaler()
X_tr_s = np.nan_to_num(scaler_rk.fit_transform(X_tr_raw), nan=0, posinf=0, neginf=0)
X_te_s = np.nan_to_num(scaler_rk.transform(X_te_raw), nan=0, posinf=0, neginf=0)
n_comp = min(100, X_tr_raw.shape[1], len(train_df) - 1)
pca_rk = PCA(n_components=n_comp, random_state=SEED)
X_rocket_train = pca_rk.fit_transform(X_tr_s)
X_rocket_test = pca_rk.transform(X_te_s)
print(f"MiniRocket: {n_comp} PCA components, {pca_rk.explained_variance_ratio_.sum():.1%} variance ({time.time()-t0:.1f}s)")"""))

# ══════════════════════════════════════════════════════════════════════
#  FEATURE BLOCK 4: UMAP / Isomap Manifold
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Feature Block 4: UMAP & Isomap Manifold Features (~60)\n\n"
    "Nonlinear trajectory projections. Subsample every 4th frame, flatten,\n"
    "then project with UMAP (5, 10, 15), PCA (10, 20), and Isomap (10)."))

cells.append(code("""t0 = time.time()
print("Computing UMAP/Isomap manifold features...")

# Subsample and flatten
train_sub = arr_train[:, ::4, :]; test_sub = arr_test[:, ::4, :]
train_flat = train_sub.reshape(len(train_df), -1)
test_flat = test_sub.reshape(len(test_df), -1)
train_flat = np.nan_to_num(train_flat, nan=0, posinf=0, neginf=0)
test_flat = np.nan_to_num(test_flat, nan=0, posinf=0, neginf=0)
scaler_mf = StandardScaler()
train_scaled = scaler_mf.fit_transform(train_flat)
test_scaled = scaler_mf.transform(test_flat)

manifold_tr, manifold_te = {}, {}

# PCA baselines
for nc in [10, 20]:
    pca = PCA(n_components=nc, random_state=SEED)
    tr = pca.fit_transform(train_scaled); te = pca.transform(test_scaled)
    for j in range(nc):
        manifold_tr[f"mf_pca{nc}_{j}"] = tr[:, j]
        manifold_te[f"mf_pca{nc}_{j}"] = te[:, j]
    print(f"  PCA({nc}): {pca.explained_variance_ratio_.sum():.1%}")

# UMAP
for nc in [5, 10, 15]:
    reducer = umap.UMAP(n_components=nc, n_neighbors=15, min_dist=0.1, random_state=SEED)
    tr = reducer.fit_transform(train_scaled); te = reducer.transform(test_scaled)
    for j in range(nc):
        manifold_tr[f"mf_umap{nc}_{j}"] = tr[:, j]
        manifold_te[f"mf_umap{nc}_{j}"] = te[:, j]
    print(f"  UMAP({nc}): done")

# Isomap
iso = Isomap(n_components=10, n_neighbors=10)
tr = iso.fit_transform(train_scaled); te = iso.transform(test_scaled)
for j in range(10):
    manifold_tr[f"mf_iso10_{j}"] = tr[:, j]
    manifold_te[f"mf_iso10_{j}"] = te[:, j]
print(f"  Isomap(10): done")

X_manifold_train = pd.DataFrame(manifold_tr).values
X_manifold_test = pd.DataFrame(manifold_te).values
print(f"Manifold total: {X_manifold_train.shape[1]} features ({time.time()-t0:.1f}s)")"""))

# ══════════════════════════════════════════════════════════════════════
#  FEATURE BLOCK 5: H36M Biomechanical (106)
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Feature Block 5: H36M Biomechanical Features (106)\n\n"
    "Literature-driven features on H36M skeleton:\n"
    "- Release mechanics: angles, velocities at ball release\n"
    "- Kinetic chain timing: proximal-to-distal peak velocity ordering\n"
    "- Phase segmentation: preparation → ascent → release → follow-through\n"
    "- Follow-through analysis: trajectory straightness, deceleration"))

cells.append(code("""# H36M skeleton construction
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

train_padded = np.stack([pad_sequence(preprocess_skeleton(s)) for s in train_seqs])
test_padded = np.stack([pad_sequence(preprocess_skeleton(s)) for s in test_seqs])
print(f"H36M: train={train_padded.shape}, test={test_padded.shape}")"""))

# Biomechanical feature functions
cells.append(code(bio_code + "\n\nt0 = time.time()\n"
    "bio_train = compute_biomechanical_features(train_seqs, train_lengths)\n"
    "bio_test = compute_biomechanical_features(test_seqs, test_lengths)\n"
    "X_bio_train = bio_train.values; X_bio_test = bio_test.values\n"
    'print(f"H36M biomechanical: {bio_train.shape[1]} features ({time.time()-t0:.1f}s)")'))

# ══════════════════════════════════════════════════════════════════════
#  FEATURE BLOCK 6: MotionBERT Embeddings
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Feature Block 6: MotionBERT DSTformer Embeddings (8,704)\n\n"
    "Frozen representations from pretrained DSTformer (MotionBERT).\n"
    "Uses HF token from Colab Secrets (🔑 icon)."))

cells.append(code("""def drop_path(x, dp=0., training=False):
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

cells.append(code("""from huggingface_hub import hf_hub_download
from google.colab import userdata

try:
    hf_token = userdata.get('HF_TOKEN')
    print("Using HF token from Colab Secrets")
except Exception:
    hf_token = None
    print("No HF_TOKEN found, trying without token...")

ckpt = hf_hub_download(
    repo_id="walterzhu/MotionBERT",
    filename="checkpoint/pretrain/MB_release/latest_epoch.bin",
    token=hf_token
)
print(f"Checkpoint: {ckpt}")

model = DSTformer(di=3, do=3, df=512, dr=512, depth=5, nh=8, mr=2, nl=nn.LayerNorm, ml=243, nj=17)
st = torch.load(ckpt, map_location="cpu")
if "model" in st: st = st["model"]
elif "model_pos" in st: st = st["model_pos"]
st = {k.replace("module.","").replace("backbone.",""):v for k,v in st.items()}

# Remap checkpoint keys to our compact model keys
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
        nk = k
        for old, repl in mappings:
            nk = nk.replace(old, repl)
        new[nk] = v
    return new

st = remap_keys(st)
m, u = model.load_state_dict(st, strict=False)
print(f"Loaded: Missing={len(m)}, Unexpected={len(u)}")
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
print(f"Embeddings: train={X_emb_train.shape}, test={X_emb_test.shape} ({time.time()-t0:.1f}s)")
del model; torch.cuda.empty_cache()"""))

# ══════════════════════════════════════════════════════════════════════
#  FEATURE SUMMARY
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Feature Summary & Stack Assembly"))
cells.append(code("""print("\\n" + "="*60)
print("  FEATURE SUMMARY")
print("="*60)
blocks = [
    ("v6 handcrafted", X_v6_train, X_v6_test),
    ("H36M biomechanical", X_bio_train, X_bio_test),
    ("FDA spline", X_fda_train, X_fda_test),
    ("DTW consistency", X_dtw_train, X_dtw_test),
    ("Temporal post-release", X_tmp_train, X_tmp_test),
    ("MiniRocket PCA", X_rocket_train, X_rocket_test),
    ("UMAP/Isomap manifold", X_manifold_train, X_manifold_test),
    ("MotionBERT embeddings", X_emb_train, X_emb_test),
]
total = 0
for name, tr, te in blocks:
    print(f"  {name:25s}: {tr.shape[1]:6d} features")
    total += tr.shape[1]
print(f"  {'TOTAL':25s}: {total:6d} features")

# All handcrafted features (no embeddings)
X_all_hc_train = np.hstack([X_v6_train, X_bio_train, X_fda_train, X_dtw_train, X_tmp_train, X_rocket_train, X_manifold_train])
X_all_hc_test = np.hstack([X_v6_test, X_bio_test, X_fda_test, X_dtw_test, X_tmp_test, X_rocket_test, X_manifold_test])
print(f"\\nAll handcrafted: {X_all_hc_train.shape[1]} features")

# EVERYTHING
X_everything_train = np.hstack([X_all_hc_train, X_emb_train])
X_everything_test = np.hstack([X_all_hc_test, X_emb_test])
print(f"Everything: {X_everything_train.shape[1]} features")"""))

# ══════════════════════════════════════════════════════════════════════
#  EVALUATION FUNCTIONS
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## LOOCV + XGBoost (GPU-Accelerated)"))
cells.append(code("""def compute_smse(y_true, y_pred, target):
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
    print(f"  ★ AVERAGE: {avg:.6f}")
    return r, avg
print("Evaluation functions ready")"""))

# ══════════════════════════════════════════════════════════════════════
#  PCA ON EMBEDDINGS
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## PCA on Embeddings"))
cells.append(code("""pca_results = {}
for n_comp in [50, 100, 200]:
    pca = PCA(n_components=n_comp, random_state=SEED)
    pca_results[n_comp] = (pca.fit_transform(X_emb_train), pca.transform(X_emb_test))
    print(f"PCA({n_comp}): {pca.explained_variance_ratio_.sum():.1%} variance")"""))

# ══════════════════════════════════════════════════════════════════════
#  ABLATION STUDY
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Full Ablation Study (9 Experiments)"))
cells.append(code("""all_results = {}
t0 = time.time()

# A: MotionBERT embeddings only
r, avg = run_exp("A: MotionBERT Embeddings Only", X_emb_train, y_dict, pids_tr)
all_results["A_emb"] = {"per_target": r, "avg": avg}

# B: v6 features only
r, avg = run_exp("B: v6 Features Only", X_v6_train, y_dict, pids_tr)
all_results["B_v6"] = {"per_target": r, "avg": avg}

# C: H36M biomechanical only
r, avg = run_exp("C: H36M Biomechanical Only", X_bio_train, y_dict, pids_tr)
all_results["C_bio"] = {"per_target": r, "avg": avg}

# D: v22b features only (FDA + DTW + temporal)
r, avg = run_exp("D: v22b Features Only (FDA+DTW+Temporal)", X_v22b_train, y_dict, pids_tr)
all_results["D_v22b"] = {"per_target": r, "avg": avg}

# E: All handcrafted (v6 + bio + FDA + DTW + temporal + MiniRocket + manifold)
r, avg = run_exp("E: All Handcrafted (No Embeddings)", X_all_hc_train, y_dict, pids_tr)
all_results["E_all_hc"] = {"per_target": r, "avg": avg}

# F: EVERYTHING (handcrafted + raw embeddings)
r, avg = run_exp("F: EVERYTHING (All HC + Raw Embeddings)", X_everything_train, y_dict, pids_tr)
all_results["F_everything"] = {"per_target": r, "avg": avg}

# G: All HC + PCA(100) embeddings
X_g_tr = np.hstack([X_all_hc_train, pca_results[100][0]])
X_g_te = np.hstack([X_all_hc_test, pca_results[100][1]])
r, avg = run_exp("G: All HC + PCA(100) Embeddings", X_g_tr, y_dict, pids_tr)
all_results["G_hc_pca100"] = {"per_target": r, "avg": avg}

# H: All HC + PCA(50) embeddings
X_h_tr = np.hstack([X_all_hc_train, pca_results[50][0]])
X_h_te = np.hstack([X_all_hc_test, pca_results[50][1]])
r, avg = run_exp("H: All HC + PCA(50) Embeddings", X_h_tr, y_dict, pids_tr)
all_results["H_hc_pca50"] = {"per_target": r, "avg": avg}

# I: v6 + bio (just the classic combo, no manifold/rocket)
X_i_tr = np.hstack([X_v6_train, X_bio_train])
r, avg = run_exp("I: v6 + Bio Only", X_i_tr, y_dict, pids_tr)
all_results["I_v6_bio"] = {"per_target": r, "avg": avg}

print(f"\\nTotal ablation time: {time.time()-t0:.0f}s")"""))

# ══════════════════════════════════════════════════════════════════════
#  RESULTS SUMMARY
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Results Summary"))
cells.append(code("""print(f"{'Experiment':<50s} {'Angle':>8s} {'Depth':>8s} {'L/R':>8s} {'AVG':>8s}")
print("-"*82)
best_name, best_avg = None, 1.0
for name, res in sorted(all_results.items()):
    pt = res["per_target"]; avg = res["avg"]
    marker = " ★" if avg == min(r["avg"] for r in all_results.values()) else ""
    print(f"{name:<50s} {pt.get('angle',0):8.6f} {pt.get('depth',0):8.6f} {pt.get('left_right',0):8.6f} {avg:8.6f}{marker}")
    if avg < best_avg: best_avg = avg; best_name = name
print(f"\\n★ Best: {best_name} -> {best_avg:.6f}")"""))

# ══════════════════════════════════════════════════════════════════════
#  SUBMISSIONS
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Generate Submissions"))
cells.append(code("""def gen_sub(X_tr, X_te, fname):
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

configs = {
    "v24b_v6.csv": (X_v6_train, X_v6_test),
    "v24b_all_hc.csv": (X_all_hc_train, X_all_hc_test),
    "v24b_everything.csv": (X_everything_train, X_everything_test),
    "v24b_hc_pca100.csv": (X_g_tr, X_g_te),
    "v24b_hc_pca50.csv": (X_h_tr, X_h_te),
}
for fname, (Xtr, Xte) in configs.items():
    gen_sub(Xtr, Xte, fname)"""))

# ══════════════════════════════════════════════════════════════════════
#  DOWNLOAD
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Download Results"))
cells.append(code("""import json
with open("v24b_full_results.json", "w") as f:
    json.dump(all_results, f, indent=2, default=str)

from google.colab import files
for f in ["v24b_full_results.json"] + list(configs.keys()):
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

out = "notebooks/v24b_motionbert_full.ipynb"
os.makedirs("notebooks", exist_ok=True)
with open(out, "w") as f:
    json.dump(nb, f, indent=1)

nb2 = json.load(open(out))
n_cells = len(nb2["cells"])
n_md = sum(1 for c in nb2["cells"] if c["cell_type"] == "markdown")
n_code = sum(1 for c in nb2["cells"] if c["cell_type"] == "code")
sz = os.path.getsize(out)
print(f"Generated: {out}")
print(f"  Cells: {n_cells} ({n_md} markdown, {n_code} code)")
print(f"  Size: {sz/1024:.1f} KB")
