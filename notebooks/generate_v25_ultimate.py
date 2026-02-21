#!/usr/bin/env python3
"""v25 Ultimate: ALL feature blocks from every pipeline + 7 NEW research-backed modules.

Generates a clean Colab notebook (.ipynb) with:
- ALL 69 body parts
- MotionBERT DSTformer embeddings (PCA sweep)
- v6 handcrafted features (1056)
- v10 physics/projectile features (41)
- v16 disjoint features: head/gaze (25), fingers (77), feet (16)
- v22b features: FDA splines (47), MiniRocket (100), DTW (17), temporal (22)
- v24b H36M biomechanical features (106)
- NEW: MultiROCKET+HYDRA, catch22, SampEn, CRP, Wavelet, RQA, DFA
- Individual per-target regression with ablation
- Per-PID LOOCV with shrinkage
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
    "# v25 Ultimate: Complete Feature Stack + Research-Backed Modules\n\n"
    "**Every feature from v6→v24b + 7 new literature-backed modules**\n\n"
    "### Feature Blocks (19 total):\n"
    "| # | Block | Source | ~Features |\n"
    "|---|-------|--------|----------|\n"
    "| 1 | Statistical aggregations | v6 | 756 |\n"
    "| 2 | Joint angles at release | v6 | 27 |\n"
    "| 3 | Kinematics (vel/acc/jerk) | v6 | 70 |\n"
    "| 4 | Spatial/phase/rim geometry | v6 | 26 |\n"
    "| 5 | Chain timing + phase stats | v6 | 116 |\n"
    "| 6 | Stability + consistency | v6 | 22 |\n"
    "| 7 | Guide hand + trunk + shot plane | v6 | 17 |\n"
    "| 8 | Wrist snap + follow-through + CoM | v6 | 16 |\n"
    "| 9 | Release consistency + body alignment | v6 | 8 |\n"
    "| 10 | Physics/projectile features | v10 | 41 |\n"
    "| 11 | Head/gaze orientation | v16 | 25 |\n"
    "| 12 | Finger mechanics | v16 | 77 |\n"
    "| 13 | Foot balance | v16 | 16 |\n"
    "| 14 | FDA spline derivatives | v22b | 47 |\n"
    "| 15 | DTW consistency (per-PID) | v22b | 17 |\n"
    "| 16 | Temporal post-release | v22b | 22 |\n"
    "| 17 | H36M biomechanical | v24b | 106 |\n"
    "| 18 | MotionBERT embeddings | v24b | PCA(150) |\n"
    "| 19 | **NEW: catch22 + SampEn + CRP + Wavelet + RQA + DFA** | Research | ~270 |\n\n"
    "**Per-target individual regression** · **Per-PID LOOCV** · **Shrinkage** · **H100 GPU**"
))

# ══════════════════════════════════════════════════════════════════════
#  SETUP + IMPORTS
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## 1. Setup & Dependencies"))
cells.append(code("""!pip install -q xgboost huggingface_hub pycatch22 PyWavelets antropy nolds aeon scikit-fda dtaidistance

import json as json_lib, math, time, warnings, os, sys
from collections import OrderedDict
import numpy as np, pandas as pd
import torch, torch.nn as nn
import xgboost as xgb
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.interpolate import UnivariateSpline

warnings.filterwarnings("ignore")
SEED = 42; np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}
RIM_CENTER = np.array([5.25, -25.0, 10.0])
MAX_FRAMES = 243
GRAVITY = 32.174  # ft/s^2
FPS = 30.0
DT = 1.0 / FPS

XGB_PARAMS = {
    "n_estimators": 500, "max_depth": 3, "learning_rate": 0.02,
    "subsample": 0.7, "colsample_bytree": 0.6, "min_child_weight": 10,
    "reg_alpha": 1.5, "reg_lambda": 5.0,
    "random_state": SEED, "n_jobs": -1, "verbosity": 0, "tree_method": "hist",
}

H36M_DIRECT_MAP = {
    0: "mid_hip", 1: "right_hip", 2: "right_knee", 3: "right_ankle",
    4: "left_hip", 5: "left_knee", 6: "left_ankle", 8: "neck", 9: "nose",
    10: "right_wrist", 11: "right_elbow", 12: "right_shoulder",
    13: "left_shoulder", 14: "left_elbow", 15: "left_wrist"
}
H36M_NAMES = ["Hip","R_Hip","R_Knee","R_Ankle","L_Hip","L_Knee","L_Ankle",
              "Spine","Neck","Nose","R_Wrist","R_Elbow","R_Shoulder",
              "L_Shoulder","L_Elbow","L_Wrist","Thorax"]
H36M = {name: idx for idx, name in enumerate(H36M_NAMES)}

print("Setup complete")"""))

# ══════════════════════════════════════════════════════════════════════
#  LOAD DATA - ALL 69 BODY PARTS
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## 2. Load Data — ALL 69 Body Parts\n\nUpload `train.csv` and `test.csv` via the Colab file panel (📁)."))
cells.append(code("""ALL_BODY_PARTS = [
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
ESSENTIAL_PARTS = ALL_BODY_PARTS[:21]  # Core 21 for v6 features
KEYPOINT_COLS = [f"{p}_{a}" for p in ESSENTIAL_PARTS for a in ["x", "y", "z"]]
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
n_train = len(train_df); n_test = len(test_df)

print(f"Train: {n_train}, Test: {n_test}, Parsed: {parsed}/{len(ALL_KEYPOINT_COLS)}")
for pid in sorted(np.unique(pids_tr)):
    mask = pids_tr == pid
    print(f"  PID {pid}: {mask.sum()} train / {(pids_te==pid).sum()} test")"""))

# ══════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## 3. Helper Functions"))
cells.append(code("""def _get_3d(ts_dict, joint, i, frame):
    x_key, y_key, z_key = f"{joint}_x", f"{joint}_y", f"{joint}_z"
    gx = ts_dict[x_key].iloc[i] if hasattr(ts_dict[x_key], 'iloc') else ts_dict[x_key][i]
    gy = ts_dict[y_key].iloc[i] if hasattr(ts_dict[y_key], 'iloc') else ts_dict[y_key][i]
    gz = ts_dict[z_key].iloc[i] if hasattr(ts_dict[z_key], 'iloc') else ts_dict[z_key][i]
    f = min(frame, len(gx)-1)
    return np.array([gx[f], gy[f], gz[f]])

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

def compute_smse(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)

def _get_finger_3d(ts_dict, finger_base, joint, i, frame):
    if "first_finger" in finger_base and joint == "pip": joint = "ip"
    col_x = f"{finger_base}_{joint}_x"
    if col_x not in ts_dict: return np.array([np.nan, np.nan, np.nan])
    vals = ts_dict[col_x].iloc[i] if hasattr(ts_dict[col_x], 'iloc') else ts_dict[col_x][i]
    f = min(frame, len(vals)-1)
    return np.array([
        vals[f],
        (_ts(ts_dict, f"{finger_base}_{joint}_y", i))[f],
        (_ts(ts_dict, f"{finger_base}_{joint}_z", i))[f],
    ])

print("Helpers defined")"""))

# ══════════════════════════════════════════════════════════════════════
#  BLOCK 1-9: v6 HANDCRAFTED FEATURES (1056)
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Block 1-9: v6 Handcrafted Features (~1056)\n\n"
    "Statistical, angles, kinematics, spatial/phase, rim geometry, chain timing, "
    "phase stats, stability, consistency, release window, guide hand, trunk, "
    "shot plane, wrist snap, follow-through, CoM, release consistency, body alignment"))

cells.append(code("""# ── Block 1: Statistical aggregations (756 features) ──
def compute_stat_features(ts_dict, n_samples):
    feature_names = []
    for p in ESSENTIAL_PARTS:
        for a in ["x", "y", "z"]:
            col = f"{p}_{a}"
            if col in ts_dict:
                for stat in ["mean", "std", "min", "max", "median", "range",
                             "q25", "q75", "iqr", "skew", "kurtosis", "last"]:
                    feature_names.append(f"{col}_{stat}")
    features = {k: [] for k in feature_names}
    for i in range(n_samples):
        for p in ESSENTIAL_PARTS:
            for a in ["x", "y", "z"]:
                col = f"{p}_{a}"
                if col not in ts_dict:
                    for stat in ["mean","std","min","max","median","range","q25","q75","iqr","skew","kurtosis","last"]:
                        features[f"{col}_{stat}"].append(np.nan)
                    continue
                arr = np.nan_to_num(_ts(ts_dict, col, i), nan=0.0)
                features[f"{col}_mean"].append(np.mean(arr))
                features[f"{col}_std"].append(np.std(arr))
                features[f"{col}_min"].append(np.min(arr))
                features[f"{col}_max"].append(np.max(arr))
                features[f"{col}_median"].append(np.median(arr))
                features[f"{col}_range"].append(np.max(arr)-np.min(arr))
                features[f"{col}_q25"].append(np.percentile(arr, 25))
                features[f"{col}_q75"].append(np.percentile(arr, 75))
                features[f"{col}_iqr"].append(np.percentile(arr,75)-np.percentile(arr,25))
                features[f"{col}_skew"].append(float(pd.Series(arr).skew()))
                features[f"{col}_kurtosis"].append(float(pd.Series(arr).kurtosis()))
                features[f"{col}_last"].append(arr[-1])
    return pd.DataFrame(features)

t0 = time.time()
stat_tr = compute_stat_features(ts_tr, n_train)
stat_te = compute_stat_features(ts_te, n_test)
print(f"Block 1 (Stats): {stat_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

cells.append(code("""# ── Block 2: Joint angles at release (27 features) ──
def compute_angle_features(ts_dict, n_samples):
    angle_defs = [
        ("r_elbow_angle", "right_shoulder", "right_elbow", "right_wrist"),
        ("l_elbow_angle", "left_shoulder", "left_elbow", "left_wrist"),
        ("r_shoulder_angle", "neck", "right_shoulder", "right_elbow"),
        ("l_shoulder_angle", "neck", "left_shoulder", "left_elbow"),
        ("r_knee_angle", "right_hip", "right_knee", "right_ankle"),
        ("l_knee_angle", "left_hip", "left_knee", "left_ankle"),
        ("r_hip_angle", "right_shoulder", "right_hip", "right_knee"),
        ("l_hip_angle", "left_shoulder", "left_hip", "left_knee"),
        ("trunk_angle", "neck", "mid_hip", "right_hip"),
    ]
    features = {}
    for name, *_ in angle_defs:
        features[f"{name}_at_release"] = []
        features[f"{name}_at_start"] = []
        features[f"{name}_change"] = []
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        for name, j1, j2, j3 in angle_defs:
            try:
                a_rf = joint_angle_3d(_get_3d(ts_dict,j1,i,rf), _get_3d(ts_dict,j2,i,rf), _get_3d(ts_dict,j3,i,rf))
                a_st = joint_angle_3d(_get_3d(ts_dict,j1,i,5), _get_3d(ts_dict,j2,i,5), _get_3d(ts_dict,j3,i,5))
                features[f"{name}_at_release"].append(a_rf)
                features[f"{name}_at_start"].append(a_st)
                features[f"{name}_change"].append(a_rf - a_st)
            except:
                features[f"{name}_at_release"].append(np.nan)
                features[f"{name}_at_start"].append(np.nan)
                features[f"{name}_change"].append(np.nan)
    return pd.DataFrame(features)

t0 = time.time()
angle_tr = compute_angle_features(ts_tr, n_train)
angle_te = compute_angle_features(ts_te, n_test)
print(f"Block 2 (Angles): {angle_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

cells.append(code("""# ── Block 3: Kinematics — velocity, acceleration, jerk (70 features) ──
def compute_kinematic_features(ts_dict, n_samples):
    joints = ["right_wrist", "right_elbow", "right_shoulder", "left_wrist",
              "right_hip", "left_hip", "mid_hip", "right_knee", "left_knee", "neck"]
    fn = []
    for j in joints:
        for m in ["speed_at_release", "speed_max", "speed_mean", "accel_at_release",
                   "accel_max", "jerk_at_release", "speed_pre_release_std"]:
            fn.append(f"{j}_{m}")
    features = {k: [] for k in fn}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        for j in joints:
            try:
                sp = _speed_3d(ts_dict, j, i)
                sp = np.nan_to_num(sp, nan=0.0)
                rfi = min(rf, len(sp)-1)
                features[f"{j}_speed_at_release"].append(sp[rfi])
                features[f"{j}_speed_max"].append(np.max(sp))
                features[f"{j}_speed_mean"].append(np.mean(sp))
                acc = np.abs(np.diff(sp))
                arf = min(rfi, len(acc)-1)
                features[f"{j}_accel_at_release"].append(acc[arf] if len(acc)>0 else 0)
                features[f"{j}_accel_max"].append(np.max(acc) if len(acc)>0 else 0)
                jerk = np.abs(np.diff(acc))
                jrf = min(arf, len(jerk)-1)
                features[f"{j}_jerk_at_release"].append(jerk[jrf] if len(jerk)>0 else 0)
                pre = sp[max(0,rfi-15):rfi]
                features[f"{j}_speed_pre_release_std"].append(np.std(pre) if len(pre)>2 else 0)
            except:
                for m in ["speed_at_release","speed_max","speed_mean","accel_at_release",
                           "accel_max","jerk_at_release","speed_pre_release_std"]:
                    features[f"{j}_{m}"].append(np.nan)
    return pd.DataFrame(features)

t0 = time.time()
kin_tr = compute_kinematic_features(ts_tr, n_train)
kin_te = compute_kinematic_features(ts_te, n_test)
print(f"Block 3 (Kinematics): {kin_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

cells.append(code("""# ── Block 4: Spatial/phase + rim geometry (26 features) ──
def compute_spatial_rim_features(ts_dict, n_samples):
    fn = ["release_height", "release_x", "release_z", "wrist_neck_offset_y",
          "wrist_neck_offset_x", "upper_arm_length", "forearm_length", "thigh_length",
          "shank_length", "shoulder_width", "hip_width", "torso_height",
          "prep_duration_ratio", "ascent_duration_ratio", "release_frame_ratio",
          "wrist_total_path_length", "wrist_path_3d",
          "rim_dist_at_release", "rim_angle_xy", "rim_angle_xz",
          "wrist_rim_velocity_component", "launch_angle_to_rim",
          "elbow_shoulder_rim_align", "hip_shoulder_rim_align",
          "wrist_height_over_rim", "distance_to_ft_line"]
    features = {k: [] for k in fn}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(_ts(ts_dict, "right_wrist_y", i))
        try:
            rw = _get_3d(ts_dict, "right_wrist", i, rf)
            nk = _get_3d(ts_dict, "neck", i, rf)
            rs = _get_3d(ts_dict, "right_shoulder", i, rf)
            ls = _get_3d(ts_dict, "left_shoulder", i, rf)
            re = _get_3d(ts_dict, "right_elbow", i, rf)
            rh = _get_3d(ts_dict, "right_hip", i, rf)
            lh = _get_3d(ts_dict, "left_hip", i, rf)
            rk = _get_3d(ts_dict, "right_knee", i, rf)
            ra = _get_3d(ts_dict, "right_ankle", i, rf)
            features["release_height"].append(rw[1])
            features["release_x"].append(rw[0])
            features["release_z"].append(rw[2])
            features["wrist_neck_offset_y"].append(rw[1]-nk[1])
            features["wrist_neck_offset_x"].append(rw[0]-nk[0])
            features["upper_arm_length"].append(np.linalg.norm(rs-re))
            features["forearm_length"].append(np.linalg.norm(re-rw))
            features["thigh_length"].append(np.linalg.norm(rh-rk))
            features["shank_length"].append(np.linalg.norm(rk-ra))
            features["shoulder_width"].append(np.linalg.norm(rs-ls))
            features["hip_width"].append(np.linalg.norm(rh-lh))
            features["torso_height"].append(np.linalg.norm(nk-(rh+lh)/2))
            features["prep_duration_ratio"].append(rf/nf)
            features["ascent_duration_ratio"].append((nf-rf)/nf)
            features["release_frame_ratio"].append(rf/nf)
            wx = np.nan_to_num(_ts(ts_dict,"right_wrist_x",i)); wy = np.nan_to_num(_ts(ts_dict,"right_wrist_y",i)); wz = np.nan_to_num(_ts(ts_dict,"right_wrist_z",i))
            path = np.sum(np.sqrt(np.diff(wx)**2+np.diff(wy)**2+np.diff(wz)**2))
            features["wrist_total_path_length"].append(path)
            features["wrist_path_3d"].append(np.linalg.norm(np.array([wx[-1]-wx[0],wy[-1]-wy[0],wz[-1]-wz[0]])))
            to_rim = RIM_CENTER - rw
            features["rim_dist_at_release"].append(np.linalg.norm(to_rim))
            features["rim_angle_xy"].append(np.degrees(np.arctan2(to_rim[1], to_rim[0])))
            features["rim_angle_xz"].append(np.degrees(np.arctan2(to_rim[2], to_rim[0])))
            if rf >= 1:
                rw_prev = _get_3d(ts_dict,"right_wrist",i,rf-1)
                vel = rw - rw_prev
                rim_dir = to_rim / (np.linalg.norm(to_rim)+1e-9)
                features["wrist_rim_velocity_component"].append(np.dot(vel, rim_dir))
                features["launch_angle_to_rim"].append(np.degrees(np.arccos(np.clip(np.dot(vel/(np.linalg.norm(vel)+1e-9), rim_dir),-1,1))))
            else:
                features["wrist_rim_velocity_component"].append(np.nan)
                features["launch_angle_to_rim"].append(np.nan)
            se_vec = re - rs; to_rim_n = to_rim/(np.linalg.norm(to_rim)+1e-9)
            features["elbow_shoulder_rim_align"].append(np.dot(se_vec/(np.linalg.norm(se_vec)+1e-9), to_rim_n))
            sh_vec = rs - rh
            features["hip_shoulder_rim_align"].append(np.dot(sh_vec/(np.linalg.norm(sh_vec)+1e-9), to_rim_n))
            features["wrist_height_over_rim"].append(rw[1] - RIM_CENTER[1])
            features["distance_to_ft_line"].append(abs(rw[2]))
        except:
            for k in fn:
                if len(features[k])==i: features[k].append(np.nan)
    return pd.DataFrame(features)

t0 = time.time()
spatial_tr = compute_spatial_rim_features(ts_tr, n_train)
spatial_te = compute_spatial_rim_features(ts_te, n_test)
print(f"Block 4 (Spatial/Rim): {spatial_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

# Save progress - write what we have so far, continue in next call
cells.append(code("""# ── Block 5: Kinetic chain timing + phase-specific stats (116 features) ──
def compute_chain_phase_features(ts_dict, n_samples):
    chain_joints = ["right_knee", "right_hip", "right_shoulder", "right_elbow", "right_wrist"]
    fn = []
    for j1, j2 in zip(chain_joints[:-1], chain_joints[1:]):
        fn.extend([f"chain_{j1}_{j2}_lag", f"chain_{j1}_{j2}_speed_ratio"])
    fn.extend(["chain_quality_score", "chain_total_duration"])
    # Phase stats: pre-release, ascent, follow-through for key joints
    phases = ["prep", "ascent", "followthru"]
    phase_joints = ["right_wrist", "right_elbow", "right_shoulder", "mid_hip"]
    for phase in phases:
        for j in phase_joints:
            for ax in ["x","y","z"]:
                for stat in ["mean","std","range","slope"]:
                    fn.append(f"{phase}_{j}_{ax}_{stat}")
    # Speed stats per phase
    for phase in phases:
        for j in ["right_wrist", "right_elbow"]:
            for stat in ["mean_speed","max_speed","speed_std"]:
                fn.append(f"{phase}_{j}_{stat}")
    features = {k: [] for k in fn}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(_ts(ts_dict, "right_wrist_y", i))
        # Chain timing
        peak_frames = {}
        for j in chain_joints:
            sp = np.nan_to_num(_speed_3d(ts_dict, j, i), nan=0.0)
            s0, s1 = int(len(sp)*0.15), int(len(sp)*0.85)
            peak_frames[j] = s0 + np.argmax(sp[s0:s1]) if s1>s0 else len(sp)//2
        for j1, j2 in zip(chain_joints[:-1], chain_joints[1:]):
            features[f"chain_{j1}_{j2}_lag"].append((peak_frames[j2]-peak_frames[j1])*DT)
            sp1 = np.nan_to_num(_speed_3d(ts_dict,j1,i),nan=0.0)
            sp2 = np.nan_to_num(_speed_3d(ts_dict,j2,i),nan=0.0)
            features[f"chain_{j1}_{j2}_speed_ratio"].append(np.max(sp2)/(np.max(sp1)+1e-9))
        is_proper = all(peak_frames[chain_joints[k]] <= peak_frames[chain_joints[k+1]] for k in range(len(chain_joints)-1))
        features["chain_quality_score"].append(1.0 if is_proper else 0.0)
        features["chain_total_duration"].append((peak_frames["right_wrist"]-peak_frames["right_knee"])*DT)
        # Phase boundaries
        prep_end = max(5, int(rf*0.4))
        asc_start = prep_end; asc_end = rf
        ft_start = rf; ft_end = min(rf+20, nf-1)
        phase_bounds = {"prep": (0, prep_end), "ascent": (asc_start, asc_end), "followthru": (ft_start, ft_end)}
        for phase in phases:
            s, e = phase_bounds[phase]
            if e <= s: e = s+1
            for j in phase_joints:
                for ax in ["x","y","z"]:
                    arr = np.nan_to_num(_ts(ts_dict, f"{j}_{ax}", i)[s:e], nan=0.0)
                    if len(arr) < 2: arr = np.array([0.0, 0.0])
                    features[f"{phase}_{j}_{ax}_mean"].append(np.mean(arr))
                    features[f"{phase}_{j}_{ax}_std"].append(np.std(arr))
                    features[f"{phase}_{j}_{ax}_range"].append(np.max(arr)-np.min(arr))
                    features[f"{phase}_{j}_{ax}_slope"].append((arr[-1]-arr[0])/(len(arr)+1e-9))
            for j in ["right_wrist", "right_elbow"]:
                sp = np.nan_to_num(_speed_3d(ts_dict, j, i), nan=0.0)
                sp_phase = sp[max(0,s):min(len(sp),e)]
                if len(sp_phase) < 1: sp_phase = np.array([0.0])
                features[f"{phase}_{j}_mean_speed"].append(np.mean(sp_phase))
                features[f"{phase}_{j}_max_speed"].append(np.max(sp_phase))
                features[f"{phase}_{j}_speed_std"].append(np.std(sp_phase))
    return pd.DataFrame(features)

t0 = time.time()
chain_tr = compute_chain_phase_features(ts_tr, n_train)
chain_te = compute_chain_phase_features(ts_te, n_test)
print(f"Block 5 (Chain/Phase): {chain_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

# ══════════════════════════════════════════════════════════════════════
#  ASSEMBLE ALL PARTS
# ══════════════════════════════════════════════════════════════════════
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gen_v25_part2 import get_part2_cells
from gen_v25_part3 import get_part3_cells
from gen_v25_part4 import get_part4_cells
from gen_v25_part5 import get_part5_cells
from gen_v25_part6 import get_part6_cells

cells.extend(get_part2_cells(md, code))
cells.extend(get_part3_cells(md, code))
cells.extend(get_part4_cells(md, code))
cells.extend(get_part5_cells(md, code))
cells.extend(get_part6_cells(md, code))

# ══════════════════════════════════════════════════════════════════════
#  WRITE NOTEBOOK
# ══════════════════════════════════════════════════════════════════════
nb = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
        "accelerator": "GPU",
        "gpuClass": "standard",
    },
    "cells": cells
}

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v25_ultimate.ipynb")
with open(out_path, "w") as f:
    json.dump(nb, f, indent=1)

print(f"\n{'='*60}")
print(f"  v25 Ultimate notebook generated!")
print(f"  Cells: {len(cells)}")
print(f"  Output: {out_path}")
print(f"{'='*60}")
