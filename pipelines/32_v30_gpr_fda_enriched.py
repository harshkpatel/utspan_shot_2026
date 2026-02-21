#!/usr/bin/env python3
"""
v30: Research-Backed Enriched FDA + ARD GPR Pipeline
====================================================
Implements ~180 biomechanical features across 5 tiers, all derived from
continuous smoothing splines. Features are justified by 19 literature searches.

Tier 1: Joint angles via dot product + spline derivatives (36 features)
Tier 2: Extended 3D kinematics for 7 key joints (51 features)
Tier 3: Kinetic chain timing (proximal-to-distal sequencing) (18 features)
Tier 4: fPCA scores from joint angle curves (~30 features)
Tier 5: Biomechanical ratios inspired by Hawk-Eye paper (15 features)

Model: Matern(2.5) ARD Kernel + WhiteKernel, with Within-Subject Z-Transforms
         and Target Cascading (Angle -> Depth -> Left/Right).

Usage:
  python3 pipelines/32_v30_gpr_fda_enriched.py
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

warnings.filterwarnings("ignore")

# ════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ════════════════════════════════════════════════════════════════════════════

SEED = 42
np.random.seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
SUB_DIR = os.path.join(BASE_DIR, "submissions")
os.makedirs(SUB_DIR, exist_ok=True)

TARGET_COLS = ["angle", "depth", "left_right"]
SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}

# FDA CONFIG
FDA_WINDOW = 20       # frames before release to analyze
SPLINE_K = 3          # cubic spline
SPLINE_S = 0.005      # smoothing factor

# Load v24b for data parsing and H36M skeleton
import importlib.util

def load_v24b_module():
    module_path = os.path.join(BASE_DIR, "pipelines", "29_v24b_motionbert_biomech.py")
    spec = importlib.util.spec_from_file_location("v24b", module_path)
    v24b = importlib.util.module_from_spec(spec)
    sys.modules["v24b"] = v24b
    spec.loader.exec_module(v24b)
    return v24b

try:
    v24b = load_v24b_module()
except Exception as e:
    print(f"FATAL: Failed to load v24b module: {e}")
    sys.exit(1)

H36M = v24b.H36M  # Joint name -> index mapping


# ════════════════════════════════════════════════════════════════════════════
#  UTILITY: Safe Spline Fitting + Evaluation
# ════════════════════════════════════════════════════════════════════════════

def safe_spline_eval(t_steps, signal, eval_t, deriv_order=0):
    """Fit a smoothing spline and evaluate its n-th derivative at eval_t."""
    if len(signal) < 4:
        return signal[-1] if deriv_order == 0 and len(signal) > 0 else 0.0
    try:
        spline = UnivariateSpline(t_steps, signal, k=SPLINE_K, s=SPLINE_S)
        if deriv_order == 0:
            return float(spline(eval_t))
        else:
            return float(spline.derivative(n=deriv_order)(eval_t))
    except Exception:
        if deriv_order == 0:
            return float(signal[-1])
        return 0.0


def joint_angle_3d(a, vertex, b):
    """Compute angle at vertex using dot product of (a-vertex) and (b-vertex)."""
    v1 = a - vertex
    v2 = b - vertex
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos_angle = np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)
    return np.degrees(np.arccos(cos_angle))


# ════════════════════════════════════════════════════════════════════════════
#  TIER 1: JOINT ANGLES VIA DOT PRODUCT + SPLINE DERIVATIVES
# ════════════════════════════════════════════════════════════════════════════

# Define the 12 joint angle triplets: (proximal, vertex, distal)
ANGLE_DEFS = [
    ("R_Shoulder_flex", "Neck", "R_Shoulder", "R_Elbow"),
    ("R_Elbow_flex",    "R_Shoulder", "R_Elbow", "R_Wrist"),
    ("L_Shoulder_flex", "Neck", "L_Shoulder", "L_Elbow"),
    ("L_Elbow_flex",    "L_Shoulder", "L_Elbow", "L_Wrist"),
    ("R_Hip_flex",      "Spine", "R_Hip", "R_Knee"),
    ("R_Knee_flex",     "R_Hip", "R_Knee", "R_Ankle"),
    ("L_Hip_flex",      "Spine", "L_Hip", "L_Knee"),
    ("L_Knee_flex",     "L_Hip", "L_Knee", "L_Ankle"),
    ("Trunk_Hip",       "Spine", "Hip", "R_Hip"),
    ("Neck_Spine",      "Neck", "Spine", "Hip"),
    ("R_Arm_plane",     "R_Elbow", "R_Shoulder", "Neck"),
    ("Wrist_Elbow_SA",  "R_Shoulder", "R_Elbow", "R_Wrist"),  # duplicate check
]

def compute_tier1_joint_angles(seq, T, rf, t_steps, release_t):
    """Compute joint angle curves over the FDA window, fit splines, extract derivatives."""
    start_frame = max(0, rf - FDA_WINDOW + 1)
    end_frame = min(rf + 1, T)
    window_len = end_frame - start_frame
    
    feats = {}
    for (name, prox, vert, dist) in ANGLE_DEFS:
        # Compute angle at each frame in the window
        angles = []
        for f in range(start_frame, end_frame):
            a = seq[f, H36M[prox], :]
            v = seq[f, H36M[vert], :]
            b = seq[f, H36M[dist], :]
            angles.append(joint_angle_3d(a, v, b))
        angles = np.array(angles, dtype=np.float64)
        
        # Spline fit over the angle curve
        feats[f"t1_{name}_angle"] = safe_spline_eval(t_steps[:window_len], angles, release_t, 0)
        feats[f"t1_{name}_angvel"] = safe_spline_eval(t_steps[:window_len], angles, release_t, 1)
        feats[f"t1_{name}_angacc"] = safe_spline_eval(t_steps[:window_len], angles, release_t, 2)
    
    # Trunk forward lean (Spine→Neck vs vertical)
    neck_at_rel = seq[rf, H36M["Neck"], :]
    spine_at_rel = seq[rf, H36M["Spine"], :]
    trunk_vec = neck_at_rel - spine_at_rel
    trunk_len = np.linalg.norm(trunk_vec)
    if trunk_len > 1e-6:
        feats["t1_trunk_fwd_lean"] = np.degrees(np.arctan2(trunk_vec[0], trunk_vec[1]))
        feats["t1_trunk_lat_lean"] = np.degrees(np.arctan2(trunk_vec[2], trunk_vec[1]))
    else:
        feats["t1_trunk_fwd_lean"] = 0.0
        feats["t1_trunk_lat_lean"] = 0.0
    
    return feats


# ════════════════════════════════════════════════════════════════════════════
#  TIER 2: EXTENDED 3D KINEMATICS VIA SPLINES
# ════════════════════════════════════════════════════════════════════════════

TIER2_JOINTS = ["R_Wrist", "R_Elbow", "R_Shoulder", "Hip", "Spine", "Neck", "R_Knee"]

def compute_tier2_kinematics(seq, T, rf, t_steps, release_t):
    """Spline-smoothed velocity and acceleration for 7 key joints."""
    start_frame = max(0, rf - FDA_WINDOW + 1)
    end_frame = min(rf + 1, T)
    window_len = end_frame - start_frame
    
    feats = {}
    for jname in TIER2_JOINTS:
        j_idx = H36M[jname]
        for c_idx, c_name in enumerate(["x", "y", "z"]):
            signal = seq[start_frame:end_frame, j_idx, c_idx].astype(np.float64)
            feats[f"t2_{jname}_{c_name}_vel"] = safe_spline_eval(t_steps[:window_len], signal, release_t, 1)
            feats[f"t2_{jname}_{c_name}_acc"] = safe_spline_eval(t_steps[:window_len], signal, release_t, 2)
    
    # Physics ratios
    wvx = feats["t2_R_Wrist_x_vel"]
    wvy = feats["t2_R_Wrist_y_vel"]
    wvz = feats["t2_R_Wrist_z_vel"]
    wrist_speed = np.sqrt(wvx**2 + wvy**2 + wvz**2)
    feats["t2_wrist_speed_3d"] = wrist_speed
    
    horiz = np.sqrt(wvx**2 + wvz**2)
    feats["t2_release_elev_angle"] = np.degrees(np.arctan2(wvy, horiz)) if horiz > 1e-6 else 0.0
    feats["t2_release_lat_angle"] = np.degrees(np.arctan2(wvz, wvx)) if abs(wvx) > 1e-6 else 0.0
    
    # Release height (wrist Y at release)
    feats["t2_release_height"] = float(seq[rf, H36M["R_Wrist"], 1])
    
    # CoM vertical velocity (avg of Hip + Spine Y velocities)
    feats["t2_com_vert_vel"] = (feats["t2_Hip_y_vel"] + feats["t2_Spine_y_vel"]) / 2.0
    
    # Hip vertical displacement over window
    hip_y_start = float(seq[start_frame, H36M["Hip"], 1])
    hip_y_end = float(seq[rf, H36M["Hip"], 1])
    feats["t2_hip_vert_disp"] = hip_y_end - hip_y_start
    
    # Wrist acceleration magnitude
    wax = feats["t2_R_Wrist_x_acc"]
    way = feats["t2_R_Wrist_y_acc"]
    waz = feats["t2_R_Wrist_z_acc"]
    feats["t2_wrist_acc_mag"] = np.sqrt(wax**2 + way**2 + waz**2)
    
    # Elbow acceleration magnitude
    eax = feats["t2_R_Elbow_x_acc"]
    eay = feats["t2_R_Elbow_y_acc"]
    eaz = feats["t2_R_Elbow_z_acc"]
    feats["t2_elbow_acc_mag"] = np.sqrt(eax**2 + eay**2 + eaz**2)
    
    return feats


# ════════════════════════════════════════════════════════════════════════════
#  TIER 3: KINETIC CHAIN TIMING (PROXIMAL-TO-DISTAL SEQUENCING)
# ════════════════════════════════════════════════════════════════════════════

CHAIN_JOINTS = ["Hip", "R_Knee", "R_Shoulder", "R_Elbow", "R_Wrist"]

def compute_tier3_kinetic_chain(seq, T, rf):
    """Extract proximal-to-distal timing features from the kinetic chain."""
    start_frame = max(0, rf - FDA_WINDOW + 1)
    end_frame = min(rf + 1, T)
    window_len = end_frame - start_frame
    
    feats = {}
    peak_frames = []
    peak_velocities = []
    
    for jname in CHAIN_JOINTS:
        j_idx = H36M[jname]
        # Compute velocity magnitude at each frame in window
        if window_len < 3:
            peak_frames.append(0)
            peak_velocities.append(0.0)
            continue
            
        velocities = []
        for f in range(start_frame + 1, end_frame):
            v = seq[f, j_idx, :] - seq[f-1, j_idx, :]
            velocities.append(np.linalg.norm(v))
        velocities = np.array(velocities)
        
        if len(velocities) == 0:
            peak_frames.append(0)
            peak_velocities.append(0.0)
        else:
            peak_f = np.argmax(velocities)
            peak_frames.append(peak_f)
            peak_velocities.append(float(velocities[peak_f]))
        
        feats[f"t3_{jname}_peak_vel"] = peak_velocities[-1]
        feats[f"t3_{jname}_peak_frame"] = float(peak_frames[-1])
    
    # Inter-joint timing delays (should be positive for proper P→D sequence)
    for i in range(len(CHAIN_JOINTS) - 1):
        prox = CHAIN_JOINTS[i]
        dist = CHAIN_JOINTS[i+1]
        delay = peak_frames[i+1] - peak_frames[i]
        feats[f"t3_delay_{prox}_{dist}"] = float(delay)
    
    # Peak velocity ratios (distal/proximal amplification)
    for i in range(len(CHAIN_JOINTS) - 1):
        prox = CHAIN_JOINTS[i]
        dist = CHAIN_JOINTS[i+1]
        ratio = peak_velocities[i+1] / (peak_velocities[i] + 1e-8)
        feats[f"t3_ratio_{prox}_{dist}"] = ratio
    
    # Chain consistency: std of timing delays
    delays = [peak_frames[i+1] - peak_frames[i] for i in range(len(peak_frames)-1)]
    feats["t3_chain_timing_std"] = float(np.std(delays))
    feats["t3_chain_timing_mean"] = float(np.mean(delays))
    
    # Total chain duration
    feats["t3_chain_duration"] = float(peak_frames[-1] - peak_frames[0])
    
    return feats


# ════════════════════════════════════════════════════════════════════════════
#  TIER 4: fPCA SCORES FROM JOINT ANGLE CURVES
# ════════════════════════════════════════════════════════════════════════════

FPCA_ANGLE_DEFS = [
    ("R_Shoulder_flex", "Neck", "R_Shoulder", "R_Elbow"),
    ("R_Elbow_flex",    "R_Shoulder", "R_Elbow", "R_Wrist"),
    ("R_Hip_flex",      "Spine", "R_Hip", "R_Knee"),
    ("R_Knee_flex",     "R_Hip", "R_Knee", "R_Ankle"),
    ("L_Knee_flex",     "L_Hip", "L_Knee", "L_Ankle"),
    ("Trunk_Hip",       "Spine", "Hip", "R_Hip"),
    ("Neck_Spine",      "Neck", "Spine", "Hip"),
    ("R_Arm_plane",     "R_Elbow", "R_Shoulder", "Neck"),
]

FPCA_EVAL_POINTS = FDA_WINDOW  # Evaluate spline at this many points
FPCA_COMPONENTS = 4   # per angle curve

def build_angle_curves(sequences, lengths):
    """Build the functional data matrix: (N_shots, N_angles, N_eval_points)."""
    N = len(sequences)
    n_angles = len(FPCA_ANGLE_DEFS)
    curves = np.zeros((N, n_angles, FPCA_EVAL_POINTS))
    
    for idx, (seq, length) in enumerate(zip(sequences, lengths)):
        T = min(length, seq.shape[0])
        rf = v24b.release_frame_h36m(seq, length)
        
        start_frame = max(0, rf - FDA_WINDOW + 1)
        end_frame = min(rf + 1, T)
        window_len = end_frame - start_frame
        
        if window_len < 4:
            continue
            
        t_steps = np.arange(window_len)
        eval_points = np.linspace(0, window_len - 1, FPCA_EVAL_POINTS)
        
        for a_idx, (name, prox, vert, dist) in enumerate(FPCA_ANGLE_DEFS):
            angles = []
            for f in range(start_frame, end_frame):
                a = seq[f, H36M[prox], :]
                v = seq[f, H36M[vert], :]
                b = seq[f, H36M[dist], :]
                angles.append(joint_angle_3d(a, v, b))
            angles = np.array(angles, dtype=np.float64)
            
            try:
                spline = UnivariateSpline(t_steps, angles, k=SPLINE_K, s=SPLINE_S)
                curves[idx, a_idx, :] = spline(eval_points)
            except Exception:
                curves[idx, a_idx, :] = np.interp(eval_points, t_steps, angles)
    
    return curves


def compute_tier4_fpca(curves_train, curves_test):
    """Run PCA on the flattened angle curves to extract fPCA-like scores."""
    n_train = curves_train.shape[0]
    n_test = curves_test.shape[0]
    n_angles = curves_train.shape[1]
    
    all_scores_train = []
    all_scores_test = []
    feature_names = []
    
    for a_idx in range(n_angles):
        angle_name = FPCA_ANGLE_DEFS[a_idx][0]
        X_tr = curves_train[:, a_idx, :]  # (N_train, FPCA_EVAL_POINTS)
        X_te = curves_test[:, a_idx, :]
        
        # Center the curves
        mean_curve = X_tr.mean(axis=0)
        X_tr_centered = X_tr - mean_curve
        X_te_centered = X_te - mean_curve
        
        # PCA on the curve matrix
        n_comp = min(FPCA_COMPONENTS, X_tr_centered.shape[0], X_tr_centered.shape[1])
        pca = PCA(n_components=n_comp, random_state=SEED)
        scores_tr = pca.fit_transform(X_tr_centered)
        scores_te = pca.transform(X_te_centered)
        
        all_scores_train.append(scores_tr)
        all_scores_test.append(scores_te)
        
        for c in range(n_comp):
            feature_names.append(f"t4_fpca_{angle_name}_pc{c+1}")
    
    X_fpca_train = np.hstack(all_scores_train)
    X_fpca_test = np.hstack(all_scores_test)
    
    print(f"  Tier 4 fPCA: {X_fpca_train.shape[1]} scores from {n_angles} angle curves")
    return X_fpca_train, X_fpca_test, feature_names


# ════════════════════════════════════════════════════════════════════════════
#  TIER 5: BIOMECHANICAL RATIOS (Hawk-Eye inspired)
# ════════════════════════════════════════════════════════════════════════════

def compute_tier5_ratios(seq, T, rf):
    """Compute higher-order biomechanical ratios."""
    feats = {}
    
    # Release height proxy (wrist Y relative to hip Y)
    wrist_y = float(seq[rf, H36M["R_Wrist"], 1])
    hip_y = float(seq[rf, H36M["Hip"], 1])
    neck_y = float(seq[rf, H36M["Neck"], 1])
    feats["t5_release_height_over_hip"] = wrist_y - hip_y
    feats["t5_release_height_over_neck"] = wrist_y - neck_y
    
    # Shooting arm extension ratio
    wrist_pos = seq[rf, H36M["R_Wrist"], :]
    elbow_pos = seq[rf, H36M["R_Elbow"], :]
    shoulder_pos = seq[rf, H36M["R_Shoulder"], :]
    
    forearm_len = np.linalg.norm(wrist_pos - elbow_pos)
    upper_arm_len = np.linalg.norm(elbow_pos - shoulder_pos)
    full_arm_len = np.linalg.norm(wrist_pos - shoulder_pos)
    max_ext = forearm_len + upper_arm_len
    feats["t5_arm_extension_ratio"] = full_arm_len / (max_ext + 1e-8)
    
    # Body alignment (shooting arm plane deviation from sagittal)
    # Project shoulder-wrist vector onto XZ plane
    sw_vec = wrist_pos - shoulder_pos
    feats["t5_shot_plane_angle"] = np.degrees(np.arctan2(sw_vec[2], sw_vec[0])) if np.linalg.norm(sw_vec[:2]) > 1e-6 else 0.0
    
    # Follow-through features (wrist position at release + 3 frames)
    ft_end = min(rf + 4, T)
    if ft_end > rf + 1:
        wrist_ft = seq[rf+1:ft_end, H36M["R_Wrist"], :]
        wrist_rel = seq[rf, H36M["R_Wrist"], :]
        ft_disp = wrist_ft[-1] - wrist_rel
        feats["t5_followthru_disp_x"] = float(ft_disp[0])
        feats["t5_followthru_disp_y"] = float(ft_disp[1])
        feats["t5_followthru_disp_z"] = float(ft_disp[2])
        feats["t5_followthru_mag"] = float(np.linalg.norm(ft_disp))
    else:
        feats["t5_followthru_disp_x"] = 0.0
        feats["t5_followthru_disp_y"] = 0.0
        feats["t5_followthru_disp_z"] = 0.0
        feats["t5_followthru_mag"] = 0.0
    
    # Bilateral asymmetry (R shoulder angle vs L shoulder angle)
    r_sa = joint_angle_3d(seq[rf, H36M["Neck"]], seq[rf, H36M["R_Shoulder"]], seq[rf, H36M["R_Elbow"]])
    l_sa = joint_angle_3d(seq[rf, H36M["Neck"]], seq[rf, H36M["L_Shoulder"]], seq[rf, H36M["L_Elbow"]])
    feats["t5_shoulder_asymmetry"] = abs(r_sa - l_sa)
    
    # Knee asymmetry
    r_ka = joint_angle_3d(seq[rf, H36M["R_Hip"]], seq[rf, H36M["R_Knee"]], seq[rf, H36M["R_Ankle"]])
    l_ka = joint_angle_3d(seq[rf, H36M["L_Hip"]], seq[rf, H36M["L_Knee"]], seq[rf, H36M["L_Ankle"]])
    feats["t5_knee_asymmetry"] = abs(r_ka - l_ka)
    
    # Release frame ratio
    feats["t5_release_frame_ratio"] = rf / T if T > 0 else 0.0
    feats["t5_release_frame"] = float(rf)
    
    # Wrist-to-shoulder vertical separation
    feats["t5_wrist_shoulder_vert"] = float(wrist_pos[1] - shoulder_pos[1])
    
    return feats


# ════════════════════════════════════════════════════════════════════════════
#  MASTER FEATURE EXTRACTOR (TIERS 1-3, 5)
# ════════════════════════════════════════════════════════════════════════════

def compute_all_features(sequences, lengths):
    """Extract Tier 1-3 and Tier 5 features for all shots."""
    all_rows = []
    
    for idx, (seq, length) in enumerate(zip(sequences, lengths)):
        T = min(length, seq.shape[0])
        rf = v24b.release_frame_h36m(seq, length)
        
        start_frame = max(0, rf - FDA_WINDOW + 1)
        end_frame = min(rf + 1, T)
        window_len = end_frame - start_frame
        t_steps = np.arange(window_len)
        release_t = t_steps[-1] if len(t_steps) > 0 else 0
        
        row = {}
        
        # Tier 1: Joint angles
        row.update(compute_tier1_joint_angles(seq, T, rf, t_steps, release_t))
        
        # Tier 2: 3D kinematics
        row.update(compute_tier2_kinematics(seq, T, rf, t_steps, release_t))
        
        # Tier 3: Kinetic chain
        row.update(compute_tier3_kinetic_chain(seq, T, rf))
        
        # Tier 5: Biomechanical ratios
        row.update(compute_tier5_ratios(seq, T, rf))
        
        all_rows.append(row)
    
    df = pd.DataFrame(all_rows).fillna(0).astype("float64")
    return df


# ════════════════════════════════════════════════════════════════════════════
#  WITHIN-SUBJECT Z-TRANSFORM
# ════════════════════════════════════════════════════════════════════════════

class WithinSubjectScaler:
    def __init__(self):
        self.stats = {}
    
    def fit(self, X, y, pids):
        self.stats = {}
        for pid in np.unique(pids):
            mask = pids == pid
            if mask.sum() > 0:
                self.stats[pid] = {
                    'X_mean': np.nanmean(X[mask], axis=0),
                    'X_std': np.nanstd(X[mask], axis=0) + 1e-8,
                    'y_mean': np.nanmean(y[mask], axis=0),
                    'y_std': np.nanstd(y[mask], axis=0) + 1e-8
                }
        return self
        
    def transform_X(self, X, pids):
        X_new = np.zeros_like(X, dtype=np.float64)
        for pid in np.unique(pids):
            if pid not in self.stats: continue
            mask = pids == pid
            X_new[mask] = (X[mask] - self.stats[pid]['X_mean']) / self.stats[pid]['X_std']
        return np.nan_to_num(X_new, nan=0.0, posinf=0.0, neginf=0.0)

    def transform_y(self, y, pids):
        y_new = np.zeros_like(y, dtype=np.float64)
        for pid in np.unique(pids):
            if pid not in self.stats: continue
            mask = pids == pid
            y_new[mask] = (y[mask] - self.stats[pid]['y_mean']) / self.stats[pid]['y_std']
        return y_new

    def inverse_transform_y(self, y_z, pids):
        y_inv = np.zeros_like(y_z, dtype=np.float64)
        for pid in np.unique(pids):
            s = self.stats.get(pid, {'y_mean': 0, 'y_std': 1})
            mask = pids == pid
            y_inv[mask] = y_z[mask] * s['y_std'] + s['y_mean']
        return y_inv


# ════════════════════════════════════════════════════════════════════════════
#  EVALUATION
# ════════════════════════════════════════════════════════════════════════════

def compute_smse(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


def evaluate_repeated_kfold(X, y_dict, pids, model_factory, n_splits=5, n_repeats=3, name="Model"):
    print(f"\n{'='*60}")
    print(f"Evaluating {name}")
    print(f"Repeated {n_splits}-Fold CV ({n_repeats} repeats), {X.shape[1]} features")
    print(f"{'='*60}")
    
    total_smse = {t: [] for t in TARGET_COLS}
    y_angle, y_depth, y_lr = y_dict["angle"], y_dict["depth"], y_dict["left_right"]
    
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED + r)
        oof_a = np.zeros(len(y_angle))
        oof_d = np.zeros(len(y_depth))
        oof_lr = np.zeros(len(y_lr))
        
        # Angle
        for tr_i, va_i in skf.split(X, pids):
            sc = WithinSubjectScaler().fit(X[tr_i], y_angle[tr_i], pids[tr_i])
            m = model_factory("angle", sc.transform_X(X[tr_i], pids[tr_i]).shape[1])
            m.fit(sc.transform_X(X[tr_i], pids[tr_i]), sc.transform_y(y_angle[tr_i], pids[tr_i]))
            oof_a[va_i] = sc.inverse_transform_y(m.predict(sc.transform_X(X[va_i], pids[va_i])), pids[va_i])
        
        # Depth (cascaded: includes angle predictions)
        for tr_i, va_i in skf.split(X, pids):
            X_d_tr = np.column_stack([X[tr_i], y_angle[tr_i]])
            X_d_va = np.column_stack([X[va_i], oof_a[va_i]])
            sc = WithinSubjectScaler().fit(X_d_tr, y_depth[tr_i], pids[tr_i])
            m = model_factory("depth", sc.transform_X(X_d_tr, pids[tr_i]).shape[1])
            m.fit(sc.transform_X(X_d_tr, pids[tr_i]), sc.transform_y(y_depth[tr_i], pids[tr_i]))
            oof_d[va_i] = sc.inverse_transform_y(m.predict(sc.transform_X(X_d_va, pids[va_i])), pids[va_i])
        
        # Left/Right (cascaded: includes angle + depth)
        for tr_i, va_i in skf.split(X, pids):
            X_lr_tr = np.column_stack([X[tr_i], y_angle[tr_i], y_depth[tr_i]])
            X_lr_va = np.column_stack([X[va_i], oof_a[va_i], oof_d[va_i]])
            sc = WithinSubjectScaler().fit(X_lr_tr, y_lr[tr_i], pids[tr_i])
            m = model_factory("left_right", sc.transform_X(X_lr_tr, pids[tr_i]).shape[1])
            m.fit(sc.transform_X(X_lr_tr, pids[tr_i]), sc.transform_y(y_lr[tr_i], pids[tr_i]))
            oof_lr[va_i] = sc.inverse_transform_y(m.predict(sc.transform_X(X_lr_va, pids[va_i])), pids[va_i])
        
        total_smse["angle"].append(compute_smse(y_angle, oof_a, "angle"))
        total_smse["depth"].append(compute_smse(y_depth, oof_d, "depth"))
        total_smse["left_right"].append(compute_smse(y_lr, oof_lr, "left_right"))

    for t in TARGET_COLS:
        avg = np.mean(total_smse[t])
        std = np.std(total_smse[t])
        print(f"  {t:>10s}: {avg:.6f} ± {std:.6f}")
    
    total = sum(np.mean(total_smse[t]) for t in TARGET_COLS) / 3
    print(f"  {'TOTAL':>10s}: {total:.6f}")
    return total


# ════════════════════════════════════════════════════════════════════════════
#  MODEL FACTORY: ARD GAUSSIAN PROCESS (Research-backed)
# ════════════════════════════════════════════════════════════════════════════

def get_ard_gpr(target, num_features):
    kernel = (
        ConstantKernel(1.0, constant_value_bounds=(1e-2, 1e2))
        * Matern(
            length_scale=np.ones(num_features),
            length_scale_bounds=(1e-1, 1e4),  # Constrained lower bound for regularization
            nu=2.5
        )
        + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-4, 1e0))
    )
    return GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=10,  # More restarts for high-dim ARD
        random_state=SEED,
        normalize_y=True
    )


# ════════════════════════════════════════════════════════════════════════════
#  SUBMISSION GENERATION
# ════════════════════════════════════════════════════════════════════════════

def generate_submission(X_tr, y_dict, pids_tr, X_te, pids_te, test_ids, model_factory, name):
    print(f"\nGenerating submission for {name}...")
    y_a, y_d, y_lr = y_dict["angle"], y_dict["depth"], y_dict["left_right"]
    sub = pd.DataFrame({"id": test_ids})
    
    # Angle
    sc = WithinSubjectScaler().fit(X_tr, y_a, pids_tr)
    m = model_factory("angle", sc.transform_X(X_tr, pids_tr).shape[1])
    print("  Training Angle..."); m.fit(sc.transform_X(X_tr, pids_tr), sc.transform_y(y_a, pids_tr))
    pa_tr = sc.inverse_transform_y(m.predict(sc.transform_X(X_tr, pids_tr)), pids_tr)
    pa_te = sc.inverse_transform_y(m.predict(sc.transform_X(X_te, pids_te)), pids_te)
    
    # Depth
    X_d_tr = np.column_stack([X_tr, pa_tr])
    X_d_te = np.column_stack([X_te, pa_te])
    sc = WithinSubjectScaler().fit(X_d_tr, y_d, pids_tr)
    m = model_factory("depth", sc.transform_X(X_d_tr, pids_tr).shape[1])
    print("  Training Depth..."); m.fit(sc.transform_X(X_d_tr, pids_tr), sc.transform_y(y_d, pids_tr))
    pd_tr = sc.inverse_transform_y(m.predict(sc.transform_X(X_d_tr, pids_tr)), pids_tr)
    pd_te = sc.inverse_transform_y(m.predict(sc.transform_X(X_d_te, pids_te)), pids_te)
    
    # Left/Right
    X_lr_tr = np.column_stack([X_tr, pa_tr, pd_tr])
    X_lr_te = np.column_stack([X_te, pa_te, pd_te])
    sc = WithinSubjectScaler().fit(X_lr_tr, y_lr, pids_tr)
    m = model_factory("left_right", sc.transform_X(X_lr_tr, pids_tr).shape[1])
    print("  Training L/R..."); m.fit(sc.transform_X(X_lr_tr, pids_tr), sc.transform_y(y_lr, pids_tr))
    plr_te = sc.inverse_transform_y(m.predict(sc.transform_X(X_lr_te, pids_te)), pids_te)
    
    for t, p in zip(TARGET_COLS, [pa_te, pd_te, plr_te]):
        lo, hi = SCALER_INFO[t]
        sub[t] = np.clip((p - lo) / (hi - lo), 0, 1)
    
    out = os.path.join(SUB_DIR, f"v30_{name}.csv")
    sub.to_csv(out, index=False)
    print(f"  Saved: {out}")


# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    
    print("Loading data...")
    train_df, train_ts = v24b.load_and_parse(os.path.join(DATA_DIR, "train.csv"))
    test_df, test_ts = v24b.load_and_parse(os.path.join(DATA_DIR, "test.csv"))
    
    y_dict = {t: train_df[t].values.astype(np.float64) for t in TARGET_COLS}
    pids_tr = train_df["participant_id"].values
    pids_te = test_df["participant_id"].values
    test_ids = test_df["id"].values
    
    print("Building H36M sequences...")
    train_seqs, train_lengths = v24b.build_h36m_sequences(train_ts, len(train_df))
    test_seqs, test_lengths = v24b.build_h36m_sequences(test_ts, len(test_df))
    train_lengths = [min(l, v24b.MAX_FRAMES) for l in train_lengths]
    test_lengths = [min(l, v24b.MAX_FRAMES) for l in test_lengths]
    
    # ── Tiers 1-3, 5: Per-shot features ──
    print("\nComputing Tier 1-3, 5 features (Joint Angles, Kinematics, Chain, Ratios)...")
    feat_train = compute_all_features(train_seqs, train_lengths)
    feat_test = compute_all_features(test_seqs, test_lengths)
    print(f"  Tiers 1-3,5: {feat_train.shape[1]} features")
    
    # ── Tier 4: fPCA ──
    print("\nComputing Tier 4: fPCA scores from joint angle curves...")
    curves_train = build_angle_curves(train_seqs, train_lengths)
    curves_test = build_angle_curves(test_seqs, test_lengths)
    fpca_train, fpca_test, fpca_names = compute_tier4_fpca(curves_train, curves_test)
    
    # ── Combine all tiers ──
    X_train = np.hstack([feat_train.values, fpca_train])
    X_test = np.hstack([feat_test.values, fpca_test])
    
    total_feats = X_train.shape[1]
    print(f"\n{'='*60}")
    print(f"TOTAL FEATURE MATRIX: train={X_train.shape}, test={X_test.shape}")
    print(f"  Tiers 1-3,5: {feat_train.shape[1]} features")
    print(f"  Tier 4 fPCA: {fpca_train.shape[1]} features")
    print(f"  TOTAL:       {total_feats} features")
    print(f"{'='*60}")
    
    # ── Evaluate ──
    evaluate_repeated_kfold(
        X_train, y_dict, pids_tr,
        model_factory=get_ard_gpr,
        n_repeats=3,
        name="v30 Enriched FDA + ARD GPR (Cascaded)"
    )
    
    # ── Submit ──
    generate_submission(
        X_train, y_dict, pids_tr,
        X_test, pids_te, test_ids,
        model_factory=get_ard_gpr,
        name="gpr_fda_enriched_cascaded"
    )
    
    elapsed = time.time() - t0
    print(f"\nDONE in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
