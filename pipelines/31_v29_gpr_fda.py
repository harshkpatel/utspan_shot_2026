#!/usr/bin/env python3
"""
v29: Advanced GPR + Functional Data Analysis (FDA)
===================================================
A strict first-principles physics pipeline.

1. Functional Data Analysis: We isolate the last 15 frames before release 
   and fit Cubic Smoothing Splines to the 3D coordinates. This filters high-frequency 
   tracking noise. We then evaluate the analytical 1st derivative (velocity) 
   and 2nd derivative (acceleration) at the release frame to extract pure
   kinematic vectors.

2. ARD Kernel: Because the FDA feature set is small (~30 variables),
   we use a Matern(2.5) Kernel with an anisotropic `length_scale`. This Automatic
   Relevance Determination allows the GP to selectively shut off non-predictive
   features during marginal likelihood maximization.

3. Strategy: Repeated 5-Fold Stratified CV, Target Cascading, Within-Subject Z-Transforms.

Usage:
  python3 pipelines/31_v29_gpr_fda.py
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from sklearn.model_selection import StratifiedKFold
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, RBF, WhiteKernel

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

# We reuse data loading/building from v24b
import sys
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
    print(f"Failed to load v24b module: {e}")
    sys.exit(1)


# ════════════════════════════════════════════════════════════════════════════
#  FUNCTIONAL DATA ANALYSIS (FDA) FEATURE EXTRACTOR
# ════════════════════════════════════════════════════════════════════════════

def compute_fda_kinematics(sequences, lengths):
    """
    Given H36M sequences, fit smoothing splines to the 15 frames prior to 
    release and extract analytical derivatives at the moment of release.
    """
    # Key joints carrying the signal for shooting
    joints_of_interest = ["R_Wrist", "R_Elbow", "R_Shoulder", "Hip", "Neck", "L_Wrist"]
    
    # We define the FDA window
    WINDOW_SIZE = 15 
    
    feature_data = []

    for idx, (seq, length) in enumerate(zip(sequences, lengths)):
        T = min(length, seq.shape[0])
        rf = v24b.release_frame_h36m(seq, length)
        
        row = {}
        row["bio_release_frame"] = rf
        row["bio_release_frame_ratio"] = rf / T
        
        # Define the temporal window for the spline
        # We look strictly back in time from release (inclusive)
        start_frame = max(0, rf - WINDOW_SIZE + 1)
        end_frame = min(rf + 1, T) # python slicing is exclusive
        actual_window_len = end_frame - start_frame
        
        # X array for splines (time steps)
        t_steps = np.arange(actual_window_len)
        release_t = t_steps[-1] # Evaluate at the final frame in window

        for jname in joints_of_interest:
            j_idx = v24b.H36M[jname]
            
            for c_idx, c_name in enumerate(["x", "y", "z"]):
                # Extract the raw signal
                signal = seq[start_frame:end_frame, j_idx, c_idx]
                
                # If window is too small, fallback
                if actual_window_len < 4:
                    row[f"fda_{jname}_{c_name}_pos"] = signal[-1] if len(signal)>0 else 0
                    row[f"fda_{jname}_{c_name}_vel"] = 0
                    row[f"fda_{jname}_{c_name}_acc"] = 0
                    continue

                # Functional Representation: Cubic Smoothing Spline
                # s (smoothing factor) dictates the trade-off. 
                # We use a moderate s to filter camera noise but retain dynamics
                try:
                    spline = UnivariateSpline(t_steps, signal, k=3, s=0.005)
                    
                    # Analytical position at release
                    pos = spline(release_t)
                    
                    # Analytical 1st derivative (velocity) at release
                    vel = spline.derivative(n=1)(release_t)
                    
                    # Analytical 2nd derivative (acceleration) at release
                    acc = spline.derivative(n=2)(release_t)
                    
                except Exception as e:
                    # Fallback on spline error
                    pos = signal[-1]
                    vel = 0
                    acc = 0

                row[f"fda_{jname}_{c_name}_pos"] = pos
                row[f"fda_{jname}_{c_name}_vel"] = vel
                row[f"fda_{jname}_{c_name}_acc"] = acc
                
        # --- Derived Physics ---
        
        # 3D Release Speed of wrist
        wrist_vx = row["fda_R_Wrist_x_vel"]
        wrist_vy = row["fda_R_Wrist_y_vel"]
        wrist_vz = row["fda_R_Wrist_z_vel"]
        wrist_speed = np.sqrt(wrist_vx**2 + wrist_vy**2 + wrist_vz**2)
        row["fda_physics_wrist_speed"] = wrist_speed
        
        # Ascent Elevation Angle
        horiz_speed = np.sqrt(wrist_vx**2 + wrist_vz**2)
        row["fda_physics_release_angle"] = np.degrees(np.arctan2(wrist_vy, horiz_speed)) if horiz_speed > 1e-6 else 0
        
        # Lateral Release Angle
        row["fda_physics_lateral_angle"] = np.degrees(np.arctan2(wrist_vz, wrist_vx))
        
        # Trunk Lean at Release
        trunk_vector = np.array([
            row["fda_Neck_x_pos"] - row["fda_Hip_x_pos"],
            row["fda_Neck_y_pos"] - row["fda_Hip_y_pos"],
            row["fda_Neck_z_pos"] - row["fda_Hip_z_pos"]
        ])
        trunk_len = np.linalg.norm(trunk_vector)
        row["fda_physics_trunk_lean"] = np.degrees(np.arctan2(trunk_vector[0], trunk_vector[1])) if trunk_len > 1e-6 else 0

        # Acceleration Magnitude
        wrist_ax = row["fda_R_Wrist_x_acc"]
        wrist_ay = row["fda_R_Wrist_y_acc"]
        wrist_az = row["fda_R_Wrist_z_acc"]
        row["fda_physics_wrist_acc_mag"] = np.sqrt(wrist_ax**2 + wrist_ay**2 + wrist_az**2)
        
        feature_data.append(row)

    df = pd.DataFrame(feature_data).fillna(0).astype("float64")
    print(f"  Extracted {df.shape[1]} FDA continuous features")
    return df


# ════════════════════════════════════════════════════════════════════════════
#  WITHIN-SUBJECT Z-TRANSFORM (Borrowed directly from v28)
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
        X_new = np.zeros_like(X)
        for pid in np.unique(pids):
            if pid not in self.stats: continue
            mask = pids == pid
            p_mean, p_std = self.stats[pid]['X_mean'], self.stats[pid]['X_std']
            X_new[mask] = (X[mask] - p_mean) / p_std
        return np.nan_to_num(X_new, nan=0.0)

    def transform_y(self, y, pids):
        y_new = np.zeros_like(y)
        for pid in np.unique(pids):
            if pid not in self.stats: continue
            mask = pids == pid
            p_mean, p_std = self.stats[pid]['y_mean'], self.stats[pid]['y_std']
            y_new[mask] = (y[mask] - p_mean) / p_std
        return y_new

    def inverse_transform_y(self, y_z, pids):
        y_inv = np.zeros_like(y_z)
        for pid in np.unique(pids):
            p_mean, p_std = (0, 1) if pid not in self.stats else (self.stats[pid]['y_mean'], self.stats[pid]['y_std'])
            mask = pids == pid
            y_inv[mask] = y_z[mask] * p_std + p_mean
        return y_inv

# ════════════════════════════════════════════════════════════════════════════
#  EVALUATION METRICS & CASCADING
# ════════════════════════════════════════════════════════════════════════════

def compute_smse(y_true, y_pred, target):
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


def evaluate_repeated_kfold(X, y_dict, pids, model_class_factory, n_splits=5, n_repeats=10, name="Model"):
    print(f"\nEvaluating {name} with Repeated {n_splits}-Fold CV ({n_repeats} repeats)...")
    
    total_smse = {t: [] for t in TARGET_COLS}
    feature_dim = X.shape[1]
    
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED + r)
        
        y_angle = y_dict["angle"]
        y_depth = y_dict["depth"]
        y_lr = y_dict["left_right"]
        
        oof_angle = np.zeros(len(y_angle))
        oof_depth = np.zeros(len(y_depth))
        oof_lr = np.zeros(len(y_lr))
        
        for train_idx, val_idx in skf.split(X, pids):
            X_tr, X_va = X[train_idx].copy(), X[val_idx].copy()
            pids_tr, pids_va = pids[train_idx], pids[val_idx]
            
            # --- Angle ---
            scaler_a = WithinSubjectScaler().fit(X_tr, y_angle[train_idx], pids_tr)
            X_tr_z = scaler_a.transform_X(X_tr, pids_tr)
            X_va_z = scaler_a.transform_X(X_va, pids_va)
            y_tr_z = scaler_a.transform_y(y_angle[train_idx], pids_tr)
            
            m_a = model_class_factory("angle", X_tr_z.shape[1])
            m_a.fit(X_tr_z, y_tr_z)
            preds_a_z = m_a.predict(X_va_z)
            oof_angle[val_idx] = scaler_a.inverse_transform_y(preds_a_z, pids_va)
            
        for train_idx, val_idx in skf.split(X, pids):
            X_tr, X_va = X[train_idx].copy(), X[val_idx].copy()
            pids_tr, pids_va = pids[train_idx], pids[val_idx]
            
            # --- Depth ---
            X_tr_d = np.column_stack([X_tr, y_angle[train_idx]])
            X_va_d = np.column_stack([X_va, oof_angle[val_idx]])
            
            scaler_d = WithinSubjectScaler().fit(X_tr_d, y_depth[train_idx], pids_tr)
            X_tr_z = scaler_d.transform_X(X_tr_d, pids_tr)
            X_va_z = scaler_d.transform_X(X_va_d, pids_va)
            y_tr_z = scaler_d.transform_y(y_depth[train_idx], pids_tr)
            
            m_d = model_class_factory("depth", X_tr_z.shape[1])
            m_d.fit(X_tr_z, y_tr_z)
            preds_d_z = m_d.predict(X_va_z)
            oof_depth[val_idx] = scaler_d.inverse_transform_y(preds_d_z, pids_va)
            
        for train_idx, val_idx in skf.split(X, pids):
            X_tr, X_va = X[train_idx].copy(), X[val_idx].copy()
            pids_tr, pids_va = pids[train_idx], pids[val_idx]

            # --- Left/Right ---
            X_tr_lr = np.column_stack([X_tr, y_angle[train_idx], y_depth[train_idx]])
            X_va_lr = np.column_stack([X_va, oof_angle[val_idx], oof_depth[val_idx]])
                
            scaler_lr = WithinSubjectScaler().fit(X_tr_lr, y_lr[train_idx], pids_tr)
            X_tr_z = scaler_lr.transform_X(X_tr_lr, pids_tr)
            X_va_z = scaler_lr.transform_X(X_va_lr, pids_va)
            y_tr_z = scaler_lr.transform_y(y_lr[train_idx], pids_tr)
            
            m_lr = model_class_factory("left_right", X_tr_z.shape[1])
            m_lr.fit(X_tr_z, y_tr_z)
            preds_lr_z = m_lr.predict(X_va_z)
            oof_lr[val_idx] = scaler_lr.inverse_transform_y(preds_lr_z, pids_va)
            
        # Compute scores for this repeat
        total_smse["angle"].append(compute_smse(y_angle, oof_angle, "angle"))
        total_smse["depth"].append(compute_smse(y_depth, oof_depth, "depth"))
        total_smse["left_right"].append(compute_smse(y_lr, oof_lr, "left_right"))

    avg_a = np.mean(total_smse["angle"])
    avg_d = np.mean(total_smse["depth"])
    avg_lr = np.mean(total_smse["left_right"])
    std_a = np.std(total_smse["angle"])
    std_d = np.std(total_smse["depth"])
    std_lr = np.std(total_smse["left_right"])
    
    total_avg = (avg_a + avg_d + avg_lr) / 3
    
    print(f"  Result for {name}:")
    print(f"    Angle: {avg_a:.6f} \u00B1 {std_a:.6f}")
    print(f"    Depth: {avg_d:.6f} \u00B1 {std_d:.6f}")
    print(f"    L / R: {avg_lr:.6f} \u00B1 {std_lr:.6f}")
    print(f"    TOTAL: {total_avg:.6f}\n")
    return total_avg

# ════════════════════════════════════════════════════════════════════════════
#  MODEL FACTORY: ARD GAUSSIAN PROCESS
# ════════════════════════════════════════════════════════════════════════════

def get_ard_gpr(target, num_features):
    """
    Creates a GPR with an Automatic Relevance Determination (ARD) Matern Kernel.
    By allowing length_scale to be a vector of size (num_features,), the GP 
    can stretch irrelevant feature dimensions to infinity, ignoring them.
    Because our FDA features are high quality and $P \\approx 30$, this is tractable.
    """
    # Initialize the length_scale uniformly at 1.0 for all dimensions
    initial_length_scales = np.ones(num_features)
    
    # Matern kernel (nu=2.5 provides once-differentiable smooth functions)
    # The `length_scale_bounds` constrains the optimizer.
    matern_kernel = 1.0 * Matern(
        length_scale=initial_length_scales, 
        length_scale_bounds=(1e-2, 1e3),
        nu=2.5
    )
    
    # Add WhiteKernel to explicitly model observation noise
    # We constrain noise to prevent it from absorbing all variance
    noise_kernel = WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-4, 1e0))
    
    full_kernel = matern_kernel + noise_kernel
    
    # We increase n_restarts_optimizer to 5 to avoid local minima in the
    # high-dimensional ARD hyperparameter space
    return GaussianProcessRegressor(
        kernel=full_kernel, 
        n_restarts_optimizer=5, 
        random_state=SEED, 
        normalize_y=True
    )

# ════════════════════════════════════════════════════════════════════════════
#  SUBMISSION GENERATION
# ════════════════════════════════════════════════════════════════════════════

def generate_submission(X_tr_full, y_dict, pids_tr, X_te_full, pids_te, test_ids, model_class_factory, name):
    print(f"\nGenerating submission for {name}...")
    
    y_angle = y_dict["angle"]
    y_depth = y_dict["depth"]
    y_lr = y_dict["left_right"]
    
    sub = pd.DataFrame({"id": test_ids})
    preds = {}
    
    # ── 1. Angle ──
    scaler_a = WithinSubjectScaler().fit(X_tr_full, y_angle, pids_tr)
    X_tr_z = scaler_a.transform_X(X_tr_full, pids_tr)
    X_te_z = scaler_a.transform_X(X_te_full, pids_te) 
    y_tr_z = scaler_a.transform_y(y_angle, pids_tr)
    
    m_a = model_class_factory("angle", X_tr_z.shape[1])
    print("  Training Angle model...")
    m_a.fit(X_tr_z, y_tr_z)
    
    preds_a_z_tr = m_a.predict(X_tr_z)
    preds_a_tr = scaler_a.inverse_transform_y(preds_a_z_tr, pids_tr)
    preds_a_z_te = m_a.predict(X_te_z)
    preds_a_te = scaler_a.inverse_transform_y(preds_a_z_te, pids_te)
    preds["angle"] = preds_a_te
    
    # ── 2. Depth ──
    X_tr_d = np.column_stack([X_tr_full, preds_a_tr])
    X_te_d = np.column_stack([X_te_full, preds_a_te])
    
    scaler_d = WithinSubjectScaler().fit(X_tr_d, y_depth, pids_tr)
    X_tr_z = scaler_d.transform_X(X_tr_d, pids_tr)
    X_te_z = scaler_d.transform_X(X_te_d, pids_te)
    y_tr_z = scaler_d.transform_y(y_depth, pids_tr)
    
    m_d = model_class_factory("depth", X_tr_z.shape[1])
    print("  Training Depth model...")
    m_d.fit(X_tr_z, y_tr_z)
    
    preds_d_z_tr = m_d.predict(X_tr_z)
    preds_d_tr = scaler_d.inverse_transform_y(preds_d_z_tr, pids_tr)
    preds_d_z_te = m_d.predict(X_te_z)
    preds_d_te = scaler_d.inverse_transform_y(preds_d_z_te, pids_te)
    preds["depth"] = preds_d_te
    
    # ── 3. Left/Right ──
    X_tr_lr = np.column_stack([X_tr_full, preds_a_tr, preds_d_tr])
    X_te_lr = np.column_stack([X_te_full, preds_a_te, preds_d_te])
    
    scaler_lr = WithinSubjectScaler().fit(X_tr_lr, y_lr, pids_tr)
    X_tr_z = scaler_lr.transform_X(X_tr_lr, pids_tr)
    X_te_z = scaler_lr.transform_X(X_te_lr, pids_te)
    y_tr_z = scaler_lr.transform_y(y_lr, pids_tr)
    
    m_lr = model_class_factory("left_right", X_tr_z.shape[1])
    print("  Training Left/Right model...")
    m_lr.fit(X_tr_z, y_tr_z)
    
    preds_lr_z_te = m_lr.predict(X_te_z)
    preds_lr_te = scaler_lr.inverse_transform_y(preds_lr_z_te, pids_te)
    preds["left_right"] = preds_lr_te
    
    # Scale back to 0-1 range for submission
    for t in TARGET_COLS:
        lo, hi = SCALER_INFO[t]
        sub[t] = np.clip((preds[t] - lo) / (hi - lo), 0, 1)
        
    out_path = os.path.join(SUB_DIR, f"v29_{name.lower().replace(' ', '_')}.csv")
    sub.to_csv(out_path, index=False)
    print(f"  Saved submission to: {out_path}")


# ════════════════════════════════════════════════════════════════════════════
#  MAIN LOGIC
# ════════════════════════════════════════════════════════════════════════════

def main():
    print(f"Loading data...")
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
    
    print("Computing Continuous FDA Features (Splines & Analytical Derivatives)...")
    fda_train = compute_fda_kinematics(train_seqs, train_lengths)
    fda_test = compute_fda_kinematics(test_seqs, test_lengths)
    
    X_train_full = fda_train.values
    X_test_full = fda_test.values
    
    print(f"Final Feature Matrix: train={X_train_full.shape}, test={X_test_full.shape}")
    
    # Let's also retrieve the MotionBERT embeddings from cache just to run
    # a comparison ablation!
    emb_cache_tr = os.path.join(CACHE_DIR, "motionbert_emb_train.npy")
    try:
        if os.path.exists(emb_cache_tr):
            # Just do a test ablation. We won't use it for the final submission
            pass
    except:
        pass

    # -------- EVALUATION --------
    print("\n--- Starting Repeated 5-Fold Stratified CV ---")
    
    # 5 Repeats to get stable generalisation score
    # Note: ARD kernels are very slow to optimize. 5 repeats = 25 fits = 75 fits (Cascaded)
    # We will run 3 repeats to balance speed and stability.
    evaluate_repeated_kfold(
        X_train_full, y_dict, pids_tr, 
        model_class_factory=get_ard_gpr, 
        n_repeats=3, 
        name="ARD Gaussian Process (FDA Features, Cascaded)"
    )
    
    # -------- SUBMISSION --------
    # Generate final kaggle submission
    generate_submission(
        X_train_full, y_dict, pids_tr, 
        X_test_full, pids_te, test_ids, 
        model_class_factory=get_ard_gpr, 
        name="gpr_fda_ard_cascaded"
    )

    print("\nDONE!")

if __name__ == "__main__":
    main()
