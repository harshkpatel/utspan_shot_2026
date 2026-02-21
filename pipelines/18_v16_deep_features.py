#!/usr/bin/env python3
"""
18_v16_deep_features.py — SPL × UTSPAN 2026 Data Challenge
=============================================================
v16: Deep Feature Mining — Head/Gaze, Full Finger, Foot Balance

Key discovery: 48 body parts (144 columns) were completely unused:
  - Eyes/ears  → head orientation, gaze proxy (r=-0.842 with depth per PID!)
  - 40 finger joints → grip mechanics, release control, snap features
  - Toes → foot balance, weight distribution, stance stability

New feature groups:
  A. Head/Gaze Orientation (~25 features)
     - Head tilt, rotation, forward lean at release
     - Gaze elevation (eye position relative to nose)
     - Head stability (variance in pre-release window)
     - Nose trajectory dynamics (velocity, acceleration at release)
     - Head-to-shoulder alignment
     - Eye line to rim angle
     
  B. Comprehensive Finger Mechanics (~60 features)
     - Individual finger curl angles at release (all 5 fingers × 2 hands)
     - Finger spread patterns (adjacent finger distances)
     - Grip width (thumb to pinky span)
     - MCP joint positions at release vs. wrist (grip height)
     - Finger extension velocity at release (snap timing)
     - Guide hand finger departure timing
     - DIP/PIP joint flexion angles
     
  C. Foot Balance Features (~20 features)
     - Toe splay (big toe to small toe distance per foot)
     - Stance width and symmetry
     - Weight shift (toe movement pre-release)
     - Foot rotation (toe positions relative to heel)
     - Toe-to-COM alignment
     - Balance index (foot centroid stability)
"""
import sys, os, time, json, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge, ElasticNet
from xgboost import XGBRegressor
from scipy import stats

warnings.filterwarnings("ignore")
np.random.seed(42)

TARGET_COLS = ["angle", "depth", "left_right"]
META_COLS = ["id", "shot_id", "participant_id"]
RIM_CENTER = np.array([5.25, -25.0, 10.0])
SEED = 42

# XGB params from v13 (our best LB)
XGB_PARAMS = {
    "n_estimators": 300, "max_depth": 3, "learning_rate": 0.03,
    "subsample": 0.7, "colsample_bytree": 0.5, "reg_alpha": 0.5,
    "reg_lambda": 2.0, "min_child_weight": 5, "random_state": SEED,
    "n_jobs": -1, "verbosity": 0,
}

# All body parts we need to parse (21 used before + 48 new = 69 total)
ALL_PARTS = [
    # Already used
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_thumb", "left_pinky",
    "right_thumb", "right_pinky", "mid_hip", "neck", "nose",
    # NEW: Head/Gaze
    "left_eye", "right_eye", "left_ear", "right_ear",
    # NEW: Right hand fingers (5 fingers × 4 joints)
    "right_first_finger_cmc", "right_first_finger_mcp", "right_first_finger_ip", "right_first_finger_distal",
    "right_second_finger_mcp", "right_second_finger_pip", "right_second_finger_dip", "right_second_finger_distal",
    "right_third_finger_mcp", "right_third_finger_pip", "right_third_finger_dip", "right_third_finger_distal",
    "right_fourth_finger_mcp", "right_fourth_finger_pip", "right_fourth_finger_dip", "right_fourth_finger_distal",
    "right_fifth_finger_mcp", "right_fifth_finger_pip", "right_fifth_finger_dip", "right_fifth_finger_distal",
    # NEW: Left hand fingers (5 fingers × 4 joints)
    "left_first_finger_cmc", "left_first_finger_mcp", "left_first_finger_ip", "left_first_finger_distal",
    "left_second_finger_mcp", "left_second_finger_pip", "left_second_finger_dip", "left_second_finger_distal",
    "left_third_finger_mcp", "left_third_finger_pip", "left_third_finger_dip", "left_third_finger_distal",
    "left_fourth_finger_mcp", "left_fourth_finger_pip", "left_fourth_finger_dip", "left_fourth_finger_distal",
    "left_fifth_finger_mcp", "left_fifth_finger_pip", "left_fifth_finger_dip", "left_fifth_finger_distal",
    # NEW: Feet
    "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe",
]


# ════════════════════════════════════════════════════════════════════════════
#  LOADING
# ════════════════════════════════════════════════════════════════════════════

def load_and_parse(csv_path):
    """Load data and parse ALL body part columns (69 parts × 3 axes).
    Returns ts_dict with pandas Series matching v6 format."""
    df = pd.read_csv(csv_path)
    ts_dict = {}
    for part in ALL_PARTS:
        for axis in "xyz":
            col = f"{part}_{axis}"
            if col in df.columns:
                ts_dict[col] = df[col].apply(
                    lambda v: np.array(json.loads(v.replace("nan", "null")), dtype=float)
                )
    return df, ts_dict


def _get_3d(ts_dict, joint, i, frame):
    x_key, y_key, z_key = f"{joint}_x", f"{joint}_y", f"{joint}_z"
    # Support both pandas Series (.iloc) and plain lists
    gx = ts_dict[x_key].iloc[i] if hasattr(ts_dict[x_key], 'iloc') else ts_dict[x_key][i]
    gy = ts_dict[y_key].iloc[i] if hasattr(ts_dict[y_key], 'iloc') else ts_dict[y_key][i]
    gz = ts_dict[z_key].iloc[i] if hasattr(ts_dict[z_key], 'iloc') else ts_dict[z_key][i]
    return np.array([gx[frame], gy[frame], gz[frame]])


def _speed_3d(ts_dict, joint, i):
    x_s = ts_dict[f"{joint}_x"]
    y_s = ts_dict[f"{joint}_y"]
    z_s = ts_dict[f"{joint}_z"]
    x = x_s.iloc[i] if hasattr(x_s, 'iloc') else x_s[i]
    y = y_s.iloc[i] if hasattr(y_s, 'iloc') else y_s[i]
    z = z_s.iloc[i] if hasattr(z_s, 'iloc') else z_s[i]
    dx, dy, dz = np.diff(x), np.diff(y), np.diff(z)
    return np.sqrt(dx**2 + dy**2 + dz**2)


def _release_frame(ts_dict, i):
    ws = _speed_3d(ts_dict, "right_wrist", i)
    ws = np.nan_to_num(ws, nan=0.0)
    n = len(ws)
    search_start = int(n * 0.3)
    search_end = int(n * 0.85)
    if search_end <= search_start:
        search_end = n
    seg = ws[search_start:search_end]
    if len(seg) == 0:
        return n // 2
    rf = search_start + np.argmax(seg)
    wy_s = ts_dict["right_wrist_y"]
    wy = wy_s.iloc[i] if hasattr(wy_s, 'iloc') else wy_s[i]
    wy_clean = np.nan_to_num(wy, nan=wy[0] if not np.isnan(wy[0]) else 0.0)
    wy_rf = search_start + np.argmax(wy_clean[search_start:search_end])
    return int(0.6 * rf + 0.4 * wy_rf)


def _ts(ts_dict, key, i):
    """Get time-series array from ts_dict, handling both Series and list."""
    s = ts_dict[key]
    return s.iloc[i] if hasattr(s, 'iloc') else s[i]


def joint_angle_3d(a, b, c):
    ba = a - b
    bc = c - b
    cos_a = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos_a, -1, 1)))


# ════════════════════════════════════════════════════════════════════════════
#  EXISTING v13 FEATURE FUNCTIONS (imported from 07_v6)  
# ════════════════════════════════════════════════════════════════════════════

# We import the v13 build_features via exec to avoid code duplication
sys.path.insert(0, os.path.dirname(__file__))

# Quick stub — load existing pipeline functions at runtime
def _import_v13_features():
    """Import build_features from 07_v6 pipeline."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "v6_pipeline",
        os.path.join(os.path.dirname(__file__), "07_v6_stacking_pipeline.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

v6 = _import_v13_features()


# ════════════════════════════════════════════════════════════════════════════
#  NEW FEATURE GROUP A: HEAD / GAZE ORIENTATION
# ════════════════════════════════════════════════════════════════════════════

def compute_head_gaze_features(ts_dict, n_samples):
    """
    Head orientation and gaze-proxy features — the strongest predictors found.
    
    Uses: nose, left_eye, right_eye, left_ear, right_ear, neck
    Within-PID correlations:
      - nose_z → depth: r = -0.842 (PID 5)
      - head_tilt → depth: r = -0.732 (PID 5)  
      - head_rotation → left_right: r = +0.710 (PID 2)
    """
    features = {k: [] for k in [
        # Release-frame features
        "head_tilt_at_release",           # ear Y difference
        "head_rotation_at_release",       # ear Z difference  
        "head_forward_lean",              # nose Z vs mid-ear Z
        "gaze_elevation",                 # mid-eye Y vs nose Y
        "head_width_proxy",               # inter-eye distance
        "nose_x_at_release",              # nose lateral position
        "nose_y_at_release",              # nose height
        "nose_z_at_release",              # nose depth
        "eye_line_angle",                 # angle of eye line to horizontal
        "head_to_rim_angle_xz",           # nose-to-rim angle in XZ plane
        "head_to_rim_angle_yz",           # nose-to-rim angle in YZ plane
        # Stability features (pre-release variance)
        "head_stability_x",               # nose X std in 10-frame pre-release
        "head_stability_y",               # nose Y std
        "head_stability_z",               # nose Z std
        "head_stability_total",           # nose total movement
        "head_jerk",                      # nose acceleration change at release
        # Alignment features
        "head_shoulder_offset_x",         # nose-to-shoulder-center lateral
        "head_shoulder_offset_z",         # nose-to-shoulder-center depth
        "head_hip_vertical_align",        # nose-to-mid_hip X offset (posture)
        # Velocity features
        "nose_velocity_at_release",       # nose 3D speed at release
        "nose_vel_x_at_release",          # nose X velocity (lateral head movement)
        "nose_vel_y_at_release",          # nose Y velocity (head rise)
        "nose_vel_z_at_release",          # nose Z velocity (head fwd/back)
        # Gaze direction change (pre vs at release)
        "head_tilt_change",               # tilt change over 10 frames pre-release
        "head_rotation_change",           # rotation change
    ]}
    
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(_ts(ts_dict, "nose_x", i))
        
        try:
            # Get positions at release
            nose = _get_3d(ts_dict, "nose", i, rf)
            le = _get_3d(ts_dict, "left_eye", i, rf)
            re = _get_3d(ts_dict, "right_eye", i, rf)
            la = _get_3d(ts_dict, "left_ear", i, rf)
            ra = _get_3d(ts_dict, "right_ear", i, rf)
            neck = _get_3d(ts_dict, "neck", i, rf)
            ls = _get_3d(ts_dict, "left_shoulder", i, rf)
            rs = _get_3d(ts_dict, "right_shoulder", i, rf)
            mh = _get_3d(ts_dict, "mid_hip", i, rf)
            
            shoulder_center = (ls + rs) / 2
            eye_center = (le + re) / 2
            ear_center = (la + ra) / 2
            
            # Release-frame features
            features["head_tilt_at_release"].append(le[1] - re[1])
            features["head_rotation_at_release"].append(la[2] - ra[2])
            features["head_forward_lean"].append(nose[2] - ear_center[2])
            features["gaze_elevation"].append(eye_center[1] - nose[1])
            features["head_width_proxy"].append(np.linalg.norm(le - re))
            features["nose_x_at_release"].append(nose[0])
            features["nose_y_at_release"].append(nose[1])
            features["nose_z_at_release"].append(nose[2])
            
            # Eye line angle (head tilt in frontal plane)
            eye_diff = re - le
            features["eye_line_angle"].append(
                np.degrees(np.arctan2(eye_diff[1], eye_diff[0]))
            )
            
            # Head-to-rim angles
            to_rim = RIM_CENTER - nose
            features["head_to_rim_angle_xz"].append(
                np.degrees(np.arctan2(to_rim[2], to_rim[0]))
            )
            features["head_to_rim_angle_yz"].append(
                np.degrees(np.arctan2(to_rim[1], to_rim[2]))
            )
            
            # Stability (pre-release window)
            start = max(0, rf - 10)
            nx = _ts(ts_dict, "nose_x", i)[start:rf]
            ny = _ts(ts_dict, "nose_y", i)[start:rf]
            nz = _ts(ts_dict, "nose_z", i)[start:rf]
            features["head_stability_x"].append(np.nanstd(nx))
            features["head_stability_y"].append(np.nanstd(ny))
            features["head_stability_z"].append(np.nanstd(nz))
            features["head_stability_total"].append(
                np.nanstd(nx) + np.nanstd(ny) + np.nanstd(nz)
            )
            
            # Head jerk (acceleration change at release)
            nose_x = _ts(ts_dict, "nose_x", i)
            nose_y = _ts(ts_dict, "nose_y", i)
            nose_z = _ts(ts_dict, "nose_z", i)
            if rf >= 2 and rf < nf - 1:
                ax1 = nose_x[rf] - 2*nose_x[rf-1] + nose_x[rf-2]
                ay1 = nose_y[rf] - 2*nose_y[rf-1] + nose_y[rf-2]
                az1 = nose_z[rf] - 2*nose_z[rf-1] + nose_z[rf-2]
                features["head_jerk"].append(np.sqrt(ax1**2 + ay1**2 + az1**2))
            else:
                features["head_jerk"].append(np.nan)
            
            # Head-shoulder alignment
            features["head_shoulder_offset_x"].append(nose[0] - shoulder_center[0])
            features["head_shoulder_offset_z"].append(nose[2] - shoulder_center[2])
            
            # Head-hip vertical alignment (posture indicator)
            features["head_hip_vertical_align"].append(nose[0] - mh[0])
            
            # Nose velocity at release
            if rf >= 1 and rf < nf:
                vx = nose_x[rf] - nose_x[rf-1]
                vy = nose_y[rf] - nose_y[rf-1]
                vz = nose_z[rf] - nose_z[rf-1]
                features["nose_velocity_at_release"].append(np.sqrt(vx**2 + vy**2 + vz**2))
                features["nose_vel_x_at_release"].append(vx)
                features["nose_vel_y_at_release"].append(vy)
                features["nose_vel_z_at_release"].append(vz)
            else:
                features["nose_velocity_at_release"].append(np.nan)
                features["nose_vel_x_at_release"].append(np.nan)
                features["nose_vel_y_at_release"].append(np.nan)
                features["nose_vel_z_at_release"].append(np.nan)
            
            # Head tilt/rotation change over pre-release window
            if start < rf - 2:
                le_early = _get_3d(ts_dict, "left_eye", i, start)
                re_early = _get_3d(ts_dict, "right_eye", i, start)
                la_early = _get_3d(ts_dict, "left_ear", i, start)
                ra_early = _get_3d(ts_dict, "right_ear", i, start)
                tilt_early = le_early[1] - re_early[1]
                rot_early = la_early[2] - ra_early[2]
                features["head_tilt_change"].append(
                    (le[1] - re[1]) - tilt_early
                )
                features["head_rotation_change"].append(
                    (la[2] - ra[2]) - rot_early
                )
            else:
                features["head_tilt_change"].append(np.nan)
                features["head_rotation_change"].append(np.nan)
                
        except (IndexError, KeyError, ValueError):
            for k in features:
                if len(features[k]) == i:
                    features[k].append(np.nan)
    
    return pd.DataFrame(features)


# ════════════════════════════════════════════════════════════════════════════
#  NEW FEATURE GROUP B: COMPREHENSIVE FINGER MECHANICS
# ════════════════════════════════════════════════════════════════════════════

def compute_comprehensive_finger_features(ts_dict, n_samples):
    """
    Full finger joint analysis — 60+ features from all 40 finger joints.
    
    Right hand (shooting hand):
      - Individual finger curl angles at release (MCP-PIP-DIP chain)
      - Fingertip velocities at release (snap timing per finger)
      - Finger spread patterns (index-middle, middle-ring etc.)
      - Grip width metrics
      - MCP joint flexion consistency
    
    Left hand (guide hand):
      - Finger departure timing (when does each finger leave?)
      - Guide hand openness at release
      - Guide finger splay change (opening up during release)
    """
    # Right hand finger names
    r_fingers = ["first", "second", "third", "fourth", "fifth"]
    l_fingers = ["first", "second", "third", "fourth", "fifth"]
    
    feature_names = []
    
    # Right hand features
    for f in r_fingers:
        feature_names.extend([
            f"r_{f}_curl_angle",           # MCP→PIP→DIP angle
            f"r_{f}_tip_speed",            # fingertip speed at release
            f"r_{f}_tip_height",           # fingertip Y at release
            f"r_{f}_extension",            # distance from MCP to distal tip
        ])
    
    # Right hand spread (4 adjacent pairs)
    for i in range(4):
        feature_names.append(f"r_finger_spread_{i}")
    
    # Right hand aggregate
    feature_names.extend([
        "r_grip_width",                    # thumb to pinky max distance
        "r_avg_curl_angle",                # average finger curl
        "r_curl_angle_std",                # curl angle variation
        "r_avg_tip_speed",                 # average fingertip speed
        "r_tip_speed_std",                 # tip speed variation (simultaneous release?)
        "r_max_tip_speed",                 # fastest finger
        "r_index_middle_speed_diff",       # index vs middle speed difference
    ])
    
    # Left hand features
    for f in l_fingers:
        feature_names.extend([
            f"l_{f}_curl_angle",
            f"l_{f}_tip_speed",
            f"l_{f}_extension",
        ])
    
    # Left hand aggregate
    feature_names.extend([
        "l_grip_width",
        "l_avg_curl_angle",
        "l_avg_tip_speed",
        "l_finger_splay_change",           # how much fingers spread during release
        "l_departure_speed",               # overall left hand departure speed
    ])
    
    features = {k: [] for k in feature_names}
    
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(_ts(ts_dict, "nose_x", i))
        
        try:
            rw = _get_3d(ts_dict, "right_wrist", i, rf)
            lw = _get_3d(ts_dict, "left_wrist", i, rf)
            
            # ── Right hand fingers ──
            r_curls = []
            r_speeds = []
            r_tips = []
            r_extensions = []
            
            for fi, f in enumerate(r_fingers):
                if f == "first":  # Thumb: CMC → MCP → IP → distal
                    joints = ["cmc", "mcp", "ip", "distal"]
                    prefix = f"right_{f}_finger"
                else:  # Other fingers: MCP → PIP → DIP → distal  
                    joints = ["mcp", "pip", "dip", "distal"]
                    prefix = f"right_{f}_finger"
                
                # Get joint positions at release
                j_pos = []
                for j in joints:
                    col_key = f"{prefix}_{j}"
                    try:
                        pos = _get_3d(ts_dict, col_key, i, rf)
                        j_pos.append(pos)
                    except (KeyError, IndexError):
                        j_pos.append(None)
                
                # Curl angle (angle at middle joint)
                if len(j_pos) >= 3 and all(p is not None for p in j_pos[:3]):
                    curl = joint_angle_3d(j_pos[0], j_pos[1], j_pos[2])
                    r_curls.append(curl)
                    features[f"r_{f}_curl_angle"].append(curl)
                else:
                    r_curls.append(np.nan)
                    features[f"r_{f}_curl_angle"].append(np.nan)
                
                # Tip speed at release
                tip_key = f"{prefix}_distal"
                if rf >= 1:
                    try:
                        tip_now = _get_3d(ts_dict, tip_key, i, rf)
                        tip_prev = _get_3d(ts_dict, tip_key, i, rf-1)
                        spd = np.linalg.norm(tip_now - tip_prev)
                        r_speeds.append(spd)
                        features[f"r_{f}_tip_speed"].append(spd)
                    except (KeyError, IndexError):
                        r_speeds.append(np.nan)
                        features[f"r_{f}_tip_speed"].append(np.nan)
                else:
                    r_speeds.append(np.nan)
                    features[f"r_{f}_tip_speed"].append(np.nan)
                
                # Tip height
                try:
                    tip = _get_3d(ts_dict, tip_key, i, rf)
                    features[f"r_{f}_tip_height"].append(tip[1])
                    r_tips.append(tip)
                except (KeyError, IndexError):
                    features[f"r_{f}_tip_height"].append(np.nan)
                    r_tips.append(None)
                
                # Extension (MCP to distal distance)
                mcp_key = f"{prefix}_mcp" if f != "first" else f"{prefix}_cmc"
                try:
                    mcp = _get_3d(ts_dict, mcp_key, i, rf)
                    tip = _get_3d(ts_dict, tip_key, i, rf)
                    ext = np.linalg.norm(tip - mcp)
                    r_extensions.append(ext)
                    features[f"r_{f}_extension"].append(ext)
                except (KeyError, IndexError):
                    r_extensions.append(np.nan)
                    features[f"r_{f}_extension"].append(np.nan)
            
            # Right hand spreads (adjacent fingertip distances)
            for si in range(4):
                if r_tips[si] is not None and r_tips[si+1] is not None:
                    features[f"r_finger_spread_{si}"].append(
                        np.linalg.norm(r_tips[si] - r_tips[si+1])
                    )
                else:
                    features[f"r_finger_spread_{si}"].append(np.nan)
            
            # Right hand aggregates
            if r_tips[0] is not None and r_tips[4] is not None:
                features["r_grip_width"].append(np.linalg.norm(r_tips[0] - r_tips[4]))
            else:
                features["r_grip_width"].append(np.nan)
            
            valid_curls = [c for c in r_curls if not np.isnan(c)]
            features["r_avg_curl_angle"].append(np.mean(valid_curls) if valid_curls else np.nan)
            features["r_curl_angle_std"].append(np.std(valid_curls) if len(valid_curls) > 1 else np.nan)
            
            valid_speeds = [s for s in r_speeds if not np.isnan(s)]
            features["r_avg_tip_speed"].append(np.mean(valid_speeds) if valid_speeds else np.nan)
            features["r_tip_speed_std"].append(np.std(valid_speeds) if len(valid_speeds) > 1 else np.nan)
            features["r_max_tip_speed"].append(np.max(valid_speeds) if valid_speeds else np.nan)
            
            # Index vs middle speed diff
            if not np.isnan(r_speeds[1]) and not np.isnan(r_speeds[2]):
                features["r_index_middle_speed_diff"].append(r_speeds[1] - r_speeds[2])
            else:
                features["r_index_middle_speed_diff"].append(np.nan)
            
            # ── Left hand fingers ──
            l_curls = []
            l_speeds = []
            l_extensions = []
            l_tips_early = []
            l_tips_late = []
            
            for fi, f in enumerate(l_fingers):
                if f == "first":
                    joints = ["cmc", "mcp", "ip", "distal"]
                    prefix = f"left_{f}_finger"
                else:
                    joints = ["mcp", "pip", "dip", "distal"]
                    prefix = f"left_{f}_finger"
                
                j_pos = []
                for j in joints:
                    col_key = f"{prefix}_{j}"
                    try:
                        pos = _get_3d(ts_dict, col_key, i, rf)
                        j_pos.append(pos)
                    except (KeyError, IndexError):
                        j_pos.append(None)
                
                if len(j_pos) >= 3 and all(p is not None for p in j_pos[:3]):
                    curl = joint_angle_3d(j_pos[0], j_pos[1], j_pos[2])
                    l_curls.append(curl)
                    features[f"l_{f}_curl_angle"].append(curl)
                else:
                    l_curls.append(np.nan)
                    features[f"l_{f}_curl_angle"].append(np.nan)
                
                tip_key = f"{prefix}_distal"
                if rf >= 1:
                    try:
                        tip_now = _get_3d(ts_dict, tip_key, i, rf)
                        tip_prev = _get_3d(ts_dict, tip_key, i, rf-1)
                        spd = np.linalg.norm(tip_now - tip_prev)
                        l_speeds.append(spd)
                        features[f"l_{f}_tip_speed"].append(spd)
                    except (KeyError, IndexError):
                        l_speeds.append(np.nan)
                        features[f"l_{f}_tip_speed"].append(np.nan)
                else:
                    l_speeds.append(np.nan)
                    features[f"l_{f}_tip_speed"].append(np.nan)
                
                try:
                    mcp_key = f"{prefix}_mcp" if f != "first" else f"{prefix}_cmc"
                    mcp = _get_3d(ts_dict, mcp_key, i, rf)
                    tip = _get_3d(ts_dict, tip_key, i, rf)
                    ext = np.linalg.norm(tip - mcp)
                    l_extensions.append(ext)
                    features[f"l_{f}_extension"].append(ext)
                except (KeyError, IndexError):
                    l_extensions.append(np.nan)
                    features[f"l_{f}_extension"].append(np.nan)
                
                # For splay change tracking
                try:
                    tip_at_rf = _get_3d(ts_dict, tip_key, i, rf)
                    l_tips_late.append(tip_at_rf)
                    early_f = max(0, rf - 15)
                    tip_at_early = _get_3d(ts_dict, tip_key, i, early_f)
                    l_tips_early.append(tip_at_early)
                except (KeyError, IndexError):
                    l_tips_late.append(None)
                    l_tips_early.append(None)
            
            # Left hand aggregates
            if l_tips_late[0] is not None and l_tips_late[4] is not None:
                features["l_grip_width"].append(np.linalg.norm(l_tips_late[0] - l_tips_late[4]))
            else:
                features["l_grip_width"].append(np.nan)
            
            valid_l_curls = [c for c in l_curls if not np.isnan(c)]
            features["l_avg_curl_angle"].append(np.mean(valid_l_curls) if valid_l_curls else np.nan)
            
            valid_l_spd = [s for s in l_speeds if not np.isnan(s)]
            features["l_avg_tip_speed"].append(np.mean(valid_l_spd) if valid_l_spd else np.nan)
            
            # Finger splay change (spread increase during release)
            early_span = 0
            late_span = 0
            span_count = 0
            for si in range(4):
                if (l_tips_early[si] is not None and l_tips_early[si+1] is not None and
                    l_tips_late[si] is not None and l_tips_late[si+1] is not None):
                    early_span += np.linalg.norm(l_tips_early[si] - l_tips_early[si+1])
                    late_span += np.linalg.norm(l_tips_late[si] - l_tips_late[si+1])
                    span_count += 1
            if span_count > 0:
                features["l_finger_splay_change"].append(late_span - early_span)
            else:
                features["l_finger_splay_change"].append(np.nan)
            
            # Left hand departure speed
            features["l_departure_speed"].append(np.mean(valid_l_spd) if valid_l_spd else np.nan)
            
        except (IndexError, KeyError, ValueError):
            for k in features:
                if len(features[k]) == i:
                    features[k].append(np.nan)
    
    return pd.DataFrame(features)


# ════════════════════════════════════════════════════════════════════════════
#  NEW FEATURE GROUP C: FOOT BALANCE
# ════════════════════════════════════════════════════════════════════════════

def compute_foot_balance_features(ts_dict, n_samples):
    """
    Foot positioning and balance features.
    
    Uses: big_toe, small_toe, heel, ankle, mid_hip for both feet.
    """
    features = {k: [] for k in [
        "left_foot_splay",                 # big toe ↔ small toe distance
        "right_foot_splay",
        "stance_width_x",                  # left big toe ↔ right big toe X distance
        "stance_width_z",                  # depth distance between feet
        "stance_asymmetry",                # difference in foot splay L vs R
        "left_toe_forward_shift",          # toe Z movement in pre-release
        "right_toe_forward_shift",
        "left_foot_rotation",              # angle of foot (heel→big toe vs Z axis)
        "right_foot_rotation",
        "balance_com_feet_offset_x",       # COM X vs foot center X
        "balance_com_feet_offset_z",       # COM Z vs foot center Z
        "left_heel_lift",                  # heel Y change pre-release
        "right_heel_lift",
        "foot_base_area",                  # approximate area of support polygon
        "toe_grip_index",                  # big toe ↔ heel distance (foot engagement)
        "weight_shift_index",              # asymmetric foot pressure proxy
    ]}
    
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(_ts(ts_dict, "nose_x", i))
        
        try:
            lbt = _get_3d(ts_dict, "left_big_toe", i, rf)
            rbt = _get_3d(ts_dict, "right_big_toe", i, rf)
            lst = _get_3d(ts_dict, "left_small_toe", i, rf)
            rst = _get_3d(ts_dict, "right_small_toe", i, rf)
            lh = _get_3d(ts_dict, "left_heel", i, rf)
            rh = _get_3d(ts_dict, "right_heel", i, rf)
            mh = _get_3d(ts_dict, "mid_hip", i, rf)
            ls = _get_3d(ts_dict, "left_shoulder", i, rf)
            rs = _get_3d(ts_dict, "right_shoulder", i, rf)
            
            # Foot splay
            l_splay = np.linalg.norm(lbt - lst)
            r_splay = np.linalg.norm(rbt - rst)
            features["left_foot_splay"].append(l_splay)
            features["right_foot_splay"].append(r_splay)
            
            # Stance width
            features["stance_width_x"].append(abs(lbt[0] - rbt[0]))
            features["stance_width_z"].append(abs(lbt[2] - rbt[2]))
            
            # Stance asymmetry
            features["stance_asymmetry"].append(l_splay - r_splay)
            
            # Toe forward shift (pre-release)
            pre_f = max(0, rf - 15)
            lbt_pre = _get_3d(ts_dict, "left_big_toe", i, pre_f)
            rbt_pre = _get_3d(ts_dict, "right_big_toe", i, pre_f)
            features["left_toe_forward_shift"].append(lbt[2] - lbt_pre[2])
            features["right_toe_forward_shift"].append(rbt[2] - rbt_pre[2])
            
            # Foot rotation (heel→big_toe angle vs Z axis)
            l_foot_vec = lbt - lh
            r_foot_vec = rbt - rh
            features["left_foot_rotation"].append(
                np.degrees(np.arctan2(l_foot_vec[0], l_foot_vec[2]))
            )
            features["right_foot_rotation"].append(
                np.degrees(np.arctan2(r_foot_vec[0], r_foot_vec[2]))
            )
            
            # Balance: COM vs foot center
            com = (ls + rs + mh) / 3  # rough COM estimate
            foot_center = (lbt + rbt + lst + rst) / 4
            features["balance_com_feet_offset_x"].append(com[0] - foot_center[0])
            features["balance_com_feet_offset_z"].append(com[2] - foot_center[2])
            
            # Heel lift (Y change pre-release)
            lh_pre = _get_3d(ts_dict, "left_heel", i, pre_f)
            rh_pre = _get_3d(ts_dict, "right_heel", i, pre_f)
            features["left_heel_lift"].append(lh[1] - lh_pre[1])
            features["right_heel_lift"].append(rh[1] - rh_pre[1])
            
            # Support polygon area (approximate rectangle)
            min_x = min(lbt[0], rbt[0], lst[0], rst[0])
            max_x = max(lbt[0], rbt[0], lst[0], rst[0])
            min_z = min(lbt[2], rbt[2], lh[2], rh[2])
            max_z = max(lbt[2], rbt[2], lh[2], rh[2])
            features["foot_base_area"].append((max_x - min_x) * (max_z - min_z))
            
            # Toe grip index (engagement of foot)
            features["toe_grip_index"].append(
                (np.linalg.norm(lbt - lh) + np.linalg.norm(rbt - rh)) / 2
            )
            
            # Weight shift (asymmetry in heel-to-toe distance)
            l_ht = np.linalg.norm(lbt - lh)
            r_ht = np.linalg.norm(rbt - rh)
            features["weight_shift_index"].append(l_ht - r_ht)
            
        except (IndexError, KeyError, ValueError):
            for k in features:
                if len(features[k]) == i:
                    features[k].append(np.nan)
    
    return pd.DataFrame(features)


# ════════════════════════════════════════════════════════════════════════════
#  FULL v16 BUILD FEATURES
# ════════════════════════════════════════════════════════════════════════════

def build_v16_features(df, ts_dict, participant_ids=None, label="train"):
    """Build v13 base + new head/finger/foot features."""
    # CRITICAL: filter ts_dict to only v6's 21 essential parts
    # Otherwise v6.compute_stat_features iterates ALL keys and bloats features
    v6_ts = {k: ts_dict[k] for k in v6.KEYPOINT_COLS if k in ts_dict}
    X_base = v6.build_features(df, v6_ts, participant_ids=participant_ids, label=label)
    n = len(df)
    
    # Add new feature groups
    t0 = time.time()
    head_df = compute_head_gaze_features(ts_dict, n)
    print(f"    Head/gaze:         {head_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    
    t0 = time.time()
    finger_df = compute_comprehensive_finger_features(ts_dict, n)
    print(f"    Fingers (full):    {finger_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    
    t0 = time.time()
    foot_df = compute_foot_balance_features(ts_dict, n)
    print(f"    Foot balance:      {foot_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    
    X = pd.concat([X_base, head_df, finger_df, foot_df], axis=1)
    
    # Remove duplicates
    if X.columns.duplicated().any():
        dupes = X.columns[X.columns.duplicated()].tolist()
        print(f"    ⚠ Removing {len(dupes)} duplicate columns")
        X = X.loc[:, ~X.columns.duplicated()]
    
    X = X.replace([np.inf, -np.inf], np.nan)
    print(f"    ══ Grand total:    {X.shape[1]:4d} features")
    return X


# ════════════════════════════════════════════════════════════════════════════
#  TRAINING & EVALUATION
# ════════════════════════════════════════════════════════════════════════════

SCALER_INFO = {"angle": (30, 60), "depth": (-12, 30), "left_right": (-16, 16)}


def compute_lb_metric(y_true, y_pred, target):
    """Competition metric: MSE on [0,1]-normalized predictions."""
    lo, hi = SCALER_INFO[target]
    s_true = (y_true - lo) / (hi - lo)
    s_pred = np.clip((y_pred - lo) / (hi - lo), 0, 1)
    return np.mean((s_true - s_pred) ** 2)


def run_loocv_with_shrinkage(X, y_all, pids, label="Experiment"):
    """
    LOO-CV with per-target optimal shrinkage toward PID mean.
    Uses the actual competition metric (MSE on normalized [0,1] values).
    """
    oof_preds = {t: np.full(len(X), np.nan) for t in TARGET_COLS}
    pid_means = {t: {} for t in TARGET_COLS}
    
    # Pre-compute pid means
    for pid in sorted(pids.unique()):
        mask = pids == pid
        for t in TARGET_COLS:
            pid_means[t][pid] = y_all[t][mask].mean()
    
    for pid in sorted(pids.unique()):
        pid_mask = pids == pid
        X_pid = X[pid_mask].copy()
        y_pid = {t: y_all[t][pid_mask].values for t in TARGET_COLS}
        n_pid = len(X_pid)
        
        for col in X_pid.columns:
            med = X_pid[col].median()
            X_pid[col] = X_pid[col].fillna(med)
        
        for target in TARGET_COLS:
            for loo_idx in range(n_pid):
                train_mask = np.ones(n_pid, dtype=bool)
                train_mask[loo_idx] = False
                
                Xt = X_pid.iloc[train_mask].values.astype(np.float64)
                yt = y_pid[target][train_mask]
                Xv = X_pid.iloc[[loo_idx]].values.astype(np.float64)
                
                model = XGBRegressor(**XGB_PARAMS)
                model.fit(Xt, yt, verbose=False)
                pred = model.predict(Xv)[0]
                
                global_idx = X_pid.index[loo_idx]
                oof_preds[target][global_idx] = pred
    
    # Find optimal shrinkage per target using correct competition metric
    results_base = {}
    results_shrink = {}
    best_alphas = {}
    
    for target in TARGET_COLS:
        valid = ~np.isnan(oof_preds[target])
        y_true = y_all[target].values[valid]
        y_pred = oof_preds[target][valid]
        
        base_smse = compute_lb_metric(y_true, y_pred, target)
        results_base[target] = base_smse
        
        # Get per-sample PID means
        pid_mean_arr = np.array([
            pid_means[target][pids.iloc[idx]] 
            for idx in range(len(pids)) if valid[idx]
        ])
        
        # Search shrinkage
        best_smse = base_smse
        best_alpha = 0.0
        for alpha in np.arange(0, 1.01, 0.02):
            blended = (1 - alpha) * y_pred + alpha * pid_mean_arr
            smse = compute_lb_metric(y_true, blended, target)
            if smse < best_smse:
                best_smse = smse
                best_alpha = alpha
        
        results_shrink[target] = best_smse
        best_alphas[target] = best_alpha
    
    results_base["AVERAGE"] = np.mean([results_base[t] for t in TARGET_COLS])
    results_shrink["AVERAGE"] = np.mean([results_shrink[t] for t in TARGET_COLS])
    return results_base, results_shrink, best_alphas, oof_preds


# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  v16: DEEP FEATURE MINING — HEAD/GAZE + FINGERS + FEET")
    print("=" * 70)
    
    # ── Load data ──
    print("\n[1/5] Loading data...")
    train_df, train_ts = load_and_parse("train.csv")
    test_df, test_ts = load_and_parse("test.csv")
    
    y_all = train_df[TARGET_COLS]
    pids = train_df["participant_id"]
    test_pids = test_df["participant_id"]
    
    # ── Build v13-only features for baseline ──
    print("\n[2/5] Building features...")
    
    v6_ts_train = {k: train_ts[k] for k in v6.KEYPOINT_COLS if k in train_ts}
    v6_ts_test = {k: test_ts[k] for k in v6.KEYPOINT_COLS if k in test_ts}
    
    X_v13 = v6.build_features(train_df, v6_ts_train, participant_ids=pids, label="train(v13)")
    X_test_v13 = v6.build_features(test_df, v6_ts_test, participant_ids=test_pids, label="test(v13)")
    n_v13 = X_v13.shape[1]
    print(f"  v13 base: {n_v13} features")
    
    # ── Build new feature groups ──
    print("\n  Building v16 add-on features...")
    n = len(train_df)
    n_test = len(test_df)
    
    t0 = time.time()
    head_df = compute_head_gaze_features(train_ts, n)
    head_df_test = compute_head_gaze_features(test_ts, n_test)
    print(f"    Head/gaze:         {head_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    
    t0 = time.time()
    finger_df = compute_comprehensive_finger_features(train_ts, n)
    finger_df_test = compute_comprehensive_finger_features(test_ts, n_test)
    print(f"    Fingers (full):    {finger_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    
    t0 = time.time()
    foot_df = compute_foot_balance_features(train_ts, n)
    foot_df_test = compute_foot_balance_features(test_ts, n_test)
    print(f"    Foot balance:      {foot_df.shape[1]:4d} features  ({time.time()-t0:.1f}s)")
    
    # Combine into feature sets for experiments
    X_v13_head = pd.concat([X_v13, head_df], axis=1)
    X_test_v13_head = pd.concat([X_test_v13, head_df_test], axis=1)
    
    X_full = pd.concat([X_v13, head_df, finger_df, foot_df], axis=1)
    X_test_full = pd.concat([X_test_v13, head_df_test, finger_df_test, foot_df_test], axis=1)
    
    # Remove inf
    for df_x in [X_v13, X_v13_head, X_full, X_test_v13, X_test_v13_head, X_test_full]:
        df_x.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    print(f"\n  Feature counts:")
    print(f"    v13 baseline:  {X_v13.shape[1]}")
    print(f"    v13 + head:    {X_v13_head.shape[1]}")
    print(f"    v16 full:      {X_full.shape[1]}")
    
    # ── Experiment A: v13 baseline ──
    print("\n" + "=" * 70)
    print("  [3/5] RUNNING EXPERIMENTS")
    print("=" * 70)
    
    print(f"\n  ── A: v13 XGB Baseline ({X_v13.shape[1]} features) ──")
    res_a_base, res_a_shrink, alphas_a, _ = run_loocv_with_shrinkage(
        X_v13, y_all, pids, "v13"
    )
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_a_shrink[t]:.6f} (α={alphas_a[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_a_shrink['AVERAGE']:.6f}")
    
    # ── Experiment B: v13 + Head/Gaze ──
    print(f"\n  ── B: v13 + Head/Gaze ({X_v13_head.shape[1]} features) ──")
    res_b_base, res_b_shrink, alphas_b, _ = run_loocv_with_shrinkage(
        X_v13_head, y_all, pids, "v13+head"
    )
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_b_shrink[t]:.6f} (α={alphas_b[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_b_shrink['AVERAGE']:.6f}")
    
    # ── Experiment C: v16 full ──
    print(f"\n  ── C: v16 Full ({X_full.shape[1]} features) ──")
    res_c_base, res_c_shrink, alphas_c, _ = run_loocv_with_shrinkage(
        X_full, y_all, pids, "v16 full"
    )
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_c_shrink[t]:.6f} (α={alphas_c[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_c_shrink['AVERAGE']:.6f}")
    
    # ── Experiment D: v13 + Fingers only ──
    X_v13_finger = pd.concat([X_v13, finger_df], axis=1)
    X_test_v13_finger = pd.concat([X_test_v13, finger_df_test], axis=1)
    X_v13_finger.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    print(f"\n  ── D: v13 + Fingers only ({X_v13_finger.shape[1]} features) ──")
    res_d_base, res_d_shrink, alphas_d, _ = run_loocv_with_shrinkage(
        X_v13_finger, y_all, pids, "v13+fingers"
    )
    for t in TARGET_COLS:
        print(f"    {t:12s}: sMSE = {res_d_shrink[t]:.6f} (α={alphas_d[t]:.2f})")
    print(f"    {'AVERAGE':12s}: sMSE = {res_d_shrink['AVERAGE']:.6f}")
    
    # ── Results summary ──
    print("\n" + "=" * 70)
    print("  [4/5] RESULTS SUMMARY")
    print("=" * 70)
    
    experiments = [
        ("A: v13 baseline", res_a_shrink["AVERAGE"], alphas_a),
        ("B: v13 + head/gaze", res_b_shrink["AVERAGE"], alphas_b),
        ("C: v16 full", res_c_shrink["AVERAGE"], alphas_c),
        ("D: v13 + fingers", res_d_shrink["AVERAGE"], alphas_d),
    ]
    
    experiments.sort(key=lambda x: x[1])
    ref = 0.008232  # v6 reference
    
    print(f"\n  {'Experiment':30s} {'sMSE':>10s} {'vs v6':>10s}")
    print(f"  {'-'*25:30s} {'-'*10:>10s} {'-'*10:>10s}")
    
    for name, smse, _ in experiments:
        delta = (smse - ref) / ref * 100
        flag = " 🏆" if smse == experiments[0][1] else ""
        print(f"  {name:30s} {smse:10.6f} {delta:+9.2f}%{flag}")
    
    print(f"\n  v13 LB:   0.008043")
    print(f"  Top-3 LB: 0.006774")
    
    # ── Generate submissions ──
    print("\n" + "=" * 70)
    print("  [5/5] GENERATING SUBMISSIONS")
    print("=" * 70)
    
    # Determine best config
    best_name, best_score, best_alphas = experiments[0]
    
    # Generate for each feature set
    configs = [
        ("v16_full", X_full, X_test_full, alphas_c),
        ("v16_head", X_v13_head, X_test_v13_head, alphas_b),
        ("v16_fingers", X_v13_finger, X_test_v13_finger, alphas_d),
    ]
    
    for sub_name, X_tr, X_te, s_alphas in configs:
        test_preds = {t: np.zeros(len(test_df)) for t in TARGET_COLS}
        
        for pid in sorted(pids.unique()):
            pid_train_mask = pids == pid
            pid_test_mask = test_pids == pid
            
            X_pid = X_tr[pid_train_mask].copy()
            X_test_pid_sub = X_te[pid_test_mask].copy()
            
            for col in X_pid.columns:
                med = X_pid[col].median()
                X_pid[col] = X_pid[col].fillna(med)
                X_test_pid_sub[col] = X_test_pid_sub[col].fillna(med)
            
            for target in TARGET_COLS:
                y_pid_t = y_all[target][pid_train_mask].values
                
                model = XGBRegressor(**XGB_PARAMS)
                model.fit(X_pid.values.astype(np.float64), y_pid_t, verbose=False)
                preds = model.predict(X_test_pid_sub.values.astype(np.float64))
                
                test_preds[target][pid_test_mask] = preds
        
        # Apply shrinkage
        for target in TARGET_COLS:
            for pid in sorted(pids.unique()):
                mask = test_pids == pid
                pid_mean = y_all[target][pids == pid].mean()
                test_preds[target][mask] = (
                    (1 - s_alphas[target]) * test_preds[target][mask] +
                    s_alphas[target] * pid_mean
                )
        
        sub = test_df[["id"]].copy()
        for t in TARGET_COLS:
            sub[t] = test_preds[t]
        
        fname = f"submission_{sub_name}.csv"
        sub.to_csv(fname, index=False)
        print(f"  ✓ {fname}")
    
    # ── Blend with v13 LB submission ──
    v13_path = "submission_v13_biomechanics.csv"
    if os.path.exists(v13_path):
        v13_sub = pd.read_csv(v13_path)
        
        for sub_name in ["v16_full", "v16_head"]:
            v16_sub = pd.read_csv(f"submission_{sub_name}.csv")
            
            for w in [0.3, 0.5]:
                blend = v13_sub.copy()
                for t in TARGET_COLS:
                    blend[t] = w * v16_sub[t] + (1 - w) * v13_sub[t]
                
                bname = f"submission_{sub_name}_v13blend{int(w*100)}.csv"
                blend.to_csv(bname, index=False)
                print(f"  ✓ {bname}")
    
    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  Completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*70}")


t_start = time.time()
main()

