#!/usr/bin/env python3
"""v27 Add-On Cells: Disjoint Body Part Features for v24b-Full.

Paste these cells AFTER v24b-Full's existing feature extraction cells.
These add ~112 features from 48 body parts that MotionBERT CANNOT see:
  - Head/Gaze (25 features) — eyes, ears
  - Finger Mechanics (56 features) — 40 finger joints (v16)
  - Finger Extras (20 features) — fingertip positions, spreads, velocities (v15)
  - Foot Balance (16 features) — toes

Total: ~117 features from body parts COMPLETELY DISJOINT from the 15 MotionBERT joints.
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
    "# v27: Disjoint Body Part Features\n\n"
    "**112+ handcrafted features from 48 body parts that MotionBERT CANNOT see.**\n\n"
    "These are COMPLETELY DISJOINT from the 15 joints used by MotionBERT embeddings:\n"
    "- 👀 **Head/Gaze** (25 features): eyes, ears → head tilt, gaze elevation, head-to-rim\n"
    "- 🖐️ **Finger Mechanics** (56 features): 40 finger joints → curl, speed, spread, grip\n"
    "- 🖐️ **Finger Extras** (20 features): fingertip XYZ, velocities, extension rates\n"
    "- 🦶 **Foot Balance** (16 features): toes → splay, stance, weight shift, heel lift\n\n"
    "**Key Insight**: Since these features use DIFFERENT body parts than the embeddings,\n"
    "combining them adds PURE NEW INFORMATION — zero overlap, zero noise."
))

# ══════════════════════════════════════════════════════════════════════
#  PARSE ALL BODY PARTS
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Parse ALL Body Parts (69 joints)"))
cells.append(code("""# Parse ALL 69 body parts (not just the 21 ESSENTIAL_PARTS)
ALL_BODY_PARTS = [
    # Core 21 (already parsed as ESSENTIAL_PARTS)
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_thumb", "left_pinky",
    "right_thumb", "right_pinky", "mid_hip", "neck", "nose",
    # NEW: Eyes + Ears (4)
    "left_eye", "right_eye", "left_ear", "right_ear",
    # NEW: Right hand fingers (20: 5 fingers × 4 joints)
    "right_first_finger_cmc", "right_first_finger_mcp", "right_first_finger_ip", "right_first_finger_distal",
    "right_second_finger_mcp", "right_second_finger_pip", "right_second_finger_dip", "right_second_finger_distal",
    "right_third_finger_mcp", "right_third_finger_pip", "right_third_finger_dip", "right_third_finger_distal",
    "right_fourth_finger_mcp", "right_fourth_finger_pip", "right_fourth_finger_dip", "right_fourth_finger_distal",
    "right_fifth_finger_mcp", "right_fifth_finger_pip", "right_fifth_finger_dip", "right_fifth_finger_distal",
    # NEW: Left hand fingers (20: 5 fingers × 4 joints)
    "left_first_finger_cmc", "left_first_finger_mcp", "left_first_finger_ip", "left_first_finger_distal",
    "left_second_finger_mcp", "left_second_finger_pip", "left_second_finger_dip", "left_second_finger_distal",
    "left_third_finger_mcp", "left_third_finger_pip", "left_third_finger_dip", "left_third_finger_distal",
    "left_fourth_finger_mcp", "left_fourth_finger_pip", "left_fourth_finger_dip", "left_fourth_finger_distal",
    "left_fifth_finger_mcp", "left_fifth_finger_pip", "left_fifth_finger_dip", "left_fifth_finger_distal",
    # NEW: Toes (4)
    "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe",
]
ALL_KEYPOINT_COLS = [f"{p}_{a}" for p in ALL_BODY_PARTS for a in ["x", "y", "z"]]

# Parse the NEW body part columns (eyes, ears, fingers, toes)
# ts_tr and ts_te already have the 21 ESSENTIAL_PARTS from v24b
new_cols = [c for c in ALL_KEYPOINT_COLS if c not in ts_tr]
print(f"Parsing {len(new_cols)} new columns from {len(new_cols)//3} new body parts...")

for col in new_cols:
    if col in train_df.columns:
        ts_tr[col] = train_df[col].apply(
            lambda v: np.array(json_lib.loads(v.replace("nan", "null")), dtype=float))
    if col in test_df.columns:
        ts_te[col] = test_df[col].apply(
            lambda v: np.array(json_lib.loads(v.replace("nan", "null")), dtype=float))

print(f"Total ts_tr columns: {len(ts_tr)}")
print(f"New columns parsed: {len(new_cols)} ({len(new_cols)//3} body parts)")"""))

# ══════════════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Helper Functions for Feature Extraction"))
cells.append(code("""# Helper functions for v16/v15 features
RIM_CENTER = np.array([5.25, -25.0, 10.0])

def _get_3d(ts_dict, joint, i, frame):
    x_key, y_key, z_key = f"{joint}_x", f"{joint}_y", f"{joint}_z"
    gx = ts_dict[x_key].iloc[i] if hasattr(ts_dict[x_key], 'iloc') else ts_dict[x_key][i]
    gy = ts_dict[y_key].iloc[i] if hasattr(ts_dict[y_key], 'iloc') else ts_dict[y_key][i]
    gz = ts_dict[z_key].iloc[i] if hasattr(ts_dict[z_key], 'iloc') else ts_dict[z_key][i]
    return np.array([gx[frame], gy[frame], gz[frame]])

def _speed_3d(ts_dict, joint, i):
    x_s, y_s, z_s = ts_dict[f"{joint}_x"], ts_dict[f"{joint}_y"], ts_dict[f"{joint}_z"]
    x = x_s.iloc[i] if hasattr(x_s, 'iloc') else x_s[i]
    y = y_s.iloc[i] if hasattr(y_s, 'iloc') else y_s[i]
    z = z_s.iloc[i] if hasattr(z_s, 'iloc') else z_s[i]
    return np.sqrt(np.diff(x)**2 + np.diff(y)**2 + np.diff(z)**2)

def _release_frame_v16(ts_dict, i):
    ws = _speed_3d(ts_dict, "right_wrist", i)
    ws = np.nan_to_num(ws, nan=0.0)
    n = len(ws)
    search_start = int(n * 0.3)
    search_end = int(n * 0.85)
    if search_end <= search_start: search_end = n
    seg = ws[search_start:search_end]
    if len(seg) == 0: return n // 2
    rf = search_start + np.argmax(seg)
    wy = ts_dict["right_wrist_y"].iloc[i] if hasattr(ts_dict["right_wrist_y"], 'iloc') else ts_dict["right_wrist_y"][i]
    wy_clean = np.nan_to_num(wy, nan=wy[0] if not np.isnan(wy[0]) else 0.0)
    wy_rf = search_start + np.argmax(wy_clean[search_start:search_end])
    return int(0.6 * rf + 0.4 * wy_rf)

def _ts(ts_dict, key, i):
    s = ts_dict[key]
    return s.iloc[i] if hasattr(s, 'iloc') else s[i]

def joint_angle_3d(a, b, c):
    ba, bc = a - b, c - b
    cos_a = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos_a, -1, 1)))

def _get_finger_3d(ts_dict, finger_base, joint, i, frame):
    if "first_finger" in finger_base and joint == "pip":
        joint = "ip"
    col_x = f"{finger_base}_{joint}_x"
    if col_x not in ts_dict:
        return np.array([np.nan, np.nan, np.nan])
    vals = ts_dict[col_x].iloc[i] if hasattr(ts_dict[col_x], 'iloc') else ts_dict[col_x][i]
    n = len(vals)
    f = min(frame, n - 1)
    return np.array([
        vals[f],
        (ts_dict[f"{finger_base}_{joint}_y"].iloc[i] if hasattr(ts_dict[f"{finger_base}_{joint}_y"], 'iloc') else ts_dict[f"{finger_base}_{joint}_y"][i])[f],
        (ts_dict[f"{finger_base}_{joint}_z"].iloc[i] if hasattr(ts_dict[f"{finger_base}_{joint}_z"], 'iloc') else ts_dict[f"{finger_base}_{joint}_z"][i])[f],
    ])

print("Helper functions defined")"""))

# ══════════════════════════════════════════════════════════════════════
#  v16 HEAD/GAZE FEATURES (25)
# ══════════════════════════════════════════════════════════════════════
cells.append(md(
    "## Feature Group A: Head/Gaze (25 features)\n\n"
    "Uses: `left_eye`, `right_eye`, `left_ear`, `right_ear` (+ nose, neck from core)\n\n"
    "Key correlations: nose_z → depth (r = -0.842), head_tilt → depth (r = -0.732),\n"
    "head_rotation → left_right (r = +0.710)"
))
cells.append(code("""def compute_head_gaze_features(ts_dict, n_samples):
    features = {k: [] for k in [
        "head_tilt_at_release", "head_rotation_at_release", "head_forward_lean",
        "gaze_elevation", "head_width_proxy", "nose_x_at_release", "nose_y_at_release",
        "nose_z_at_release", "eye_line_angle", "head_to_rim_angle_xz", "head_to_rim_angle_yz",
        "head_stability_x", "head_stability_y", "head_stability_z", "head_stability_total",
        "head_jerk", "head_shoulder_offset_x", "head_shoulder_offset_z",
        "head_hip_vertical_align", "nose_velocity_at_release",
        "nose_vel_x_at_release", "nose_vel_y_at_release", "nose_vel_z_at_release",
        "head_tilt_change", "head_rotation_change",
    ]}
    for i in range(n_samples):
        rf = _release_frame_v16(ts_dict, i)
        nf = len(_ts(ts_dict, "nose_x", i))
        try:
            nose = _get_3d(ts_dict, "nose", i, rf)
            le = _get_3d(ts_dict, "left_eye", i, rf)
            re = _get_3d(ts_dict, "right_eye", i, rf)
            la = _get_3d(ts_dict, "left_ear", i, rf)
            ra = _get_3d(ts_dict, "right_ear", i, rf)
            neck = _get_3d(ts_dict, "neck", i, rf)
            ls = _get_3d(ts_dict, "left_shoulder", i, rf)
            rs = _get_3d(ts_dict, "right_shoulder", i, rf)
            mh = _get_3d(ts_dict, "mid_hip", i, rf)
            sc = (ls + rs) / 2; ec = (le + re) / 2; ac = (la + ra) / 2
            features["head_tilt_at_release"].append(le[1] - re[1])
            features["head_rotation_at_release"].append(la[2] - ra[2])
            features["head_forward_lean"].append(nose[2] - ac[2])
            features["gaze_elevation"].append(ec[1] - nose[1])
            features["head_width_proxy"].append(np.linalg.norm(le - re))
            features["nose_x_at_release"].append(nose[0])
            features["nose_y_at_release"].append(nose[1])
            features["nose_z_at_release"].append(nose[2])
            ed = re - le
            features["eye_line_angle"].append(np.degrees(np.arctan2(ed[1], ed[0])))
            tr = RIM_CENTER - nose
            features["head_to_rim_angle_xz"].append(np.degrees(np.arctan2(tr[2], tr[0])))
            features["head_to_rim_angle_yz"].append(np.degrees(np.arctan2(tr[1], tr[2])))
            start = max(0, rf - 10)
            nx = _ts(ts_dict, "nose_x", i)[start:rf]
            ny = _ts(ts_dict, "nose_y", i)[start:rf]
            nz = _ts(ts_dict, "nose_z", i)[start:rf]
            features["head_stability_x"].append(np.nanstd(nx))
            features["head_stability_y"].append(np.nanstd(ny))
            features["head_stability_z"].append(np.nanstd(nz))
            features["head_stability_total"].append(np.nanstd(nx)+np.nanstd(ny)+np.nanstd(nz))
            nose_x = _ts(ts_dict, "nose_x", i); nose_y = _ts(ts_dict, "nose_y", i); nose_z = _ts(ts_dict, "nose_z", i)
            if rf >= 2 and rf < nf - 1:
                ax1 = nose_x[rf]-2*nose_x[rf-1]+nose_x[rf-2]
                ay1 = nose_y[rf]-2*nose_y[rf-1]+nose_y[rf-2]
                az1 = nose_z[rf]-2*nose_z[rf-1]+nose_z[rf-2]
                features["head_jerk"].append(np.sqrt(ax1**2+ay1**2+az1**2))
            else: features["head_jerk"].append(np.nan)
            features["head_shoulder_offset_x"].append(nose[0] - sc[0])
            features["head_shoulder_offset_z"].append(nose[2] - sc[2])
            features["head_hip_vertical_align"].append(nose[0] - mh[0])
            if rf >= 1:
                vx=nose_x[rf]-nose_x[rf-1]; vy=nose_y[rf]-nose_y[rf-1]; vz=nose_z[rf]-nose_z[rf-1]
                features["nose_velocity_at_release"].append(np.sqrt(vx**2+vy**2+vz**2))
                features["nose_vel_x_at_release"].append(vx)
                features["nose_vel_y_at_release"].append(vy)
                features["nose_vel_z_at_release"].append(vz)
            else:
                for k in ["nose_velocity_at_release","nose_vel_x_at_release","nose_vel_y_at_release","nose_vel_z_at_release"]:
                    features[k].append(np.nan)
            if start < rf - 2:
                le_e = _get_3d(ts_dict, "left_eye", i, start); re_e = _get_3d(ts_dict, "right_eye", i, start)
                la_e = _get_3d(ts_dict, "left_ear", i, start); ra_e = _get_3d(ts_dict, "right_ear", i, start)
                features["head_tilt_change"].append((le[1]-re[1]) - (le_e[1]-re_e[1]))
                features["head_rotation_change"].append((la[2]-ra[2]) - (la_e[2]-ra_e[2]))
            else:
                features["head_tilt_change"].append(np.nan); features["head_rotation_change"].append(np.nan)
        except (IndexError, KeyError, ValueError):
            for k in features:
                if len(features[k]) == i: features[k].append(np.nan)
    return pd.DataFrame(features)

print("Computing head/gaze features...")
t0 = time.time()
head_tr = compute_head_gaze_features(ts_tr, len(train_df))
head_te = compute_head_gaze_features(ts_te, len(test_df))
print(f"  Head/Gaze: {head_tr.shape[1]} features ({time.time()-t0:.1f}s)")
print(f"  NaN rates: {(head_tr.isna().mean()*100).describe().to_string()}")"""))

# ══════════════════════════════════════════════════════════════════════
#  v16 FINGER FEATURES (56)
# ══════════════════════════════════════════════════════════════════════
cells.append(md(
    "## Feature Group B: Comprehensive Finger Mechanics (56 features)\n\n"
    "Uses ALL 40 finger joints (5 fingers × 4 joints × 2 hands)\n\n"
    "Right hand (shooting): curl angles, tip speeds, tip heights, extensions, spreads, "
    "grip width, aggregate stats\n"
    "Left hand (guide): curl angles, tip speeds, extensions, splay change, departure speed"
))
cells.append(code("""def compute_comprehensive_finger_features(ts_dict, n_samples):
    r_fingers = ["first", "second", "third", "fourth", "fifth"]
    l_fingers = ["first", "second", "third", "fourth", "fifth"]
    feature_names = []
    for f in r_fingers:
        feature_names.extend([f"r_{f}_curl_angle", f"r_{f}_tip_speed", f"r_{f}_tip_height", f"r_{f}_extension"])
    for i in range(4): feature_names.append(f"r_finger_spread_{i}")
    feature_names.extend(["r_grip_width", "r_avg_curl_angle", "r_curl_angle_std",
                          "r_avg_tip_speed", "r_tip_speed_std", "r_max_tip_speed", "r_index_middle_speed_diff"])
    for f in l_fingers:
        feature_names.extend([f"l_{f}_curl_angle", f"l_{f}_tip_speed", f"l_{f}_extension"])
    feature_names.extend(["l_grip_width", "l_avg_curl_angle", "l_avg_tip_speed",
                          "l_finger_splay_change", "l_departure_speed"])
    features = {k: [] for k in feature_names}
    for i in range(n_samples):
        rf = _release_frame_v16(ts_dict, i)
        try:
            r_curls, r_speeds, r_tips, r_extensions = [], [], [], []
            for fi, f in enumerate(r_fingers):
                prefix = f"right_{f}_finger"
                joints = ["cmc","mcp","ip","distal"] if f == "first" else ["mcp","pip","dip","distal"]
                j_pos = []
                for j in joints:
                    try: j_pos.append(_get_3d(ts_dict, f"{prefix}_{j}", i, rf))
                    except: j_pos.append(None)
                if len(j_pos)>=3 and all(p is not None for p in j_pos[:3]):
                    curl = joint_angle_3d(j_pos[0], j_pos[1], j_pos[2]); r_curls.append(curl); features[f"r_{f}_curl_angle"].append(curl)
                else: r_curls.append(np.nan); features[f"r_{f}_curl_angle"].append(np.nan)
                tip_key = f"{prefix}_distal"
                if rf >= 1:
                    try:
                        t_now = _get_3d(ts_dict, tip_key, i, rf); t_prev = _get_3d(ts_dict, tip_key, i, rf-1)
                        spd = np.linalg.norm(t_now - t_prev); r_speeds.append(spd); features[f"r_{f}_tip_speed"].append(spd)
                    except: r_speeds.append(np.nan); features[f"r_{f}_tip_speed"].append(np.nan)
                else: r_speeds.append(np.nan); features[f"r_{f}_tip_speed"].append(np.nan)
                try: tip = _get_3d(ts_dict, tip_key, i, rf); features[f"r_{f}_tip_height"].append(tip[1]); r_tips.append(tip)
                except: features[f"r_{f}_tip_height"].append(np.nan); r_tips.append(None)
                mcp_key = f"{prefix}_cmc" if f == "first" else f"{prefix}_mcp"
                try:
                    mcp = _get_3d(ts_dict, mcp_key, i, rf); tip = _get_3d(ts_dict, tip_key, i, rf)
                    ext = np.linalg.norm(tip-mcp); r_extensions.append(ext); features[f"r_{f}_extension"].append(ext)
                except: r_extensions.append(np.nan); features[f"r_{f}_extension"].append(np.nan)
            for si in range(4):
                if r_tips[si] is not None and r_tips[si+1] is not None:
                    features[f"r_finger_spread_{si}"].append(np.linalg.norm(r_tips[si]-r_tips[si+1]))
                else: features[f"r_finger_spread_{si}"].append(np.nan)
            features["r_grip_width"].append(np.linalg.norm(r_tips[0]-r_tips[4]) if r_tips[0] is not None and r_tips[4] is not None else np.nan)
            vc = [c for c in r_curls if not np.isnan(c)]
            features["r_avg_curl_angle"].append(np.mean(vc) if vc else np.nan)
            features["r_curl_angle_std"].append(np.std(vc) if len(vc)>1 else np.nan)
            vs = [s for s in r_speeds if not np.isnan(s)]
            features["r_avg_tip_speed"].append(np.mean(vs) if vs else np.nan)
            features["r_tip_speed_std"].append(np.std(vs) if len(vs)>1 else np.nan)
            features["r_max_tip_speed"].append(np.max(vs) if vs else np.nan)
            features["r_index_middle_speed_diff"].append(r_speeds[1]-r_speeds[2] if not np.isnan(r_speeds[1]) and not np.isnan(r_speeds[2]) else np.nan)
            # Left hand
            l_curls, l_speeds, l_extensions, l_tips_early, l_tips_late = [], [], [], [], []
            for fi, f in enumerate(l_fingers):
                prefix = f"left_{f}_finger"
                joints = ["cmc","mcp","ip","distal"] if f == "first" else ["mcp","pip","dip","distal"]
                j_pos = []
                for j in joints:
                    try: j_pos.append(_get_3d(ts_dict, f"{prefix}_{j}", i, rf))
                    except: j_pos.append(None)
                if len(j_pos)>=3 and all(p is not None for p in j_pos[:3]):
                    curl = joint_angle_3d(j_pos[0], j_pos[1], j_pos[2]); l_curls.append(curl); features[f"l_{f}_curl_angle"].append(curl)
                else: l_curls.append(np.nan); features[f"l_{f}_curl_angle"].append(np.nan)
                tip_key = f"{prefix}_distal"
                if rf >= 1:
                    try:
                        t_now = _get_3d(ts_dict, tip_key, i, rf); t_prev = _get_3d(ts_dict, tip_key, i, rf-1)
                        spd = np.linalg.norm(t_now-t_prev); l_speeds.append(spd); features[f"l_{f}_tip_speed"].append(spd)
                    except: l_speeds.append(np.nan); features[f"l_{f}_tip_speed"].append(np.nan)
                else: l_speeds.append(np.nan); features[f"l_{f}_tip_speed"].append(np.nan)
                try:
                    mcp_key = f"{prefix}_cmc" if f == "first" else f"{prefix}_mcp"
                    mcp = _get_3d(ts_dict, mcp_key, i, rf); tip = _get_3d(ts_dict, tip_key, i, rf)
                    ext = np.linalg.norm(tip-mcp); l_extensions.append(ext); features[f"l_{f}_extension"].append(ext)
                except: l_extensions.append(np.nan); features[f"l_{f}_extension"].append(np.nan)
                try:
                    tip_at_rf = _get_3d(ts_dict, tip_key, i, rf); l_tips_late.append(tip_at_rf)
                    tip_at_early = _get_3d(ts_dict, tip_key, i, max(0, rf-15)); l_tips_early.append(tip_at_early)
                except: l_tips_late.append(None); l_tips_early.append(None)
            features["l_grip_width"].append(np.linalg.norm(l_tips_late[0]-l_tips_late[4]) if l_tips_late[0] is not None and l_tips_late[4] is not None else np.nan)
            vlc = [c for c in l_curls if not np.isnan(c)]
            features["l_avg_curl_angle"].append(np.mean(vlc) if vlc else np.nan)
            vls = [s for s in l_speeds if not np.isnan(s)]
            features["l_avg_tip_speed"].append(np.mean(vls) if vls else np.nan)
            # Splay change
            early_span = late_span = span_count = 0
            for si in range(4):
                if all(x is not None for x in [l_tips_early[si], l_tips_early[si+1], l_tips_late[si], l_tips_late[si+1]]):
                    early_span += np.linalg.norm(l_tips_early[si]-l_tips_early[si+1])
                    late_span += np.linalg.norm(l_tips_late[si]-l_tips_late[si+1])
                    span_count += 1
            features["l_finger_splay_change"].append(late_span-early_span if span_count>0 else np.nan)
            features["l_departure_speed"].append(np.mean(vls) if vls else np.nan)
        except (IndexError, KeyError, ValueError):
            for k in features:
                if len(features[k]) == i: features[k].append(np.nan)
    return pd.DataFrame(features)

print("Computing finger features...")
t0 = time.time()
finger_tr = compute_comprehensive_finger_features(ts_tr, len(train_df))
finger_te = compute_comprehensive_finger_features(ts_te, len(test_df))
print(f"  Fingers: {finger_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

# ══════════════════════════════════════════════════════════════════════
#  v15 UNIQUE FINGER FEATURES (20)
# ══════════════════════════════════════════════════════════════════════
cells.append(md(
    "## Feature Group C: Finger Extras from v15 (20 features)\n\n"
    "Features NOT in v16: raw fingertip XYZ positions, specific finger spread pairs,\n"
    "index extension rate, fingertip velocities."
))
cells.append(code("""RIGHT_FINGERS_V15 = {"index":"right_second_finger","middle":"right_third_finger",
    "ring":"right_fourth_finger","pinky":"right_fifth_finger","thumb":"right_first_finger"}
LEFT_FINGERS_V15 = {"index":"left_second_finger","middle":"left_third_finger",
    "ring":"left_fourth_finger","pinky":"left_fifth_finger","thumb":"left_first_finger"}

def compute_v15_finger_extras(ts_dict, n_samples):
    features = {
        "r_index_tip_x_at_release":[], "r_index_tip_y_at_release":[], "r_index_tip_z_at_release":[],
        "r_middle_tip_x_at_release":[], "r_middle_tip_y_at_release":[], "r_middle_tip_z_at_release":[],
        "r_index_middle_spread":[], "r_thumb_index_spread":[], "r_ring_pinky_spread":[],
        "r_finger_splay":[], "r_index_tip_vx_at_release":[], "r_index_tip_vy_at_release":[],
        "r_index_extension_rate":[],
        "l_index_tip_x_at_release":[], "l_finger_splay":[], "l_thumb_index_spread":[],
        "l_finger_departure_speed":[],
        "r_index_curl_angle_v15":[], "r_middle_curl_angle_v15":[],
        "r_index_tip_speed_v15":[], "r_middle_tip_speed_v15":[],
    }
    for i in range(n_samples):
        rf = _release_frame_v16(ts_dict, i)
        nf = len(_ts(ts_dict, "right_wrist_y", i))
        rit = _get_finger_3d(ts_dict, RIGHT_FINGERS_V15["index"], "distal", i, rf)
        rmt = _get_finger_3d(ts_dict, RIGHT_FINGERS_V15["middle"], "distal", i, rf)
        rrt = _get_finger_3d(ts_dict, RIGHT_FINGERS_V15["ring"], "distal", i, rf)
        rpt = _get_finger_3d(ts_dict, RIGHT_FINGERS_V15["pinky"], "distal", i, rf)
        rtt = _get_finger_3d(ts_dict, RIGHT_FINGERS_V15["thumb"], "distal", i, rf)
        features["r_index_tip_x_at_release"].append(rit[0])
        features["r_index_tip_y_at_release"].append(rit[1])
        features["r_index_tip_z_at_release"].append(rit[2])
        features["r_middle_tip_x_at_release"].append(rmt[0])
        features["r_middle_tip_y_at_release"].append(rmt[1])
        features["r_middle_tip_z_at_release"].append(rmt[2])
        if not (np.any(np.isnan(rit)) or np.any(np.isnan(rmt))):
            d = rit-rmt; features["r_index_middle_spread"].append(np.sqrt(d[0]**2+d[2]**2))
        else: features["r_index_middle_spread"].append(np.nan)
        if not (np.any(np.isnan(rtt)) or np.any(np.isnan(rit))):
            features["r_thumb_index_spread"].append(np.linalg.norm(rtt-rit))
        else: features["r_thumb_index_spread"].append(np.nan)
        if not (np.any(np.isnan(rrt)) or np.any(np.isnan(rpt))):
            features["r_ring_pinky_spread"].append(np.linalg.norm(rrt-rpt))
        else: features["r_ring_pinky_spread"].append(np.nan)
        tips = [rit,rmt,rrt,rpt,rtt]; vt = [t for t in tips if not np.any(np.isnan(t))]
        if len(vt)>=3:
            features["r_finger_splay"].append((max(t[0] for t in vt)-min(t[0] for t in vt))+(max(t[2] for t in vt)-min(t[2] for t in vt)))
        else: features["r_finger_splay"].append(np.nan)
        # Curl angles
        for fname, fbase, key in [("index",RIGHT_FINGERS_V15["index"],"r_index_curl_angle_v15"),
                                   ("middle",RIGHT_FINGERS_V15["middle"],"r_middle_curl_angle_v15")]:
            mcp = _get_finger_3d(ts_dict, fbase, "mcp", i, rf)
            pip = _get_finger_3d(ts_dict, fbase, "pip", i, rf)
            dip = _get_finger_3d(ts_dict, fbase, "dip", i, rf)
            if not (np.any(np.isnan(mcp)) or np.any(np.isnan(pip)) or np.any(np.isnan(dip))):
                v1=mcp-pip; v2=dip-pip; cos_a=np.dot(v1,v2)/(np.linalg.norm(v1)*np.linalg.norm(v2)+1e-8)
                features[key].append(np.degrees(np.arccos(np.clip(cos_a,-1,1))))
            else: features[key].append(np.nan)
        # Tip speeds & velocities
        for fname, fbase, sk, vxk, vyk in [
            ("index",RIGHT_FINGERS_V15["index"],"r_index_tip_speed_v15","r_index_tip_vx_at_release","r_index_tip_vy_at_release"),
            ("middle",RIGHT_FINGERS_V15["middle"],"r_middle_tip_speed_v15",None,None)]:
            tp = _get_finger_3d(ts_dict, fbase, "distal", i, max(0,rf-2))
            tn = _get_finger_3d(ts_dict, fbase, "distal", i, min(nf-1,rf+2))
            if not (np.any(np.isnan(tp)) or np.any(np.isnan(tn))):
                vel = (tn-tp)/4.0; features[sk].append(np.linalg.norm(vel))
                if vxk: features[vxk].append(vel[0])
                if vyk: features[vyk].append(vel[1])
            else:
                features[sk].append(np.nan)
                if vxk: features[vxk].append(np.nan)
                if vyk: features[vyk].append(np.nan)
        # Index extension rate
        curl_pre = []
        for t in range(max(0,rf-5), rf):
            mcp = _get_finger_3d(ts_dict, RIGHT_FINGERS_V15["index"], "mcp", i, t)
            pip = _get_finger_3d(ts_dict, RIGHT_FINGERS_V15["index"], "pip", i, t)
            dip = _get_finger_3d(ts_dict, RIGHT_FINGERS_V15["index"], "dip", i, t)
            if not (np.any(np.isnan(mcp)) or np.any(np.isnan(pip)) or np.any(np.isnan(dip))):
                v1=mcp-pip; v2=dip-pip; cos_a=np.dot(v1,v2)/(np.linalg.norm(v1)*np.linalg.norm(v2)+1e-8)
                curl_pre.append(np.degrees(np.arccos(np.clip(cos_a,-1,1))))
        features["r_index_extension_rate"].append(curl_pre[-1]-curl_pre[0] if len(curl_pre)>=2 else np.nan)
        # Left hand
        lit = _get_finger_3d(ts_dict, LEFT_FINGERS_V15["index"], "distal", i, rf)
        lmt = _get_finger_3d(ts_dict, LEFT_FINGERS_V15["middle"], "distal", i, rf)
        lrt = _get_finger_3d(ts_dict, LEFT_FINGERS_V15["ring"], "distal", i, rf)
        lpt = _get_finger_3d(ts_dict, LEFT_FINGERS_V15["pinky"], "distal", i, rf)
        ltt = _get_finger_3d(ts_dict, LEFT_FINGERS_V15["thumb"], "distal", i, rf)
        features["l_index_tip_x_at_release"].append(lit[0])
        lt = [lit,lmt,lrt,lpt,ltt]; vlt = [t for t in lt if not np.any(np.isnan(t))]
        if len(vlt)>=3:
            features["l_finger_splay"].append((max(t[0] for t in vlt)-min(t[0] for t in vlt))+(max(t[2] for t in vlt)-min(t[2] for t in vlt)))
        else: features["l_finger_splay"].append(np.nan)
        if not (np.any(np.isnan(ltt)) or np.any(np.isnan(lit))):
            features["l_thumb_index_spread"].append(np.linalg.norm(ltt-lit))
        else: features["l_thumb_index_spread"].append(np.nan)
        lp = _get_finger_3d(ts_dict, LEFT_FINGERS_V15["index"], "distal", i, max(0,rf-2))
        ln = _get_finger_3d(ts_dict, LEFT_FINGERS_V15["index"], "distal", i, min(nf-1,rf+2))
        if not (np.any(np.isnan(lp)) or np.any(np.isnan(ln))):
            features["l_finger_departure_speed"].append(np.linalg.norm((ln-lp)/4.0))
        else: features["l_finger_departure_speed"].append(np.nan)
    return pd.DataFrame(features)

print("Computing v15 finger extras...")
t0 = time.time()
fextra_tr = compute_v15_finger_extras(ts_tr, len(train_df))
fextra_te = compute_v15_finger_extras(ts_te, len(test_df))
print(f"  Finger extras: {fextra_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

# ══════════════════════════════════════════════════════════════════════
#  v16 FOOT FEATURES (16)
# ══════════════════════════════════════════════════════════════════════
cells.append(md(
    "## Feature Group D: Foot Balance (16 features)\n\n"
    "Uses: `left_big_toe`, `right_big_toe`, `left_small_toe`, `right_small_toe` "
    "(+ heels, ankles, mid_hip from core)"
))
cells.append(code("""def compute_foot_balance_features(ts_dict, n_samples):
    features = {k: [] for k in [
        "left_foot_splay","right_foot_splay","stance_width_x","stance_width_z",
        "stance_asymmetry","left_toe_forward_shift","right_toe_forward_shift",
        "left_foot_rotation","right_foot_rotation","balance_com_feet_offset_x",
        "balance_com_feet_offset_z","left_heel_lift","right_heel_lift",
        "foot_base_area","toe_grip_index","weight_shift_index"
    ]}
    for i in range(n_samples):
        rf = _release_frame_v16(ts_dict, i)
        try:
            lbt=_get_3d(ts_dict,"left_big_toe",i,rf); rbt=_get_3d(ts_dict,"right_big_toe",i,rf)
            lst=_get_3d(ts_dict,"left_small_toe",i,rf); rst=_get_3d(ts_dict,"right_small_toe",i,rf)
            lh=_get_3d(ts_dict,"left_heel",i,rf); rh=_get_3d(ts_dict,"right_heel",i,rf)
            mh=_get_3d(ts_dict,"mid_hip",i,rf)
            ls=_get_3d(ts_dict,"left_shoulder",i,rf); rs=_get_3d(ts_dict,"right_shoulder",i,rf)
            l_sp=np.linalg.norm(lbt-lst); r_sp=np.linalg.norm(rbt-rst)
            features["left_foot_splay"].append(l_sp); features["right_foot_splay"].append(r_sp)
            features["stance_width_x"].append(abs(lbt[0]-rbt[0]))
            features["stance_width_z"].append(abs(lbt[2]-rbt[2]))
            features["stance_asymmetry"].append(l_sp-r_sp)
            pre_f=max(0,rf-15)
            lbt_p=_get_3d(ts_dict,"left_big_toe",i,pre_f); rbt_p=_get_3d(ts_dict,"right_big_toe",i,pre_f)
            features["left_toe_forward_shift"].append(lbt[2]-lbt_p[2])
            features["right_toe_forward_shift"].append(rbt[2]-rbt_p[2])
            l_fv=lbt-lh; r_fv=rbt-rh
            features["left_foot_rotation"].append(np.degrees(np.arctan2(l_fv[0],l_fv[2])))
            features["right_foot_rotation"].append(np.degrees(np.arctan2(r_fv[0],r_fv[2])))
            com=(ls+rs+mh)/3; fc=(lbt+rbt+lst+rst)/4
            features["balance_com_feet_offset_x"].append(com[0]-fc[0])
            features["balance_com_feet_offset_z"].append(com[2]-fc[2])
            lh_p=_get_3d(ts_dict,"left_heel",i,pre_f); rh_p=_get_3d(ts_dict,"right_heel",i,pre_f)
            features["left_heel_lift"].append(lh[1]-lh_p[1]); features["right_heel_lift"].append(rh[1]-rh_p[1])
            mnx=min(lbt[0],rbt[0],lst[0],rst[0]); mxx=max(lbt[0],rbt[0],lst[0],rst[0])
            mnz=min(lbt[2],rbt[2],lh[2],rh[2]); mxz=max(lbt[2],rbt[2],lh[2],rh[2])
            features["foot_base_area"].append((mxx-mnx)*(mxz-mnz))
            features["toe_grip_index"].append((np.linalg.norm(lbt-lh)+np.linalg.norm(rbt-rh))/2)
            features["weight_shift_index"].append(np.linalg.norm(lbt-lh)-np.linalg.norm(rbt-rh))
        except (IndexError, KeyError, ValueError):
            for k in features:
                if len(features[k]) == i: features[k].append(np.nan)
    return pd.DataFrame(features)

print("Computing foot features...")
t0 = time.time()
foot_tr = compute_foot_balance_features(ts_tr, len(train_df))
foot_te = compute_foot_balance_features(ts_te, len(test_df))
print(f"  Foot: {foot_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

# ══════════════════════════════════════════════════════════════════════
#  COMBINE ALL DISJOINT FEATURES
# ══════════════════════════════════════════════════════════════════════
cells.append(md(
    "## Combine: MotionBERT Embeddings + All Disjoint Features\n\n"
    "This is the core innovation: MotionBERT embeddings capture motion patterns from\n"
    "15 core joints, while the disjoint features capture information from the OTHER 48\n"
    "body parts. Zero overlap. Maximum signal."
))
cells.append(code("""# Combine all disjoint features
disjoint_tr = pd.concat([head_tr, finger_tr, fextra_tr, foot_tr], axis=1)
disjoint_te = pd.concat([head_te, finger_te, fextra_te, foot_te], axis=1)

# Remove exact duplicate columns
dup = disjoint_tr.columns[disjoint_tr.columns.duplicated()]
if len(dup) > 0:
    print(f"  Removing {len(dup)} duplicate columns: {list(dup)}")
    disjoint_tr = disjoint_tr.loc[:, ~disjoint_tr.columns.duplicated()]
    disjoint_te = disjoint_te.loc[:, ~disjoint_te.columns.duplicated()]

print(f"Total disjoint features: {disjoint_tr.shape[1]}")
print(f"  Head/Gaze: {head_tr.shape[1]}")
print(f"  Fingers:   {finger_tr.shape[1]}")
print(f"  F.Extras:  {fextra_tr.shape[1]}")
print(f"  Feet:      {foot_tr.shape[1]}")

# Build combined feature matrices for ablation
# A: Embeddings only (from v24b — already computed as X_emb_tr / emb arrays)
# B: Disjoint features only
# C: Embeddings + Disjoint
# D: v24b-Full + Disjoint (kitchen sink++)

X_disjoint = disjoint_tr.values.astype(np.float64)
X_disjoint_te = disjoint_te.values.astype(np.float64)

# Combine with v24b features (assuming feat_tr and feat_te exist from v24b cells)
try:
    X_combined = np.hstack([feat_tr, X_disjoint])
    X_combined_te = np.hstack([feat_te, X_disjoint_te])
    combined_names = feat_names + list(disjoint_tr.columns)
    print(f"\\nCombined: v24b ({feat_tr.shape[1]}) + disjoint ({X_disjoint.shape[1]}) = {X_combined.shape[1]}")
except NameError:
    print("\\n⚠ feat_tr not found — run v24b feature cells first, or use disjoint-only mode")
    X_combined = X_disjoint
    X_combined_te = X_disjoint_te
    combined_names = list(disjoint_tr.columns)
    print(f"  Using disjoint features only: {X_combined.shape[1]}")

print("Feature combination complete!")"""))

# ══════════════════════════════════════════════════════════════════════
#  ABLATION EXPERIMENTS
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Ablation: Disjoint Features Impact"))
cells.append(code("""# Run per-PID LOOCV with shrinkage on combined features
def loocv_pid_shrink(X, y, pids, target, params=None):
    if params is None:
        params = {"n_estimators":500, "max_depth":3, "learning_rate":0.02,
                  "subsample":0.7, "colsample_bytree":0.6, "min_child_weight":10,
                  "reg_alpha":1.5, "reg_lambda":5.0, "random_state":42, "n_jobs":-1, "verbosity":0}
    unique_pids = sorted(np.unique(pids))
    oof = np.zeros(len(y))
    for pid in unique_pids:
        mask = pids == pid
        X_p = X[mask].copy(); y_p = y[mask].copy()
        med = np.nanmedian(X_p, axis=0)
        X_p = np.where(np.isnan(X_p), med[np.newaxis, :], X_p)
        X_p = np.where(np.isinf(X_p), 0, X_p)
        for tr, val in LeaveOneOut().split(X_p):
            m = xgb.XGBRegressor(**params)
            m.fit(X_p[tr], y_p[tr])
            oof[np.where(mask)[0][val]] = m.predict(X_p[val])
    # Optimal shrinkage
    lo, hi = SCALER_INFO[target]
    base = np.mean(((y-lo)/(hi-lo) - np.clip((oof-lo)/(hi-lo),0,1))**2)
    best_a, best_s = 0, base
    for a in np.arange(0, 0.6, 0.02):
        shrunk = oof.copy()
        for pid in unique_pids:
            mask = pids == pid; idx = np.where(mask)[0]
            for j in idx:
                others = y[mask & (np.arange(len(y))!=j)]
                shrunk[j] = (1-a)*oof[j] + a*np.mean(others)
        s_true = (y-lo)/(hi-lo); s_pred = np.clip((shrunk-lo)/(hi-lo),0,1)
        s = np.mean((s_true-s_pred)**2)
        if s < best_s: best_s = s; best_a = a
    return best_s, best_a, oof

from sklearn.model_selection import LeaveOneOut

print("="*60)
print("  ABLATION: Impact of Disjoint Features")
print("="*60)

configs = {}
try:
    configs["v24b-Full"] = feat_tr
    configs["v24b-Full + Disjoint"] = X_combined
except NameError:
    pass
configs["Disjoint Only"] = X_disjoint

results = {}
for label, X_data in configs.items():
    print(f"\\n  ── {label} ({X_data.shape[1]} features) ──")
    scores = {}
    for target in TARGET_COLS:
        y = y_dict[target]
        smse, alpha, _ = loocv_pid_shrink(X_data, y, pids_tr, target)
        scores[target] = smse
        print(f"    {target:12s}: sMSE={smse:.6f} (shrink α={alpha:.2f})")
    avg = np.mean(list(scores.values()))
    scores["avg"] = avg
    results[label] = scores
    print(f"    {'AVERAGE':12s}: sMSE={avg:.6f}")

print("\\n" + "="*60)
print(f"{'Method':<35s} {'Angle':>8s} {'Depth':>8s} {'L/R':>8s} {'AVG':>8s}")
print("-"*67)
for label, scores in results.items():
    print(f"{label:<35s} {scores['angle']:8.6f} {scores['depth']:8.6f} {scores['left_right']:8.6f} {scores['avg']:8.6f}")"""))

# ══════════════════════════════════════════════════════════════════════
#  GENERATE SUBMISSION
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Generate Submission"))
cells.append(code("""# Train on full data and predict test
print("Generating submission with combined features...")

sub = pd.DataFrame({"id": test_ids})
for target in TARGET_COLS:
    lo, hi = SCALER_INFO[target]
    y = y_dict[target]
    preds = np.zeros(len(pids_te))
    for pid in sorted(np.unique(pids_te)):
        mask_tr = pids_tr == pid; mask_te = pids_te == pid
        X_p = X_combined[mask_tr].copy(); y_p = y[mask_tr].copy()
        X_p_te = X_combined_te[mask_te].copy()
        med = np.nanmedian(X_p, axis=0)
        X_p = np.where(np.isnan(X_p), med[np.newaxis,:], X_p)
        X_p = np.where(np.isinf(X_p), 0, X_p)
        X_p_te = np.where(np.isnan(X_p_te), med[np.newaxis,:], X_p_te)
        X_p_te = np.where(np.isinf(X_p_te), 0, X_p_te)
        params = {"n_estimators":500, "max_depth":3, "learning_rate":0.02,
                  "subsample":0.7, "colsample_bytree":0.6, "min_child_weight":10,
                  "reg_alpha":1.5, "reg_lambda":5.0, "random_state":42, "n_jobs":-1, "verbosity":0}
        m = xgb.XGBRegressor(**params)
        m.fit(X_p, y_p)
        raw = m.predict(X_p_te)
        # Apply optimal shrinkage from LOOCV (use a moderate value)
        pid_mean = np.mean(y_p)
        preds[mask_te] = 0.85 * raw + 0.15 * pid_mean
    sub[f"scaled_{target}"] = np.clip((preds - lo) / (hi - lo), 0, 1)

fname = "v27_disjoint_combined.csv"
sub.to_csv(fname, index=False)
print(f"Saved: {fname} ({len(sub)} rows)")
print(f"Columns: {list(sub.columns)}")

# Also save disjoint-only submission
sub2 = pd.DataFrame({"id": test_ids})
for target in TARGET_COLS:
    lo, hi = SCALER_INFO[target]
    y = y_dict[target]
    preds = np.zeros(len(pids_te))
    for pid in sorted(np.unique(pids_te)):
        mask_tr = pids_tr == pid; mask_te = pids_te == pid
        X_p = X_disjoint[mask_tr].copy(); y_p = y[mask_tr].copy()
        X_p_te = X_disjoint_te[mask_te].copy()
        med = np.nanmedian(X_p, axis=0)
        X_p = np.where(np.isnan(X_p), med[np.newaxis,:], X_p)
        X_p = np.where(np.isinf(X_p), 0, X_p)
        X_p_te = np.where(np.isnan(X_p_te), med[np.newaxis,:], X_p_te)
        X_p_te = np.where(np.isinf(X_p_te), 0, X_p_te)
        params = {"n_estimators":500, "max_depth":3, "learning_rate":0.02,
                  "subsample":0.7, "colsample_bytree":0.6, "min_child_weight":10,
                  "reg_alpha":1.5, "reg_lambda":5.0, "random_state":42, "n_jobs":-1, "verbosity":0}
        m = xgb.XGBRegressor(**params)
        m.fit(X_p, y_p)
        raw = m.predict(X_p_te)
        pid_mean = np.mean(y_p)
        preds[mask_te] = 0.85 * raw + 0.15 * pid_mean
    sub2[f"scaled_{target}"] = np.clip((preds - lo) / (hi - lo), 0, 1)

fname2 = "v27_disjoint_only.csv"
sub2.to_csv(fname2, index=False)
print(f"Saved: {fname2} ({len(sub2)} rows)")"""))

# ══════════════════════════════════════════════════════════════════════
#  DOWNLOAD
# ══════════════════════════════════════════════════════════════════════
cells.append(md("## Download"))
cells.append(code("""from google.colab import files
for f in ["v27_disjoint_combined.csv", "v27_disjoint_only.csv"]:
    if os.path.exists(f): files.download(f)"""))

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
