"""Part 4: Blocks 14-17 (FDA splines, DTW, temporal, H36M biomechanical) + new research features"""

def get_part4_cells(md, code):
    cells = []

    # ── Block 14: FDA Spline Features (47) — from v22b ──
    cells.append(md("## Block 14: FDA Spline Derivatives (~47)\n\nFunctional Data Analysis: cubic splines fit to joint trajectories around release"))
    cells.append(code("""def _fit_spline_and_derivatives(coords, t_release, window=15):
    T = len(coords)
    start = max(0, t_release - window)
    end = min(T, t_release + window)
    seg = coords[start:end]
    t = np.arange(len(seg))
    if len(seg) < 5: return 0, 0, 0, 0
    try:
        spl = UnivariateSpline(t, seg, s=0.5*len(seg), k=3)
        t_rel = t_release - start
        t_rel = np.clip(t_rel, t[0], t[-1])
        val = float(spl(t_rel))
        d1 = float(spl.derivative(n=1)(t_rel))
        d2 = float(spl.derivative(n=2)(t_rel))
        residuals = seg - spl(t)
        smoothness = np.std(residuals)
        return val, d1, d2, smoothness
    except: return 0, 0, 0, 0

def compute_fda_features(ts_dict, n_samples):
    joints = ["right_wrist","right_elbow","right_shoulder","left_wrist","right_knee"]
    fn = []
    for j in joints:
        for ax in ["x","y","z"]:
            for d in ["val","d1","d2","smooth"]:
                fn.append(f"fda_{j}_{ax}_{d}")
    # Cross-joint
    fn.extend(["fda_wrist_elbow_d1_ratio_y","fda_elbow_shoulder_d1_ratio_y"])
    features = {k: [] for k in fn}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        for j in joints:
            for ax in ["x","y","z"]:
                arr = np.nan_to_num(_ts(ts_dict, f"{j}_{ax}", i))
                val, d1, d2, sm = _fit_spline_and_derivatives(arr, rf)
                features[f"fda_{j}_{ax}_val"].append(val)
                features[f"fda_{j}_{ax}_d1"].append(d1)
                features[f"fda_{j}_{ax}_d2"].append(d2)
                features[f"fda_{j}_{ax}_smooth"].append(sm)
        wd1 = features["fda_right_wrist_y_d1"][-1]
        ed1 = features["fda_right_elbow_y_d1"][-1]
        sd1 = features["fda_right_shoulder_y_d1"][-1]
        features["fda_wrist_elbow_d1_ratio_y"].append(wd1/(ed1+1e-9))
        features["fda_elbow_shoulder_d1_ratio_y"].append(ed1/(sd1+1e-9))
    return pd.DataFrame(features)

t0 = time.time()
fda_tr = compute_fda_features(ts_tr, n_train)
fda_te = compute_fda_features(ts_te, n_test)
print(f"Block 14 (FDA): {fda_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

    # ── Block 15: DTW Consistency (17) — from v22b ──
    cells.append(md("## Block 15: DTW Consistency per-PID (~17)"))
    cells.append(code("""def compute_dtw_features(ts_dict, n_samples, pids):
    from dtaidistance import dtw as dtw_lib
    dtw_joints = ["right_wrist","right_elbow","right_shoulder","right_knee"]
    fn = []
    for j in dtw_joints:
        for ax in ["x","y","z"]:
            fn.append(f"dtw_{j}_{ax}_dev")
    fn.extend(["dtw_total_deviation","dtw_rank_in_pid",
               "dtw_wrist_y_dev","dtw_elbow_y_dev","dtw_shoulder_y_dev"])
    features = {k: [] for k in fn}
    # Build PID templates
    pid_templates = {}
    for pid in np.unique(pids):
        mask = pids == pid; idxs = np.where(mask)[0]
        templates = {}
        for j in dtw_joints:
            for ax in ["x","y","z"]:
                arrs = [np.nan_to_num(_ts(ts_dict,f"{j}_{ax}",idx)) for idx in idxs]
                min_len = min(len(a) for a in arrs)
                templates[f"{j}_{ax}"] = np.mean([a[:min_len] for a in arrs], axis=0)
        pid_templates[pid] = templates
    for i in range(n_samples):
        pid = pids[i]
        total_dev = 0; devs = {}
        for j in dtw_joints:
            for ax in ["x","y","z"]:
                arr = np.nan_to_num(_ts(ts_dict,f"{j}_{ax}",i))
                tmpl = pid_templates[pid][f"{j}_{ax}"]
                min_len = min(len(arr), len(tmpl))
                try: d = dtw_lib.distance(arr[:min_len].astype(np.double), tmpl[:min_len].astype(np.double))
                except: d = 0
                features[f"dtw_{j}_{ax}_dev"].append(d)
                devs[f"{j}_{ax}"] = d; total_dev += d
        features["dtw_total_deviation"].append(total_dev)
        # Rank within PID
        mask = pids == pid; idxs = np.where(mask)[0]
        all_devs = []
        for idx in idxs:
            arr = np.nan_to_num(_ts(ts_dict,"right_wrist_y",idx))
            tmpl = pid_templates[pid]["right_wrist_y"]
            ml = min(len(arr),len(tmpl))
            try: all_devs.append(dtw_lib.distance(arr[:ml].astype(np.double), tmpl[:ml].astype(np.double)))
            except: all_devs.append(0)
        rank = sorted(all_devs).index(devs.get("right_wrist_y",0)) if devs.get("right_wrist_y",0) in sorted(all_devs) else len(all_devs)//2
        features["dtw_rank_in_pid"].append(rank / (len(idxs)+1e-9))
        features["dtw_wrist_y_dev"].append(devs.get("right_wrist_y",0))
        features["dtw_elbow_y_dev"].append(devs.get("right_elbow_y",0))
        features["dtw_shoulder_y_dev"].append(devs.get("right_shoulder_y",0))
    return pd.DataFrame(features)

t0 = time.time()
dtw_tr = compute_dtw_features(ts_tr, n_train, pids_tr)
dtw_te = compute_dtw_features(ts_te, n_test, pids_te)
print(f"Block 15 (DTW): {dtw_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

    # ── Block 16: Temporal post-release (22) — from v22b ──
    cells.append(md("## Block 16: Temporal Post-Release (~22)"))
    cells.append(code("""def compute_temporal_features(ts_dict, n_samples):
    fn = []
    for j in ["right_wrist","right_elbow"]:
        for t_off in [3,5,10]:
            for ax in ["x","y","z"]:
                fn.append(f"post{t_off}_{j}_{ax}_change")
    fn.extend(["post_speed_decay_ratio","post_height_gain","post_lateral_drift_total","post_elbow_extension"])
    features = {k: [] for k in fn}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(_ts(ts_dict,"right_wrist_y",i))
        for j in ["right_wrist","right_elbow"]:
            pos_rf = _get_3d(ts_dict,j,i,rf)
            for t_off in [3,5,10]:
                pos_post = _get_3d(ts_dict,j,i,min(nf-1,rf+t_off))
                delta = pos_post - pos_rf
                for ax_i, ax in enumerate(["x","y","z"]):
                    features[f"post{t_off}_{j}_{ax}_change"].append(delta[ax_i])
        sp = np.nan_to_num(_speed_3d(ts_dict,"right_wrist",i))
        rfi = min(rf,len(sp)-1)
        sp_post = sp[rfi:min(len(sp),rfi+10)]
        features["post_speed_decay_ratio"].append(sp_post[-1]/(sp_post[0]+1e-9) if len(sp_post)>1 else 1)
        rw_rf = _get_3d(ts_dict,"right_wrist",i,rf)
        rw_10 = _get_3d(ts_dict,"right_wrist",i,min(nf-1,rf+10))
        features["post_height_gain"].append(rw_10[1]-rw_rf[1])
        features["post_lateral_drift_total"].append(rw_10[2]-rw_rf[2])
        re_rf = _get_3d(ts_dict,"right_elbow",i,rf); rs_rf = _get_3d(ts_dict,"right_shoulder",i,rf)
        re_10 = _get_3d(ts_dict,"right_elbow",i,min(nf-1,rf+10)); rs_10 = _get_3d(ts_dict,"right_shoulder",i,min(nf-1,rf+10))
        features["post_elbow_extension"].append(joint_angle_3d(rs_10,re_10,rw_10)-joint_angle_3d(rs_rf,re_rf,rw_rf))
    return pd.DataFrame(features)

t0 = time.time()
temp_tr = compute_temporal_features(ts_tr, n_train)
temp_te = compute_temporal_features(ts_te, n_test)
print(f"Block 16 (Temporal): {temp_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

    # ── Block 17: NEW Research Features (catch22 + SampEn + Wavelet + DFA) ──
    cells.append(md("## Block 17: NEW Research-Backed Features\n\ncatch22, Sample Entropy, Wavelet decomposition, DFA — applied to key joint trajectories"))
    cells.append(code("""import pycatch22

def compute_research_features(ts_dict, n_samples):
    research_joints = ["right_wrist", "right_elbow", "right_shoulder"]
    fn = []
    # catch22: 22 features per signal
    for j in research_joints:
        for ax in ["x","y","z"]:
            for ci in range(22):
                fn.append(f"c22_{j}_{ax}_{ci}")
    # Sample Entropy: 1 per signal
    for j in research_joints:
        for ax in ["x","y","z"]:
            fn.append(f"sampen_{j}_{ax}")
    # Wavelet energy: 4 levels per signal
    for j in research_joints:
        for ax in ["x","y","z"]:
            for level in range(4):
                fn.append(f"wavelet_{j}_{ax}_L{level}")
            fn.append(f"wavelet_{j}_{ax}_approx")
    # DFA: 1 per signal
    for j in research_joints:
        for ax in ["x","y","z"]:
            fn.append(f"dfa_{j}_{ax}")
    features = {k: [] for k in fn}
    print(f"  Computing {len(fn)} research features for {n_samples} samples...")
    for i in range(n_samples):
        if i % 50 == 0: print(f"    {i}/{n_samples}", end=" ", flush=True)
        for j in research_joints:
            for ax in ["x","y","z"]:
                arr = np.nan_to_num(_ts(ts_dict, f"{j}_{ax}", i), nan=0.0).astype(float)
                arr = arr[~np.isnan(arr)]
                if len(arr) < 10: arr = np.zeros(20)
                # catch22
                try:
                    c22 = pycatch22.catch22_all(arr.tolist())
                    for ci, val in enumerate(c22["values"]):
                        features[f"c22_{j}_{ax}_{ci}"].append(val if np.isfinite(val) else 0)
                except:
                    for ci in range(22): features[f"c22_{j}_{ax}_{ci}"].append(0)
                # Sample Entropy
                try:
                    import antropy
                    se = antropy.sample_entropy(arr, order=2)
                    features[f"sampen_{j}_{ax}"].append(se if np.isfinite(se) else 0)
                except: features[f"sampen_{j}_{ax}"].append(0)
                # Wavelet
                try:
                    import pywt
                    coeffs = pywt.wavedec(arr, 'db4', level=4)
                    for level in range(4):
                        if level+1 < len(coeffs):
                            features[f"wavelet_{j}_{ax}_L{level}"].append(np.sum(coeffs[level+1]**2))
                        else: features[f"wavelet_{j}_{ax}_L{level}"].append(0)
                    features[f"wavelet_{j}_{ax}_approx"].append(np.sum(coeffs[0]**2))
                except:
                    for level in range(4): features[f"wavelet_{j}_{ax}_L{level}"].append(0)
                    features[f"wavelet_{j}_{ax}_approx"].append(0)
                # DFA
                try:
                    import nolds
                    features[f"dfa_{j}_{ax}"].append(nolds.dfa(arr) if len(arr)>20 else 0.5)
                except: features[f"dfa_{j}_{ax}"].append(0.5)
    print()
    return pd.DataFrame(features)

t0 = time.time()
research_tr = compute_research_features(ts_tr, n_train)
research_te = compute_research_features(ts_te, n_test)
print(f"Block 17 (Research): {research_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

    return cells
