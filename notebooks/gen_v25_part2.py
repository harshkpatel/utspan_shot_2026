"""Part 2: Blocks 6-12 (stability, guide hand, physics, head, fingers, feet, FDA/DTW/temporal)"""
# This file is imported by generate_v25_ultimate.py

def get_part2_cells(md, code):
    cells = []

    # ── Block 6: Stability + consistency + release window (22) ──
    cells.append(md("## Block 6: Stability, Consistency, Release Window (~31)"))
    cells.append(code("""def compute_stability_features(ts_dict, n_samples, pids):
    fn = ["head_var_x","head_var_y","head_var_z","shoulder_symmetry",
          "hip_lateral_sway","foot_spread","hip_stability","ankle_var","com_sway"]
    # Release window
    for ax in ["x","y","z"]:
        fn.append(f"rw_wrist_{ax}_delta")
    for m in ["rw_speed_at_release","rw_speed_pre3","rw_speed_post3",
              "rw_accel_at_release","rw_elbow_speed","rw_shoulder_speed",
              "rw_wrist_height_delta","rw_elbow_angle_delta","rw_trunk_lean_delta"]:
        fn.append(m)
    # Per-PID consistency
    for j in ["right_wrist","right_elbow"]:
        for m in ["speed_cv_pid","speed_std_pid","path_std_pid","rf_std_pid"]:
            fn.append(f"{j}_{m}")
    features = {k: [] for k in fn}
    # Pre-compute PID templates
    pid_data = {}
    for pid in np.unique(pids):
        mask = pids == pid
        idxs = np.where(mask)[0]
        pid_data[pid] = idxs
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(_ts(ts_dict, "right_wrist_y", i))
        try:
            pre_s, pre_e = max(0,rf-15), rf
            for joint, fn_prefix in [("nose","head"),("mid_hip","hip")]:
                for ax_i, ax in enumerate(["x","y","z"]):
                    arr = np.nan_to_num(_ts(ts_dict, f"{joint}_{ax}", i)[pre_s:pre_e])
                    if fn_prefix=="head": features[f"head_var_{ax}"].append(np.var(arr) if len(arr)>1 else 0)
            rs=_get_3d(ts_dict,"right_shoulder",i,rf); ls=_get_3d(ts_dict,"left_shoulder",i,rf)
            features["shoulder_symmetry"].append(abs(rs[1]-ls[1]))
            hip_arr = np.nan_to_num(_ts(ts_dict,"mid_hip_x",i)[pre_s:pre_e])
            features["hip_lateral_sway"].append(np.std(hip_arr) if len(hip_arr)>1 else 0)
            la=_get_3d(ts_dict,"left_ankle",i,rf); ra=_get_3d(ts_dict,"right_ankle",i,rf)
            features["foot_spread"].append(np.linalg.norm(la-ra))
            hip_y = np.nan_to_num(_ts(ts_dict,"mid_hip_y",i)[pre_s:pre_e])
            features["hip_stability"].append(np.std(hip_y) if len(hip_y)>1 else 0)
            for ax in ["x","y","z"]:
                a_arr = np.nan_to_num(_ts(ts_dict,f"right_ankle_{ax}",i)[pre_s:pre_e])
                if ax=="x": features["ankle_var"].append(np.var(a_arr) if len(a_arr)>1 else 0)
            com_x = np.nan_to_num(_ts(ts_dict,"mid_hip_x",i))
            features["com_sway"].append(np.std(com_x[:rf]) if rf>5 else 0)
            # Release window
            rw = _get_3d(ts_dict,"right_wrist",i,rf)
            rw_pre = _get_3d(ts_dict,"right_wrist",i,max(0,rf-3))
            rw_post = _get_3d(ts_dict,"right_wrist",i,min(nf-1,rf+3))
            for ax_i, ax in enumerate(["x","y","z"]):
                features[f"rw_wrist_{ax}_delta"].append(rw_post[ax_i]-rw_pre[ax_i])
            sp = np.nan_to_num(_speed_3d(ts_dict,"right_wrist",i))
            rfi = min(rf, len(sp)-1)
            features["rw_speed_at_release"].append(sp[rfi])
            features["rw_speed_pre3"].append(np.mean(sp[max(0,rfi-3):rfi]) if rfi>0 else 0)
            features["rw_speed_post3"].append(np.mean(sp[rfi:min(len(sp),rfi+3)]))
            acc = np.abs(np.diff(sp))
            features["rw_accel_at_release"].append(acc[min(rfi,len(acc)-1)] if len(acc)>0 else 0)
            esp = np.nan_to_num(_speed_3d(ts_dict,"right_elbow",i))
            features["rw_elbow_speed"].append(esp[min(rf,len(esp)-1)])
            ssp = np.nan_to_num(_speed_3d(ts_dict,"right_shoulder",i))
            features["rw_shoulder_speed"].append(ssp[min(rf,len(ssp)-1)])
            features["rw_wrist_height_delta"].append(rw_post[1]-rw_pre[1])
            ea_rf = joint_angle_3d(_get_3d(ts_dict,"right_shoulder",i,rf),_get_3d(ts_dict,"right_elbow",i,rf),rw)
            ea_pre = joint_angle_3d(_get_3d(ts_dict,"right_shoulder",i,max(0,rf-5)),_get_3d(ts_dict,"right_elbow",i,max(0,rf-5)),rw_pre)
            features["rw_elbow_angle_delta"].append(ea_rf-ea_pre)
            nk=_get_3d(ts_dict,"neck",i,rf); mh=_get_3d(ts_dict,"mid_hip",i,rf)
            nk_pre=_get_3d(ts_dict,"neck",i,max(0,rf-5)); mh_pre=_get_3d(ts_dict,"mid_hip",i,max(0,rf-5))
            features["rw_trunk_lean_delta"].append((nk[2]-mh[2])-(nk_pre[2]-mh_pre[2]))
            # Per-PID consistency
            pid = pids[i]
            pid_idxs = pid_data[pid]
            for j in ["right_wrist","right_elbow"]:
                speeds_at_rf = []
                paths = []
                rfs = []
                for idx in pid_idxs:
                    sp_j = np.nan_to_num(_speed_3d(ts_dict,j,idx))
                    rf_j = _release_frame(ts_dict,idx)
                    speeds_at_rf.append(sp_j[min(rf_j,len(sp_j)-1)])
                    paths.append(np.sum(sp_j))
                    rfs.append(rf_j)
                features[f"{j}_speed_cv_pid"].append(np.std(speeds_at_rf)/(np.mean(speeds_at_rf)+1e-9))
                features[f"{j}_speed_std_pid"].append(np.std(speeds_at_rf))
                features[f"{j}_path_std_pid"].append(np.std(paths))
                features[f"{j}_rf_std_pid"].append(np.std(rfs))
        except:
            for k in fn:
                if len(features[k])==i: features[k].append(np.nan)
    return pd.DataFrame(features)

t0 = time.time()
stab_tr = compute_stability_features(ts_tr, n_train, pids_tr)
stab_te = compute_stability_features(ts_te, n_test, pids_te)
print(f"Block 6 (Stability): {stab_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

    # ── Block 7: Guide hand + trunk + shot plane (17) ──
    cells.append(md("## Block 7: Guide Hand, Trunk, Shot Plane (~17)"))
    cells.append(code("""def compute_guide_trunk_plane(ts_dict, n_samples):
    fn = ["guide_separation_speed","guide_lateral_push","guide_height_diff",
          "guide_timing","guide_separation_dist","guide_wrist_angle",
          "guide_elbow_angle","guide_departure_speed",
          "trunk_lean_fwd","trunk_lean_lateral","trunk_rotation","trunk_lean_change",
          "trunk_angular_vel",
          "shot_plane_alignment","shot_plane_consistency","arm_plane_deviation",
          "elbow_wrist_rim_plane_angle"]
    features = {k: [] for k in fn}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(_ts(ts_dict,"right_wrist_y",i))
        try:
            lw=_get_3d(ts_dict,"left_wrist",i,rf); rw=_get_3d(ts_dict,"right_wrist",i,rf)
            lw_pre=_get_3d(ts_dict,"left_wrist",i,max(0,rf-10)); rw_pre=_get_3d(ts_dict,"right_wrist",i,max(0,rf-10))
            features["guide_separation_dist"].append(np.linalg.norm(lw-rw))
            sep_speed = np.linalg.norm(lw-rw) - np.linalg.norm(lw_pre-rw_pre)
            features["guide_separation_speed"].append(sep_speed/10.0)
            features["guide_lateral_push"].append(lw[2]-rw[2])
            features["guide_height_diff"].append(lw[1]-rw[1])
            lw_sp = np.nan_to_num(_speed_3d(ts_dict,"left_wrist",i)); rw_sp = np.nan_to_num(_speed_3d(ts_dict,"right_wrist",i))
            lw_peak = np.argmax(lw_sp[int(len(lw_sp)*0.3):int(len(lw_sp)*0.85)]) + int(len(lw_sp)*0.3)
            rw_peak = np.argmax(rw_sp[int(len(rw_sp)*0.3):int(len(rw_sp)*0.85)]) + int(len(rw_sp)*0.3)
            features["guide_timing"].append((lw_peak-rw_peak)*DT)
            le=_get_3d(ts_dict,"left_elbow",i,rf); ls=_get_3d(ts_dict,"left_shoulder",i,rf)
            features["guide_wrist_angle"].append(joint_angle_3d(le,lw,rw))
            features["guide_elbow_angle"].append(joint_angle_3d(ls,le,lw))
            lw_post = _get_3d(ts_dict,"left_wrist",i,min(nf-1,rf+5))
            features["guide_departure_speed"].append(np.linalg.norm(lw_post-lw)/5.0)
            # Trunk
            nk=_get_3d(ts_dict,"neck",i,rf); mh=_get_3d(ts_dict,"mid_hip",i,rf)
            rs=_get_3d(ts_dict,"right_shoulder",i,rf)
            features["trunk_lean_fwd"].append(nk[2]-mh[2])
            features["trunk_lean_lateral"].append(nk[0]-mh[0])
            rh=_get_3d(ts_dict,"right_hip",i,rf); lh=_get_3d(ts_dict,"left_hip",i,rf)
            sh_vec=rs-ls; hp_vec=rh-lh
            cos_rot = np.dot(sh_vec[[0,2]], hp_vec[[0,2]])/(np.linalg.norm(sh_vec[[0,2]])*np.linalg.norm(hp_vec[[0,2]])+1e-9)
            features["trunk_rotation"].append(np.degrees(np.arccos(np.clip(cos_rot,-1,1))))
            nk_pre=_get_3d(ts_dict,"neck",i,max(0,rf-10)); mh_pre=_get_3d(ts_dict,"mid_hip",i,max(0,rf-10))
            features["trunk_lean_change"].append((nk[2]-mh[2])-(nk_pre[2]-mh_pre[2]))
            features["trunk_angular_vel"].append(abs((nk[2]-mh[2])-(nk_pre[2]-mh_pre[2]))/(10*DT))
            # Shot plane
            re=_get_3d(ts_dict,"right_elbow",i,rf)
            v1=re-rs; v2=rw-re
            pn = np.cross(v1,v2); pnn = np.linalg.norm(pn)
            if pnn > 0.01:
                pn = pn/pnn; rim_vec = RIM_CENTER-rw
                features["shot_plane_alignment"].append(abs(np.dot(rim_vec/(np.linalg.norm(rim_vec)+1e-9), pn)))
                features["arm_plane_deviation"].append(abs(np.dot(rim_vec, pn)))
            else:
                features["shot_plane_alignment"].append(np.nan)
                features["arm_plane_deviation"].append(np.nan)
            # Plane consistency
            norms = []
            for t in range(max(0,rf-8), min(nf-1,rf+3)):
                s_t=_get_3d(ts_dict,"right_shoulder",i,t); e_t=_get_3d(ts_dict,"right_elbow",i,t); w_t=_get_3d(ts_dict,"right_wrist",i,t)
                pn_t = np.cross(e_t-s_t, w_t-e_t)
                n_t = np.linalg.norm(pn_t)
                if n_t>0.01: norms.append(pn_t/n_t)
            if len(norms)>2:
                angs = [np.degrees(np.arccos(np.clip(np.dot(norms[k],norms[k-1]),-1,1))) for k in range(1,len(norms))]
                features["shot_plane_consistency"].append(np.mean(angs))
            else: features["shot_plane_consistency"].append(np.nan)
            features["elbow_wrist_rim_plane_angle"].append(np.degrees(np.arctan2(v2[2],v2[0])))
        except:
            for k in fn:
                if len(features[k])==i: features[k].append(np.nan)
    return pd.DataFrame(features)

t0 = time.time()
guide_tr = compute_guide_trunk_plane(ts_tr, n_train)
guide_te = compute_guide_trunk_plane(ts_te, n_test)
print(f"Block 7 (Guide/Trunk/Plane): {guide_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

    # ── Block 8: Wrist snap + follow-through + CoM (16) ──
    cells.append(md("## Block 8: Wrist Snap, Follow-Through, CoM (~16)"))
    cells.append(code("""def compute_snap_ft_com(ts_dict, n_samples):
    fn = ["wrist_snap_angular_vel","forearm_angle_at_release","wrist_snap_timing",
          "wrist_height_post5",
          "ft_wrist_height_gain","ft_wrist_lateral_drift","ft_elbow_ext",
          "ft_duration_proxy","ft_speed_decay","ft_curvature",
          "com_y_at_release","com_velocity_y","com_sway_pre","com_height_change",
          "com_x_offset","com_forward_lean"]
    features = {k: [] for k in fn}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(_ts(ts_dict,"right_wrist_y",i))
        try:
            rw=_get_3d(ts_dict,"right_wrist",i,rf); re=_get_3d(ts_dict,"right_elbow",i,rf)
            rs=_get_3d(ts_dict,"right_shoulder",i,rf)
            rw_pre=_get_3d(ts_dict,"right_wrist",i,max(0,rf-3))
            v_now=rw-re; v_pre=rw_pre-_get_3d(ts_dict,"right_elbow",i,max(0,rf-3))
            n1=np.linalg.norm(v_now); n2=np.linalg.norm(v_pre)
            if n1>0.01 and n2>0.01:
                cos_a = np.dot(v_now,v_pre)/(n1*n2)
                features["wrist_snap_angular_vel"].append(np.degrees(np.arccos(np.clip(cos_a,-1,1)))/(3*DT))
            else: features["wrist_snap_angular_vel"].append(0)
            fa = np.degrees(np.arctan2(v_now[1], np.sqrt(v_now[0]**2+v_now[2]**2)))
            features["forearm_angle_at_release"].append(fa)
            # Snap timing: when does max angular velocity occur?
            ang_vels = []
            for t in range(max(1,rf-10), min(nf-1,rf+5)):
                vt=_get_3d(ts_dict,"right_wrist",i,t)-_get_3d(ts_dict,"right_elbow",i,t)
                vt_pre=_get_3d(ts_dict,"right_wrist",i,t-1)-_get_3d(ts_dict,"right_elbow",i,t-1)
                n1t=np.linalg.norm(vt); n2t=np.linalg.norm(vt_pre)
                if n1t>0.01 and n2t>0.01:
                    ang_vels.append(np.degrees(np.arccos(np.clip(np.dot(vt,vt_pre)/(n1t*n2t),-1,1))))
                else: ang_vels.append(0)
            features["wrist_snap_timing"].append((np.argmax(ang_vels)-10)*DT if ang_vels else 0)
            rw_post5=_get_3d(ts_dict,"right_wrist",i,min(nf-1,rf+5))
            features["wrist_height_post5"].append(rw_post5[1]-rw[1])
            # Follow-through
            ft_end = min(rf+15,nf-1)
            rw_ft=_get_3d(ts_dict,"right_wrist",i,ft_end)
            features["ft_wrist_height_gain"].append(rw_ft[1]-rw[1])
            features["ft_wrist_lateral_drift"].append(rw_ft[2]-rw[2])
            re_ft=_get_3d(ts_dict,"right_elbow",i,ft_end)
            features["ft_elbow_ext"].append(joint_angle_3d(rs,re_ft,rw_ft)-joint_angle_3d(rs,re,rw))
            features["ft_duration_proxy"].append((ft_end-rf)*DT)
            sp = np.nan_to_num(_speed_3d(ts_dict,"right_wrist",i))
            sp_ft = sp[min(rf,len(sp)-1):min(ft_end,len(sp))]
            features["ft_speed_decay"].append(sp_ft[-1]/(sp_ft[0]+1e-9) if len(sp_ft)>1 else 1)
            wx=np.nan_to_num(_ts(ts_dict,"right_wrist_x",i)[rf:ft_end])
            wy=np.nan_to_num(_ts(ts_dict,"right_wrist_y",i)[rf:ft_end])
            wz=np.nan_to_num(_ts(ts_dict,"right_wrist_z",i)[rf:ft_end])
            if len(wx)>3:
                dx=np.diff(wx);dy=np.diff(wy);dz=np.diff(wz)
                ddx=np.diff(dx);ddy=np.diff(dy);ddz=np.diff(dz)
                sp_ft2=np.sqrt(dx**2+dy**2+dz**2)
                curv=np.mean(np.sqrt(ddx**2+ddy**2+ddz**2)/(sp_ft2[:-1]**2+1e-6))
                features["ft_curvature"].append(curv)
            else: features["ft_curvature"].append(0)
            # CoM
            mh=_get_3d(ts_dict,"mid_hip",i,rf); ls_=_get_3d(ts_dict,"left_shoulder",i,rf); nk=_get_3d(ts_dict,"neck",i,rf)
            com = 0.4*mh + 0.15*ls_ + 0.15*rs + 0.3*nk
            features["com_y_at_release"].append(com[1])
            mh_pre=_get_3d(ts_dict,"mid_hip",i,max(0,rf-3))
            com_pre = 0.4*mh_pre + 0.15*_get_3d(ts_dict,"left_shoulder",i,max(0,rf-3)) + 0.15*_get_3d(ts_dict,"right_shoulder",i,max(0,rf-3)) + 0.3*_get_3d(ts_dict,"neck",i,max(0,rf-3))
            features["com_velocity_y"].append((com[1]-com_pre[1])/(3*DT))
            mh_arr = np.nan_to_num(_ts(ts_dict,"mid_hip_x",i)[:rf])
            features["com_sway_pre"].append(np.std(mh_arr) if len(mh_arr)>2 else 0)
            mh_start=_get_3d(ts_dict,"mid_hip",i,5)
            features["com_height_change"].append(mh[1]-mh_start[1])
            features["com_x_offset"].append(com[0]-mh[0])
            features["com_forward_lean"].append(nk[2]-mh[2])
        except:
            for k in fn:
                if len(features[k])==i: features[k].append(np.nan)
    return pd.DataFrame(features)

t0 = time.time()
snap_tr = compute_snap_ft_com(ts_tr, n_train)
snap_te = compute_snap_ft_com(ts_te, n_test)
print(f"Block 8 (Snap/FT/CoM): {snap_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

    # ── Block 9: Body alignment (8) ──
    cells.append(md("## Block 9: Body Alignment (~8)"))
    cells.append(code("""def compute_alignment_features(ts_dict, n_samples):
    fn = ["midline_offset_x","midline_offset_z","shoulder_elbow_wrist_align",
          "vertical_stack_score","lateral_lean","shoulder_tilt",
          "hip_shoulder_offset","elbow_alignment_score"]
    features = {k: [] for k in fn}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        try:
            rs=_get_3d(ts_dict,"right_shoulder",i,rf); ls=_get_3d(ts_dict,"left_shoulder",i,rf)
            re=_get_3d(ts_dict,"right_elbow",i,rf); rw=_get_3d(ts_dict,"right_wrist",i,rf)
            rh=_get_3d(ts_dict,"right_hip",i,rf); lh=_get_3d(ts_dict,"left_hip",i,rf)
            mh=_get_3d(ts_dict,"mid_hip",i,rf); nk=_get_3d(ts_dict,"neck",i,rf)
            mid_sh = (rs+ls)/2; mid_hp = (rh+lh)/2
            features["midline_offset_x"].append(mid_sh[0]-mid_hp[0])
            features["midline_offset_z"].append(mid_sh[2]-mid_hp[2])
            arm_line = rw-rs; arm_len = np.linalg.norm(arm_line)
            se = re-rs; proj = np.dot(se, arm_line/(arm_len+1e-9))
            features["shoulder_elbow_wrist_align"].append(proj/arm_len if arm_len>0.01 else 0)
            vert = np.array([0,1,0])
            trunk = nk-mh; trunk_n = np.linalg.norm(trunk)
            features["vertical_stack_score"].append(abs(np.dot(trunk/(trunk_n+1e-9), vert)))
            features["lateral_lean"].append(nk[0]-mh[0])
            features["shoulder_tilt"].append(rs[1]-ls[1])
            features["hip_shoulder_offset"].append(np.linalg.norm((rs+ls)/2-(rh+lh)/2))
            # Elbow alignment: how close is elbow to shoulder-wrist line
            sw = rw-rs; se_vec = re-rs
            t_proj = np.dot(se_vec, sw)/(np.dot(sw,sw)+1e-9)
            closest = rs + t_proj*sw
            features["elbow_alignment_score"].append(np.linalg.norm(re-closest))
        except:
            for k in fn:
                if len(features[k])==i: features[k].append(np.nan)
    return pd.DataFrame(features)

t0 = time.time()
align_tr = compute_alignment_features(ts_tr, n_train)
align_te = compute_alignment_features(ts_te, n_test)
print(f"Block 9 (Alignment): {align_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

    return cells
