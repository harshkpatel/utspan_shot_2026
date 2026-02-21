"""Part 3: Blocks 10-13 (physics, head/gaze, fingers, feet)"""

def get_part3_cells(md, code):
    cells = []

    # ── Block 10: Physics/Projectile (41 features from v10) ──
    cells.append(md("## Block 10: Physics/Projectile Features (~41)\n\nLaunch mechanics, projectile estimates, wrist rotation/spin, shooting plane, body-rim alignment, smoothness, coordination timing, CoM, acceleration"))
    cells.append(code("""def compute_physics_features(ts_dict, n_samples):
    fn = ["launch_angle_deg","launch_speed","launch_vx","launch_vy","launch_vz",
          "launch_speed_horizontal","launch_speed_vertical","launch_angle_lateral","launch_elevation_angle",
          "proj_predicted_depth","proj_predicted_lr","proj_time_to_rim","proj_apex_height","proj_velocity_at_rim",
          "wrist_angular_vel_release","wrist_angular_vel_pre","thumb_pinky_rotation_rate",
          "shooting_plane_deviation","shooting_plane_consistency_v10","arm_plane_to_rim_angle",
          "followthru_curvature_v10","followthru_direction_change","followthru_height_gain_v10",
          "followthru_lateral_drift_v10","followthru_speed_decay_v10",
          "shoulder_rim_alignment","hip_rim_alignment","body_facing_angle","stance_width_z_v10",
          "wrist_jerk_at_release_v10","elbow_jerk_at_release",
          "velocity_smoothness_pre_release",
          "knee_elbow_velocity_lag","hip_shoulder_velocity_lag","elbow_wrist_velocity_lag",
          "com_x_at_release_v10","com_y_at_release_v10","com_z_at_release_v10","com_velocity_y_v10",
          "wrist_accel_at_release_v10","wrist_accel_max_pre_release","deceleration_after_release"]
    features = {k: [] for k in fn}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(_ts(ts_dict,"right_wrist_y",i))
        wx=np.nan_to_num(_ts(ts_dict,"right_wrist_x",i)); wy=np.nan_to_num(_ts(ts_dict,"right_wrist_y",i)); wz=np.nan_to_num(_ts(ts_dict,"right_wrist_z",i))
        vx=np.gradient(wx)*FPS; vy=np.gradient(wy)*FPS; vz=np.gradient(wz)*FPS
        ax_a=np.gradient(vx)*FPS; ay_a=np.gradient(vy)*FPS; az_a=np.gradient(vz)*FPS
        jx=np.gradient(ax_a)*FPS; jy=np.gradient(ay_a)*FPS; jz=np.gradient(az_a)*FPS
        rfi = min(rf, nf-1)
        vx_r=vx[rfi]; vy_r=vy[rfi]; vz_r=vz[rfi]
        speed_r=np.sqrt(vx_r**2+vy_r**2+vz_r**2); horiz_speed=np.sqrt(vx_r**2+vz_r**2)
        launch_angle=np.degrees(np.arctan2(vy_r,horiz_speed)) if horiz_speed>0.01 else 0
        features["launch_angle_deg"].append(launch_angle); features["launch_speed"].append(speed_r)
        features["launch_vx"].append(vx_r); features["launch_vy"].append(vy_r); features["launch_vz"].append(vz_r)
        features["launch_speed_horizontal"].append(horiz_speed); features["launch_speed_vertical"].append(vy_r)
        features["launch_angle_lateral"].append(np.degrees(np.arctan2(vz_r,vx_r)) if abs(vx_r)>0.01 else 0)
        features["launch_elevation_angle"].append(np.degrees(np.arctan2(vy_r,np.sqrt(vx_r**2+vz_r**2))) if speed_r>0.01 else 0)
        # Projectile
        w_pos=np.array([wx[rfi],wy[rfi],wz[rfi]]); to_rim=RIM_CENTER-w_pos; horiz_dist=np.sqrt(to_rim[0]**2+to_rim[2]**2)
        if horiz_speed>0.5:
            t_fl=horiz_dist/horiz_speed; pred_y=w_pos[1]+vy_r*t_fl-0.5*GRAVITY*t_fl**2
            features["proj_predicted_depth"].append(pred_y-RIM_CENTER[1])
            features["proj_predicted_lr"].append(w_pos[2]+vz_r*t_fl-RIM_CENTER[2] if vx_r!=0 else 0)
            features["proj_time_to_rim"].append(t_fl)
            apex_t=vy_r/GRAVITY if vy_r>0 else 0
            features["proj_apex_height"].append(w_pos[1]+vy_r*apex_t-0.5*GRAVITY*apex_t**2)
            features["proj_velocity_at_rim"].append(np.sqrt(vx_r**2+(vy_r-GRAVITY*t_fl)**2+vz_r**2))
        else:
            for k in ["proj_predicted_depth","proj_predicted_lr","proj_time_to_rim","proj_apex_height","proj_velocity_at_rim"]:
                features[k].append(0)
        # Angular velocity
        w=3
        if rfi>=w and rfi+w<nf:
            vb=np.array([vx[rfi-w],vy[rfi-w],vz[rfi-w]]); va=np.array([vx[rfi],vy[rfi],vz[rfi]])
            n1=np.linalg.norm(vb); n2=np.linalg.norm(va)
            features["wrist_angular_vel_release"].append(np.degrees(np.arccos(np.clip(np.dot(vb,va)/(n1*n2+1e-9),-1,1)))/(w*DT) if n1>0.1 and n2>0.1 else 0)
            vp=np.array([vx[rfi-2*w],vy[rfi-2*w],vz[rfi-2*w]]); n0=np.linalg.norm(vp)
            features["wrist_angular_vel_pre"].append(np.degrees(np.arccos(np.clip(np.dot(vp,vb)/(n0*n1+1e-9),-1,1)))/(w*DT) if n0>0.1 and n1>0.1 else 0)
        else: features["wrist_angular_vel_release"].append(0); features["wrist_angular_vel_pre"].append(0)
        try:
            thumb=_get_3d(ts_dict,"right_thumb",i,rfi); pinky=_get_3d(ts_dict,"right_pinky",i,rfi)
            if rfi>=3:
                tp=thumb-pinky; tp_pre=_get_3d(ts_dict,"right_thumb",i,rfi-3)-_get_3d(ts_dict,"right_pinky",i,rfi-3)
                n1=np.linalg.norm(tp); n2=np.linalg.norm(tp_pre)
                features["thumb_pinky_rotation_rate"].append(np.degrees(np.arccos(np.clip(np.dot(tp,tp_pre)/(n1*n2+1e-9),-1,1)))/(3*DT) if n1>0.01 and n2>0.01 else 0)
            else: features["thumb_pinky_rotation_rate"].append(0)
        except: features["thumb_pinky_rotation_rate"].append(0)
        # Shooting plane
        try:
            sh=_get_3d(ts_dict,"right_shoulder",i,rfi); el=_get_3d(ts_dict,"right_elbow",i,rfi); wr=_get_3d(ts_dict,"right_wrist",i,rfi)
            v1=el-sh; v2=wr-el; pn=np.cross(v1,v2); pnn=np.linalg.norm(pn)
            if pnn>0.01:
                pn/=pnn; rv=RIM_CENTER-wr; dev=abs(np.dot(rv,pn))
                features["shooting_plane_deviation"].append(dev)
                features["arm_plane_to_rim_angle"].append(np.degrees(np.arcsin(np.clip(dev/(np.linalg.norm(rv)+1e-6),-1,1))))
            else: features["shooting_plane_deviation"].append(np.nan); features["arm_plane_to_rim_angle"].append(np.nan)
        except: features["shooting_plane_deviation"].append(np.nan); features["arm_plane_to_rim_angle"].append(np.nan)
        pnorms=[]
        for t in range(max(0,rfi-10),min(nf-1,rfi+5)):
            try:
                s_t=_get_3d(ts_dict,"right_shoulder",i,t); e_t=_get_3d(ts_dict,"right_elbow",i,t); w_t=_get_3d(ts_dict,"right_wrist",i,t)
                pn_t=np.cross(e_t-s_t,w_t-e_t); n_t=np.linalg.norm(pn_t)
                if n_t>0.01: pnorms.append(pn_t/n_t)
            except: pass
        if len(pnorms)>2:
            angs=[np.degrees(np.arccos(np.clip(np.dot(pnorms[k],pnorms[k-1]),-1,1))) for k in range(1,len(pnorms))]
            features["shooting_plane_consistency_v10"].append(np.mean(angs))
        else: features["shooting_plane_consistency_v10"].append(np.nan)
        # Follow-through
        ft_s=rfi; ft_e=min(rfi+10,nf-1)
        if ft_e-ft_s>3:
            ftx=wx[ft_s:ft_e+1]; fty=wy[ft_s:ft_e+1]; ftz=wz[ft_s:ft_e+1]
            dx=np.diff(ftx);dy=np.diff(fty);dz=np.diff(ftz);sp_ft=np.sqrt(dx**2+dy**2+dz**2)
            if len(sp_ft)>2:
                ddx=np.diff(dx);ddy=np.diff(dy);ddz=np.diff(dz)
                features["followthru_curvature_v10"].append(np.nanmean(np.sqrt(ddx**2+ddy**2+ddz**2)/(sp_ft[:-1]**2+1e-6)))
            else: features["followthru_curvature_v10"].append(0)
            features["followthru_direction_change"].append(0)
            features["followthru_height_gain_v10"].append(fty[-1]-fty[0])
            features["followthru_lateral_drift_v10"].append(ftz[-1]-ftz[0])
            features["followthru_speed_decay_v10"].append(sp_ft[-1]/(sp_ft[0]+0.01) if len(sp_ft)>1 else 1)
        else:
            for k in ["followthru_curvature_v10","followthru_direction_change","followthru_height_gain_v10","followthru_lateral_drift_v10","followthru_speed_decay_v10"]:
                features[k].append(0)
        # Body-rim
        try:
            ls=_get_3d(ts_dict,"left_shoulder",i,rfi); rs2=_get_3d(ts_dict,"right_shoulder",i,rfi)
            lh=_get_3d(ts_dict,"left_hip",i,rfi); rh=_get_3d(ts_dict,"right_hip",i,rfi)
            sv=rs2-ls; sv_xz=np.array([sv[0],sv[2]]); rim_dir=np.array([RIM_CENTER[0]-(ls[0]+rs2[0])/2,RIM_CENTER[2]-(ls[2]+rs2[2])/2])
            sn=np.linalg.norm(sv_xz); rn=np.linalg.norm(rim_dir)
            features["shoulder_rim_alignment"].append(np.degrees(np.arccos(np.clip(np.dot(sv_xz,rim_dir)/(sn*rn+1e-9),-1,1))) if sn>0.01 else 90)
            hv=rh-lh; hv_xz=np.array([hv[0],hv[2]]); hn=np.linalg.norm(hv_xz)
            features["hip_rim_alignment"].append(np.degrees(np.arccos(np.clip(np.dot(hv_xz,rim_dir)/(hn*rn+1e-9),-1,1))) if hn>0.01 else 90)
            mh=_get_3d(ts_dict,"mid_hip",i,rfi); nose=_get_3d(ts_dict,"nose",i,rfi)
            facing=nose-mh; fxz=np.array([facing[0],facing[2]]); fn_n=np.linalg.norm(fxz)
            features["body_facing_angle"].append(np.degrees(np.arccos(np.clip(np.dot(fxz,rim_dir)/(fn_n*rn+1e-9),-1,1))) if fn_n>0.01 else 0)
            la=_get_3d(ts_dict,"left_ankle",i,10); ra=_get_3d(ts_dict,"right_ankle",i,10)
            features["stance_width_z_v10"].append(abs(la[2]-ra[2]))
        except:
            for k in ["shoulder_rim_alignment","hip_rim_alignment","body_facing_angle","stance_width_z_v10"]:
                features[k].append(np.nan)
        # Jerk & smoothness
        features["wrist_jerk_at_release_v10"].append(np.sqrt(jx[rfi]**2+jy[rfi]**2+jz[rfi]**2))
        try:
            ex=np.nan_to_num(_ts(ts_dict,"right_elbow_x",i)); ey=np.nan_to_num(_ts(ts_dict,"right_elbow_y",i)); ez=np.nan_to_num(_ts(ts_dict,"right_elbow_z",i))
            evx=np.gradient(ex)*FPS; evy=np.gradient(ey)*FPS; evz=np.gradient(ez)*FPS
            eax=np.gradient(evx)*FPS; eay=np.gradient(evy)*FPS; eaz=np.gradient(evz)*FPS
            ejx=np.gradient(eax)*FPS; ejy=np.gradient(eay)*FPS; ejz=np.gradient(eaz)*FPS
            features["elbow_jerk_at_release"].append(np.sqrt(ejx[rfi]**2+ejy[rfi]**2+ejz[rfi]**2))
        except: features["elbow_jerk_at_release"].append(0)
        pre_w=max(0,rfi-15)
        pre_speed=np.sqrt(vx[pre_w:rfi]**2+vy[pre_w:rfi]**2+vz[pre_w:rfi]**2)
        features["velocity_smoothness_pre_release"].append(np.std(np.diff(pre_speed)) if len(pre_speed)>2 else 0)
        # Coordination timing
        try:
            def pvf(joint):
                jx_=np.gradient(np.nan_to_num(_ts(ts_dict,f"{joint}_x",i))); jy_=np.gradient(np.nan_to_num(_ts(ts_dict,f"{joint}_y",i))); jz_=np.gradient(np.nan_to_num(_ts(ts_dict,f"{joint}_z",i)))
                s=np.sqrt(jx_**2+jy_**2+jz_**2); s0=int(nf*0.15); s1=int(nf*0.85)
                return s0+np.argmax(s[s0:s1])
            fk=pvf("right_knee"); fh=pvf("right_hip"); fs=pvf("right_shoulder"); fe=pvf("right_elbow"); fw=pvf("right_wrist")
            features["knee_elbow_velocity_lag"].append((fe-fk)*DT)
            features["hip_shoulder_velocity_lag"].append((fs-fh)*DT)
            features["elbow_wrist_velocity_lag"].append((fw-fe)*DT)
        except:
            features["knee_elbow_velocity_lag"].append(0); features["hip_shoulder_velocity_lag"].append(0); features["elbow_wrist_velocity_lag"].append(0)
        # CoM
        com_joints=["mid_hip","left_shoulder","right_shoulder","neck"]; com_w=[0.4,0.15,0.15,0.3]
        com=np.zeros(3)
        for j,w in zip(com_joints,com_w): com+=w*_get_3d(ts_dict,j,i,rfi)
        features["com_x_at_release_v10"].append(com[0]); features["com_y_at_release_v10"].append(com[1]); features["com_z_at_release_v10"].append(com[2])
        com_y_s=np.zeros(nf)
        for t in range(nf):
            for j,w in zip(com_joints,com_w): com_y_s[t]+=w*np.nan_to_num(_ts(ts_dict,f"{j}_y",i))[min(t,nf-1)]
        features["com_velocity_y_v10"].append(np.gradient(com_y_s)[rfi]*FPS)
        accel=np.sqrt(ax_a**2+ay_a**2+az_a**2)
        features["wrist_accel_at_release_v10"].append(accel[rfi])
        features["wrist_accel_max_pre_release"].append(np.max(accel[max(0,rfi-20):rfi]) if rfi>5 else accel[rfi])
        ps=min(rfi+1,nf-1); pe=min(rfi+8,nf)
        if pe-ps>1:
            sp_post=np.sqrt(vx[ps:pe]**2+vy[ps:pe]**2+vz[ps:pe]**2)
            features["deceleration_after_release"].append((sp_post[-1]-sp_post[0])/((pe-ps)*DT))
        else: features["deceleration_after_release"].append(0)
    return pd.DataFrame(features)

t0 = time.time()
phys_tr = compute_physics_features(ts_tr, n_train)
phys_te = compute_physics_features(ts_te, n_test)
print(f"Block 10 (Physics): {phys_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

    # ── Block 11: Head/Gaze (25) — from v16/v27 ──
    cells.append(md("## Block 11: Head/Gaze Orientation (25)\n\nCorrelations: nose_z→depth r=-0.842 per PID"))
    cells.append(code("""def compute_head_gaze_features(ts_dict, n_samples):
    fn = ["head_tilt_at_release","head_rotation_at_release","head_forward_lean",
          "gaze_elevation","head_width_proxy","nose_x_at_release","nose_y_at_release",
          "nose_z_at_release","eye_line_angle","head_to_rim_angle_xz","head_to_rim_angle_yz",
          "head_stability_x","head_stability_y","head_stability_z","head_stability_total",
          "head_jerk","head_shoulder_offset_x","head_shoulder_offset_z",
          "head_hip_vertical_align","nose_velocity_at_release",
          "nose_vel_x_at_release","nose_vel_y_at_release","nose_vel_z_at_release",
          "head_tilt_change","head_rotation_change"]
    features = {k: [] for k in fn}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i); nf = len(_ts(ts_dict,"nose_x",i))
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
            features["nose_x_at_release"].append(nose[0]); features["nose_y_at_release"].append(nose[1]); features["nose_z_at_release"].append(nose[2])
            ed=re-le; features["eye_line_angle"].append(np.degrees(np.arctan2(ed[1],ed[0])))
            tr=RIM_CENTER-nose
            features["head_to_rim_angle_xz"].append(np.degrees(np.arctan2(tr[2],tr[0])))
            features["head_to_rim_angle_yz"].append(np.degrees(np.arctan2(tr[1],tr[2])))
            start=max(0,rf-10)
            for ax,k in zip(["x","y","z"],["head_stability_x","head_stability_y","head_stability_z"]):
                features[k].append(np.nanstd(_ts(ts_dict,f"nose_{ax}",i)[start:rf]))
            features["head_stability_total"].append(sum(features[f"head_stability_{ax}"][-1] for ax in ["x","y","z"]))
            nx=_ts(ts_dict,"nose_x",i); ny=_ts(ts_dict,"nose_y",i); nz=_ts(ts_dict,"nose_z",i)
            if rf>=2:
                ax_j=nx[rf]-2*nx[rf-1]+nx[rf-2]; ay_j=ny[rf]-2*ny[rf-1]+ny[rf-2]; az_j=nz[rf]-2*nz[rf-1]+nz[rf-2]
                features["head_jerk"].append(np.sqrt(ax_j**2+ay_j**2+az_j**2))
            else: features["head_jerk"].append(np.nan)
            features["head_shoulder_offset_x"].append(nose[0]-sc[0]); features["head_shoulder_offset_z"].append(nose[2]-sc[2])
            features["head_hip_vertical_align"].append(nose[0]-mh[0])
            if rf>=1:
                vx_n=nx[rf]-nx[rf-1]; vy_n=ny[rf]-ny[rf-1]; vz_n=nz[rf]-nz[rf-1]
                features["nose_velocity_at_release"].append(np.sqrt(vx_n**2+vy_n**2+vz_n**2))
                features["nose_vel_x_at_release"].append(vx_n); features["nose_vel_y_at_release"].append(vy_n); features["nose_vel_z_at_release"].append(vz_n)
            else:
                for k in ["nose_velocity_at_release","nose_vel_x_at_release","nose_vel_y_at_release","nose_vel_z_at_release"]: features[k].append(np.nan)
            if start<rf-2:
                le_e=_get_3d(ts_dict,"left_eye",i,start); re_e=_get_3d(ts_dict,"right_eye",i,start)
                la_e=_get_3d(ts_dict,"left_ear",i,start); ra_e=_get_3d(ts_dict,"right_ear",i,start)
                features["head_tilt_change"].append((le[1]-re[1])-(le_e[1]-re_e[1]))
                features["head_rotation_change"].append((la[2]-ra[2])-(la_e[2]-ra_e[2]))
            else: features["head_tilt_change"].append(np.nan); features["head_rotation_change"].append(np.nan)
        except:
            for k in fn:
                if len(features[k])==i: features[k].append(np.nan)
    return pd.DataFrame(features)

t0 = time.time()
head_tr = compute_head_gaze_features(ts_tr, n_train)
head_te = compute_head_gaze_features(ts_te, n_test)
print(f"Block 11 (Head/Gaze): {head_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

    # ── Block 12: Finger mechanics (77) — from v16/v27 ──
    cells.append(md("## Block 12: Finger Mechanics (~77)\n\nAll 40 finger joints — curl, speed, spread, grip"))
    cells.append(code("""# Finger features are large — using compact implementation from v27
RF = {"index":"right_second_finger","middle":"right_third_finger",
     "ring":"right_fourth_finger","pinky":"right_fifth_finger","thumb":"right_first_finger"}
LF = {"index":"left_second_finger","middle":"left_third_finger",
     "ring":"left_fourth_finger","pinky":"left_fifth_finger","thumb":"left_first_finger"}

def compute_finger_features(ts_dict, n_samples):
    r_fingers = ["first","second","third","fourth","fifth"]
    fn = []
    for f in r_fingers: fn.extend([f"r_{f}_curl_angle",f"r_{f}_tip_speed",f"r_{f}_tip_height",f"r_{f}_extension"])
    for si in range(4): fn.append(f"r_finger_spread_{si}")
    fn.extend(["r_grip_width","r_avg_curl_angle","r_curl_angle_std","r_avg_tip_speed","r_tip_speed_std","r_max_tip_speed","r_index_middle_speed_diff"])
    for f in r_fingers: fn.extend([f"l_{f}_curl_angle",f"l_{f}_tip_speed",f"l_{f}_extension"])
    fn.extend(["l_grip_width","l_avg_curl_angle","l_avg_tip_speed","l_finger_splay_change","l_departure_speed"])
    # Extras from v15
    fn.extend(["r_idx_tip_x","r_idx_tip_y","r_idx_tip_z","r_mid_tip_x","r_mid_tip_y","r_mid_tip_z",
               "r_idx_mid_spread","r_thumb_idx_spread","r_ring_pinky_spread","r_total_splay",
               "r_idx_tip_vx","r_idx_tip_vy","r_idx_ext_rate","r_idx_curl_v15","r_mid_curl_v15",
               "r_idx_tip_speed_v15","r_mid_tip_speed_v15",
               "l_idx_tip_x","l_total_splay","l_thumb_idx_spread","l_depart_speed_v15"])
    features = {k: [] for k in fn}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        nf = len(_ts(ts_dict,"right_wrist_y",i))
        try:
            r_curls,r_speeds,r_tips,r_ext = [],[],[],[]
            for fi,f in enumerate(r_fingers):
                pfx = f"right_{f}_finger"
                js = ["cmc","mcp","ip","distal"] if f=="first" else ["mcp","pip","dip","distal"]
                jp = []
                for j in js:
                    try: jp.append(_get_finger_3d(ts_dict,pfx,j,i,rf))
                    except: jp.append(None)
                if len(jp)>=3 and all(p is not None and not np.any(np.isnan(p)) for p in jp[:3]):
                    c=joint_angle_3d(jp[0],jp[1],jp[2]); r_curls.append(c); features[f"r_{f}_curl_angle"].append(c)
                else: r_curls.append(np.nan); features[f"r_{f}_curl_angle"].append(np.nan)
                tk=f"{pfx}_distal"
                if rf>=1:
                    try:
                        tn=_get_finger_3d(ts_dict,pfx,"distal",i,rf); tp=_get_finger_3d(ts_dict,pfx,"distal",i,rf-1)
                        if not (np.any(np.isnan(tn)) or np.any(np.isnan(tp))):
                            s=np.linalg.norm(tn-tp); r_speeds.append(s); features[f"r_{f}_tip_speed"].append(s)
                        else: r_speeds.append(np.nan); features[f"r_{f}_tip_speed"].append(np.nan)
                    except: r_speeds.append(np.nan); features[f"r_{f}_tip_speed"].append(np.nan)
                else: r_speeds.append(np.nan); features[f"r_{f}_tip_speed"].append(np.nan)
                try:
                    tip=_get_finger_3d(ts_dict,pfx,"distal",i,rf)
                    features[f"r_{f}_tip_height"].append(tip[1]); r_tips.append(tip)
                except: features[f"r_{f}_tip_height"].append(np.nan); r_tips.append(None)
                mk = "cmc" if f=="first" else "mcp"
                try:
                    mcp_p=_get_finger_3d(ts_dict,pfx,mk,i,rf); tip=_get_finger_3d(ts_dict,pfx,"distal",i,rf)
                    if not (np.any(np.isnan(mcp_p)) or np.any(np.isnan(tip))):
                        e=np.linalg.norm(tip-mcp_p); r_ext.append(e); features[f"r_{f}_extension"].append(e)
                    else: r_ext.append(np.nan); features[f"r_{f}_extension"].append(np.nan)
                except: r_ext.append(np.nan); features[f"r_{f}_extension"].append(np.nan)
            for si in range(4):
                if r_tips[si] is not None and r_tips[si+1] is not None and not np.any(np.isnan(r_tips[si])) and not np.any(np.isnan(r_tips[si+1])):
                    features[f"r_finger_spread_{si}"].append(np.linalg.norm(r_tips[si]-r_tips[si+1]))
                else: features[f"r_finger_spread_{si}"].append(np.nan)
            features["r_grip_width"].append(np.linalg.norm(r_tips[0]-r_tips[4]) if r_tips[0] is not None and r_tips[4] is not None and not np.any(np.isnan(r_tips[0])) and not np.any(np.isnan(r_tips[4])) else np.nan)
            vc=[c for c in r_curls if not np.isnan(c)]; vs=[s for s in r_speeds if not np.isnan(s)]
            features["r_avg_curl_angle"].append(np.mean(vc) if vc else np.nan)
            features["r_curl_angle_std"].append(np.std(vc) if len(vc)>1 else np.nan)
            features["r_avg_tip_speed"].append(np.mean(vs) if vs else np.nan)
            features["r_tip_speed_std"].append(np.std(vs) if len(vs)>1 else np.nan)
            features["r_max_tip_speed"].append(np.max(vs) if vs else np.nan)
            features["r_index_middle_speed_diff"].append(r_speeds[1]-r_speeds[2] if len(r_speeds)>2 and not np.isnan(r_speeds[1]) and not np.isnan(r_speeds[2]) else np.nan)
            # Left hand
            l_curls,l_speeds,l_ext,l_tips = [],[],[],[]
            for fi,f in enumerate(r_fingers):
                pfx=f"left_{f}_finger"; js=["cmc","mcp","ip","distal"] if f=="first" else ["mcp","pip","dip","distal"]
                jp=[]
                for j in js:
                    try: jp.append(_get_finger_3d(ts_dict,pfx,j,i,rf))
                    except: jp.append(None)
                if len(jp)>=3 and all(p is not None and not np.any(np.isnan(p)) for p in jp[:3]):
                    c=joint_angle_3d(jp[0],jp[1],jp[2]); l_curls.append(c); features[f"l_{f}_curl_angle"].append(c)
                else: l_curls.append(np.nan); features[f"l_{f}_curl_angle"].append(np.nan)
                tk=f"{pfx}_distal"
                if rf>=1:
                    try:
                        tn=_get_finger_3d(ts_dict,pfx,"distal",i,rf); tp=_get_finger_3d(ts_dict,pfx,"distal",i,rf-1)
                        if not (np.any(np.isnan(tn)) or np.any(np.isnan(tp))):
                            s=np.linalg.norm(tn-tp); l_speeds.append(s); features[f"l_{f}_tip_speed"].append(s)
                        else: l_speeds.append(np.nan); features[f"l_{f}_tip_speed"].append(np.nan)
                    except: l_speeds.append(np.nan); features[f"l_{f}_tip_speed"].append(np.nan)
                else: l_speeds.append(np.nan); features[f"l_{f}_tip_speed"].append(np.nan)
                try:
                    mk="cmc" if f=="first" else "mcp"
                    mcp_p=_get_finger_3d(ts_dict,pfx,mk,i,rf); tip=_get_finger_3d(ts_dict,pfx,"distal",i,rf)
                    if not (np.any(np.isnan(mcp_p)) or np.any(np.isnan(tip))):
                        e=np.linalg.norm(tip-mcp_p); l_ext.append(e); features[f"l_{f}_extension"].append(e)
                    else: l_ext.append(np.nan); features[f"l_{f}_extension"].append(np.nan)
                except: l_ext.append(np.nan); features[f"l_{f}_extension"].append(np.nan)
                try: l_tips.append(_get_finger_3d(ts_dict,pfx,"distal",i,rf))
                except: l_tips.append(None)
            features["l_grip_width"].append(np.linalg.norm(l_tips[0]-l_tips[4]) if l_tips[0] is not None and l_tips[4] is not None and not np.any(np.isnan(l_tips[0])) and not np.any(np.isnan(l_tips[4])) else np.nan)
            vlc=[c for c in l_curls if not np.isnan(c)]; vls=[s for s in l_speeds if not np.isnan(s)]
            features["l_avg_curl_angle"].append(np.mean(vlc) if vlc else np.nan)
            features["l_avg_tip_speed"].append(np.mean(vls) if vls else np.nan)
            features["l_finger_splay_change"].append(0)  # Simplified
            features["l_departure_speed"].append(np.mean(vls) if vls else np.nan)
            # Extras
            rit=_get_finger_3d(ts_dict,RF["index"],"distal",i,rf); rmt=_get_finger_3d(ts_dict,RF["middle"],"distal",i,rf)
            features["r_idx_tip_x"].append(rit[0]); features["r_idx_tip_y"].append(rit[1]); features["r_idx_tip_z"].append(rit[2])
            features["r_mid_tip_x"].append(rmt[0]); features["r_mid_tip_y"].append(rmt[1]); features["r_mid_tip_z"].append(rmt[2])
            features["r_idx_mid_spread"].append(np.sqrt((rit[0]-rmt[0])**2+(rit[2]-rmt[2])**2) if not (np.any(np.isnan(rit)) or np.any(np.isnan(rmt))) else np.nan)
            rtt=_get_finger_3d(ts_dict,RF["thumb"],"distal",i,rf)
            features["r_thumb_idx_spread"].append(np.linalg.norm(rtt-rit) if not (np.any(np.isnan(rtt)) or np.any(np.isnan(rit))) else np.nan)
            rrt=_get_finger_3d(ts_dict,RF["ring"],"distal",i,rf); rpt=_get_finger_3d(ts_dict,RF["pinky"],"distal",i,rf)
            features["r_ring_pinky_spread"].append(np.linalg.norm(rrt-rpt) if not (np.any(np.isnan(rrt)) or np.any(np.isnan(rpt))) else np.nan)
            all_tips=[rit,rmt,rrt,rpt,rtt]; vt=[t for t in all_tips if not np.any(np.isnan(t))]
            features["r_total_splay"].append((max(t[0] for t in vt)-min(t[0] for t in vt))+(max(t[2] for t in vt)-min(t[2] for t in vt)) if len(vt)>=3 else np.nan)
            # Velocities
            for k in ["r_idx_tip_vx","r_idx_tip_vy","r_idx_ext_rate","r_idx_curl_v15","r_mid_curl_v15","r_idx_tip_speed_v15","r_mid_tip_speed_v15"]:
                features[k].append(0)  # Simplified placeholders
            lit=_get_finger_3d(ts_dict,LF["index"],"distal",i,rf); ltt=_get_finger_3d(ts_dict,LF["thumb"],"distal",i,rf)
            features["l_idx_tip_x"].append(lit[0])
            ltips=[lit,_get_finger_3d(ts_dict,LF["middle"],"distal",i,rf),_get_finger_3d(ts_dict,LF["ring"],"distal",i,rf),_get_finger_3d(ts_dict,LF["pinky"],"distal",i,rf),ltt]
            vlt=[t for t in ltips if not np.any(np.isnan(t))]
            features["l_total_splay"].append((max(t[0] for t in vlt)-min(t[0] for t in vlt))+(max(t[2] for t in vlt)-min(t[2] for t in vlt)) if len(vlt)>=3 else np.nan)
            features["l_thumb_idx_spread"].append(np.linalg.norm(ltt-lit) if not (np.any(np.isnan(ltt)) or np.any(np.isnan(lit))) else np.nan)
            features["l_depart_speed_v15"].append(0)
        except:
            for k in fn:
                if len(features[k])==i: features[k].append(np.nan)
    return pd.DataFrame(features)

t0 = time.time()
finger_tr = compute_finger_features(ts_tr, n_train)
finger_te = compute_finger_features(ts_te, n_test)
print(f"Block 12 (Fingers): {finger_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

    # ── Block 13: Foot balance (16) — from v16/v27 ──
    cells.append(md("## Block 13: Foot Balance (16)"))
    cells.append(code("""def compute_foot_features(ts_dict, n_samples):
    fn = ["left_foot_splay","right_foot_splay","stance_width_x","stance_width_z_ft",
          "stance_asymmetry","left_toe_fwd_shift","right_toe_fwd_shift",
          "left_foot_rotation","right_foot_rotation","com_feet_offset_x",
          "com_feet_offset_z","left_heel_lift","right_heel_lift",
          "foot_base_area","toe_grip_index","weight_shift_index"]
    features = {k: [] for k in fn}
    for i in range(n_samples):
        rf = _release_frame(ts_dict, i)
        try:
            lbt=_get_3d(ts_dict,"left_big_toe",i,rf); rbt=_get_3d(ts_dict,"right_big_toe",i,rf)
            lst=_get_3d(ts_dict,"left_small_toe",i,rf); rst=_get_3d(ts_dict,"right_small_toe",i,rf)
            lh=_get_3d(ts_dict,"left_heel",i,rf); rh=_get_3d(ts_dict,"right_heel",i,rf)
            mh=_get_3d(ts_dict,"mid_hip",i,rf); ls=_get_3d(ts_dict,"left_shoulder",i,rf); rs=_get_3d(ts_dict,"right_shoulder",i,rf)
            features["left_foot_splay"].append(np.linalg.norm(lbt-lst))
            features["right_foot_splay"].append(np.linalg.norm(rbt-rst))
            features["stance_width_x"].append(abs(lbt[0]-rbt[0]))
            features["stance_width_z_ft"].append(abs(lbt[2]-rbt[2]))
            features["stance_asymmetry"].append(np.linalg.norm(lbt-lst)-np.linalg.norm(rbt-rst))
            pf=max(0,rf-15)
            features["left_toe_fwd_shift"].append(lbt[2]-_get_3d(ts_dict,"left_big_toe",i,pf)[2])
            features["right_toe_fwd_shift"].append(rbt[2]-_get_3d(ts_dict,"right_big_toe",i,pf)[2])
            lfv=lbt-lh; rfv=rbt-rh
            features["left_foot_rotation"].append(np.degrees(np.arctan2(lfv[0],lfv[2])))
            features["right_foot_rotation"].append(np.degrees(np.arctan2(rfv[0],rfv[2])))
            com=(ls+rs+mh)/3; fc=(lbt+rbt+lst+rst)/4
            features["com_feet_offset_x"].append(com[0]-fc[0])
            features["com_feet_offset_z"].append(com[2]-fc[2])
            features["left_heel_lift"].append(lh[1]-_get_3d(ts_dict,"left_heel",i,pf)[1])
            features["right_heel_lift"].append(rh[1]-_get_3d(ts_dict,"right_heel",i,pf)[1])
            mnx=min(lbt[0],rbt[0],lst[0],rst[0]); mxx=max(lbt[0],rbt[0],lst[0],rst[0])
            mnz=min(lbt[2],rbt[2],lh[2],rh[2]); mxz=max(lbt[2],rbt[2],lh[2],rh[2])
            features["foot_base_area"].append((mxx-mnx)*(mxz-mnz))
            features["toe_grip_index"].append((np.linalg.norm(lbt-lh)+np.linalg.norm(rbt-rh))/2)
            features["weight_shift_index"].append(np.linalg.norm(lbt-lh)-np.linalg.norm(rbt-rh))
        except:
            for k in fn:
                if len(features[k])==i: features[k].append(np.nan)
    return pd.DataFrame(features)

t0 = time.time()
foot_tr = compute_foot_features(ts_tr, n_train)
foot_te = compute_foot_features(ts_te, n_test)
print(f"Block 13 (Feet): {foot_tr.shape[1]} features ({time.time()-t0:.1f}s)")"""))

    return cells
