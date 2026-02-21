"""Part 5: MotionBERT embeddings, ablation framework, submission generation"""

def get_part5_cells(md, code):
    cells = []

    # ── MotionBERT DSTformer ──
    cells.append(md("## Block 18: MotionBERT Embeddings\n\nDSTformer → mean-pool → PCA(100/150/200)"))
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
        skeleton[:, 7, :] = (skeleton[:, 0, :] + skeleton[:, 8, :]) / 2.0  # Spine
        skeleton[:, 16, :] = (skeleton[:, 12, :] + skeleton[:, 13, :]) / 2.0  # Thorax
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

train_seqs, train_lengths = build_h36m_sequences(ts_tr, n_train)
test_seqs, test_lengths = build_h36m_sequences(ts_te, n_test)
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
def trunc_normal_(t, mean=0., std=1., a=-2., b=2.):
    def nc(x): return (1.+math.erf(x/math.sqrt(2.)))/2.
    with torch.no_grad():
        l,u=nc((a-mean)/std),nc((b-mean)/std); t.uniform_(2*l-1,2*u-1); t.erfinv_()
        t.mul_(std*math.sqrt(2.)); t.add_(mean); t.clamp_(a,b); return t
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

# PCA variants
pca_variants = {}
for nc in [100, 150, 200]:
    pca = PCA(n_components=nc, random_state=SEED)
    pca_variants[nc] = {
        "tr": pca.fit_transform(X_emb_train),
        "te": pca.transform(X_emb_test),
        "var": pca.explained_variance_ratio_.sum()
    }
    print(f"PCA({nc}): variance = {pca_variants[nc]['var']:.3f}")
print("MotionBERT embeddings ready")"""))

    # ── COMBINE + ABLATION ──
    cells.append(md("## Feature Matrix Assembly + Ablation\n\nCombine all blocks, build ablation configs, run per-PID LOOCV with shrinkage"))
    cells.append(code("""# Combine all handcrafted feature blocks
all_blocks = {
    "stats": (stat_tr, stat_te),
    "angles": (angle_tr, angle_te),
    "kinematics": (kin_tr, kin_te),
    "spatial_rim": (spatial_tr, spatial_te),
    "chain_phase": (chain_tr, chain_te),
    "stability": (stab_tr, stab_te),
    "guide_trunk": (guide_tr, guide_te),
    "snap_ft_com": (snap_tr, snap_te),
    "alignment": (align_tr, align_te),
    "physics": (phys_tr, phys_te),
    "head_gaze": (head_tr, head_te),
    "fingers": (finger_tr, finger_te),
    "feet": (foot_tr, foot_te),
    "fda": (fda_tr, fda_te),
    "dtw": (dtw_tr, dtw_te),
    "temporal": (temp_tr, temp_te),
    "research": (research_tr, research_te),
}

X_hc_tr = pd.concat([v[0] for v in all_blocks.values()], axis=1)
X_hc_te = pd.concat([v[1] for v in all_blocks.values()], axis=1)

# Remove duplicates
dup = X_hc_tr.columns[X_hc_tr.columns.duplicated()]
if len(dup) > 0:
    print(f"Removing {len(dup)} duplicate columns")
    X_hc_tr = X_hc_tr.loc[:, ~X_hc_tr.columns.duplicated()]
    X_hc_te = X_hc_te.loc[:, ~X_hc_te.columns.duplicated()]

X_hc_tr_np = X_hc_tr.values.astype(np.float64)
X_hc_te_np = X_hc_te.values.astype(np.float64)
hc_names = list(X_hc_tr.columns)

print(f"\\nTotal handcrafted features: {X_hc_tr_np.shape[1]}")
print("\\nPer-block breakdown:")
for name, (tr, _) in all_blocks.items():
    print(f"  {name:20s}: {tr.shape[1]:4d}")

# Build ablation configs
ablation_configs = {}
# HC only
ablation_configs["A: HC_raw"] = {"tr": X_hc_tr_np, "te": X_hc_te_np}
# Emb only
for nc in [100, 150, 200]:
    ablation_configs[f"B: Emb_PCA{nc}"] = {"tr": pca_variants[nc]["tr"], "te": pca_variants[nc]["te"]}
# HC + Emb combos
for nc in [100, 150, 200]:
    ablation_configs[f"C: HC+Emb{nc}"] = {
        "tr": np.hstack([X_hc_tr_np, pca_variants[nc]["tr"]]),
        "te": np.hstack([X_hc_te_np, pca_variants[nc]["te"]])
    }
# Without research features (to measure their impact)
X_no_research_tr = pd.concat([v[0] for k,v in all_blocks.items() if k!="research"], axis=1)
X_no_research_te = pd.concat([v[1] for k,v in all_blocks.items() if k!="research"], axis=1)
X_no_research_tr = X_no_research_tr.loc[:, ~X_no_research_tr.columns.duplicated()].values.astype(np.float64)
X_no_research_te = X_no_research_te.loc[:, ~X_no_research_te.columns.duplicated()].values.astype(np.float64)
ablation_configs["D: HC_no_research+Emb150"] = {
    "tr": np.hstack([X_no_research_tr, pca_variants[150]["tr"]]),
    "te": np.hstack([X_no_research_te, pca_variants[150]["te"]])
}

print("\\nAblation configs:")
for name, cfg in ablation_configs.items():
    print(f"  {name}: {cfg['tr'].shape[1]} features")"""))

    # ── LOOCV + SHRINKAGE ──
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
    # Optimal shrinkage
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
print("  v25 ULTIMATE ABLATION — All Feature Blocks")
print("="*70)

t0_all = time.time()
all_results = {}

for exp_name, cfg in ablation_configs.items():
    print(f"\\n{'='*60}")
    print(f"  {exp_name}  ({cfg['tr'].shape[1]} features)")
    print(f"{'='*60}")
    results = {}
    for target in TARGET_COLS:
        t_start = time.time()
        smse, alpha, _ = loocv_pid_shrink(cfg["tr"], y_dict[target], pids_tr, target)
        results[target] = {"smse": smse, "alpha": alpha}
        print(f"  {target:10s}: sMSE={smse:.6f}  α={alpha:.2f}  ({time.time()-t_start:.1f}s)")
    avg = np.mean([r["smse"] for r in results.values()])
    print(f"  ★ AVERAGE: {avg:.6f}")
    all_results[exp_name] = {"results": results, "avg": avg, "n_features": cfg["tr"].shape[1]}

# Print leaderboard
print(f"\\n\\n{'='*70}")
print("  FINAL LEADERBOARD")
print(f"{'='*70}")
sorted_results = sorted(all_results.items(), key=lambda x: x[1]["avg"])
for rank, (name, data) in enumerate(sorted_results, 1):
    marker = " ★ BEST" if rank == 1 else ""
    print(f"  #{rank}: {name:35s}  avg={data['avg']:.6f}  ({data['n_features']} feats){marker}")
print(f"\\nTotal time: {time.time()-t0_all:.0f}s")"""))

    # ── SUBMISSION ──
    cells.append(md("## Generate Submission\n\nUsing the best config with 10-seed ensemble + target cascading"))
    cells.append(code("""# Find best config
best_name = sorted_results[0][0]
best_cfg = ablation_configs[best_name]
print(f"Best config: {best_name} ({best_cfg['tr'].shape[1]} features)")

seeds = [42, 7, 2025, 123, 999, 314, 2718, 1618, 8675, 309]

def generate_submission(X_train, X_test, y_dict, pids_tr, pids_te, test_ids, fname):
    preds = {}
    X_cas_tr, X_cas_te = X_train.copy(), X_test.copy()
    for target in TARGET_COLS:
        y = y_dict[target]
        all_preds = []
        for seed in seeds:
            # Clean
            med = np.nanmedian(X_cas_tr, axis=0)
            Xtr = np.where(np.isnan(X_cas_tr), med[np.newaxis,:], X_cas_tr)
            Xtr = np.where(np.isinf(Xtr), 0, Xtr)
            Xte = np.where(np.isnan(X_cas_te), med[np.newaxis,:], X_cas_te)
            Xte = np.where(np.isinf(Xte), 0, Xte)
            # Per-PID base margin
            pid_means = {pid: np.mean(y[pids_tr==pid]) for pid in np.unique(pids_tr)}
            gm = np.mean(y)
            bm_tr = np.array([pid_means[p] for p in pids_tr])
            bm_te = np.array([pid_means.get(p, gm) for p in pids_te])
            params = XGB_PARAMS.copy(); params['random_state'] = seed
            m = xgb.XGBRegressor(**params)
            m.fit(Xtr, y, base_margin=bm_tr)
            all_preds.append(m.predict(Xte, base_margin=bm_te))
        preds[target] = np.mean(all_preds, axis=0)
        # Target cascading
        X_cas_tr = np.column_stack([X_cas_tr, np.zeros(len(X_train))])
        X_cas_te = np.column_stack([X_cas_te, preds[target]])
    sub = pd.DataFrame({"id": test_ids})
    for t in TARGET_COLS:
        lo, hi = SCALER_INFO[t]
        sub[t] = np.clip((preds[t] - lo) / (hi - lo), 0, 1)
    sub.to_csv(fname, index=False)
    print(f"  Saved: {fname}")
    return sub

sub = generate_submission(best_cfg["tr"], best_cfg["te"], y_dict, pids_tr, pids_te, test_ids, "submission_v25_best.csv")
print(f"\\nSubmission shape: {sub.shape}")
print(sub.describe())"""))

    return cells
