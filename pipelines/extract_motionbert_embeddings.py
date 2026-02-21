#!/usr/bin/env python3
"""Extract MotionBERT embeddings in a separate process (handles Mac segfault)."""
import os, sys, json, math
import numpy as np
from collections import OrderedDict

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

import torch
import torch.nn as nn

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Minimal trunc_normal
def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x): return (1. + math.erf(x / math.sqrt(2.))) / 2.
    with torch.no_grad():
        l, u = norm_cdf((a - mean) / std), norm_cdf((b - mean) / std)
        tensor.uniform_(2*l-1, 2*u-1); tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.)); tensor.add_(mean); tensor.clamp_(min=a, max=b)
        return tensor

def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)

def drop_path(x, drop_prob=0., training=False):
    if drop_prob == 0. or not training: return x
    keep = 1 - drop_prob
    shape = (x.shape[0],) + (1,)*(x.ndim-1)
    r = keep + torch.rand(shape, dtype=x.dtype, device=x.device); r.floor_()
    return x.div(keep)*r

class DropPath(nn.Module):
    def __init__(self, dp=None): super().__init__(); self.drop_prob = dp
    def forward(self, x): return drop_path(x, self.drop_prob, self.training)

class MLP_Block(nn.Module):
    def __init__(self, inf, hf=None, of=None, act=nn.GELU, drop=0.):
        super().__init__(); of=of or inf; hf=hf or inf
        self.fc1=nn.Linear(inf,hf); self.act=act(); self.fc2=nn.Linear(hf,of); self.drop=nn.Dropout(drop)
    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))

class Attention(nn.Module):
    def __init__(self, dim, nh=8, qkv_bias=False, qk_scale=None, ad=0., pd=0., st_mode='vanilla'):
        super().__init__(); self.num_heads=nh; hd=dim//nh; self.scale=qk_scale or hd**-0.5
        self.attn_drop=nn.Dropout(ad); self.proj=nn.Linear(dim,dim); self.mode=st_mode
        if self.mode=='parallel': self.ts_attn=nn.Linear(dim*2,dim*2)
        self.qkv=nn.Linear(dim,dim*3,bias=qkv_bias); self.proj_drop=nn.Dropout(pd)
    def forward(self, x, seqlen=1):
        B,N,C=x.shape
        qkv=self.qkv(x).reshape(B,N,3,self.num_heads,C//self.num_heads).permute(2,0,3,1,4)
        q,k,v=qkv[0],qkv[1],qkv[2]
        if self.mode=='spatial': x=self._spatial(q,k,v)
        elif self.mode=='temporal': x=self._temporal(q,k,v,seqlen)
        else: raise NotImplementedError(self.mode)
        return self.proj_drop(self.proj(x))
    def _spatial(self, q,k,v):
        B,_,N,C=q.shape; a=(q@k.transpose(-2,-1))*self.scale; a=self.attn_drop(a.softmax(-1))
        return (a@v).transpose(1,2).reshape(B,N,C*self.num_heads)
    def _temporal(self, q,k,v,sl=8):
        B,_,N,C=q.shape
        qt=q.reshape(-1,sl,self.num_heads,N,C).permute(0,2,3,1,4)
        kt=k.reshape(-1,sl,self.num_heads,N,C).permute(0,2,3,1,4)
        vt=v.reshape(-1,sl,self.num_heads,N,C).permute(0,2,3,1,4)
        a=self.attn_drop((qt@kt.transpose(-2,-1)*self.scale).softmax(-1))
        return (a@vt).permute(0,3,2,1,4).reshape(B,N,C*self.num_heads)

class Block(nn.Module):
    def __init__(self, dim, nh, mlp_ratio=4., mlp_out_ratio=1., qkv_bias=True, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                 st_mode='stage_st', att_fuse=False):
        super().__init__(); self.st_mode=st_mode
        self.norm1_s=norm_layer(dim); self.norm1_t=norm_layer(dim)
        self.attn_s=Attention(dim,nh,qkv_bias,qk_scale,attn_drop,drop,st_mode="spatial")
        self.attn_t=Attention(dim,nh,qkv_bias,qk_scale,attn_drop,drop,st_mode="temporal")
        self.drop_path=DropPath(drop_path) if drop_path>0. else nn.Identity()
        self.norm2_s=norm_layer(dim); self.norm2_t=norm_layer(dim)
        hd=int(dim*mlp_ratio); od=int(dim*mlp_out_ratio)
        self.mlp_s=MLP_Block(dim,hd,od,act_layer,drop); self.mlp_t=MLP_Block(dim,hd,od,act_layer,drop)
    def forward(self, x, seqlen=1):
        if self.st_mode=='stage_st':
            x=x+self.drop_path(self.attn_s(self.norm1_s(x),seqlen)); x=x+self.drop_path(self.mlp_s(self.norm2_s(x)))
            x=x+self.drop_path(self.attn_t(self.norm1_t(x),seqlen)); x=x+self.drop_path(self.mlp_t(self.norm2_t(x)))
        elif self.st_mode=='stage_ts':
            x=x+self.drop_path(self.attn_t(self.norm1_t(x),seqlen)); x=x+self.drop_path(self.mlp_t(self.norm2_t(x)))
            x=x+self.drop_path(self.attn_s(self.norm1_s(x),seqlen)); x=x+self.drop_path(self.mlp_s(self.norm2_s(x)))
        return x

class DSTformer(nn.Module):
    def __init__(self, dim_in=3, dim_out=3, dim_feat=256, dim_rep=512,
                 depth=5, num_heads=8, mlp_ratio=4, num_joints=17, maxlen=243,
                 qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm, att_fuse=True):
        super().__init__(); self.dim_out=dim_out; self.dim_feat=dim_feat
        self.joints_embed=nn.Linear(dim_in,dim_feat); self.pos_drop=nn.Dropout(p=drop_rate)
        dpr=[x.item() for x in torch.linspace(0,drop_path_rate,depth)]
        self.blocks_st=nn.ModuleList([Block(dim_feat,num_heads,mlp_ratio,qkv_bias=qkv_bias,qk_scale=qk_scale,drop=drop_rate,attn_drop=attn_drop_rate,drop_path=dpr[i],norm_layer=norm_layer,st_mode="stage_st") for i in range(depth)])
        self.blocks_ts=nn.ModuleList([Block(dim_feat,num_heads,mlp_ratio,qkv_bias=qkv_bias,qk_scale=qk_scale,drop=drop_rate,attn_drop=attn_drop_rate,drop_path=dpr[i],norm_layer=norm_layer,st_mode="stage_ts") for i in range(depth)])
        self.norm=norm_layer(dim_feat)
        self.pre_logits=nn.Sequential(OrderedDict([('fc',nn.Linear(dim_feat,dim_rep)),('act',nn.Tanh())])) if dim_rep else nn.Identity()
        self.head=nn.Linear(dim_rep,dim_out) if dim_out>0 else nn.Identity()
        self.temp_embed=nn.Parameter(torch.zeros(1,maxlen,1,dim_feat))
        self.pos_embed=nn.Parameter(torch.zeros(1,num_joints,dim_feat))
        trunc_normal_(self.temp_embed,std=.02); trunc_normal_(self.pos_embed,std=.02)
        self.apply(self._init_weights)
        self.att_fuse=att_fuse
        if self.att_fuse:
            self.ts_attn=nn.ModuleList([nn.Linear(dim_feat*2,2) for _ in range(depth)])
            for i in range(depth): self.ts_attn[i].weight.data.fill_(0); self.ts_attn[i].bias.data.fill_(0.5)
    def _init_weights(self, m):
        if isinstance(m,nn.Linear):
            trunc_normal_(m.weight,std=.02)
            if m.bias is not None: nn.init.constant_(m.bias,0)
        elif isinstance(m,nn.LayerNorm): nn.init.constant_(m.bias,0); nn.init.constant_(m.weight,1.0)
    def forward(self, x, return_rep=False):
        B,F,J,C=x.shape; x=x.reshape(-1,J,C); BF=x.shape[0]; x=self.joints_embed(x)
        x=x+self.pos_embed; _,J,C=x.shape; x=x.reshape(-1,F,J,C)+self.temp_embed[:,:F,:,:]
        x=x.reshape(BF,J,C); x=self.pos_drop(x)
        for idx,(bs,bt) in enumerate(zip(self.blocks_st,self.blocks_ts)):
            xs=bs(x,F); xt=bt(x,F)
            if self.att_fuse:
                a=self.ts_attn[idx](torch.cat([xs,xt],dim=-1)).softmax(-1)
                x=xs*a[:,:,0:1]+xt*a[:,:,1:2]
            else: x=(xs+xt)*0.5
        x=self.norm(x); x=x.reshape(B,F,J,-1); x=self.pre_logits(x)
        return x if return_rep else self.head(x)
    def get_representation(self, x): return self.forward(x, return_rep=True)

# ═══════════════════════════════════════════════════════════════
ESSENTIAL_PARTS=["left_shoulder","right_shoulder","left_elbow","right_elbow",
    "left_wrist","right_wrist","left_hip","right_hip","left_knee","right_knee",
    "left_ankle","right_ankle","left_heel","right_heel","left_thumb","left_pinky",
    "right_thumb","right_pinky","mid_hip","neck","nose"]
KEYPOINT_COLS=[f"{p}_{a}" for p in ESSENTIAL_PARTS for a in ["x","y","z"]]
H36M_DIRECT_MAP={0:"mid_hip",1:"right_hip",2:"right_knee",3:"right_ankle",
    4:"left_hip",5:"left_knee",6:"left_ankle",8:"neck",9:"nose",
    10:"right_wrist",11:"right_elbow",12:"right_shoulder",
    13:"left_shoulder",14:"left_elbow",15:"left_wrist"}
MAX_FRAMES=243

def load_and_parse(csv_path):
    import pandas as pd
    df=pd.read_csv(csv_path); ts={}
    for col in KEYPOINT_COLS:
        if col in df.columns:
            ts[col]=df[col].apply(lambda v: np.array(json.loads(v.replace("nan","null")),dtype=float))
    return df, ts

def build_h36m(ts_dict, n):
    ref="mid_hip_x"; lengths=[len(ts_dict[ref].iloc[i]) for i in range(n)]
    seqs=[]
    for i in range(n):
        T=min(lengths[i],MAX_FRAMES); sk=np.zeros((T,17,3),dtype=np.float32)
        for h,j in H36M_DIRECT_MAP.items():
            for c,a in enumerate(["x","y","z"]):
                col=f"{j}_{a}"
                if col in ts_dict: sk[:T,h,c]=np.nan_to_num(ts_dict[col].iloc[i][:T],nan=0.0)
        sk[:,7,:]=(sk[:,0,:]+sk[:,8,:])/2; sk[:,16,:]=(sk[:,12,:]+sk[:,13,:])/2
        seqs.append(sk)
    return seqs, lengths

def preprocess(seq):
    hip=seq[:,0:1,:]; c=seq-hip
    r_sh=c[:,12,:]; l_sh=c[:,13,:]
    tl=np.mean([np.linalg.norm(r_sh,axis=-1).mean(),np.linalg.norm(l_sh,axis=-1).mean()])
    if tl>0.01: c=c/tl
    return c.astype(np.float32)

def pad(seq, ml=MAX_FRAMES):
    T,J,C=seq.shape
    if T>=ml: return seq[:ml]
    p=np.zeros((ml,J,C),dtype=np.float32); p[:T]=seq; return p

if __name__=="__main__":
    import time
    DATA_DIR=os.path.join(BASE_DIR,"data")
    cache_dir=os.path.join(BASE_DIR,"cache"); os.makedirs(cache_dir,exist_ok=True)

    print("Loading data...")
    train_df,train_ts=load_and_parse(os.path.join(DATA_DIR,"train.csv"))
    test_df,test_ts=load_and_parse(os.path.join(DATA_DIR,"test.csv"))

    print("Building H36M...")
    tr_seqs,tr_lens=build_h36m(train_ts,len(train_df))
    te_seqs,te_lens=build_h36m(test_ts,len(test_df))
    tr_pad=np.stack([pad(preprocess(s)) for s in tr_seqs])
    te_pad=np.stack([pad(preprocess(s)) for s in te_seqs])

    print("Loading MotionBERT checkpoint...")
    from huggingface_hub import hf_hub_download
    ckpt_path=hf_hub_download(repo_id="walterzhu/MotionBERT",
                              filename="checkpoint/pretrain/MB_release/latest_epoch.bin")
    print(f"  {ckpt_path}")

    model=DSTformer(dim_in=3,dim_out=3,dim_feat=512,dim_rep=512,depth=5,
                    num_heads=8,mlp_ratio=2,norm_layer=nn.LayerNorm,maxlen=243,num_joints=17)
    ckpt=torch.load(ckpt_path,map_location='cpu',weights_only=False)
    if 'model' in ckpt: state=ckpt['model']
    elif 'model_pos' in ckpt: state=ckpt['model_pos']
    else: state=ckpt
    state={k.replace('module.','').replace('backbone.',''):v for k,v in state.items()}
    m,u=model.load_state_dict(state,strict=False)
    print(f"  Missing={len(m)}, Unexpected={len(u)}")
    model.eval()

    print("Extracting embeddings...")
    t0=time.time()
    @torch.no_grad()
    def extract(data, bs=2):
        all_e=[]
        for i in range(0,len(data),bs):
            b=torch.FloatTensor(data[i:i+bs])
            f=model.get_representation(b).mean(dim=1).reshape(b.shape[0],-1)
            all_e.append(f.numpy())
            if i%20==0: print(f"  {i}/{len(data)}",end="\r")
        print()
        return np.concatenate(all_e,axis=0)

    emb_tr=extract(tr_pad)
    emb_te=extract(te_pad)
    print(f"  Train: {emb_tr.shape}, Test: {emb_te.shape}")
    print(f"  Time: {time.time()-t0:.0f}s")

    np.save(os.path.join(cache_dir,"motionbert_emb_train.npy"),emb_tr)
    np.save(os.path.join(cache_dir,"motionbert_emb_test.npy"),emb_te)
    print("✅ Saved embeddings to cache/")
