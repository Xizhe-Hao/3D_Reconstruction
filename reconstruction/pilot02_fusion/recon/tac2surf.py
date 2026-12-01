"""Tactile sequence -> control-node displacement -> heat-kernel diffusion over the rest surface (pilot02).
Ground truth: fused height maps on cells observed by the D405s (source 1/2/3) + punch-bottom cells (4).
Usage: tac2surf.py prep                      (Laplacian eigenbasis, nodes, segments -> model/prep.npz)
       tac2surf.py run GPU JOB [JOB ...]      JOB = variant:fold   (fold = test press 3..12)
"""
import sys, os, json, time, numpy as np
O='/mnt/afs_engine/linrui/sensor_recon/recon'; E=f'{O}/viewer_data'; MD=f'{O}/model'; os.makedirs(f'{MD}/runs',exist_ok=True)
meta=json.load(open(f'{E}/meta.json')); ny,nx,T=meta['ny'],meta['nx'],meta['n_frames']
M=np.load(f'{E}/mask.npy'); V=int(M.sum()); vid=-np.ones((ny,nx),int); vid[M]=np.arange(V)
H=np.fromfile(f'{E}/heights.bin','<i2').reshape(T,ny,nx); SRC=np.fromfile(f'{E}/source.bin',np.uint8).reshape(T,ny,nx)
REST=np.array([np.nan if v is None else v for v in meta['rest']],np.float32).reshape(ny,nx)
U=(H[:,M].astype(np.float32)*0.1-REST[M][None])           # T x V  displacement (mm, z up)
S=SRC[:,M]; W_OBS=np.select([S==3,(S==1)|(S==2),S==4],[1.0,0.7,1.0],0.0).astype(np.float32)
U=np.nan_to_num(U); TAC=np.array(meta['tactile'],np.float32)/450.
F=meta['frame']; press=np.array(F['press']); phase=np.array(F['phase']); load=np.array([np.nan if v is None else v for v in F['load']],np.float32)
gx=meta['x0']+meta['cell_mm']*np.arange(nx); gy=meta['y0']+meta['cell_mm']*np.arange(ny); GX,GY=np.meshgrid(gx,gy); XY=np.stack([GX[M],GY[M]],1).astype(np.float32)
P=meta['punch']; foot=(GX>P['x0'])&(GX<P['x1'])&(GY>P['y0'])&(GY<P['y1'])
from scipy import ndimage as ndi
ring=(ndi.binary_dilation(foot,np.ones((7,7)))&~foot&M)[M]
starts={p:int(np.argmax(press==p)) for p in range(1,13)}
def segment(p):
    a=0 if p==1 else starts[p]-6; b=T if p==12 else starts[p+1]-6; return np.arange(a,b)

if sys.argv[1]=='prep':
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import eigsh
    r,c=[],[]
    for dj,di in ((0,1),(1,0)):
        a=vid[:ny-dj,:nx-di]; b=vid[dj:,di:]; ok=(a>=0)&(b>=0); r+=list(a[ok]); c+=list(b[ok])
    A=coo_matrix((np.ones(len(r)),(r,c)),shape=(V,V)); A=((A+A.T)>0).astype(float); L=(diags(np.asarray(A.sum(1)).ravel())-A)/meta['cell_mm']**2
    lam,Phi=eigsh(L.tocsc(),k=300,sigma=-1e-4,which='LM'); o=np.argsort(lam); lam,Phi=lam[o],Phi[:,o]
    def fps(k,seed=0):
        sel=[int(np.argmin(np.hypot(*(XY-XY.mean(0)).T)))]; d=np.full(V,np.inf)
        for _ in range(k-1):
            d=np.minimum(d,np.hypot(*(XY-XY[sel[-1]]).T)); sel.append(int(np.argmax(d)))
        return np.array(sel)
    np.savez(f'{MD}/prep.npz',lam=lam.astype(np.float32),Phi=Phi.astype(np.float32),nodes16=fps(16),nodes64=fps(64),nodes128=fps(128),xy=XY,ring=ring)
    print('V',V,'lambda range',lam[[0,1,-1]].round(5),'segments',{p:(int(segment(p)[0]),int(segment(p)[-1])) for p in range(1,13)})
    sys.exit()

import torch, torch.nn as nn, torch.nn.functional as Fn
PR=np.load(f'{MD}/prep.npz')
VARIANTS={  # name: (window, temporal feats, decoder, K, learn tau per frame)
 'B2_frame':   dict(W=1, feats=False,dec='nodes',K=64, tau='frame'),
 'B3_dense':   dict(W=36,feats=True, dec='dense',K=0,  tau=None),
 'M':          dict(W=36,feats=True, dec='nodes',K=64, tau='frame'),
 'A_fixtau':   dict(W=36,feats=True, dec='nodes',K=64, tau='fixed'),
 'A_K16':      dict(W=36,feats=True, dec='nodes',K=16, tau='frame'),
 'A_K128':     dict(W=36,feats=True, dec='nodes',K=128,tau='frame'),
 'A_W6':       dict(W=6, feats=True, dec='nodes',K=64, tau='frame'),
}
def windows(idx,W,feats):
    x=np.concatenate([np.repeat(TAC[:1],W,0),TAC]); i=idx[:,None]+np.arange(W)[None]+1   # frames t-W+1..t (padded)
    w=x[i]                                                         # B x W x 16
    if not feats: return np.stack([w,np.zeros_like(w),w],-1)
    d=np.diff(np.concatenate([w[:,:1],w],1),axis=1); pk=np.maximum.accumulate(w,axis=1)
    return np.stack([w,d*5,pk],-1)                                 # B x W x 16 x 3
class Net(nn.Module):
    def __init__(s,cfg,dev):
        super().__init__(); s.cfg=cfg; h=32
        s.pad=nn.Parameter(torch.randn(16,8)*.1); s.gru=nn.GRU(3+8,h,batch_first=True)
        s.att=nn.MultiheadAttention(h,4,batch_first=True); s.ln=nn.LayerNorm(h)
        s.g=nn.Sequential(nn.Linear(h,h),nn.GELU(),nn.Linear(h,h))
        if cfg['dec']=='dense':
            s.dense=nn.Sequential(nn.Linear(16*h+h,256),nn.GELU(),nn.Linear(256,V))
        else:
            K=cfg['K']; nodes=PR[f'nodes{K}']; s.register_buffer('xyn',torch.tensor((PR['xy'][nodes]-PR['xy'].mean(0))/60.,device=dev))
            fr=2.**torch.arange(5,device=dev); s.register_buffer('fr',fr)
            s.q=nn.Sequential(nn.Linear(4*5+2,h),nn.GELU(),nn.Linear(h,h)); s.kv=nn.Linear(h+8,h)
            s.xatt=nn.MultiheadAttention(h,4,batch_first=True); s.out=nn.Sequential(nn.Linear(2*h,h),nn.GELU(),nn.Linear(h,1))
            M_=150; s.register_buffer('lam',torch.tensor(PR['lam'][:M_],device=dev)); s.register_buffer('Phi',torch.tensor(PR['Phi'][:,:M_],device=dev))
            s.register_buffer('Phin',torch.tensor(PR['Phi'][nodes,:M_],device=dev))
            s.tau_head=nn.Linear(h,1); s.tau0=nn.Parameter(torch.tensor(0.))
    def tau(s,g):
        base=60.*torch.exp(s.tau0)
        if s.cfg['tau']=='fixed': return base.expand(g.shape[0])
        return base*torch.exp(torch.tanh(s.tau_head(g).squeeze(-1))*1.5)       # ~[13x down, 4.5x up] around base, mm^2
    def forward(s,x):                                   # x: B W 16 3
        B,W,P_,C=x.shape; pe=s.pad[None,None].expand(B,W,16,8)
        z=torch.cat([x,pe],-1).permute(0,2,1,3).reshape(B*16,W,C+8); _,hN=s.gru(z); hp=hN[-1].reshape(B,16,-1)
        hp=s.ln(hp+s.att(hp,hp,hp)[0]); g=s.g(hp.mean(1))
        if s.cfg['dec']=='dense': return s.dense(torch.cat([hp.reshape(B,-1),g],1)),None,None
        ff=torch.cat([torch.sin(s.xyn[:,None,:]*s.fr[None,:,None]),torch.cos(s.xyn[:,None,:]*s.fr[None,:,None])],1).reshape(len(s.xyn),-1)
        q=s.q(torch.cat([ff,s.xyn],1))[None].expand(B,-1,-1); kv=s.kv(torch.cat([hp,s.pad[None].expand(B,16,8)],-1))
        nf=s.xatt(q,kv,kv)[0]; d=s.out(torch.cat([nf,g[:,None].expand(-1,nf.shape[1],-1)],-1)).squeeze(-1)*10.   # B x K (mm)
        tau=s.tau(g); k=torch.exp(-tau[:,None]*s.lam[None])                              # B x M
        Wk=torch.einsum('vm,bm,km->bvk',s.Phi,k,s.Phin).clamp_min(0)+1e-6
        u=(Wk@d[...,None]).squeeze(-1)/Wk.sum(-1); return u,d,tau
def ridge_pred(tr,te,lam=1e-2):
    X=np.c_[TAC,np.ones(T)]; Xt=X[tr]; w=W_OBS[tr]>0; out=np.zeros((len(te),V),np.float32)
    A=np.einsum('tv,ti,tj->vij',w.astype(np.float32),Xt,Xt)+lam*np.eye(17)[None]; b=np.einsum('tv,ti,tv->vi',w.astype(np.float32),Xt,U[tr])
    Wv=np.linalg.solve(A,b[...,None])[...,0]; return X[te]@Wv.T
def run(variant,fold,dev):
    te=segment(fold); tr=np.setdiff1d(np.arange(T),te); tag=f'{variant}_f{fold:02d}'; t0=time.time()
    if variant=='B0_zero': pred=np.zeros((len(te),V),np.float32); info={}
    elif variant=='B1_ridge': pred=ridge_pred(tr,te); info={}
    else:
        cfg=VARIANTS[variant]; torch.manual_seed(0); np.random.seed(0)
        net=Net(cfg,dev).to(dev); opt=torch.optim.AdamW(net.parameters(),3e-3,weight_decay=1e-4); steps=1500
        sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=steps,pct_start=.1)
        Ut=torch.tensor(U,device=dev); Wt=torch.tensor(W_OBS,device=dev)
        # oversample pressed frames 3:1 so the dent dominates
        pw=np.where(press[tr]>0,3.,1.); pw/=pw.sum()
        for it in range(steps):
            b=np.random.choice(tr,128,p=pw); x=windows(b,cfg['W'],cfg['feats'])
            x=x+np.random.randn(*x.shape).astype(np.float32)*.01; x=x*(np.random.rand(x.shape[0],1,16,1)>.1)
            u,_,_=net(torch.tensor(x,device=dev)); bt=torch.tensor(b,device=dev)
            l=(Fn.huber_loss(u,Ut[bt],reduction='none',delta=1.)*Wt[bt]).sum()/Wt[bt].sum()
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step()
        net.eval(); outs=[]; taus=[]; ds=[]
        with torch.no_grad():
            for i in range(0,len(te),256):
                u,d,tau=net(torch.tensor(windows(te[i:i+256],cfg['W'],cfg['feats']),device=dev)); outs.append(u.cpu().numpy())
                if tau is not None: taus.append(tau.cpu().numpy()); ds.append(d.cpu().numpy())
        pred=np.concatenate(outs); info=dict(params=sum(p.numel() for p in net.parameters()),final_loss=float(l))
        if taus: info['tau']=np.concatenate(taus); info['d']=np.concatenate(ds).astype(np.float16)
    np.savez_compressed(f'{MD}/runs/{tag}.npz',te=te,pred=pred.astype(np.float16),**{k:v for k,v in info.items() if isinstance(v,np.ndarray)})
    json.dump({k:v for k,v in info.items() if not isinstance(v,np.ndarray)}|dict(sec=round(time.time()-t0,1)),open(f'{MD}/runs/{tag}.json','w'))
    print(tag,'done',round(time.time()-t0,1),'s',flush=True)
if sys.argv[1]=='run':
    dev=f'cuda:{sys.argv[2]}'
    for job in sys.argv[3:]:
        v,f=job.split(':'); run(v,int(f),dev)
