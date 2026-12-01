"""Stage A2: per-view Sim3 ICP of DA3 depth (rest frames) onto the D405-754 cloud -> metric RGB poses in the D405 colour frame."""
import sys, json, numpy as np, pandas as pd, torch
sys.path.insert(0,'/mnt/afs_engine/linrui/sensor_recon/recon')
from recon_common import *
from depth_anything_3.api import DepthAnything3
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
M='/mnt/afs_engine/linrui/sensor_recon/3D_Reconstruction/reconstruction/outputs/models/DA3-GIANT'
model=DepthAnything3.from_pretrained(M).to('cuda').eval()
P0=json.load(open('/mnt/afs_engine/linrui/sensor_recon/recon/poses.json'))
frames=P0['frames']; views=[0,1,2]
def umeyama(A,B):          # find s,R,t: B ~ s R A + t
    ma,mb=A.mean(0),B.mean(0); a,b=A-ma,B-mb; U,S,Vt=np.linalg.svd(b.T@a/len(A)); d=np.sign(np.linalg.det(U@Vt))
    Dg=np.diag([1,1,d]); R=U@Dg@Vt; s=(S*np.diag(Dg)).sum()/(a**2).sum()*len(A); return s,R,mb-s*R@ma
res={v:[] for v in views}; rng=np.random.default_rng(0)
for k in frames:
    imgs=[d405_color(k)]+[RGBReader(v,k).read() for v in views]
    Ks=np.stack([d405_K()]+[rgb_K(v) for v in views]).astype(np.float32)
    with torch.no_grad(): pr=model.inference(imgs,intrinsics=Ks.copy(),process_res=504,process_res_method='upper_bound_resize')
    dep=np.asarray(pr.depth,np.float32); Kp=np.asarray(pr.intrinsics,np.float64)
    _,Xd=d405_depth_in_color(k); Xd=Xd[(Xd[:,2]>60)&(Xd[:,2]<450)]; tree=cKDTree(Xd)
    for i,v in enumerate(views,1):
        vv,uu=np.nonzero(dep[i]>0); z=dep[i][vv,uu]
        X=np.stack([(uu-Kp[i,0,2])/Kp[i,0,0]*z,(vv-Kp[i,1,2])/Kp[i,1,1]*z,z],1)
        X=X[rng.choice(len(X),min(40000,len(X)),replace=False)]
        T=np.array(P0['A'][str(v)]); s=P0['scale_median']; R=T[:3,:3]; t=T[:3,3]
        for it,th in enumerate([40,40,25,25,15,15,10,10,6,6,4,4,4]):
            Y=s*X@R.T+t; d,j=tree.query(Y,distance_upper_bound=th); m=np.isfinite(d)
            if m.sum()<500: break
            s,R,t=umeyama(X[m],Xd[j[m]])
        Y=s*X@R.T+t; d,_=tree.query(Y); m=d<4
        res[v].append(dict(k=int(k),s=s,R=R,t=t,inl=float(m.mean()),p50=float(np.median(d[d<30]))))
        print(f'frame {k} view {v}: scale {s:.1f}, centre {t.round(1)}, inlier<4mm {m.mean():.2f}, |d| p50 {np.median(d[d<30]):.2f} mm',flush=True)
out={}
for v in views:
    r=[x for x in res[v] if x['inl']>0.2]
    Rm=Rot.from_matrix(np.array([x['R'] for x in r])).mean().as_matrix(); tm=np.median([x['t'] for x in r],0)
    T=np.eye(4); T[:3,:3]=Rm; T[:3,3]=tm; out[v]=T.tolist()
    print(f'view {v}: used {len(r)}/{len(res[v])}, centre {tm.round(1)} spread {np.std([x["t"] for x in r],0).round(1)}, inlier mean {np.mean([x["inl"] for x in r]):.2f}')
P0['C']=out; P0['C_note']='per-view Sim3 ICP of DA3 rest depth to D405 cloud; depth scale is re-fitted per frame'
json.dump(P0,open('/mnt/afs_engine/linrui/sensor_recon/recon/poses.json','w'),indent=1)
