"""Stage A3: rig-constrained pose. RGB cams keep their mutual calibration (mm); solve one rigid world->D405 transform.
Per view/frame DA3 depth gets an affine fit to D405 depth rendered into that view; then rigid ICP of all views to the D405 cloud."""
import sys, json, os, numpy as np, torch
sys.path.insert(0,'/mnt/afs_engine/linrui/sensor_recon/recon')
from recon_common import *
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
OUT='/mnt/afs_engine/linrui/sensor_recon/recon'; cache=f'{OUT}/cache/rest_da3.npz'; os.makedirs(f'{OUT}/cache',exist_ok=True)
P0=json.load(open(f'{OUT}/poses.json')); frames=P0['frames']; views=[0,1,2]
if not os.path.exists(cache):
    from depth_anything_3.api import DepthAnything3
    model=DepthAnything3.from_pretrained(f'/mnt/afs_engine/linrui/sensor_recon/3D_Reconstruction/reconstruction/outputs/models/DA3-GIANT').to('cuda').eval()
    deps=[];Kps=[]
    for k in frames:
        imgs=[d405_color(k)]+[RGBReader(v,k).read() for v in views]
        Ks=np.stack([d405_K()]+[rgb_K(v) for v in views]).astype(np.float32)
        with torch.no_grad(): pr=model.inference(imgs,intrinsics=Ks.copy(),process_res=504,process_res_method='upper_bound_resize')
        deps.append(np.asarray(pr.depth,np.float32)); Kps.append(np.asarray(pr.intrinsics,np.float64))
    np.savez(cache,dep=np.stack(deps),Kp=np.stack(Kps),frames=frames)
C=np.load(cache); DEP,KP=C['dep'],C['Kp']; h,w=DEP.shape[2:]
def calib_T(v):
    c=CAMS[v]; T=np.eye(4); T[:3,:3]=c['R_world_to_cam']; T[:3,3]=c['t_world_to_cam']; return T
clouds=[]
for k in frames:
    _,Xd=d405_depth_in_color(k); clouds.append(Xd[(Xd[:,2]>60)&(Xd[:,2]<450)])
trees=[cKDTree(X) for X in clouds]
def render(X,Pinv,K):   # D405 points -> depth image of a view (z-buffer)
    Y=X@Pinv[:3,:3].T+Pinv[:3,3]; Y=Y[Y[:,2]>10]; u=np.round(Y[:,0]/Y[:,2]*K[0,0]+K[0,2]).astype(int); v=np.round(Y[:,1]/Y[:,2]*K[1,1]+K[1,2]).astype(int)
    m=(u>=0)&(u<w)&(v>=0)&(v<h); Z=np.full((h,w),np.inf); np.minimum.at(Z,(v[m],u[m]),Y[m,2]); Z[~np.isfinite(Z)]=0; return Z
def affine(z,zr):
    a,b=np.median(zr/z),0.0
    for th in (30,15,8,5):
        r=zr-(a*z+b); m=np.abs(r)<th
        if m.sum()<200: break
        A=np.stack([z[m],np.ones(m.sum())],1); a,b=np.linalg.lstsq(A,zr[m],rcond=None)[0]
    return a,b
def view_points(fi,i,v,P,a,b,step=3):
    d=DEP[fi,i]; K=KP[fi,i]; vv,uu=np.mgrid[0:h:step,0:w:step]; z=d[vv,uu]; m=z>0; z=a*z[m]+b; uu,vv=uu[m],vv[m]
    X=np.stack([(uu-K[0,2])/K[0,0]*z,(vv-K[1,2])/K[1,1]*z,z],1); return X@P[:3,:3].T+P[:3,3]
def umeyama_rigid(A,B):
    ma,mb=A.mean(0),B.mean(0); U,S,Vt=np.linalg.svd((B-mb).T@(A-ma)); d=np.sign(np.linalg.det(U@Vt)); R=U@np.diag([1,1,d])@Vt; return R,mb-R@ma
def evaluate(T,tag):
    out={}
    for i,v in enumerate(views,1):
        P=T@np.linalg.inv(calib_T(v)); ds=[]; ab=[]
        for fi in range(len(frames)):
            Zr=render(clouds[fi],np.linalg.inv(P),KP[fi,i]); d=DEP[fi,i]; m=(Zr>0)&(d>0)
            a,b=affine(d[m],Zr[m]); ab.append((a,b))
            X=view_points(fi,i,v,P,a,b); dd,_=trees[fi].query(X[::4]); ds.append(dd)
        dd=np.concatenate(ds); out[v]=dict(p50=float(np.median(dd[dd<30])),in4=float((dd<4).mean()),a=float(np.median([x[0] for x in ab])),b=float(np.median([x[1] for x in ab])))
    print(tag,{v:{k:round(x,2) for k,x in o.items()} for v,o in out.items()},flush=True); return out
inits={'world_avg':np.array(P0['T_world_to_d405'])}
for v in views: inits[f'via{v}']=np.array(P0['A'][str(v)])@calib_T(v)
best=None
for name,T in inits.items():
    for it in range(12):
        src=[];dst=[]
        for i,v in enumerate(views,1):
            P=T@np.linalg.inv(calib_T(v))
            for fi in range(0,len(frames),2):
                Zr=render(clouds[fi],np.linalg.inv(P),KP[fi,i]); d=DEP[fi,i]; m=(Zr>0)&(d>0)
                if m.sum()<500: continue
                a,b=affine(d[m],Zr[m]); X=view_points(fi,i,v,P,a,b,step=6)
                th=[30,20,15,10,8,6,5,4,4,4,4,4][it]; dd,j=trees[fi].query(X,distance_upper_bound=th); mm=np.isfinite(dd)
                src.append(X[mm]); dst.append(clouds[fi][j[mm]])
        R,t=umeyama_rigid(np.concatenate(src),np.concatenate(dst)); dT=np.eye(4); dT[:3,:3]=R; dT[:3,3]=t; T=dT@T
    o=evaluate(T,f'init {name}:'); sc=np.mean([x['p50'] for x in o.values()])
    if best is None or sc<best[0]: best=(sc,name,T,o)
print('best',best[1],round(best[0],2))
T=best[2]; P0['T_world_to_d405_rig']=T.tolist(); P0['R']={v:(T@np.linalg.inv(calib_T(v))).tolist() for v in views}
P0['R_eval']={v:o for v,o in best[3].items()}; P0['R_note']='rig-constrained (RGB calibration + one rigid transform fitted to D405); per-frame affine depth fit'
json.dump(P0,open(f'{OUT}/poses.json','w'),indent=1)
for v in views: print('view',v,'centre in D405 frame',np.array(P0['R'][v])[:3,3].round(1))
