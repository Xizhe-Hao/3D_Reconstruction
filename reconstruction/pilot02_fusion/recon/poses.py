"""Stage A: metric poses of RGB cams 0,1,2 in the D405-754 colour frame from DA3 on rest frames."""
import sys, json, numpy as np, pandas as pd, torch
sys.path.insert(0,'/mnt/afs_engine/linrui/sensor_recon/recon')
from recon_common import *
from depth_anything_3.api import DepthAnything3
from scipy.spatial.transform import Rotation as Rot
M='/mnt/afs_engine/linrui/sensor_recon/3D_Reconstruction/reconstruction/outputs/models/DA3-GIANT'
model=DepthAnything3.from_pretrained(M).to('cuda').eval()
df=pd.read_csv(D/'frames_aligned.csv')
rest=df[(df.load_N_smooth.fillna(0)<0.2)&(df.distance_mm.fillna(196)>190)].frame_index.values
frames=rest[np.linspace(0,len(rest)-1,24).astype(int)]
views=[0,1,2]
def calib_T(v):
    c=CAMS[v]; T=np.eye(4); T[:3,:3]=c['R_world_to_cam']; T[:3,3]=c['t_world_to_cam']; return T
per={v:[] for v in views}; scales=[]; store=[]
for k in frames:
    imgs=[d405_color(k)]+[RGBReader(v,k).read() for v in views]
    Ks=np.stack([d405_K()]+[rgb_K(v) for v in views]).astype(np.float32)
    with torch.no_grad(): pr=model.inference(imgs,intrinsics=Ks.copy(),process_res=504,process_res_method='upper_bound_resize')
    dep=np.asarray(pr.depth,np.float32); ext=np.asarray(pr.extrinsics,np.float64); h,w=dep.shape[1:]
    Zt,_=d405_depth_in_color(k); Zs=cv2.resize(Zt,(w,h),interpolation=cv2.INTER_NEAREST)
    m=(Zs>0)&(dep[0]>0); s=np.median(Zs[m]/dep[0][m]); scales.append(s)
    E=np.tile(np.eye(4),(4,1,1)); E[:,:3]=ext
    for i,v in enumerate(views,1):
        T=E[0]@np.linalg.inv(E[i]); T[:3,3]*=s; per[v].append(T)     # cam_v -> d405 (mm)
    store.append((k,dep*s,np.asarray(pr.intrinsics,np.float64),Zs))
    print('frame',k,'scale',round(s,1),flush=True)
def avg(Ts):
    Ts=np.array(Ts); R=Rot.from_matrix(Ts[:,:3,:3]).mean().as_matrix(); t=np.median(Ts[:,:3,3],0)
    out=np.eye(4); out[:3,:3]=R; out[:3,3]=t; return out
A={v:avg(per[v]) for v in views}                                   # variant A: direct per-view
for v in views:
    Ts=np.array(per[v]); ang=[np.degrees(Rot.from_matrix(A[v][:3,:3].T@T[:3,:3]).magnitude()) for T in Ts]
    print(f'view {v}: centre {A[v][:3,3].round(1)}, spread t {np.std(Ts[:,:3,3],0).round(1)} mm, rot p50 {np.median(ang):.2f} deg')
W=[A[v]@calib_T(v) for v in views]                                  # world -> d405 estimates
Tw=avg(W)
for v,Wv in zip(views,W):
    print(f'  world->d405 via view {v}: dt {np.linalg.norm(Wv[:3,3]-Tw[:3,3]):.1f} mm, drot {np.degrees(Rot.from_matrix(Tw[:3,:3].T@Wv[:3,:3]).magnitude()):.2f} deg')
B={v:Tw@np.linalg.inv(calib_T(v)) for v in views}                  # variant B: calibration rig + one rigid transform
def score(P):
    out={}
    for v_i,v in enumerate(views,1):
        errs=[]
        for k,dep,Kp,Zs in store:
            vv,uu=np.nonzero(dep[v_i]>0); z=dep[v_i][vv,uu]
            X=np.stack([(uu-Kp[v_i,0,2])/Kp[v_i,0,0]*z,(vv-Kp[v_i,1,2])/Kp[v_i,1,1]*z,z,np.ones_like(z)],1)
            X0=(X@P[v].T)[:,:3]; uv=X0[:,:2]/X0[:,2:]@np.diag([Kp[0,0,0],Kp[0,1,1]])+[Kp[0,0,2],Kp[0,1,2]]
            ui,vi=uv[:,0].astype(int),uv[:,1].astype(int); ok=(ui>=0)&(ui<Zs.shape[1])&(vi>=0)&(vi<Zs.shape[0])&(X0[:,2]>0)
            zt=Zs[vi[ok],ui[ok]]; g=zt>0; errs.append(X0[ok,2][g]-zt[g])
        e=np.concatenate(errs); out[v]=(np.median(np.abs(e)).round(2),np.median(e).round(2),(np.abs(e)<5).mean().round(2))
    return out
print('score A (per-view DA3 poses): |dz| p50, bias, frac<5mm',score(A))
print('score B (calib rig + 1 rigid):',score(B))
json.dump(dict(frames=frames.tolist(),scale_median=float(np.median(scales)),A={v:A[v].tolist() for v in views},B={v:B[v].tolist() for v in views},
               T_world_to_d405=Tw.tolist(),note='T maps cam_v coords (mm) -> D405-754 colour frame (mm)'),open('/mnt/afs_engine/linrui/sensor_recon/recon/poses.json','w'),indent=1)
