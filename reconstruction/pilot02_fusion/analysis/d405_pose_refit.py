import json, cv2, numpy as np, pathlib, sys
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot
D=pathlib.Path('/mnt/afs_engine/linrui/sensor_recon/data/drive_20261201/pilot02_20261123_share')
cal=json.load(open(D/'calibration/blackfly_calibration.json')); cams={c['index']:c for c in cal['cameras']}
k=int(sys.argv[2]) if len(sys.argv)>2 else 1548; s=sys.argv[1]
ims={}
for v,name in [(0,'camera_0_26182177_6fps.mp4'),(2,'camera_2_26224284_6fps.mp4')]:
    c=cams[v]; cap=cv2.VideoCapture(str(D/'video'/name)); cap.set(cv2.CAP_PROP_POS_FRAMES,k); ok,im=cap.read()
    g=cv2.cvtColor(cv2.undistort(im,np.array(c['K']),np.array(c['dist'])),cv2.COLOR_BGR2GRAY).astype(np.float32)
    ims[v]=g
def sampler(v,P,img):
    c=cams[v]; K=np.array(c['K'],float)
    Xc=P@np.array(c['R_world_to_cam']).T+np.array(c['t_world_to_cam']); uv=Xc[:,:2]/Xc[:,2:]@np.diag([K[0,0],K[1,1]])+[K[0,2],K[1,2]]
    out=cv2.remap(img,uv[:,0].astype(np.float32).reshape(200,-1),uv[:,1].astype(np.float32).reshape(200,-1),cv2.INTER_LINEAR,borderValue=np.nan).ravel()
    out[Xc[:,2]<=0]=np.nan; return out
c=json.load(open(D/f'calibration/d405_world_{s}.json')); st=json.load(open(D/f'd405_{s}/d455.json')); K=st['depth_intrinsics']
raw=cv2.imread(str(D/f'd405_{s}/depth/{k:09d}.png'),-1); v,u=np.nonzero(raw); z=raw[v,u]*st['depth_scale_m']*1000.
sel=(z>80)&(z<350); v,u,z=v[sel],u[sel],z[sel]
X=np.stack([(u-K['ppx'])/K['fx']*z,(v-K['ppy'])/K['fy']*z,z],1)
rng=np.random.default_rng(0); X=X[rng.choice(len(X),min(40000,len(X)),replace=False)]
R0=np.array(c['R_world_to_depth']); t0=np.array(c['t_world_to_depth'])
# parametrise camera->world: P_w = R0.T (X - t0) perturbed: P_w = Rd @ (R0.T@(X-t0)) + td  (perturbation in world frame about sponge centre)
base=(X-t0)@R0; ctr=np.median(base,0)
def apply(p,Xb=base):
    Rd=Rot.from_rotvec(p[:3]).as_matrix(); return (Xb-ctr)@Rd.T+ctr+p[3:]
def cost(p,blur):
    P=apply(p); a=sampler(0,P,blur[0]); b=sampler(2,P,blur[2]); m=np.isfinite(a)&np.isfinite(b)
    if m.sum()<5000: return 1.0
    return -np.corrcoef(a[m],b[m])[0,1]
p=np.zeros(6)
for sig in [15,8,4,2,0]:
    blur={v:(cv2.GaussianBlur(ims[v],(0,0),sig) if sig else ims[v]) for v in ims}
    # coarse grid on translation at the coarsest level
    if sig==15:
        best=(cost(p,blur),p.copy())
        for dx in range(-60,61,15):
            for dy in range(-60,61,15):
                for dz in range(-30,31,15):
                    q=np.r_[0,0,0,dx,dy,dz]; cc=cost(q,blur)
                    if cc<best[0]: best=(cc,q)
        p=best[1]; print('grid best',best[0].round(3),p)
    r=minimize(cost,p,args=(blur,),method='Powell',options={'xtol':1e-4,'ftol':1e-5,'maxfev':4000})
    p=r.x; print(f'sigma {sig}: NCC={-r.fun:.3f} rot(deg)={np.degrees(np.linalg.norm(p[:3])):.2f} t={p[3:].round(2)}',flush=True)
Rd=Rot.from_rotvec(p[:3]).as_matrix()
# new world->depth: P_w = Rd (R0.T (X - t0) - ctr) + ctr + td  =>  X = R0 Rd.T (P_w - ctr - td) + R0 ctr + t0
Rn=R0@Rd.T; tn=-Rn@(ctr+p[3:])+R0@ctr+t0
out=dict(serial=s,frame=k,ncc=float(-r.fun),R_world_to_depth=Rn.tolist(),t_world_to_depth=tn.tolist(),delta_rotvec=p[:3].tolist(),delta_t_mm=p[3:].tolist(),
         intrinsics='d455.json depth_intrinsics (848x480)',method='maximise NCC of cam0/cam2 grey values sampled at D405 points (cams 0,2 = good calibration)')
pathlib.Path('/mnt/afs_engine/linrui/sensor_recon/calib').mkdir(exist_ok=True)
json.dump(out,open(f'/mnt/afs_engine/linrui/sensor_recon/calib/d405_world_{s}_refit.json','w'),indent=1)
print('saved',out['ncc'])
