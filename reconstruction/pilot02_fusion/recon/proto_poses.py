import sys, numpy as np, torch
sys.path.insert(0,'/mnt/afs_engine/linrui/sensor_recon/recon')
from recon_common import *
from depth_anything_3.api import DepthAnything3
M='/mnt/afs_engine/linrui/sensor_recon/3D_Reconstruction/reconstruction/outputs/models/DA3-GIANT'
model=DepthAnything3.from_pretrained(M).to('cuda').eval()
views=[0,1,2]; frames=[int(a) for a in sys.argv[1:]] or [1548]
readers=None
for k in frames:
    imgs=[d405_color(k)]+[RGBReader(v,k).read() for v in views]
    Ks=np.stack([d405_K()]+[rgb_K(v) for v in views]).astype(np.float32)
    pr=model.inference(imgs,intrinsics=Ks.copy(),process_res=504,process_res_method='upper_bound_resize')
    dep=np.asarray(pr.depth,np.float32); ext=np.asarray(pr.extrinsics,np.float64); h,w=dep.shape[1:]
    Zt,_=d405_depth_in_color(k); Zt_s=cv2.resize(Zt,(w,h),interpolation=cv2.INTER_NEAREST)
    m=(Zt_s>0)&(dep[0]>0); s=np.median(Zt_s[m]/dep[0][m])
    r=Zt_s[m]-s*dep[0][m]
    print(f'frame {k}: proc {w}x{h}; D405 view scale {s:.2f} mm/unit, |res| p50 {np.percentile(np.abs(r),50):.2f} p90 {np.percentile(np.abs(r),90):.2f} mm')
    # put every view into the D405 colour frame (metric) and compare with D405 depth
    E=np.tile(np.eye(4),(4,1,1)); E[:,:3]=ext
    T0=E[0]
    Kp=np.asarray(pr.intrinsics,np.float64)
    for i,v in enumerate(views,1):
        vv,uu=np.nonzero(dep[i]>0); z=dep[i][vv,uu]
        Xv=np.stack([(uu-Kp[i,0,2])/Kp[i,0,0]*z,(vv-Kp[i,1,2])/Kp[i,1,1]*z,z,np.ones_like(z)],1)
        X0=(Xv@np.linalg.inv(E[i]).T@T0.T)[:,:3]*s
        uv=X0[:,:2]/X0[:,2:]@np.diag([Kp[0,0,0],Kp[0,1,1]])+[Kp[0,0,2],Kp[0,1,2]]
        ui,vi=uv[:,0].astype(int),uv[:,1].astype(int); ok=(ui>=0)&(ui<w)&(vi>=0)&(vi<h)&(X0[:,2]>0)
        zt=Zt_s[vi[ok],ui[ok]]; zz=X0[ok,2]; g=zt>0
        d=zz[g]-zt[g]; vis=np.abs(d)<30
        print(f'   view {v}: overlap {g.sum()} px; |z - D405| p50 {np.percentile(np.abs(d),50):.2f} mm, frac<5mm {(np.abs(d)<5).mean():.2f}; pose centre (D405 frame, mm) {(np.linalg.inv(T0@np.linalg.inv(E[i]))[:3,3]*0+ (T0@np.linalg.inv(E[i]))[:3,3]*s).round(0)}')
