"""Stage B: per-frame DA3 (D405 colour + RGB 0,1,2, intrinsics only), per-view affine depth fit to D405,
height maps on the sponge grid. Usage: run_recon.py SHARD NSHARD"""
import sys, json, os, time, numpy as np, pandas as pd, torch
sys.path.insert(0,'/mnt/afs_engine/linrui/sensor_recon/recon')
from recon_common import *
from depth_anything_3.api import DepthAnything3
OUT='/mnt/afs_engine/linrui/sensor_recon/recon'
sh,nsh=int(sys.argv[1]),int(sys.argv[2])
G=json.load(open(f'{OUT}/geometry.json')); c0=np.array(G['plane_point']); Rs=np.array(G['R_cam_to_sponge'])
PZ=json.load(open(f'{OUT}/poses.json')); views=[0,1,2]; POSE={v:np.array(PZ['C'][str(v)]) for v in views}
X0,X1,Y0,Y1,S=-100.,120.,-110.,50.,2.0; nx,ny=int((X1-X0)/S),int((Y1-Y0)/S)
PU=dict(x0=9.5,x1=23.0,y0=-53.6,y1=-17.6); MARG=2.5
df=pd.read_csv(D/'frames_aligned.csv'); N=len(df)
b=np.linspace(0,N,nsh+1).astype(int); frames=range(b[sh],b[sh+1])
model=DepthAnything3.from_pretrained(f'/mnt/afs_engine/linrui/sensor_recon/3D_Reconstruction/reconstruction/outputs/models/DA3-GIANT').to('cuda').eval()
def to_s(X): return (X-c0)@Rs.T
def hmap(Q):
    m=(Q[:,2]>-45)&(Q[:,2]<8)&~((Q[:,0]>PU['x0']-MARG)&(Q[:,0]<PU['x1']+MARG)&(Q[:,1]>PU['y0']-MARG)&(Q[:,1]<PU['y1']+MARG))
    Q=Q[m]; i=((Q[:,0]-X0)/S).astype(int); j=((Q[:,1]-Y0)/S).astype(int); ok=(i>=0)&(i<nx)&(j>=0)&(j<ny)&(Q[:,0]>=X0)&(Q[:,1]>=Y0)
    s=pd.DataFrame(dict(c=j[ok]*nx+i[ok],z=Q[ok,2])).groupby('c').z.median()
    H=np.full(nx*ny,np.nan,np.float32); H[s.index.values]=s.values; return H.reshape(ny,nx)
def render(X,Pinv,K,h,w):
    Y=X@Pinv[:3,:3].T+Pinv[:3,3]; Y=Y[Y[:,2]>10]; u=np.round(Y[:,0]/Y[:,2]*K[0,0]+K[0,2]).astype(int); v=np.round(Y[:,1]/Y[:,2]*K[1,1]+K[1,2]).astype(int)
    m=(u>=0)&(u<w)&(v>=0)&(v<h); Z=np.full((h,w),np.inf); np.minimum.at(Z,(v[m],u[m]),Y[m,2]); Z[~np.isfinite(Z)]=0; return Z
def affine(z,zr):
    a,b=np.median(zr/z),0.0
    for th in (30,15,8,5):
        r=zr-(a*z+b); m=np.abs(r)<th
        if m.sum()<200: break
        a,b=np.linalg.lstsq(np.stack([z[m],np.ones(m.sum())],1),zr[m],rcond=None)[0]
    r=zr-(a*z+b); return a,b,float(np.median(np.abs(r)))
readers={v:RGBReader(v,frames[0]) for v in views}
HD=np.full((len(frames),ny,nx),np.nan,np.float16); HV=np.full((len(frames),3,ny,nx),np.nan,np.float16); AB=np.zeros((len(frames),3,3),np.float32)
lastX=None; t0=time.time()
for fi,k in enumerate(frames):
    imgs=[d405_color(k)]+[readers[v].read() for v in views]
    _,Xd=d405_depth_in_color(k)
    okd=bool(df.loc[k,f'd405_{SER}_ok']) if f'd405_{SER}_ok' in df else True
    if Xd is None or not okd: Xd=lastX
    else: Xd=Xd[(Xd[:,2]>60)&(Xd[:,2]<450)]; lastX=Xd; HD[fi]=hmap(to_s(Xd))
    Ks=np.stack([d405_K()]+[rgb_K(v) for v in views]).astype(np.float32)
    with torch.no_grad(): pr=model.inference(imgs,intrinsics=Ks.copy(),process_res=504,process_res_method='upper_bound_resize')
    dep=np.asarray(pr.depth,np.float32); Kp=np.asarray(pr.intrinsics,np.float64); h,w=dep.shape[1:]
    for i,v in enumerate(views,1):
        P=POSE[v]; Zr=render(Xd,np.linalg.inv(P),Kp[i],h,w); d=dep[i]; m=(Zr>0)&(d>0)
        if m.sum()<500: continue
        a,bb,r=affine(d[m],Zr[m]); AB[fi,i-1]=(a,bb,r)
        vv,uu=np.nonzero(d>0); z=a*d[vv,uu]+bb
        X=np.stack([(uu-Kp[i,0,2])/Kp[i,0,0]*z,(vv-Kp[i,1,2])/Kp[i,1,1]*z,z],1)@P[:3,:3].T+P[:3,3]
        HV[fi,i-1]=hmap(to_s(X))
    if fi%20==0: print(f'shard {sh} frame {k} ({fi+1}/{len(frames)}) {time.time()-t0:.0f}s affine res {AB[fi,:,2].round(2)}',flush=True)
np.savez_compressed(f'{OUT}/cache/shard_{sh:02d}.npz',frames=np.array(list(frames)),HD=HD,HV=HV,AB=AB,grid=np.array([X0,X1,Y0,Y1,S]))
print('DONE',sh,time.time()-t0)
