"""Stage B2: second depth camera (D405-845) -> sponge-frame height maps on the same grid as run_recon.
Init from calibration (world->depth of 845, world->colour of 754), refine with point-to-plane ICP on rest frames.
Usage: d405b.py [register|heights]"""
import sys, json, time, numpy as np, pandas as pd, cv2
from scipy.spatial import cKDTree
sys.path.insert(0,'/mnt/afs_engine/linrui/sensor_recon/recon')
from recon_common import *
O='/mnt/afs_engine/linrui/sensor_recon/recon'
S2='427622272845'; C1=json.load(open(D/f'calibration/d405_world_{SER}.json')); C2=json.load(open(D/f'calibration/d405_world_{S2}.json'))
C2w=C2; C2=json.load(open(D/f'd405_{S2}/d455.json'))   # recorded depth is 848x480: use the stream intrinsics, not the 1280x720 calibration ones
G=json.load(open(f'{O}/geometry.json')); c0=np.array(G['plane_point']); Rs=np.array(G['R_cam_to_sponge'])
X0,X1,Y0,Y1,S=-100.,120.,-110.,50.,2.0; nx,ny=int((X1-X0)/S),int((Y1-Y0)/S)
PU=dict(x0=9.5,x1=23.0,y0=-53.6,y1=-17.6); MARG=2.5
df=pd.read_csv(D/'frames_aligned.csv'); N=len(df)
def to_s(X): return (X-c0)@Rs.T
def raw_pts(ser,k,C):
    raw=cv2.imread(str(D/f'd405_{ser}/depth/{k:09d}.png'),-1)
    if raw is None: return None
    Kd=C['depth_intrinsics']; v,u=np.nonzero(raw); z=raw[v,u]*C['depth_scale_m']*1000.
    m=(z>60)&(z<450); u,v,z=u[m],v[m],z[m]
    return np.stack([(u-Kd['ppx'])/Kd['fx']*z,(v-Kd['ppy'])/Kd['fy']*z,z],1)
# 845 depth frame -> world -> 754 colour frame (the frame run_recon uses before to_s)
Rwd=np.array(C2w['R_world_to_depth']); twd=np.array(C2w['t_world_to_depth'])
Rwc=np.array(C1['R_world_to_color']); twc=np.array(C1['t_world_to_color'])
R0=Rwc@Rwd.T; t0=twc-R0@twd
def hmap(Q):
    m=(Q[:,2]>-45)&(Q[:,2]<8)&~((Q[:,0]>PU['x0']-MARG)&(Q[:,0]<PU['x1']+MARG)&(Q[:,1]>PU['y0']-MARG)&(Q[:,1]<PU['y1']+MARG))
    Q=Q[m]; i=((Q[:,0]-X0)/S).astype(int); j=((Q[:,1]-Y0)/S).astype(int); ok=(i>=0)&(i<nx)&(j>=0)&(j<ny)&(Q[:,0]>=X0)&(Q[:,1]>=Y0)
    s=pd.DataFrame(dict(c=j[ok]*nx+i[ok],z=Q[ok,2])).groupby('c').z.median()
    H=np.full(nx*ny,np.nan,np.float32); H[s.index.values]=s.values; return H.reshape(ny,nx)
def box(Q): return (Q[:,0]>X0-20)&(Q[:,0]<X1+20)&(Q[:,1]>Y0-40)&(Q[:,1]<Y1+20)&(Q[:,2]>-50)&(Q[:,2]<10)

if sys.argv[1]=='register':
    rest=[k for k in range(0,200,10) if df.load_N_smooth.fillna(0)[k]<0.2]
    A=np.concatenate([to_s(d405_depth_in_color(k)[1])[::2] for k in rest]); A=A[box(A)]
    B=np.concatenate([raw_pts(S2,k,C2)[::2] for k in rest])
    Bs=to_s(B@R0.T+t0); B=B[box(Bs)]
    print('754 pts',len(A),'845 pts in box',len(B))
    print('845 extent (calib init) x',np.percentile(to_s(B@R0.T+t0)[:,0],[1,99]).round(0),'y',np.percentile(to_s(B@R0.T+t0)[:,1],[1,99]).round(0))
    print('754 extent x',np.percentile(A[:,0],[1,99]).round(0),'y',np.percentile(A[:,1],[1,99]).round(0))
    rng=np.random.default_rng(0); A=A[rng.choice(len(A),min(len(A),150000),replace=False)]
    tr=cKDTree(A); _,nb=tr.query(A,k=12); nrm=np.zeros_like(A)
    for i0 in range(0,len(A),20000):
        P=A[nb[i0:i0+20000]]-A[nb[i0:i0+20000]].mean(1,keepdims=True); C=np.einsum('nki,nkj->nij',P,P); nrm[i0:i0+20000]=np.linalg.eigh(C)[1][:,:,0]
    # work in sponge frame: T maps 845 sponge-frame(init) points onto 754 sponge frame
    Bi=to_s(B@R0.T+t0); Bi=Bi[rng.choice(len(Bi),min(len(Bi),100000),replace=False)]
    R=np.eye(3); t=np.zeros(3)
    for it,th in enumerate([20,20,10,10,6,4,3,3,2,2,2,2]):
        Q=Bi@R.T+t; d,j=tr.query(Q); m=d<th; p,q,n=Q[m],A[j[m]],nrm[j[m]]
        r=((q-p)*n).sum(1); J=np.c_[np.cross(p,n),n]; x=np.linalg.lstsq(J,r,rcond=None)[0]
        w=x[:3]; dR=cv2.Rodrigues(w)[0]; R=dR@R; t=dR@t+x[3:]
        print(f'icp {it} th {th} matched {m.mean():.2f} p2plane med {np.median(np.abs(r)):.2f} mm')
    Q=Bi@R.T+t; d,j=tr.query(Q); m=d<3; r=np.abs(((A[j[m]]-Q[m])*nrm[j[m]]).sum(1))
    print('final overlap frac',m.mean().round(2),'|r| median',np.median(r).round(2),'p90',np.percentile(r,90).round(2))
    print('correction: rot deg',np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])).round(2),'t mm',t.round(2))
    Bf=to_s(B@R0.T+t0)@R.T+t
    print('845 extent (refined) x',np.percentile(Bf[:,0],[1,99]).round(0),'y',np.percentile(Bf[:,1],[1,99]).round(0))
    json.dump(dict(R0=R0.tolist(),t0=t0.tolist(),R=R.tolist(),t=t.tolist()),open(f'{O}/d405b_reg.json','w'),indent=1)
    H1=hmap(A); H2=hmap(Bf); b=np.isfinite(H1)&np.isfinite(H2)
    print('rest height maps: 754 cells',np.isfinite(H1).sum(),'845 cells',np.isfinite(H2).sum(),'both',b.sum(),'diff median',np.nanmedian(H2[b]-H1[b]).round(2),'|diff| p90',np.percentile(np.abs(H2[b]-H1[b]),90).round(2))
else:
    T=json.load(open(f'{O}/d405b_reg.json')); R0,t0,R,t=[np.array(T[k]) for k in ('R0','t0','R','t')]
    HD2=np.full((N,ny,nx),np.nan,np.float16); last=None; t1=time.time()
    for k in range(N):
        ok=bool(df.loc[k,f'd405_{S2}_ok'])
        X=raw_pts(S2,k,C2) if ok else None
        if X is None: HD2[k]=last if last is not None else np.nan; continue
        last=hmap(to_s(X@R0.T+t0)@R.T+t); HD2[k]=last
        if k%200==0: print(k,f'{time.time()-t1:.0f}s',flush=True)
    np.savez_compressed(f'{O}/cache/hd845.npz',HD2=HD2,grid=np.array([X0,X1,Y0,Y1,S]))
    print('DONE',time.time()-t1)
