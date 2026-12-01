"""Register D405-845 depth frame -> D405-754 colour frame using SIFT matches between the two colour images,
lifted to 3D with each camera's depth, then RANSAC Kabsch + point-to-plane ICP polish. Writes recon/d405b_reg.json"""
import sys, json, numpy as np, pandas as pd, cv2
from scipy.spatial import cKDTree
sys.path.insert(0,'/mnt/afs_engine/linrui/sensor_recon/recon')
from recon_common import *
O='/mnt/afs_engine/linrui/sensor_recon/recon'
G=json.load(open(f'{O}/geometry.json')); c0=np.array(G['plane_point']); Rs=np.array(G['R_cam_to_sponge'])
def to_s(X): return (X-c0)@Rs.T
def cam(ser):
    C=json.load(open(D/f'd405_{ser}/d455.json')); c=C['color_intrinsics']; Kd=C['depth_intrinsics']
    K=np.array([[c['fx'],0,c['ppx']],[0,c['fy'],c['ppy']],[0,0,1]]); dist=np.array(c['coeffs'])
    dc=C['depth_to_color']; R=np.array(dc['rotation_col_major']).reshape(3,3).T; t=np.array(dc['translation_m'])*1000
    return C,K,dist,Kd,R,t
def frame(ser,k):
    C,K,dist,Kd,R,t=cam(ser)
    im=cv2.undistort(cv2.imread(str(D/f'd405_{ser}/color/{k:09d}.jpg')),K,dist)
    raw=cv2.imread(str(D/f'd405_{ser}/depth/{k:09d}.png'),-1); v,u=np.nonzero(raw); z=raw[v,u]*C['depth_scale_m']*1000.
    m=(z>60)&(z<450); u,v,z=u[m],v[m],z[m]
    Xd=np.stack([(u-Kd['ppx'])/Kd['fx']*z,(v-Kd['ppy'])/Kd['fy']*z,z],1); Xc=Xd@R.T+t
    h,w=im.shape[:2]; uu=np.round(Xc[:,0]/Xc[:,2]*K[0,0]+K[0,2]).astype(int); vv=np.round(Xc[:,1]/Xc[:,2]*K[1,1]+K[1,2]).astype(int)
    ok=(uu>=0)&(uu<w)&(vv>=0)&(vv<h); P=np.full((h,w,3),np.nan,np.float32); Zb=np.full((h,w),np.inf)
    o=np.argsort(-Xc[ok,2]); idx=np.nonzero(ok)[0][o]; P[vv[idx],uu[idx]]=Xc[idx]   # nearest written last
    return im,P,Xd,Xc,R,t
def lift(P,kp):
    out=[]
    for x,y in kp:
        x,y=int(round(x)),int(round(y)); w=P[max(0,y-2):y+3,max(0,x-2):x+3].reshape(-1,3); w=w[np.isfinite(w[:,0])]
        out.append(np.median(w,0) if len(w)>=3 else [np.nan]*3)
    return np.array(out)
def kabsch(A,B):
    ca,cb=A.mean(0),B.mean(0); U,S,Vt=np.linalg.svd((A-ca).T@(B-cb)); d=np.sign(np.linalg.det(Vt.T@U.T))
    R=Vt.T@np.diag([1,1,d])@U.T; return R,cb-R@ca
sift=cv2.SIFT_create(8000); bf=cv2.BFMatcher()
SB='427622272845'
PA,PB=[],[]
for k in [0,40,80,120,160]:
    ia,Pa,_,_,_,_=frame(SER,k); ib,Pb,_,_,_,_=frame(SB,k)
    ka,da=sift.detectAndCompute(cv2.cvtColor(ia,cv2.COLOR_BGR2GRAY),None); kb,db=sift.detectAndCompute(cv2.cvtColor(ib,cv2.COLOR_BGR2GRAY),None)
    ms=[m for m,n in bf.knnMatch(db,da,k=2) if m.distance<0.75*n.distance]
    xb=lift(Pb,[kb[m.queryIdx].pt for m in ms]); xa=lift(Pa,[ka[m.trainIdx].pt for m in ms])
    g=np.isfinite(xa[:,0])&np.isfinite(xb[:,0]); PA.append(xa[g]); PB.append(xb[g]); print('frame',k,'matches',len(ms),'with depth',g.sum())
A=np.concatenate(PA); B=np.concatenate(PB)          # A: 754 colour frame, B: 845 colour frame
rng=np.random.default_rng(0); best=(0,None)
for _ in range(20000):
    s=rng.choice(len(A),3,replace=False); R,t=kabsch(B[s],A[s]); r=np.linalg.norm(B@R.T+t-A,axis=1); n=(r<4).sum()
    if n>best[0]: best=(n,(R,t))
R,t=best[1]
for th in (4,3,2.5):
    inl=np.linalg.norm(B@R.T+t-A,axis=1)<th; R,t=kabsch(B[inl],A[inl])
r=np.linalg.norm(B@R.T+t-A,axis=1); inl=r<2.5
print('RANSAC inliers',inl.sum(),'of',len(A),'residual median',np.median(r[inl]).round(2),'mm')
# inlier spread in sponge frame (check it is not a single cluster)
Si=to_s(A[inl]); print('inlier spread sponge-frame x',np.percentile(Si[:,0],[5,95]).round(0),'y',np.percentile(Si[:,1],[5,95]).round(0))
# compose: 845 depth frame -> 845 colour (R2,t2) -> 754 colour (R,t)
_,_,_,_,R2,t2=frame(SB,0)
Rf=R@R2; tf=R@t2+t
json.dump(dict(R0=Rf.tolist(),t0=tf.tolist(),R=np.eye(3).tolist(),t=[0,0,0],method='sift3d'),open(f'{O}/d405b_reg.json','w'),indent=1)
# evaluate on rest frame: height maps
_,_,XdB,_,_,_=frame(SB,0); Xa=d405_depth_in_color(0)[1]
QA=to_s(Xa); QB=to_s(XdB@Rf.T+tf)
def hm(Q):
    m=(Q[:,2]>-45)&(Q[:,2]<12); Q=Q[m]; i=((Q[:,0]+110)/4).astype(int); j=((Q[:,1]+140)/4).astype(int); ok=(i>=0)&(i<60)&(j>=0)&(j<52)
    s=pd.DataFrame(dict(c=j[ok]*60+i[ok],z=Q[ok,2])).groupby('c').z.median(); H=np.full(60*52,np.nan); H[s.index.values]=s.values; return H.reshape(52,60)
ha,hb=hm(QA),hm(QB); bb=np.isfinite(ha)&np.isfinite(hb); d=hb[bb]-ha[bb]
print('rest common cells',bb.sum(),'diff median',np.median(d).round(2),'|d| p50/p90',np.percentile(np.abs(d),[50,90]).round(2))
for j in range(52): print(f'{-140+4*j:5d} '+''.join('#' if bb[j,i] else 'A' if np.isfinite(ha[j,i]) else 'B' if np.isfinite(hb[j,i]) else '.' for i in range(60)))
