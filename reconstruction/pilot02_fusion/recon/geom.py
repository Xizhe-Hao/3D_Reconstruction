"""Sponge frame + punch geometry from D405-754 alone. Writes recon/geometry.json"""
import sys, json, numpy as np, pandas as pd, cv2
sys.path.insert(0,'/mnt/afs_engine/linrui/sensor_recon/recon')
from recon_common import *
df=pd.read_csv(D/'frames_aligned.csv')
def pts(k):
    Z,X=d405_depth_in_color(k); return X
# rest cloud: frames 0..39 stacked
R=np.concatenate([pts(k)[::3] for k in range(0,40,4)])
R=R[(R[:,2]>60)&(R[:,2]<400)]
# RANSAC plane, prefer the largest plane among points near the image centre ray region
rng=np.random.default_rng(0); best=(0,None)
Rr=R[rng.choice(len(R),min(50000,len(R)),replace=False)]
for _ in range(1500):
    s=Rr[rng.choice(len(Rr),3,replace=False)]; n=np.cross(s[1]-s[0],s[2]-s[0]); nn=np.linalg.norm(n)
    if nn<1e-6: continue
    n/=nn; d=-n@s[0]; inl=np.abs(Rr@n+d)<2.0
    if inl.sum()>best[0]: best=(inl.sum(),(n,d))
n,d=best[1]; inl=np.abs(R@n+d)<2.0
P=R[inl]; c=P.mean(0); u,s,vt=np.linalg.svd(P-c,full_matrices=False); n=vt[2]; 
if n[2]>0: n=-n            # normal points toward the camera (camera looks along +z)
print('plane inliers',inl.sum(),'of',len(R),'rms',np.sqrt(np.mean(((P-c)@n)**2)).round(2),'normal',n.round(3))
# sponge frame axes: z=n (up), x = camera x projected onto plane
ex=np.array([1.,0,0]); ex-=n*(ex@n); ex/=np.linalg.norm(ex); ey=np.cross(n,ex)
Rs=np.stack([ex,ey,n]); to_s=lambda X:(X-c)@Rs.T
S=to_s(P); print('top plane extent x',np.percentile(S[:,0],[1,99]).round(0),'y',np.percentile(S[:,1],[1,99]).round(0))
# punch at peak of press 11: points 5..60 mm above the plane
pk=int(df.loc[df[df.press==11].load_N_smooth.idxmax(),'frame_index'])
Q=to_s(pts(pk)); up=Q[(Q[:,2]>8)&(Q[:,2]<70)]
# keep the biggest connected blob in xy
img=np.zeros((400,400),np.uint8); ij=np.clip(((up[:,:2]+200)).astype(int),0,399); img[ij[:,1],ij[:,0]]=255
img=cv2.morphologyEx(img,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); n_,lab,st,cen=cv2.connectedComponentsWithStats(img)
big=1+np.argmax(st[1:,4]); sel=lab[ij[:,1],ij[:,0]]==big; up=up[sel]
rect=cv2.minAreaRect(up[:,:2].astype(np.float32))
print('punch blob pts',len(up),'minAreaRect centre',np.round(rect[0],1),'size',np.round(rect[1],1),'angle',round(rect[2],1),'z range',np.percentile(up[:,2],[5,95]).round(1))
# per-press contact crosshead position
f=df[df.indentation_mm.notna()]
dc=(f.distance_mm+f.indentation_mm).groupby(f.press).median()
print('contact crosshead position per press (mm):',dc.round(2).to_dict())
geom=dict(reference='D405 262122272754 colour camera (undistorted, cropped 640x480)',plane_point=c.tolist(),R_cam_to_sponge=Rs.tolist(),
          punch=dict(centre_xy=list(rect[0]),size=list(rect[1]),angle_deg=rect[2],from_frame=pk),contact_distance_mm=dc.to_dict())
json.dump(geom,open('/mnt/afs_engine/linrui/sensor_recon/recon/geometry.json','w'),indent=1)
# figure: top view rest + punch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
A=to_s(R); fig,ax=plt.subplots(1,2,figsize=(14,6))
sc=ax[0].scatter(A[::10,0],A[::10,1],c=A[::10,2],s=1,vmin=-30,vmax=10); plt.colorbar(sc,ax=ax[0]); ax[0].set_aspect('equal'); ax[0].set_title('rest, sponge frame, z (mm)')
sc=ax[1].scatter(Q[::5,0],Q[::5,1],c=Q[::5,2],s=1,vmin=-20,vmax=40); plt.colorbar(sc,ax=ax[1]); ax[1].set_aspect('equal'); ax[1].set_title(f'frame {pk} (press 11 peak)')
box=cv2.boxPoints(rect); ax[1].plot(*np.r_[box,box[:1]].T,'r-')
for a in ax: a.set_xlim(-120,120); a.set_ylim(-120,120)
plt.savefig('/tmp/sr_geom.png',dpi=70)
