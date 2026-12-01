"""Stage C: fuse D405 + corrected RGB height maps, punch overwrite, hole fill, export viewer data."""
import sys, json, glob, os, numpy as np, pandas as pd, cv2
from scipy import ndimage as ndi
sys.path.insert(0,'/mnt/afs_engine/linrui/sensor_recon/recon')
from recon_common import *
O='/mnt/afs_engine/linrui/sensor_recon/recon'; EX=f'{O}/viewer_data'; os.makedirs(EX,exist_ok=True)
sh=[np.load(f) for f in sorted(glob.glob(f'{O}/cache/shard_*.npz'))]
fr=np.concatenate([s['frames'] for s in sh]); HD=np.concatenate([s['HD'] for s in sh]).astype(np.float32)
HV=np.concatenate([s['HV'] for s in sh]).astype(np.float32); X0,X1,Y0,Y1,S=sh[0]['grid']
T,ny,nx=HD.shape; assert (fr==np.arange(T)).all(), 'missing frames'
# second depth camera D405-845 (recon/d405b*.py): merge -> HD; code 1=754 only, 2=845 only, 3=both (mean)
H2=np.load(f'{O}/cache/hd845.npz')['HD2'].astype(np.float32); assert H2.shape==HD.shape
f1,f2=np.isfinite(HD),np.isfinite(H2); agree=f1&f2&(np.abs(HD-H2)<3)
DSRC=np.where(agree,3,np.where(f1,1,np.where(f2,2,0))).astype(np.uint8)
HD=np.where(agree,(HD+H2)/2,np.where(f1,HD,H2)).astype(np.float32)
print('depth coverage per frame (cells): 754 %.0f, 845 %.0f, both-agree %.0f, merged %.0f'%(f1.sum()/T,f2.sum()/T,agree.sum()/T,np.isfinite(HD).sum()/T))
gx=X0+S*(np.arange(nx)+.5); gy=Y0+S*(np.arange(ny)+.5); GX,GY=np.meshgrid(gx,gy)
df=pd.read_csv(D/'frames_aligned.csv'); G=json.load(open(f'{O}/geometry.json'))
PU=dict(x0=9.5,x1=23.0,y0=-53.6,y1=-17.6)
foot=(GX>PU['x0'])&(GX<PU['x1'])&(GY>PU['y0'])&(GY<PU['y1'])
restf=df[(df.load_N_smooth.fillna(0)<0.2)&(df.distance_mm.fillna(196)>190)].frame_index.values
restf=restf[restf<200]
RD=np.nanmedian(HD[restf],0)
# per-frame per-view plane correction to D405 (robust), then rest maps of views
def plane_fix(hv,hd):
    g=np.isfinite(hv)&np.isfinite(hd)&(hd>-30)
    if g.sum()<80: return None
    A=np.c_[np.ones(g.sum()),GX[g],GY[g]]; r=hd[g]-hv[g]; m=np.ones(len(r),bool)
    for th in (10,5,3):
        c=np.linalg.lstsq(A[m],r[m],rcond=None)[0]; m=np.abs(r-A@c)<th
        if m.sum()<50: break
    return c, float(np.median(np.abs(r-A@c)))
VC=np.full_like(HV,np.nan); vres=np.full((T,3),np.nan)
for t in range(T):
    for v in range(3):
        o=plane_fix(HV[t,v],HD[t])
        if o is None: continue
        c,r=o; vres[t,v]=r
        if r<4: VC[t,v]=HV[t,v]+c[0]+c[1]*GX+c[2]*GY
print('per-view residual to D405 after plane fix (median over frames, mm):',np.nanmedian(vres,0).round(2),'views used frac',np.mean(vres<4,0).round(2))
RV=np.nanmedian(np.nanmedian(VC[restf],0),0)
REST=np.where(np.isfinite(RD),RD,RV)
mask=np.isfinite(RD)&(RD>-6)    # flat sponge top seen by the D405s at rest (rounded rim excluded)
lab,n=ndi.label(mask); big=np.argmax(np.bincount(lab.ravel())[1:])+1; mask=lab==big
mask=ndi.binary_closing(mask,np.ones((7,7)),iterations=2)|(foot&ndi.binary_dilation(mask,np.ones((7,7))))
mask=ndi.binary_fill_holes(mask)
# sponge top is convex: hull closes the punch-shadow notch that both D405s miss (filled by RGB / interpolation)
pts=np.argwhere(mask)[:,::-1].astype(np.int32); hull=np.zeros(mask.shape,np.uint8); cv2.fillConvexPoly(hull,cv2.convexHull(pts),1)
print('hull adds cells',int((hull.astype(bool)&~mask).sum())); mask=hull.astype(bool)
edge=mask&~ndi.binary_erosion(mask,np.ones((5,5)))
foot&=mask
# edge outliers: cells added by closing whose rest height is a gap/side reading -> treat as holes every frame
RM=ndi.generic_filter(np.where(mask&np.isfinite(REST),REST,np.nan),np.nanmedian,size=7,mode='nearest')
bad=mask&~foot&(~np.isfinite(REST)|(np.abs(REST-RM)>4))
REST=np.where(bad,RM,REST)
print('rest outlier cells treated as holes',int(bad.sum()))
print('grid',ny,nx,'sponge cells',mask.sum(),'footprint cells',foot.sum())
# punch bottom per frame (sponge frame z)
ring=ndi.binary_dilation(foot,np.ones((5,5)))&~foot&np.isfinite(RD)
z_surf0=float(np.nanmedian(REST[ring])); cd=G['contact_distance_mm']; cdk={int(float(k)):v for k,v in cd.items()}
pk=df.press.fillna(0).astype(int).values
near=np.zeros(T,int); last=1
for t in range(T):
    if pk[t]>0: last=pk[t]
    near[t]=pk[t] if pk[t]>0 else last
nxt=np.zeros(T,int); nn=12
for t in range(T-1,-1,-1):
    if pk[t]>0: nn=pk[t]
    nxt[t]=nn
use=np.where(pk>0,pk,nxt)            # between presses, use the upcoming press contact position
dist=df.distance_mm.values
bottom=np.array([z_surf0+(dist[t]-cdk[use[t]]) if np.isfinite(dist[t]) else z_surf0+9.5 for t in range(T)])
print('surface z at punch ring',round(z_surf0,2),'bottom z range',np.nanmin(bottom).round(1),np.nanmax(bottom).round(1))
H=np.full((T,ny,nx),np.nan,np.float32); SRC=np.zeros((T,ny,nx),np.uint8)
def fill(h,valid):
    idx=ndi.distance_transform_edt(~valid,return_distances=False,return_indices=True)
    f=h[tuple(idx)]; hole=~valid
    for _ in range(25):          # smooth the filled cells only (Laplace relaxation)
        f2=ndi.uniform_filter(f,3); f[hole]=f2[hole]
    return f
for t in range(T):
    h=HD[t].copy(); s=DSRC[t].copy()
    rv=np.nanmedian(VC[t],0) if np.isfinite(VC[t]).any() else np.full((ny,nx),np.nan)
    m=~np.isfinite(h)&np.isfinite(rv)&(np.abs(rv-np.nan_to_num(REST,nan=0))<25); h[m]=rv[m]
    bv=np.argmin(np.where(np.isfinite(VC[t]),np.abs(VC[t]-rv[None]),np.inf),0); s[m]=6+bv[m]   # RGB view closest to the median
    h[~mask]=np.nan; s[~mask]=0
    h[foot]=np.nan; s[foot]=0
    h[bad]=np.nan; s[bad]=0
    valid=np.isfinite(h)&mask
    f=fill(np.where(valid,h,0),valid)
    pf=foot&(f>bottom[t]); f[pf]=bottom[t]; s[pf]=4
    s[mask&~valid&(s==0)&~pf]=5
    f=np.where(valid,ndi.median_filter(f,3),f)
    fm=np.pad(np.where(mask,f,np.nan),2,constant_values=np.nan)
    md=np.nanmedian(np.lib.stride_tricks.sliding_window_view(fm,(5,5)).reshape(ny,nx,25),-1)
    ol=((s>=5)|edge)&np.isfinite(md)&(np.abs(f-md)>4)&~foot; f[ol]=md[ol]   # RGB/fill spikes (mask-aware median)
    f[~mask]=np.nan; H[t]=f; SRC[t]=s
# temporal smoothing of RGB-only and filled cells (3-frame median)
Hs=ndi.median_filter(H,size=(3,1,1)); sm=SRC>=5; H[sm]=Hs[sm]
SN={0:'none',1:'D405-754',2:'D405-845',3:'D405 754+845',4:'punch bottom (force gauge)',5:'interpolated',6:'RGB cam 0 (DA3)',7:'RGB cam 1 (DA3)',8:'RGB cam 2 (DA3)'}
# rest reference for cells without a D405 rest reading (hull-added / outliers): fused rest-frame median
RF=np.nanmedian(H[restf],0); nr=mask&(bad|~np.isfinite(RD)); REST=np.where(nr,RF,REST); print('rest from fused rest frames for cells',int(nr.sum()))
# crop to mask bbox
ys,xs=np.nonzero(mask); j0,j1,i0,i1=ys.min(),ys.max()+1,xs.min(),xs.max()+1
H=H[:,j0:j1,i0:i1]; SRC=SRC[:,j0:j1,i0:i1]; M=mask[j0:j1,i0:i1]; REST_c=REST[j0:j1,i0:i1]
q=np.where(np.isfinite(H),np.round(H*10),-32768).astype('<i2'); q.tofile(f'{EX}/heights.bin'); SRC.tofile(f'{EX}/source.bin')
# validation: dent at punch vs indentation, and visible-dent peak near punch
dent=np.nanmedian(H[:, :, :][:, M][:, :0],1) if False else None
pads=[f'r{r}c{c}' for r in range(1,5) for c in range(1,5)]
adc=df[[f'{p}_adc12' for p in pads]].values.astype(float); base=np.median(adc[:40],0); tac=np.clip(base-adc,0,None)
Hr=H-np.where(np.isfinite(REST_c),REST_c,0)[None]
ringc=ndi.binary_dilation(foot[j0:j1,i0:i1],np.ones((7,7)))&~foot[j0:j1,i0:i1]&M
vis_dent=-np.nanmedian(np.where(ringc[None],Hr,np.nan).reshape(T,-1),1)
vol=-np.nansum(np.where(M[None],np.minimum(Hr,0),0).reshape(T,-1),1)*S*S/1000.  # cm^3
ind=df.indentation_mm.values; ok=np.isfinite(ind)
print('ring dent vs indentation: r=%.3f, median |diff| %.2f mm'%(np.corrcoef(vis_dent[ok],ind[ok])[0,1],np.nanmedian(np.abs(vis_dent[ok]-ind[ok]))))
l=df.load_N_smooth.values; ok2=np.isfinite(l)
pp=pd.DataFrame(dict(p=pk,ind=ind,dent=vis_dent,load=l)).query('p>0').groupby('p').max().round(1); print(pp.T.to_string())
print('dent volume vs load r=%.3f, vs tactile_response r=%.3f'%(np.corrcoef(vol[ok2],l[ok2])[0,1],np.corrcoef(vol,df.tactile_response.values)[0,1]))
print('source share (sponge cells):',{SN[k]:round(float(((SRC==k)&M[None]).sum()/M.sum()/T),3) for k in range(1,9)})
f=lambda a:[None if not np.isfinite(x) else round(float(x),3) for x in a]
meta=dict(n_frames=T,fps=6,ny=int(j1-j0),nx=int(i1-i0),x0=float(gx[i0]),y0=float(gy[j0]),cell_mm=float(S),height_scale=0.1,nodata=-32768,
  source_codes={str(k):v for k,v in SN.items()},
  punch=dict(PU,height=60.0,note='footprint estimated: 13.5 mm from D405, 36 mm from RGB triangulation'),
  rest=f(REST_c.ravel()),
  frame=dict(t=f(df.t_s.values),load=f(df.load_N_smooth.values),distance=f(dist),indentation=f(ind),press=pk.tolist(),
             phase=df.phase.fillna('').tolist(),tactile_response=f(df.tactile_response.values),bottom=f(bottom),vis_dent=f(vis_dent),dent_volume=f(vol)),
  tactile=np.round(tac).astype(int).tolist(),pads=pads,
  view_residual_mm=f(np.nanmedian(vres,0)),frame_ref='sponge frame from D405-754 top-plane fit; z up, mm; D405-845 registered by SIFT-3D RANSAC')
json.dump(meta,open(f'{EX}/meta.json','w'))
np.save(f'{EX}/mask.npy',M)
# texture from rest D405 colour (4 px per cell) + cam 2 fallback
up=4; tx=float(gx[i0])-S/2+(np.arange((i1-i0)*up)+.5)*S/up; ty=float(gy[j0])-S/2+(np.arange((j1-j0)*up)+.5)*S/up; TX,TY=np.meshgrid(tx,ty)
Rz=cv2.resize(np.nan_to_num(np.where(np.isfinite(REST_c),REST_c,0)).astype(np.float32),(len(tx),len(ty)),interpolation=cv2.INTER_LINEAR)
Ps=np.stack([TX,TY,Rz],-1).reshape(-1,3); c0=np.array(G['plane_point']); Rs=np.array(G['R_cam_to_sponge']); Xc=Ps@Rs+c0
K=d405_K(); u=Xc[:,0]/Xc[:,2]*K[0,0]+K[0,2]; v=Xc[:,1]/Xc[:,2]*K[1,1]+K[1,2]
im=d405_color(int(restf[0])).astype(np.float32)
tex=np.zeros((len(Ps),3),np.float32); inb=(u>=0)&(u<W-1)&(v>=0)&(v<480)
tex[inb]=cv2.remap(im,u.reshape(len(ty),-1).astype(np.float32),v.reshape(len(ty),-1).astype(np.float32),cv2.INTER_LINEAR).reshape(-1,3)[inb]
PZ=json.load(open(f'{O}/poses.json')); P=np.array(PZ['C']['2']); Pi=np.linalg.inv(P); Y=Xc@Pi[:3,:3].T+Pi[:3,3]; Kr=rgb_K(2)
u2=Y[:,0]/Y[:,2]*Kr[0,0]+Kr[0,2]; v2=Y[:,1]/Y[:,2]*Kr[1,1]+Kr[1,2]; im2=RGBReader(2,int(restf[0])).read().astype(np.float32)
t2=cv2.remap(im2,u2.reshape(len(ty),-1).astype(np.float32),v2.reshape(len(ty),-1).astype(np.float32),cv2.INTER_LINEAR).reshape(-1,3)
tex[~inb]=t2[~inb]
cv2.imwrite(f'{EX}/texture.jpg',cv2.cvtColor(tex.reshape(len(ty),len(tx),3).clip(0,255).astype(np.uint8),cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,90])
print('exported',EX,os.listdir(EX))
