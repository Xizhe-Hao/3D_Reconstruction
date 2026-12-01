"""D405 depth -> world height maps -> displacement field per frame (reference surface for pilot02).
Usage: python d405_field.py [--stride N]   writes sensor_recon/analysis/d405_field/"""
import json, sys, cv2, numpy as np, pandas as pd, pathlib, argparse
from concurrent.futures import ThreadPoolExecutor
D=pathlib.Path('/mnt/afs_engine/linrui/sensor_recon/data/drive_20261201/pilot02_20261123_share')
O=pathlib.Path('/mnt/afs_engine/linrui/sensor_recon/analysis/d405_field'); O.mkdir(parents=True,exist_ok=True)
ap=argparse.ArgumentParser(); ap.add_argument('--stride',type=int,default=1); ap.add_argument('--cell',type=float,default=2.0)
ap.add_argument('--zwin',type=float,nargs=2,default=(5.0,60.0)); ap.add_argument('--xy',type=float,nargs=4,default=(-45.0,25.0,-190.0,-60.0),help='xmin xmax ymin ymax world mm'); a=ap.parse_args()
df=pd.read_csv(D/'frames_aligned.csv')
SER=['262122272754','427622272845']
cal={s:json.load(open(D/f'calibration/d405_world_{s}.json')) for s in SER}
def world(s,k):
    p=D/f'd405_{s}/depth/{int(k):09d}.png'
    if not p.exists(): return None
    raw=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
    if raw is None: return None
    c=cal[s]; K=json.load(open(D/f'd405_{s}/d455.json'))['depth_intrinsics']
    v,u=np.nonzero(raw); z=raw[v,u].astype(np.float64)*c['depth_scale_m']*1000
    corr=c.get('depth_correction') or {}
    if s=='427622272845' or (173<=np.median(z)<=229):   # README: ...754 fit valid only 173-229 mm
        z=(z-corr.get('offset_mm',0))/(1+corr.get('scale_error',0))
    X=np.stack([(u-K['ppx'])/K['fx']*z,(v-K['ppy'])/K['fy']*z,z],1)
    R=np.array(c['R_world_to_depth']); t=np.array(c['t_world_to_depth'])
    return (X-t)@R
# grid extent from frame 0
P0=np.concatenate([w for s in SER if (w:=world(s,0)) is not None])
print('frame0 world pts',P0.shape, 'z pct',np.percentile(P0[:,2],[5,50,95]).round(1))
if a.xy is None:
    top=P0[P0[:,2]>np.percentile(P0[:,2],60)]
    x0,x1=np.percentile(top[:,0],[2,98]); y0,y1=np.percentile(top[:,1],[2,98])
else: x0,x1,y0,y1=a.xy
nx=int((x1-x0)/a.cell); ny=int((y1-y0)/a.cell)
print('grid x',round(x0,1),round(x1,1),'y',round(y0,1),round(y1,1),nx,ny)
def hmap(P):
    if P is None: return np.full((ny,nx),np.nan)
    ix=((P[:,0]-x0)/a.cell).astype(int); iy=((P[:,1]-y0)/a.cell).astype(int)
    m=(ix>=0)&(ix<nx)&(iy>=0)&(iy<ny)&(P[:,2]>a.zwin[0])&(P[:,2]<a.zwin[1]); ix,iy,z=ix[m],iy[m],P[m,2]
    H=np.full(nx*ny,np.nan); lin=iy*nx+ix
    o=np.lexsort((z,lin)); lin,z=lin[o],z[o]
    u,st,cnt=np.unique(lin,return_index=True,return_counts=True)
    H[u]=z[st+cnt//2]   # median z per cell
    return H.reshape(ny,nx)
frames=df.frame_index.values[::a.stride]
def one(k):
    r=df.iloc[k]; hs=[]
    for s in SER:
        hs.append(hmap(world(s,k)) if int(r.get(f'd405_{s}_ok',1))==1 else np.full((ny,nx),np.nan))
    return hs
with ThreadPoolExecutor(16) as ex: H=np.array(list(ex.map(one,frames)))   # T,2,ny,nx
rest_idx=np.where(frames<40)[0]
rest=np.nanmedian(H[rest_idx],axis=0)
disp=rest[None]-H                      # + = pushed down, per sensor
disp[disp< -3.0]=np.nan                # cell >3 mm above rest = punch / arm, not sponge
fused=np.nanmean(disp,axis=1)          # T,ny,nx
np.savez_compressed(O/'d405_field.npz',frames=frames,disp=disp.astype(np.float32),fused=fused.astype(np.float32),rest=rest.astype(np.float32),
                    grid=np.array([x0,x1,y0,y1,a.cell]))
# per-frame summary: dent depth = 98th pct displacement over the sponge
rows=[]
for i,k in enumerate(frames):
    f=fused[i]; v=f[np.isfinite(f)]
    rows.append(dict(frame_index=int(k),dent_p98_mm=np.percentile(v,98) if v.size else np.nan,dent_max_mm=np.nanmax(f) if v.size else np.nan,
                     mean_disp_mm=np.nanmean(f) if v.size else np.nan,valid_cells=int(v.size),
                     agree_mm=np.nanmedian(np.abs(disp[i,0]-disp[i,1]))))
S=pd.DataFrame(rows).merge(df[['frame_index','load_N_smooth','indentation_mm','tactile_response','press','phase']],on='frame_index')
S.to_csv(O/'d405_per_frame.csv',index=False)
fr=S[S.load_N_smooth.notna()]
for a_,b_ in [('dent_p98_mm','indentation_mm'),('dent_p98_mm','load_N_smooth'),('dent_p98_mm','tactile_response'),('mean_disp_mm','tactile_response')]:
    x=fr[[a_,b_]].dropna(); print(f'{a_} vs {b_}: r={x[a_].corr(x[b_]):.3f} n={len(x)}')
print('two D405 agreement |d1-d2| median over frames (mm):',round(S.agree_mm.median(),3))
print(S[S.press>0].groupby('press')[['dent_p98_mm','dent_max_mm','indentation_mm','load_N_smooth','tactile_response']].max().round(2))
