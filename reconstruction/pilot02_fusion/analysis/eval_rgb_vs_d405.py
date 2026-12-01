"""Score an RGB (DA3) reconstruction's displacement field against the D405 field on the same grid.
python eval_rgb_vs_d405.py <result_dir>   -> <result_dir>/vs_d405/"""
import sys, json, pathlib, numpy as np, pandas as pd, cv2, warnings
warnings.filterwarnings('ignore')
R=pathlib.Path(sys.argv[1]); O=R/'vs_d405'; O.mkdir(exist_ok=True)
D=pathlib.Path('/mnt/afs_engine/linrui/sensor_recon/data/drive_20261201/pilot02_20261123_share')
x0,x1,y0,y1,cell=-45.,25.,-190.,-60.,2.; zw=(5.,60.)
nx=int((x1-x0)/cell); ny=int((y1-y0)/cell)
def hmap(P):
    ix=((P[:,0]-x0)/cell).astype(int); iy=((P[:,1]-y0)/cell).astype(int)
    m=(ix>=0)&(ix<nx)&(iy>=0)&(iy<ny)&(P[:,2]>zw[0])&(P[:,2]<zw[1]); lin=(iy*nx+ix)[m]; z=P[m,2]
    H=np.full(nx*ny,np.nan)
    if z.size:
        o=np.lexsort((z,lin)); lin,z=lin[o],z[o]; u,st,c=np.unique(lin,return_index=True,return_counts=True); H[u]=z[st+c//2]
    return H.reshape(ny,nx)
cal=json.load(open(D/'calibration/blackfly_calibration.json')); cams={c['index']:c for c in cal['cameras']}
dep=np.load(R/'depths_da3_m.npz'); Dm=dep['depths_m']; F=dep['frame_indices']; V,T,h,w=Dm.shape
vv,uu=np.mgrid[0:h,0:w]
def rgb_world(v,t):
    c=cams[v]; K=np.array(c['K'],float).copy(); K[0]*=w/c['image_size'][0]; K[1]*=h/c['image_size'][1]
    z=Dm[v,t]*1000.; m=np.isfinite(z)&(z>0)
    X=np.stack([(uu[m]-K[0,2])/K[0,0]*z[m],(vv[m]-K[1,2])/K[1,1]*z[m],z[m]],1)
    Rw=np.array(c['R_world_to_cam']); tw=np.array(c['t_world_to_cam'])
    return (X-tw)@Rw
Hr=np.array([[hmap(rgb_world(v,t)) for t in range(T)] for v in range(V)])   # V,T,ny,nx
# D405
SER=['262122272754','427622272845']; dc={s:json.load(open(D/f'calibration/d405_world_{s}.json')) for s in SER}
def d405_world(s,k):
    p=D/f'd405_{s}/depth/{int(k):09d}.png'
    raw=cv2.imread(str(p),cv2.IMREAD_UNCHANGED) if p.exists() else None
    if raw is None: return None
    c=dc[s]; K=json.load(open(D/f'd405_{s}/d455.json'))['depth_intrinsics']; v,u=np.nonzero(raw); z=raw[v,u]*c['depth_scale_m']*1000.
    cr=c.get('depth_correction') or {}
    if s=='427622272845' or 173<=np.median(z)<=229: z=(z-cr.get('offset_mm',0))/(1+cr.get('scale_error',0))
    X=np.stack([(u-K['ppx'])/K['fx']*z,(v-K['ppy'])/K['fy']*z,z],1)
    return (X-np.array(c['t_world_to_depth']))@np.array(c['R_world_to_depth'])
Hd=np.array([[hmap(P) if (P:=d405_world(s,k)) is not None else np.full((ny,nx),np.nan) for k in F] for s in SER])
df=pd.read_csv(D/'frames_aligned.csv').set_index('frame_index')
rest_t=np.where(df.loc[F,'press'].values==0)[0][:12]       # pre-contact frames of this clip
print('frames',F[0],F[-1],'rest frames',len(rest_t),'d405 frames present',[int(np.isfinite(Hd[i]).any(axis=(1,2)).sum()) for i in range(2)])
def disp(H):
    r=np.nanmedian(H[:,rest_t] if H.ndim==4 else H[rest_t],axis=-3); d=r[...,None,:,:]-H if H.ndim==4 else r[None]-H
    d[d<-3]=np.nan; return d
dR=disp(Hr); dD=disp(Hd)
ref=np.nanmean(dD,axis=0)                                    # D405 fused reference, T,ny,nx
cands={'rgb4':np.nanmedian(dR,axis=0),'rgb02':np.nanmedian(dR[[0,2]],axis=0)}
for v in range(V): cands[f'view{v}']=dR[v]
rows=[]; summ={}
load=df.loc[F,'load_N_smooth'].values; ind=df.loc[F,'indentation_mm'].values; tac=df.loc[F,'tactile_response'].values
refp98=np.array([np.nanpercentile(ref[t],98) if np.isfinite(ref[t]).any() else np.nan for t in range(T)])
for name,X in cands.items():
    err=[];p98=[]
    for t in range(T):
        m=np.isfinite(X[t])&np.isfinite(ref[t]); err.append(X[t][m]-ref[t][m])
        p98.append(np.nanpercentile(X[t],98) if np.isfinite(X[t]).any() else np.nan)
    e=np.concatenate(err); p98=np.array(p98)
    loaded=load>5
    eL=np.concatenate([err[t] for t in range(T) if loaded[t]]) if loaded.any() else np.array([np.nan])
    s=dict(cells=int(e.size),bias_mm=float(np.median(e)),mae_mm=float(np.median(np.abs(e))),p90_abs_mm=float(np.percentile(np.abs(e),90)),
           mae_loaded_mm=float(np.median(np.abs(eL))),
           r_p98_vs_d405=float(pd.Series(p98).corr(pd.Series(refp98))),r_p98_vs_load=float(pd.Series(p98).corr(pd.Series(load))),
           r_p98_vs_tactile=float(pd.Series(p98).corr(pd.Series(tac))),noise_rest_mm=float(np.nanstd(X[rest_t])))
    summ[name]=s
    for t in range(T): rows.append(dict(method=name,frame_index=int(F[t]),p98_mm=p98[t],d405_p98_mm=refp98[t],load_N=load[t],indentation_mm=ind[t],tactile=tac[t]))
summ['d405']=dict(r_p98_vs_load=float(pd.Series(refp98).corr(pd.Series(load))),r_p98_vs_tactile=float(pd.Series(refp98).corr(pd.Series(tac))),
                  two_d405_agree_mae_mm=float(np.nanmedian(np.abs(dD[0]-dD[1]))))
json.dump(summ,open(O/'summary.json','w'),indent=1); pd.DataFrame(rows).to_csv(O/'per_frame.csv',index=False)
np.savez_compressed(O/'fields.npz',frames=F,rgb4=cands['rgb4'],rgb02=cands['rgb02'],d405=ref)
print(pd.DataFrame(summ).T.round(3).to_string())
# figure: peak frame maps
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
tp=int(np.nanargmax(load)); fig,ax=plt.subplots(1,4,figsize=(18,5))
for a,(n,X) in zip(ax,[('D405',ref),('rgb4',cands['rgb4']),('rgb02',cands['rgb02']),('view0',dR[0])]):
    im=a.imshow(X[tp],origin='lower',extent=[x0,x1,y0,y1],vmin=-2,vmax=15,cmap='magma'); a.set_title(f'{n} frame {F[tp]} disp mm'); plt.colorbar(im,ax=a)
plt.savefig(O/'peak_maps.png',dpi=70)
fig,ax=plt.subplots(figsize=(10,4))
for n in ['rgb4','rgb02']: ax.plot(F,[np.nanpercentile(cands[n][t],98) for t in range(T)],label=n)
ax.plot(F,refp98,'k',label='D405'); ax.plot(F,ind,'--',label='Mark-10 indentation'); ax2=ax.twinx(); ax2.plot(F,tac,'g:',label='tactile'); ax.legend(loc='upper left'); ax.set_ylabel('dent p98 mm')
plt.savefig(O/'p98_timeseries.png',dpi=70)
