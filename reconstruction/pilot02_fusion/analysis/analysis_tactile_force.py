import pandas as pd, numpy as np, json
D='/mnt/afs_engine/linrui/sensor_recon/data/drive_20261201/pilot02_20261123_share/'
df=pd.read_csv(D+'frames_aligned.csv')
pads=[c for c in df.columns if c.endswith('_adc12')]
print('frames',len(df),'pads',len(pads)); print(df[['load_N_smooth','indentation_mm','distance_mm','tactile_response']].describe().round(2).T)
f=df[df.force_in_run==1].copy()
base=df[pads].iloc[:40].median()
resp=(base-f[pads]).clip(lower=0)
f['resp_sum']=resp.sum(1)
print('\ncorr (pearson/spearman) over force run:')
for a,b in [('tactile_response','load_N_smooth'),('tactile_response','indentation_mm'),('load_N_smooth','indentation_mm')]:
    x=f[[a,b]].dropna(); print(f'{a:18s} vs {b:15s} r={x[a].corr(x[b]):.3f} rho={x[a].corr(x[b],method="spearman"):.3f} n={len(x)}')
print('\nper-pad corr with load_N_smooth, noise std (first 40 frames), max response:')
noise=df[pads].iloc[:40].std()
for p in pads:
    r=(base[p]-f[p]).corr(f['load_N_smooth'])
    print(f'{p[:4]} r={r:+.3f} noise={noise[p]:5.1f} max_resp={(base[p]-f[p]).max():6.0f}')
print('\nper press: peak load, peak indentation, peak tactile_response')
g=f[f.press>0].groupby('press').agg(load=('load_N_smooth','max'),ind=('indentation_mm','max'),tac=('tactile_response','max'),n=('frame_index','size'))
print(g.round(2))
# lag: cross-corr between tactile_response and load
x=f.dropna(subset=['load_N_smooth'])
a=(x.tactile_response-x.tactile_response.mean()).values; b=(x.load_N_smooth-x.load_N_smooth.mean()).values
lags=range(-6,7); cc=[np.corrcoef(np.roll(a,l)[10:-10],b[10:-10])[0,1] for l in lags]
print('\nlag(frames,+ = tactile later) corr:',{l:round(c,3) for l,c in zip(lags,cc)})
