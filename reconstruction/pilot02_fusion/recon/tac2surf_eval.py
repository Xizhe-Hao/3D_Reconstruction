"""Aggregate leave-one-press-out runs -> model/results.json (+ viewer prediction files for the sub-page)."""
import sys, os, glob, json, numpy as np
sys.argv=[sys.argv[0],'none']
exec(open('/mnt/afs_engine/linrui/sensor_recon/recon/tac2surf.py').read().split("if sys.argv[1]=='prep':")[0])
PR=np.load(f'{MD}/prep.npz'); ring=PR['ring']
VAR=['B0_zero','B1_ridge','B2_frame','B3_dense','M','A_fixtau','A_K16','A_K128','A_W6']
FOLDS=list(range(3,13))
obs=W_OBS>0; dentm=(U<-1)&obs
def ringdrop(u): return -np.median(u[:,ring],1)
gt_ring=ringdrop(U)
res={}; full={}
for v in VAR:
    P=np.full((T,V),np.nan,np.float32); taus=np.full(T,np.nan,np.float32); have=[]
    for f in FOLDS:
        p=f'{MD}/runs/{v}_f{f:02d}.npz'
        if not os.path.exists(p): continue
        z=np.load(p); P[z['te']]=z['pred'].astype(np.float32); have.append(f)
        if 'tau' in z: taus[z['te']]=z['tau']
    if not have: continue
    tst=np.isfinite(P[:,0])
    e=np.abs(P-U)
    def st(m): return dict(med=float(np.median(e[m])),p90=float(np.percentile(e[m],90)),mean=float(e[m].mean())) if m.any() else None
    per_press={}
    for f in have:
        s=segment(f); m=np.zeros((T,V),bool); m[s]=obs[s]; d=np.zeros((T,V),bool); d[s]=dentm[s]
        pk=s[np.nanargmax(np.nan_to_num(load[s],nan=-1))]
        per_press[f]=dict(all=st(m),dent=st(d),peak_drop_gt=float(gt_ring[pk]),peak_drop_pred=float(ringdrop(P[pk:pk+1])[0]),peak_load=float(load[pk]))
    phases={}
    for ph in ('free','loading','hold','unloading'):
        m=obs&tst[:,None]&(phase==ph)[:,None]; d=dentm&tst[:,None]&(phase==ph)[:,None]; phases[ph]=dict(all=st(m),dent=st(d))
    pr=ringdrop(np.nan_to_num(P)); rd=np.where(tst,np.abs(pr-gt_ring),np.nan)
    dead=tst&(np.nan_to_num(load)>0.2)&(np.nan_to_num(load)<3)
    res[v]=dict(folds=have,all=st(obs&tst[:,None]),dent=st(dentm&tst[:,None]),ring_drop_mae=float(np.nanmean(rd)),
                ring_drop_mae_pressed=float(np.nanmean(rd[press>0])),deadzone_dent=st(dentm&dead[:,None]),phases=phases,per_press=per_press)
    full[v]=dict(P=P,tau=taus,ring=pr)
    print(f"{v:10s} folds {len(have):2d} | all med {res[v]['all']['med']:.2f} p90 {res[v]['all']['p90']:.2f} | dent med {res[v]['dent']['med']:.2f} p90 {res[v]['dent']['p90']:.2f} | ring MAE pressed {res[v]['ring_drop_mae_pressed']:.2f} | unload dent med {phases['unloading']['dent']['med'] if phases['unloading']['dent'] else float('nan'):.2f}")
if len(sys.argv)>1 and 'export' in sys.argv[-1] or os.environ.get('EXPORT'):
    X=f'{E}/model'; os.makedirs(X,exist_ok=True)
    tst=np.isfinite(full['M']['P'][:,0])
    for v in ('M','B1_ridge','B3_dense'):
        if v not in full: continue
        P=np.nan_to_num(full[v]['P'],nan=0.)
        G=np.full((T,ny,nx),-32768,'<i2'); hh=np.round((P+REST[M][None])*10).astype('<i2'); G[:,M]=hh; G.tofile(f'{X}/pred_{v}.bin')
    rs=lambda a:[None if not np.isfinite(x) else round(float(x),3) for x in a]
    nodes=PR['nodes64']; dM=np.full((T,64),np.nan,np.float32)
    for f in FOLDS:
        z=np.load(f'{MD}/runs/M_f{f:02d}.npz'); dM[z['te']]=z['d'].astype(np.float32)
    out=dict(results=res,test_mask=tst.tolist(),gt_ring=rs(gt_ring),
             ring={v:rs(full[v]['ring']) for v in full},tau_M=rs(full['M']['tau']),
             nodes64_xy=PR['xy'][nodes].round(1).tolist(),nodes16_xy=PR['xy'][PR['nodes16']].round(1).tolist(),nodes128_xy=PR['xy'][PR['nodes128']].round(1).tolist(),
             node_d_M=[[None if not np.isfinite(x) else round(float(x),2) for x in r] for r in dM],
             segments={p:[int(segment(p)[0]),int(segment(p)[-1])] for p in range(1,13)},
             params={v:json.load(open(f'{MD}/runs/{v}_f11.json')).get('params') for v in VAR if os.path.exists(f'{MD}/runs/{v}_f11.json')},
             variants=VAR)
    json.dump(out,open(f'{X}/results.json','w')); print('exported',X,os.listdir(X))
