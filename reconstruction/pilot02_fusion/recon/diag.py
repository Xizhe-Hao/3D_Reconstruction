import sys; frames_override=[int(a) for a in sys.argv[1:]]
sys.argv=['x','0','1']
src=open('/mnt/afs_engine/linrui/sensor_recon/recon/run_recon.py').read().split("readers={v:")[0]
exec(src)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,ax=plt.subplots(len(frames_override),5,figsize=(25,4*len(frames_override)))
for r,k in enumerate(frames_override):
    imgs=[d405_color(k)]+[RGBReader(v,k).read() for v in views]
    _,Xd=d405_depth_in_color(k); Xd=Xd[(Xd[:,2]>60)&(Xd[:,2]<450)]; hd=hmap(to_s(Xd))
    Ks=np.stack([d405_K()]+[rgb_K(v) for v in views]).astype(np.float32)
    with torch.no_grad(): pr=model.inference(imgs,intrinsics=Ks.copy(),process_res=504,process_res_method='upper_bound_resize')
    dep=np.asarray(pr.depth,np.float32); Kp=np.asarray(pr.intrinsics,np.float64); h,w=dep.shape[1:]
    e=[X0,X1,Y0,Y1]; ax[r,0].imshow(hd,origin='lower',extent=e,vmin=-25,vmax=5); ax[r,0].set_title(f'D405 {k}')
    for i,v in enumerate(views,1):
        P=POSE[v]; Zr=render(Xd,np.linalg.inv(P),Kp[i],h,w); d=dep[i]; m=(Zr>0)&(d>0)
        a,bb,res=affine(d[m],Zr[m]); rr=Zr[m]-(a*d[m]+bb)
        vv,uu=np.nonzero(d>0); z=a*d[vv,uu]+bb
        X=np.stack([(uu-Kp[i,0,2])/Kp[i,0,0]*z,(vv-Kp[i,1,2])/Kp[i,1,1]*z,z],1)@P[:3,:3].T+P[:3,3]
        hv=hmap(to_s(X)); g=np.isfinite(hv)&np.isfinite(hd)&(hd>-12)
        dd=(hv-hd)[g]
        print(k,'view',v,'a,b',round(a,1),round(bb,1),'ray res p25/50/75',np.percentile(np.abs(rr),[25,50,75]).round(1),'| map overlap',g.sum(),'dz p50',np.median(dd).round(1),'|dz| p50',np.median(np.abs(dd)).round(1))
        ax[r,i].imshow(hv,origin='lower',extent=e,vmin=-25,vmax=5); ax[r,i].set_title(f'view {v}')
        ax[r,4].hist(np.clip(dd,-30,30),60,histtype='step',label=str(v))
    ax[r,4].legend()
plt.savefig('/tmp/diag.png',dpi=55)
