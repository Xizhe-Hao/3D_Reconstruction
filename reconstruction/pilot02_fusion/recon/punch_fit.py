import sys,json,numpy as np,pandas as pd
sys.path.insert(0,'/mnt/afs_engine/linrui/sensor_recon/recon')
from recon_common import *
from scipy.optimize import minimize
G=json.load(open('/mnt/afs_engine/linrui/sensor_recon/recon/geometry.json'))
c=np.array(G['plane_point']);Rs=np.array(G['R_cam_to_sponge']);to_s=lambda X:(X-c)@Rs.T
X0,X1,Y0,Y1,S=-90,110,-60,45,2.0
nx,ny=int((X1-X0)/S),int((Y1-Y0)/S)
def hmap(k):
    Q=to_s(d405_depth_in_color(k)[1]); m=(Q[:,2]>-40)&(Q[:,2]<6)
    Q=Q[m]; i=((Q[:,0]-X0)/S).astype(int); j=((Q[:,1]-Y0)/S).astype(int); ok=(i>=0)&(i<nx)&(j>=0)&(j<ny)
    import pandas as pd
    s=pd.DataFrame(dict(c=j[ok]*nx+i[ok],z=Q[ok,2])).groupby('c').z.median()
    H=np.full(nx*ny,np.nan); H[s.index]=s.values; return H.reshape(ny,nx)
rest=np.nanmedian(np.stack([hmap(k) for k in range(0,40,5)]),0)
df=pd.read_csv(D/'frames_aligned.csv')
res=[]
for p in [9,10,11]:
    pk=int(df.loc[df[df.press==p].load_N_smooth.idxmax(),'frame_index']); dz=rest-hmap(pk)
    gx,gy=np.meshgrid(X0+S*(np.arange(nx)+.5),Y0+S*(np.arange(ny)+.5))
    m=np.isfinite(dz)&(dz>0.5)
    print('press',p,'frame',pk,'ind',df.loc[pk,'indentation_mm'],'max visible dent',np.nanpercentile(dz[m],99).round(1))
    def cost(q):
        r=np.hypot(gx[m]-q[0],gy[m]-q[1]); b=np.digitize(r,np.arange(0,120,4)); v=0
        for bb in np.unique(b):
            s=dz[m][b==bb]; v+=((s-s.mean())**2).sum()
        return v
    best=min(((cost((x,y)),x,y) for x in range(-20,60,3) for y in range(-70,0,3)))
    o=minimize(cost,best[1:],method='Nelder-Mead'); print('  radial-fit centre',o.x.round(1))
    res.append(o.x)
    np.save(f'/tmp/dz{p}.npy',dz)
print('mean centre',np.mean(res,0).round(1))
np.save('/tmp/rest_h.npy',rest)
