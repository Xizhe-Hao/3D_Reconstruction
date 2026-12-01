import sys,json,numpy as np,pandas as pd
sys.path.insert(0,'/mnt/afs_engine/linrui/sensor_recon/recon')
from recon_common import *
G=json.load(open('/mnt/afs_engine/linrui/sensor_recon/recon/geometry.json'))
c=np.array(G['plane_point']);Rs=np.array(G['R_cam_to_sponge']);to_s=lambda X:(X-c)@Rs.T
df=pd.read_csv(D/'frames_aligned.csv')
for k in [0,20,1500,1578]:
    Q=to_s(d405_depth_in_color(k)[1]); m=(Q[:,0]>-20)&(Q[:,0]<60)&(Q[:,1]>-60)&(Q[:,1]<10)&(Q[:,2]>2)&(Q[:,2]<120)
    q=Q[m]; r=df.loc[k]
    print(k,'dist',r.distance_mm,'ind',r.indentation_mm,'n',len(q))
    if len(q):
        for zl,zh in [(2,10),(10,30),(30,60),(60,120)]:
            s=q[(q[:,2]>=zl)&(q[:,2]<zh)]
            if len(s)>20: print('  z',zl,zh,'n',len(s),'x p2/p98',np.percentile(s[:,0],[2,98]).round(1),'y p2/p50/p98',np.percentile(s[:,1],[2,50,98]).round(1))
    # sponge surface around: min z in grid near punch
    m2=(Q[:,0]>-40)&(Q[:,0]<80)&(Q[:,1]>-45)&(Q[:,1]<35)&(Q[:,2]<2)
    q2=Q[m2]; 
    if k==1578:
        i=np.argsort(q2[:,2])[:200]; print('  deepest visible sponge pts xy mean',q2[i,:2].mean(0).round(1),'z',q2[i,2].mean().round(1))
