import sys,json,itertools,numpy as np
sys.path.insert(0,'/mnt/afs_engine/linrui/sensor_recon/recon')
from recon_common import *
from scipy.optimize import least_squares
O='/mnt/afs_engine/linrui/sensor_recon/recon'
G=json.load(open(f'{O}/geometry.json')); c0=np.array(G['plane_point']); Rs=np.array(G['R_cam_to_sponge'])
PZ=json.load(open(f'{O}/poses.json'))
obs={0:np.array([(575,337),(957,392)],float),2:np.array([(740,540),(843,540),(1060,380)],float)}
ZB=float(sys.argv[1]) if len(sys.argv)>1 else 9.4
def proj(v,Xs):
    X=Xs@Rs+c0                                   # sponge -> D405 colour frame
    P=np.array(PZ['C'][str(v)]); Pi=np.linalg.inv(P); Y=X@Pi[:3,:3].T+Pi[:3,3]
    K=np.array(CAMS[v]['K'],float); return (Y[:,:2]/Y[:,2:])*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
def corners(p):
    cx,cy,wx,wy,th=p; R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
    xy=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*[wx/2,wy/2]@R.T+[cx,cy]; return np.c_[xy,np.full(4,ZB)]
def resid(p):
    r=[]
    for v,o in obs.items():
        pc=proj(v,corners(p))
        for u in o: r.append(np.min(np.linalg.norm(pc-u,axis=1)))
    return np.array(r)
best=None
for cy in (-30,-35,-40): 
  for wy in (15,25,36):
    for th in (-0.3,0,0.3):
        s=least_squares(resid,[16.3,cy,13.5,wy,th],bounds=([0,-70,5,5,-1.6],[35,0,50,60,1.6]))
        if best is None or s.cost<best.cost: best=s
p=best.x; print('ZB',ZB,'fit cx,cy,wx,wy,theta(deg):',p[:4].round(1),np.degrees(p[4]).round(1),'px resid',resid(p).round(1))
for v in obs: print(' cam',v,'projected corners',proj(v,corners(p)).round(0).tolist())
