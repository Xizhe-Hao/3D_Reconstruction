"""Shared IO for the pilot02 3RGB+1depth reconstruction (D405-754 colour frame = reference frame)."""
import json, pathlib, cv2, numpy as np
D=pathlib.Path('/mnt/afs_engine/linrui/sensor_recon/data/drive_20261201/pilot02_20261123_share')
CAL=json.load(open(D/'calibration/blackfly_calibration.json')); CAMS={c['index']:c for c in CAL['cameras']}
VIDS={0:'camera_0_26182177_6fps.mp4',1:'camera_1_26182178_6fps.mp4',2:'camera_2_26224284_6fps.mp4',3:'camera_3_26224290_6fps.mp4'}
SER='262122272754'; ST=json.load(open(D/f'd405_{SER}/d455.json'))
W,H=640,480; CROP_X=(848-W)//2
def rgb_K(v):
    K=np.array(CAMS[v]['K'],float).copy(); K[0]*=W/2048; K[1]*=H/1536; return K
def d405_K():
    c=ST['color_intrinsics']; return np.array([[c['fx'],0,c['ppx']-CROP_X],[0,c['fy'],c['ppy']],[0,0,1]],float)
class RGBReader:
    """Sequential decoder for one camera (undistort at full res, resize to W×H)."""
    def __init__(self,v,start):
        c=CAMS[v]; K=np.array(c['K'],float)
        self.map=cv2.initUndistortRectifyMap(K,np.array(c['dist']),None,K,(2048,1536),cv2.CV_32FC1)
        self.cap=cv2.VideoCapture(str(D/'video'/VIDS[v])); self.cap.set(cv2.CAP_PROP_POS_FRAMES,start); self.k=start
    def read(self):
        ok,im=self.cap.read(); self.k+=1
        if not ok: raise RuntimeError('decode failed')
        im=cv2.remap(im,*self.map,cv2.INTER_LINEAR); return cv2.cvtColor(cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
def d405_color(k):
    c=ST['color_intrinsics']; K=np.array([[c['fx'],0,c['ppx']],[0,c['fy'],c['ppy']],[0,0,1]])
    im=cv2.imread(str(D/f'd405_{SER}/color/{k:09d}.jpg')); im=cv2.undistort(im,K,np.array(c['coeffs']))
    return cv2.cvtColor(im[:,CROP_X:CROP_X+W],cv2.COLOR_BGR2RGB)
def d405_depth_in_color(k):
    """D405 depth registered into the undistorted, cropped colour view (mm, 0 = none), plus colour-frame points."""
    raw=cv2.imread(str(D/f'd405_{SER}/depth/{k:09d}.png'),-1)
    if raw is None: return None,None
    Kd=ST['depth_intrinsics']; v,u=np.nonzero(raw); z=raw[v,u]*ST['depth_scale_m']*1000.
    X=np.stack([(u-Kd['ppx'])/Kd['fx']*z,(v-Kd['ppy'])/Kd['fy']*z,z],1)
    dc=ST['depth_to_color']; R=np.array(dc['rotation_col_major']).reshape(3,3).T; t=np.array(dc['translation_m'])*1000
    Xc=X@R.T+t; K=d405_K(); uv=Xc[:,:2]/Xc[:,2:]@np.diag([K[0,0],K[1,1]])+[K[0,2],K[1,2]]
    ui,vi=np.round(uv[:,0]).astype(int),np.round(uv[:,1]).astype(int); m=(ui>=0)&(ui<W)&(vi>=0)&(vi<H)&(Xc[:,2]>0)
    Z=np.full((H,W),np.inf); np.minimum.at(Z,(vi[m],ui[m]),Xc[m,2]); Z[~np.isfinite(Z)]=0
    return Z.astype(np.float32), Xc[m]
