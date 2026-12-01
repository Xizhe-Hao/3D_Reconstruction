import json, os, pathlib, cv2
D=pathlib.Path('/mnt/afs_engine/linrui/sensor_recon/data/drive_20261201/pilot02_20261123_share')
S=pathlib.Path('/mnt/afs_engine/linrui/sensor_recon/3D_Reconstruction/reconstruction/data/pilot02')
S.mkdir(parents=True,exist_ok=True)
vids=sorted(p.name for p in (D/'video').glob('camera_*_6fps.mp4'))
for v in vids:
    l=S/v
    if not l.exists(): l.symlink_to(D/'video'/v)
for src,dst in [('calibration/blackfly_calibration.json','calibration.json'),('frames_aligned.csv','multimodal_video_alignment.csv')]:
    l=S/dst
    if not l.exists(): l.symlink_to(D/src)
for d in D.glob('d405_*'):
    l=S/d.name
    if not l.exists(): l.symlink_to(d)
n=[int(cv2.VideoCapture(str(D/'video'/v)).get(cv2.CAP_PROP_FRAME_COUNT)) for v in vids]
print('video frame counts',n)
exp={'frame_count':min(n),'fps':6.0,'camera_count':4,'videos':vids,'alignment':'multimodal_video_alignment.csv',
     'note':'generated 2026-12-01 from pilot02_20261123_share for run_test_session.py'}
(S/'multimodal_video_export.json').write_text(json.dumps(exp,indent=1))
print(json.dumps(exp))
