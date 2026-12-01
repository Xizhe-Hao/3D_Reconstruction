import gdown, os, time, json, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
root='/mnt/afs_engine/linrui/sensor_recon/data/drive_20261201/'
fs=gdown.download_folder(url='https://drive.google.com/drive/folders/1QIwwB2oO_RG4ZrGAvuLlD_S5D9PE1N-9',output=root,skip_download=True,quiet=True)
todo=[f for f in fs if not (os.path.exists(f.local_path) and os.path.getsize(f.local_path)>0)]
print('listed',len(fs),'todo',len(todo),flush=True)
def get(f):
    os.makedirs(os.path.dirname(f.local_path),exist_ok=True)
    for a in range(5):
        try:
            tmp=f.local_path+'.part'
            r=gdown.download(id=f.id,output=tmp,quiet=True)
            if r and os.path.getsize(tmp)>0:
                os.replace(tmp,f.local_path); return True,f
        except Exception as e:
            pass
        time.sleep(3*(a+1))
    return False,f
fail=[]; n=0; t0=time.time()
with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 12) as ex:
    for fu in as_completed([ex.submit(get,f) for f in todo]):
        ok,f=fu.result(); n+=1
        if not ok: fail.append({'id':f.id,'path':f.path}); print('FAIL',f.path,flush=True)
        if n%100==0: print(f'{n}/{len(todo)} {time.time()-t0:.0f}s fail={len(fail)}',flush=True)
json.dump({'n':len(fs),'failed':fail,'t':time.time()},open(root+'_download_status.json','w'),indent=1)
print('DONE listed',len(fs),'failed',len(fail),flush=True)
