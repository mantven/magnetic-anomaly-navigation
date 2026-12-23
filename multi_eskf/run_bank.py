from bank import *
from bench import extract,save
from concurrent.futures import ProcessPoolExecutor
import os

def trial(task):
    k,mode=task
    q=load(k)
    t,pos,conf,ids=extract(k)
    np.testing.assert_allclose(t,q.t[199::10],rtol=0,atol=1.e-5)
    imu=np.load(ROOT.parent/'fusion'/'imu'/(k+'.npy'))
    guard=not mode.endswith('_raw')
    out=infer(q.t,imu,pos,conf,ids,(q.xy[9],q.yaw[9]) if mode.startswith('warm') else None,guard,mode.endswith('_exclusive'))
    np.savez(OUTDIR/f'{k}_{mode}.npz',timestamp=t,**out)
    p=out['state'][:,:,:2]
    error=np.linalg.norm(p-q.xy[199::10,None],axis=2)
    s=out['selected']
    return k,mode,np.round([error[np.arange(len(s)),s].mean(),error.min(1).mean(),np.sum(np.diff(s)!=0)],2)
if __name__=='__main__':
    os.environ['OPENBLAS_NUM_THREADS']='1'
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS","1"))) as pool:
        for r in pool.map(trial,[(k,m) for m in (sys.argv[1:] or ['warm','cold','warm_raw','cold_raw','warm_exclusive','cold_exclusive']) for k in TEST]):print(*r,flush=True)
