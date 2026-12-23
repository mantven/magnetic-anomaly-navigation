from loop import *
import csv,os
from concurrent.futures import ProcessPoolExecutor
def save(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def extract(k):
    root=D.parent/'ins'/'results'
    with np.load(root/f'{k}_new_ins.npz') as data:
        pos,ids=data['pos'],data['ids']
    rows=np.genfromtxt(root/f'{k}_new.csv',delimiter=',',names=True)
    conf=np.stack([rows[f'p10_{i}'] for i in [1,2,3]],axis=1)
    return rows['timestamp'],pos,conf,ids
variants={'warm':{},'fixed':dict(fixed=True),'primary':dict(primary=True),'cold':dict(cold=True),'strict':dict(threshold=.9),'loose':dict(threshold=.5)}
variants.update(track=dict(diffuse=True),track50=dict(diffuse=True,threshold=.5),
                track30=dict(diffuse=True,threshold=.3),constant30=dict(diffuse=True,threshold=.3,fixed=True),
                cold30=dict(diffuse=True,threshold=.3,cold=True))
for name,opts in [('safe',{}),('safe50',dict(threshold=.5)),('safe30',dict(threshold=.3)),
                  ('safe_fixed',dict(fixed=True)),('safe_cold',dict(cold=True)),
                  ('safe_primary',dict(primary=True))]:
    variants[name]=dict(diffuse=True,robust=True,**opts)
for name,opts in [('course',{}),('course_fixed',dict(fixed=True)),('course_cold',dict(cold=True)),
                  ('course_one',dict(primary=True)),('course70',dict(threshold=.7))]:
    variants[name]=dict(dict(diffuse=True,threshold=.3,heading=True),**opts)
def trial(key):
    k,method=key
    q=load(k)
    t,pos,conf,ids=extract(k)
    np.testing.assert_allclose(t,q.t[199::10],rtol=0,atol=.00001)
    imu=np.load(D.parent/'fusion'/'imu'/(k+'.npy'))
    params=variants[method].copy()
    if not params.pop('cold',False):params['start']=(q.xy[9],q.yaw[9])
    xy,events,nav=solve(q.t,imu,pos,conf,ids,**params)
    err=np.linalg.norm(xy-q.xy[199::10],axis=1)
    rows=[]
    for i,(event,h,nis,sd,age) in enumerate(events):
        rows.append(dict(timestamp=t[i],x=xy[i,0],y=xy[i,1],error=err[i],event=event,hypothesis=h,nis=nis,sigma=sd,age=age if age<=i else i+19,**{f'confidence{j+1}':conf[i,j] for j in range(3)}))
    save(OUT/f'{k}_{method}.csv',rows)
    np.save(OUT/f'{k}_{method}.npy',nav)
    return k,method,round(float(err.mean()),2)
if __name__=='__main__':
    os.environ['OPENBLAS_NUM_THREADS']='1'
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS","1"))) as pool:
        for x in pool.map(trial,[(k,m) for m in (sys.argv[1:] or variants) for k in TEST]):print(*x,flush=True)
