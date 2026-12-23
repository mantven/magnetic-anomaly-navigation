"""Second experiment. Evaluate angle-only and magnetic innovations on held-out runs."""
from sequence import *
import argparse

def signal(v, weight):
    # Unit horizontal vector (relative to body axes); never use a GT yaw here.
    n=len(v)//10
    x=v[:n*10].reshape(n,10,3).mean(axis=1)
    p=np.vstack([np.zeros((1,3)),x.cumsum(0)])
    i=np.arange(1,n+1)
    def mean(w):
        return (p[i]-p[np.maximum(i-w,0)])/np.minimum(i,w)[:,None]
    short=mean(2)
    angle=np.arctan2(short[:,1],short[:,0])
    h=np.c_[np.cos(angle),np.sin(angle)]*2.7
    return np.c_[h,weight*(short-mean(10))[:,2]/2]

def map_data(refs,weight):
    values=[signal(r.v,weight) for r in refs]
    return np.vstack(values),[len(v) for v in values],np.vstack([r.xy[9::10] for r in refs])

def localize(v,bank,lens,coords,weight,gain):
    # Carry the posterior forward; use bounded batches to avoid a whole cost matrix for long runs.
    q=signal(v,weight)
    costs=(row for i in range(0,len(q),128) for row in dist(q[i:i+128],bank))
    return coords[track(costs,lens,gain)]

def benchmark():
    data={k:load(k) for k in TRAIN+['F8']+TEST}
    def estimate(k,refs,w,g,control=''):
        q=data[k]
        bank,lens,coords=map_data([data[j] for j in refs],w)
        if control=='chunks':
            ends=[]
            for i in range(0,len(q.v)-9,600):
                v=q.v[i:i+600]
                if len(v)>=200:
                    ends.extend(localize(v,bank,lens,coords,w,g)[19:])
            gt=np.vstack([q.xy[i+199:i+600:10] for i in range(0,len(q.v)-9,600)])
            return np.linalg.norm(np.array(ends)-gt,axis=1)
        if control=='yaw':
            def yaw(r):
                a=r.yaw
                return signal(np.c_[np.cos(a),np.sin(a),np.zeros(len(a))],0)
            bank=np.vstack([yaw(data[j]) for j in refs])
            output=coords[track(dist(yaw(q),bank),lens,g)]
        else:
            if control=='shift':
                off=0
                for length in lens:
                    bank[off:off+length,2]=np.roll(bank[off:off+length,2],90)
                    off+=length
            output=localize(q.v,bank,lens,coords,w,g)
        err=np.linalg.norm(output[19:]-q.xy[199::10],axis=1)
        return err,output[19:]
    scores=[]
    for w in [0,.15,.35,.65,1.]:
        for g in [.4,1.,2.]:
            es=[]
            for k in ['F8','R7','C6']:
                e,_=estimate(k,[j for j in TRAIN if j!=k],w,g)
                es.append(e.mean())
            scores.append(dict(weight=w,gain=g,F8=es[0],R7=es[1],C6=es[2],score=np.mean(es)))
        print(scores[-3:],flush=True)
    write('selection.csv',scores)
    win=min(scores,key=lambda a:a['score'])
    angle=min((s for s in scores if s['weight']==0),key=lambda a:a['score'])
    print('chosen',win,flush=True)
    w,g=win['weight'],win['gain']
    import json
    (OUT/'model.json').write_text(json.dumps(dict(weight=w,gain=g,refs=TRAIN),indent=2))
    rows=[];pool={}
    for k in TEST:
        others=[j for j in TRAIN if int(data[j].t[0]//86400)!=int(data[k].t[0]//86400)]
        for label,refs,alpha,temp,ctrl in [('chosen',TRAIN,w,g,''),('angle',TRAIN,0,angle['gain'],''),
             ('without_z',TRAIN,0,g,''),('shift',TRAIN,w,g,'shift'),('chunks',TRAIN,w,g,'chunks'),
             ('other_day',others,w,g,''),('yaw_oracle',TRAIN,0,angle['gain'],'yaw')]:
            out=estimate(k,refs,alpha,temp,ctrl)
            if ctrl=='chunks': err=out
            else: err,pred=out
            if label=='chosen':
                np.savetxt(OUT/(k+'_prediction.csv'),np.c_[data[k].t[199::10],data[k].xy[199::10],pred,err],
                    delimiter=',',header='timestamp,x,y,pred_x,pred_y,error',comments='',fmt='%.8f')
            rows.append(dict(run=k,method=label,**stats(err)))
            pool.setdefault(label,[]).append(err)
    write('final_runs.csv',rows)
    write('final.csv',[dict(method=m,**stats(np.concatenate(e)),macro=np.mean([x.mean() for x in e])) for m,e in pool.items()])

def predict(path,target):
    import json
    model=json.loads((OUT/'model.json').read_text())
    with path.open(encoding='utf-8-sig') as f: fields=f.readline().strip().split(',')
    s=np.loadtxt(path,skiprows=1,delimiter=',',usecols=[fields.index(f) for f in ('timestamp','Mx','My','Mz')],ndmin=2)
    if len(s)<200 or not np.isfinite(s).all() or np.max(abs(np.diff(s[:,0])-.1))>.01: raise ValueError('Expected consecutive 10 Hz data')
    w=model['weight']
    pred=localize(s[:,1:],*map_data([load(j) for j in model['refs']],w),w,model['gain'])
    with target.open('x') as out:
        np.savetxt(out,np.c_[s[199::10,0],pred[19:]],delimiter=',',fmt='%.8f',header='timestamp,pred_x,pred_y',comments='')
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--predict',type=Path,nargs=2)
    args=cli.parse_args()
    with threadpool_limits(1):
        if args.predict:predict(*args.predict)
        else:benchmark()
