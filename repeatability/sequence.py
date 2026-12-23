"""Causal sequence localization. No query coordinates, speed, time of day or angles."""
from common import *
from scipy.special import softmax
from threadpoolctl import threadpool_limits

def observe(v,F):
    # 1 Hz, first observation after 1 s. Retain all windows ending after 20 s.
    n=len(F)//10
    x=np.c_[v,F][:n*10].reshape(n,10,4).mean(axis=1)
    def mean(w):
        p=np.vstack([np.zeros((1,4)),x.cumsum(0)])
        i=np.arange(1,n+1)
        return (p[i]-p[np.maximum(i-w,0)])/np.minimum(i,w)[:,None]
    short=mean(2)
    diff=short-mean(10)
    step=x-mean(3)
    return dict(raw=x/7, scalar=x[:,3:]/7, horizontal=x[:,:2]/7,
                z=x[:,2:3]/6, deltaZ=diff[:,2:3]/2, deltaF=diff[:,3:]/2,
                delta=diff[:,:3]/2, delta4=diff/2, step=step[:,:3]/1.5,
                mix=np.c_[diff[:,:3]/2,short[:,:2]/12],
                mixZ=np.c_[diff[:,2]/2,short[:,:2]/12],
                mix4=np.c_[diff/2,short[:,:2]/12])

def dist(q,m):
    q,m=q.astype('f'),m.astype('f')
    d=(q*q).sum(1)[:,None]+(m*m).sum(1)[None,:]-2*(q@m.T)
    return np.maximum(d,0,out=d)

def track(cost,lens,gain=2.,reset=0.001,history=None):
    return np.array([p.argmax() for p in forward(cost,lens,gain,reset,history)])

def forward(cost,lens,gain=2.,reset=0.001,history=None):
    n=sum(lens)
    starts=np.cumsum([0]+lens[:-1])
    ends=np.cumsum(lens)-1
    prior=np.full(n,1/n)
    p=prior.copy()

    for i,c in enumerate(cost):
        if i==0 or (history and i%history==0):
            p=prior.copy()
        else:
            t=.12*p
            t[1:]+=.76*p[:-1]
            t[2:]+=.12*p[:-2]
            t[starts]=.12*p[starts]
            t[starts+1]=.12*p[starts+1]+.76*p[starts]
            lost=.88*p[ends].sum()+.12*p[ends-1].sum()
            p=t*(1-reset)+(reset+(1-reset)*lost)/n
        p*=(1+c/3)**(-gain)
        p/=p.sum()
        yield p

def stats(e):
    return dict(n=len(e),mae=e.mean(),median=np.median(e),p95=np.percentile(e,95),hit10=100*np.mean(e<=10),bad100=100*np.mean(e>100))
def bench():
    keys=TRAIN+['F8']+TEST
    r={k:load(k) for k in keys}
    feats={k:observe(t.v,t.F) for k,t in r.items()}
    xy={k:t.xy[9::10] for k,t in r.items()}
    def predict(k,refs,method,gain=2.,history=None):
        data=[feats[j][method] for j in refs]
        a=dist(feats[k][method],np.vstack(data))
        loc=track(a,list(map(len,data)),gain,history=history)
        return np.vstack([xy[j] for j in refs])[loc]
    def errors(k,pred):
        return np.linalg.norm(xy[k][19:]-pred[19:],axis=1)
    tuning=[]
    for method in feats['F8']:
        for gain in [1.,2.,4.]:
            es=[]
            for k in ['F8','R7','C6']:
                es.append(errors(k,predict(k,[j for j in TRAIN if j!=k],method,gain)))
            tuning.append(dict(method=method,gain=gain,F8=es[0].mean(),R7=es[1].mean(),C6=es[2].mean(),score=np.mean([e.mean() for e in es])))
        write('tuning.csv',tuning)
        print(tuning[-3]['method'],min(t['score'] for t in tuning[-3:]),flush=True)
    best=min(tuning,key=lambda x:x['score'])
    print('selected',best,flush=True)
    result=[];all_e={}
    for k in TEST:
        runs={f:predict(k,TRAIN,f) for f in feats[k]}
        for h in (None,60):
            runs['selected' if h is None else 'restart60']=predict(k,TRAIN,best['method'],best['gain'],h)
        refs=[j for j in TRAIN if int(r[j].t[0]//86400)!=int(r[k].t[0]//86400)]
        runs['other_day']=predict(k,refs,best['method'],best['gain'])
        for method,p in runs.items():
            e=errors(k,p)
            all_e.setdefault(method,[]).append(e)
            result.append(dict(run=k,method=method,**stats(e)))
        np.savetxt(OUT/(k+'_track.csv'),np.c_[r[k].t[199::10],xy[k][19:],runs['selected'][19:],errors(k,runs['selected']),errors(k,runs['restart60']),errors(k,runs['other_day'])],delimiter=',',header='timestamp,x,y,pred_x,pred_y,error,restart60,other_day',comments='',fmt='%.8f')
        print(k,result[-3],flush=True)
    write('per_run.csv',result)
    write('pooled.csv',[dict(method=m,**stats(np.concatenate(e)),macro=np.mean([x.mean() for x in e])) for m,e in all_e.items()])
if __name__=='__main__':
    with threadpool_limits(1): bench()
