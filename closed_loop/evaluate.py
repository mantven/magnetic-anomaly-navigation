from bench import *
def metrics(e):
    return dict(n=len(e),mae=e.mean(),median=np.median(e),p95=np.percentile(e,95),max=e.max(),hit4=100*np.mean(e<=4),hit10=100*np.mean(e<=10),bad100=100*np.mean(e>100))
def read(k,method):
    return np.genfromtxt(OUT/f'{k}_{method}.csv',delimiter=',',names=True,dtype=None,encoding='utf-8-sig')
def evaluate():
    errors={'graph':[],'unaided':[]}
    runs=[];means=[];gaps=[]
    for k in TEST:
        q=load(k)
        t,pos,c,ids=extract(k)
        xy=q.xy[199::10]
        nav=np.load(D.parent/'ins'/'results'/f'{k}_nav.npy')
        u=(nav[19:,0]+1j*nav[19:,1])*np.exp(1j*q.yaw[9])+complex(*q.xy[9])
        for method,pts in [('graph',pos[:,0]),('unaided',np.c_[u.real,u.imag])]:
            errors[method].append(np.linalg.norm(pts-xy,axis=1))
    for method,group in errors.items():
        means.append(dict(method=method,**metrics(np.concatenate(group)),updates=0,alt=0,relocks=0,search=0))
    for method in variants:
        group=[];logs=[]
        for k in TEST:
            q=load(k)
            r=read(k,method)
            np.testing.assert_allclose(q.t[199::10],r['timestamp'],rtol=0,atol=.00001)
            e=np.linalg.norm(q.xy[199::10]-np.c_[r['x'],r['y']],axis=1)
            np.testing.assert_allclose(e,r['error'])
            assert np.isfinite(e).all()
            group.append(e);logs.append(r)
            runs.append(dict(method=method,run=k,**metrics(e),search=sum(r['event']=='search'),max_age=r['age'].max()))
        z=np.concatenate(logs)
        assert len(z)==6718
        ev=z['event']
        means.append(dict(method=method,**metrics(z['error']),updates=sum(ev=='update'),alt=sum(z['hypothesis']>1),relocks=sum(ev=='relock'),search=sum(ev=='search')))
        for label,mask in [('search',ev=='search'),('locked',ev!='search'),('fix',z['age']==0),('between',z['age']>0),('1-10',(z['age']>0)&(z['age']<=10)),('11-30',(z['age']>10)&(z['age']<=30)),('31-60',(z['age']>30)&(z['age']<=60)),('61+',z['age']>60)]:
            if mask.any():gaps.append(dict(method=method,interval=label,**metrics(z['error'][mask])))
    save(OUT/'summary.csv',means)
    save(OUT/'by_run.csv',runs)
    save(OUT/'gaps.csv',gaps)
    for r in means:print(r['method'],*(round(r[j],2) for j in ('mae','median','p95','hit10','alt','relocks')))
    return means,runs,gaps,errors
if __name__=='__main__':evaluate()
