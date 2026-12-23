"""Diagnostic use of ground truth. These features are not used in sequence.py."""
from common import *
from itertools import combinations
from scipy.ndimage import uniform_filter1d
from threadpoolctl import threadpool_limits

def yawX(r):
    return np.c_[np.ones(len(r.v)),np.cos(r.yaw),np.sin(r.yaw)]
def regress(r):
    return np.linalg.lstsq(yawX(r),r.v,rcond=None)[0]
def rms(x):
    return np.sqrt(np.mean(np.sum(x*x,axis=1)))
def rcoef(a,b):
    a=a-a.mean(0);b=b-b.mean(0)
    return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
def prepare(k,r,prior):
    X=yawX(r)
    res=r.v-X@regress(r)
    early=r.v-X@np.linalg.lstsq(X[:600],r.v[:600],rcond=None)[0]
    fix=r.v-X@prior
    fix-=fix[:600].mean(0)
    fit,w=calib(r)
    info=dict(run=k,name=names[k],utc=datetime.fromtimestamp(r.t[0],timezone.utc).isoformat(),n=len(r.v),
              length_m=r.d[-1],mean_z=r.v[:,2].mean(),mean_F=r.F.mean(),yaw_r2=1-(res**2).sum()/((r.v-r.v.mean(0))**2).sum(),
              condition60=np.linalg.cond(X[:600]),rms60=rms(early[600:]),rms_prior=rms(fix[600:]),rms_full=rms(res[600:]))
    idx=np.searchsorted(r.d,np.arange(1,r.d[-1],1))
    v=smooth(r.v,5,axis=0)[idx]
    F=smooth(r.F,5)[idx,None]
    world=smooth(w-fit[3:],5,axis=0)[idx]
    detrend=v-uniform_filter1d(v,11,axis=0,mode='nearest')
    fields=dict(F=F,vector=v,Z=v[:,2:],yaw=X[idx,1:],res=smooth(res,5,axis=0)[idx],
                world=world,localZ=detrend[:,2:],prior=smooth(fix,5,axis=0)[idx])
    return SimpleNamespace(xy=r.xy[idx],yaw=r.yaw[idx],z=r.z[idx],f=fields,t=r.t[idx]-r.t[0]),info

def align(a,b,opposite=False):
    # Find nearest within heading gate before applying the spatial threshold.
    d,j=cKDTree(b.xy).query(a.xy,k=24)
    ok=np.cos(a.yaw[:,None]-b.yaw[j])*(1-2*int(opposite))>=np.cos(np.deg2rad(15))
    i=np.where((ok & (d<=1.5)).any(1))[0]
    return i,j[i,np.argmax(ok[i],axis=1)]
def control(a,b,i,j):
    # Randomly select 10 distant alternatives with similar heading per location.
    rng=np.random.default_rng(42)
    triples=[]
    for u,v in zip(i,j):
        good=np.flatnonzero((np.cos(b.yaw-b.yaw[v])>=np.cos(np.deg2rad(1)))&
                            (np.sum((b.xy-a.xy[u])**2,axis=1)>50**2)&(b.t>=60))
        if a.t[u]>=60 and b.t[v]>=60 and len(good)>=1:
            triples.append([u,v,*rng.choice(good,10)])
    if len(triples)<50:return None
    u,v,*l=np.array(triples).T
    l=np.array(l).T
    scores={}
    for key,x in a.f.items():
        y=b.f[key]
        true=np.linalg.norm(x[u]-y[v],axis=1)[:,None]
        false=np.linalg.norm(x[u,None]-y[l],axis=2)
        scores[key]=100*((true<false)+.5*(true==false)).mean()
    return dict(points=len(u),**scores)

def run():
    data={k:load(k) for k in names}
    runs={};session=[]
    for k,r in data.items():
        prior=np.mean([regress(data[j]) for j in TRAIN if j!=k],axis=0)
        runs[k],s=prepare(k,r,prior)
        session.append(s)
    write('sessions.csv',session)
    rows=[];controls=[];strata=[];local=[]
    for ka,kb in combinations(runs,2):
        a,b=runs[ka],runs[kb]
        for opp in (False,True):
            i,j=align(a,b,opp)
            if len(i)<80: continue
            head=dict(A=ka,B=kb,direction='opposite' if opp else 'same',n=len(i))
            gap=np.linalg.norm(a.xy[i]-b.xy[j],axis=1)
            row=dict(**head,median_xy=np.median(gap),median_abs_dz=np.median(np.abs(a.z[i]-b.z[j])))
            for key,x in a.f.items():
                y=b.f[key]
                row['r_'+key]=rcoef(x[i],y[j])
                row['rms_'+key]=rms(x[i]-y[j])
            row['bias_Z']=np.median(b.f['Z'][j]-a.f['Z'][i])
            rows.append(row)
            if not opp and ka[0]==kb[0]:
                ctrl=control(a,b,i,j)
                if ctrl: controls.append(dict(**head,**ctrl))
                for lo,hi in [(0,.5),(.5,1.),(1.,1.5)]:
                    k=(gap>=lo)&(gap<hi)
                    if k.sum()>=30:
                        strata.append(dict(A=ka,B=kb,lo=lo,hi=hi,n=k.sum(),**{'r_'+key:rcoef(a.f[key][i[k]],b.f[key][j[k]]) for key in ('F','res','localZ','world')}))
                for left in range(0,len(a.xy)-49,50):
                    k=(i>=left)&(i<left+50)
                    if k.sum()<35:continue
                    local.append(dict(A=ka,B=kb,start_m=left+1,end_m=left+50,x=a.xy[left,0],y=a.xy[left,1],n=k.sum(),
                            **{'r_'+key:rcoef(a.f[key][i[k]],b.f[key][j[k]]) for key in ('F','res','localZ','world')}))
    for f,records in [('pairs',rows),('controls',controls),('distance',strata),('segments',local)]:
        write(f+'.csv',records)
    return runs
if __name__=='__main__':
    with threadpool_limits(1):run()
