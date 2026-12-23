"""Magnetic likelihood, location-dependent reliability, causal gyro integration."""
from extract import HERE
from common import load,TRAIN,TEST,names
from sequence import dist,forward,stats
from final_model import signal
import sys, csv
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import uniform_filter1d
from scipy.signal import lfilter
import torch
sys.path.append(str(HERE.parent/'STGRL'))
from network import Encoder,embed
from data import windows,normalize,robust_raw
from threadpoolctl import threadpool_limits

OUT=HERE/'results'
OUT.mkdir(exist_ok=True)
def write(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as file:
        w=csv.DictWriter(file,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def difference(a,n=4):
    return a-a[np.maximum(np.arange(len(a))-n,0)]

def turn(t,imu):
    # Low-pass accelerometer in body axes for the local vertical.
    times=imu[:,0]
    dt=np.diff(times,prepend=times[0])
    a=imu[:,4:7]
    vertical=lfilter([.01],[1,-.99],a,axis=0,zi=.99*a[:1])[0]
    vertical/=np.maximum(np.linalg.norm(vertical,axis=1,keepdims=True),1e-8)
    rate=(imu[:,1:4]*vertical).sum(1)
    theta=np.cumsum(rate*np.minimum(dt,.025))
    j=np.searchsorted(times,t,side='right')-1
    assert j.min()>=0 and np.max(t-times[j])<.2
    return difference(theta[j])

class Bank:
    def __init__(self):
        d=HERE.parent/'STGRL'/'results'/'robust'
        with np.load(d/'map.npz') as data:
            self.mean,self.scale=data['mean'],data['scale']
            stored=data['bank']
        self.net=Encoder(8)
        self.net.load_state_dict(torch.load(d/'encoder.pt',weights_only=True,map_location='cpu'))
        self.net.eval()
        refs=[load(k) for k in TRAIN]
        self.xy=np.vstack([r.xy[9::10] for r in refs])
        self.lens=[len(r.v)//10 for r in refs]
        self.m=np.vstack([signal(r.v,1) for r in refs])
        self.dyaw=np.concatenate([difference(np.unwrap(r.yaw[9::10])) for r in refs])
        self.z=np.vstack([self.encode(r.v) for r in refs])
        present=np.linalg.norm(self.z,axis=1)>.9
        assert np.allclose(self.z[present],stored,atol=2e-5)
        self.tree=cKDTree(self.xy)
        self.reliability(refs,present)

    def encode(self,v):
        # robust_raw recomputes the magnitude after per-window vertical centering.
        a=windows(np.c_[v,np.linalg.norm(v,axis=1)])[0]
        x=normalize(robust_raw(a),self.mean,self.scale)
        return np.pad(embed(self.net,x),((19,0),(0,0)))

    def reliability(self,refs,present):
        route=np.repeat(np.arange(len(refs)),self.lens)
        yaw=np.concatenate([r.yaw[9::10] for r in refs])
        acc=np.zeros((len(route),3))
        for k in range(len(refs)):
            inds=np.flatnonzero(route==k)
            d,j=cKDTree(self.xy[inds]).query(self.xy,k=8)
            j=inds[j]
            ok=(route[:,None]!=k)&(d<=3)&(np.cos(yaw[:,None]-yaw[j])>=np.cos(np.deg2rad(20)))
            i=np.flatnonzero(ok.any(1))
            j=j[i,ok[i].argmax(1)]
            acc[i,0]+=1
            acc[i,1]+=(self.m[i,2]-self.m[j,2])**2/2
            acc[i,2]+=1-(self.z[i]*self.z[j]).sum(1)
        # 21 s reference neighborhood. Shrink sparse estimates towards global prior.
        global_var=acc[:,1:].sum(0)/acc[:,0].sum()
        pooled=np.vstack([uniform_filter1d(acc[route==k],21,axis=0,mode='constant')*21 for k in range(len(refs))])
        var=(pooled[:,1:]+6*global_var)/(pooled[:,0:1]+6)
        self.rel=(global_var/(global_var+var))*2
        self.rel=np.clip(self.rel,.25,1.6)
        self.rel[pooled[:,0]<3]=.35
        self.present=present
        if getattr(self,'skip_export',False):return
        write('reliability.csv',[dict(route=TRAIN[k],x=x,y=y,support=int(round(count)),var_z=v,weight_z=a,weight_net=b)
            for k,(x,y),count,v,(a,b) in zip(route,self.xy,pooled[:,0],var[:,0],self.rel)])

    def inputs(self,v,t,imu=None):
        f=signal(v,1)
        self.h=dist(f[:,:2],self.m[:,:2])
        self.dz=dist(f[:,2:],self.m[:,2:])*.35**2
        self.sim=self.encode(v)@self.z.T
        self.sim[:,~self.present]=0
        self.imu=0
        if imu is not None:
            dy=turn(t[9::10],imu)
            self.imu=np.log1p(((dy[:,None]-self.dyaw[None,:])/.22)**2).astype('f')

    def infer(self,nav=.0,nn=.0,adapt=False,pf=0,seed=42,shuffle=False):
        gyro=nav*self.imu
        base=-.4*np.log1p(self.h/3)-gyro
        wz,wn=self.rel.T if adapt else (1.,1.)
        if shuffle:
            wz,wn=np.random.default_rng(42).permutation(self.rel).T
        fine=-np.log1p((self.h+wz*self.dz)/3)-gyro+nn*wn*self.sim
        rng=np.random.default_rng(seed)
        out=[]
        for a,b in zip(filtering(base,self.lens,0,rng),filtering(fine,self.lens,pf,rng)):
            center=self.xy[a.argmax()]
            idx=np.asarray(self.tree.query_ball_point(center,20))
            out.append(self.xy[idx[b[idx].argmax()]] if b[idx].max()>0 else center)
        return np.array(out)[19:]

def filtering(logscore,lens,particles,rng):
    # Exact coarse filter. Optional bootstrap PF for refinement.
    if not particles:
        yield from forward(3*np.expm1(-logscore),lens,1.)
        return
    n=sum(lens)
    end=np.repeat(np.cumsum(lens),lens)
    idx=rng.integers(n,size=particles)
    for t,s in enumerate(logscore):
        if t:
            nxt=idx+np.searchsorted([.12,.88],rng.random(particles))
            reset=(nxt>=end[idx])|(rng.random(particles)<.001)
            nxt[reset]=rng.integers(n,size=reset.sum())
            idx=nxt
        w=np.exp(s[idx].astype(float))
        w/=w.sum()
        p=np.bincount(idx,weights=w,minlength=n)
        # Smooth particle density across adjacent reference indices within each run.
        yield np.concatenate([uniform_filter1d(a,5,mode='constant') for a in np.split(p,np.cumsum(lens)[:-1])])
        cdf=w.cumsum()
        cdf[-1]=1.
        idx=idx[np.searchsorted(cdf,(np.arange(particles)+rng.random())/particles)]

def setup():
    torch.set_num_threads(3)
    return Bank()
