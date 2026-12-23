"""Discrete route association and IMU preintegration for a wheeled/legged planar approximation."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'fusion'))
from core import setup,load,TRAIN,TEST,HERE,stats,threadpool_limits
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import lfilter
from scipy.spatial import cKDTree
import csv
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def wrap(z):
    return (z+np.pi)%(2*np.pi)-np.pi

def inertial(times,imu):
    """Causal heading and horizontal relative path in an arbitrary initial frame.
    Short-term forward acceleration with gravity removal and speed constraint.
    """
    t=imu[:,0]
    dt=np.clip(np.diff(t,prepend=t[0]),0,.025)
    a=imu[:,4:]
    vertical=lfilter([.01],[1,-.99],a,axis=0,zi=.99*a[:1])[0]
    vertical/=np.maximum(np.linalg.norm(vertical,axis=1,keepdims=True),1.e-6)
    gyro=(imu[:,1:4]*vertical).sum(1)
    yaw=np.cumsum(gyro*dt)
    # Livox accelerations in g. Forward speed correction decays in about 0.5 s.
    ax=np.clip((a[:,0]-vertical[:,0])*9.80665,-7,7)
    dv=lfilter([1],[1,-.99],ax*dt)
    # Trailing activity, no future samples.
    norm=np.linalg.norm(a,axis=1)
    i=np.arange(1,len(a)+1);j=np.maximum(i-120,0)
    def avg(x):
        c=np.r_[0,x.cumsum()]
        return (c[i]-c[j])/(i-j)
    std=np.sqrt(np.maximum(0,avg(norm**2)-avg(norm)**2))
    moving=np.clip((std-.018)/.06,0,1)
    speed=moving*np.clip(1.24+dv,0,2.)
    pos=np.cumsum(speed*dt*np.exp(1j*yaw))
    end=np.searchsorted(t,times,side='right')-1
    if end.min()<0 or np.max(times-t[end])>.2:raise ValueError('Missing IMU coverage')
    return yaw[end],pos[end]

class Graph:
    def __init__(self,b):
        self.b=b
        self.xy=b.xy
        keys=getattr(b,'keys',TRAIN)
        self.rot=np.concatenate([load(k).yaw[9::10] for k in keys])
        self.ends=np.cumsum(b.lens)-1
        self.starts=np.r_[0,self.ends[:-1]+1]
        self.track=np.repeat(np.arange(len(keys)),b.lens)
        self.n=len(self.rot)
        self.edges=[]
        for d in (0,1,2):
            v=np.roll(self.xy,-d,axis=0)-self.xy
            self.edges.append((wrap(np.roll(self.rot,-d)-self.rot).astype('f'),np.linalg.norm(v,axis=1).astype('f')))
        # Neighborhood for suppression of repeated observations of the same location.
        self.near=b.tree.query_ball_point(self.xy,25)

    def inputs(self,v,t,imu):
        self.b.inputs(v,t,imu)
        self.y,self.p=inertial(t[9::10],imu)
        self.dtheta=np.diff(self.y,prepend=self.y[0])
        self.ds=np.abs(np.diff(self.p,prepend=self.p[0]))
        self.nt=len(self.y)

    def potentials(self,beta=.3,net=.10,mag=.4,reset=.0005,imu=True):
        b=self.b
        log=-mag*np.log1p((b.h+b.dz*b.rel[:,0].astype('f'))/3)
        log+=net*b.sim*b.rel[:,1].astype('f')
        if imu:log-=.05*b.imu
        self.obs=np.exp(log).astype('f')
        self.reset=reset
        self.trans=[]
        for d,(turn,length) in enumerate(self.edges):
            a=np.full_like(self.obs,[.12,.76,.12][d])
            if imu:
                residual=(turn-self.dtheta[:,None].astype('f'))/.16
                # Outlier-resistant turn agreement on the circle.
                u=np.minimum(abs(residual),abs(abs(residual)-2*np.pi/.16))
                r=(length-self.ds[:,None].astype('f'))/.65
                a*=np.power(1+u*u+.35*r*r,-beta)
            if d:
                a[:,self.ends]=0
                if d==2:a[:,self.ends-1]=0
            self.trans.append(a)
        # Global relocalization component, with lost boundary mass returned to the prior.
        self.extra=np.zeros(self.n,dtype='f')
        self.extra[self.ends]=.88
        self.extra[self.ends-1]=.12

    def solve(self,lag=0,prune=False):
        """Forward sum-product; truncated backward messages condition each state on <= lag new samples."""
        f=np.empty_like(self.obs)
        p=self.obs[0]
        f[0]=p/p.sum()
        a,b,c=self.trans
        for t in range(1,len(f)):
            p=f[t-1]
            if prune:
                ids=self.near[p.argmax()]
                single=np.zeros_like(p)
                single[ids]=p[ids]
                p=single/single.sum()
            base=(self.reset+(1-self.reset)*(p@self.extra))/self.n
            z=a[t]*p
            z[1:]+=b[t,:-1]*p[:-1]
            z[2:]+=c[t,:-2]*p[:-2]
            z=((1-self.reset)*z+base)*self.obs[t]
            f[t]=z/z.sum()
        if lag:
            # One backward sweep per requested horizon; last lag outputs use available suffix only.
            msg=np.ones_like(f)
            for _ in range(lag):
                w=msg[1:]*self.obs[1:]
                base=w.mean(1)[:,None]
                z=a[1:]*w
                z[:,:-1]+=b[1:,:-1]*w[:,1:]
                z[:,:-2]+=c[1:,:-2]*w[:,2:]
                z=(1-self.reset)*(z+base*self.extra)+self.reset*base
                msg[:-1]=z/z.mean(axis=1,keepdims=True)
            f*=msg
            f/=f.sum(1,keepdims=True)
        return f

    def modes(self,f,k=3):
        # Rank by local support along each reference, suppress within 25 m across all references.
        scores=np.hstack([uniform_filter1d(a,7,axis=1,mode='constant') for a in np.split(f,self.starts[1:],axis=1)])
        labels=np.zeros((len(f),k),int);mass=np.zeros_like(labels,dtype=float)
        for t,row in enumerate(scores):
            for h in range(k):
                j=row.argmax()
                labels[t,h]=j
                zone=self.near[j]
                mass[t,h]=f[t,zone].sum()
                row[zone]=-1
        return labels,mass


def linear_chain(y,delta,weight,precision):
    """Solve batched tridiagonal normal equations for unary and relative factors."""
    diag=weight.copy()
    diag[:,1:]+=precision
    diag[:,:-1]+=precision
    rhs=weight*y
    rhs[:,1:]+=delta*precision
    rhs[:,:-1]-=delta*precision
    for j in range(1,y.shape[1]):
        k=precision[:,j-1]/diag[:,j-1]
        diag[:,j]-=k*precision[:,j-1]
        rhs[:,j]+=k*rhs[:,j-1]
    rhs[:,-1]/=diag[:,-1]
    for j in range(y.shape[1]-2,-1,-1):
        rhs[:,j]=(rhs[:,j]+precision[:,j]*rhs[:,j+1])/diag[:,j]
    return rhs

def refine(g,belief,labels,width=12,diagnostics=None):
    """Local robust pose subgraphs, one per hypothesis, with frozen associations."""
    n,k=labels.shape
    last=labels.ravel()
    lag=np.arange(width-1,-1,-1)
    t=np.repeat(np.arange(19,19+n),k)[:,None]-lag
    expected=last[:,None]-lag
    start=g.starts[g.track[last]][:,None,None]
    end=g.ends[g.track[last]][:,None,None]
    js=np.clip(expected[:,:,None]+np.arange(-6,7),start,end)
    # Choose earlier anchors near the same branch. Retain the current mode.
    scores=belief[t[:,:,None],js]*np.exp(-.5*((js-expected[:,:,None])/3.)**2)
    j=np.take_along_axis(js,scores.argmax(2)[:,:,None],axis=2)[:,:,0]
    j[:,-1]=last
    ref=g.xy[j,0]+1j*g.xy[j,1]
    psi=np.unwrap(g.rot[j],axis=1)
    delta_yaw=np.diff(g.y[t],axis=1)
    w=np.ones_like(psi)
    w[:,-1]=2
    precision=np.full_like(delta_yaw,1/.055**2)
    yaw=linear_chain(psi,delta_yaw,w/.18**2,precision)
    delta=np.diff(g.p[t],axis=1)*np.exp(1j*(yaw[:,:-1]-g.y[t[:,:-1]]))
    point=ref.copy()
    for _ in range(3):
        robust=1/np.sqrt(1+(abs(point-ref)/3)**2)
        point=linear_chain(ref,delta,w*robust/2.5**2,np.full_like(delta_yaw,1/.65**2))
    if diagnostics is not None:
        for residual in (point-ref,np.diff(point,axis=1)-delta,yaw-psi,np.diff(yaw,axis=1)-delta_yaw):
            diagnostics.append(np.sqrt(np.mean(abs(residual)**2,axis=1)).reshape(n,k))
    ans=point[:,-1].reshape(n,k)
    return np.stack((ans.real,ans.imag),axis=-1)

def predict(g,lag=0,prune=False,continuous=True):
    belief=g.solve(lag,prune)
    labels,mass=g.modes(belief[19:])
    raw=g.xy[labels]
    pos=refine(g,belief,labels) if continuous else raw
    return pos,raw,mass,labels

def configure(g,variant='long',imu=True,network=True):
    if variant=='first':
        g.potentials(.6,.15 if network else 0,.25,imu=imu)
    elif variant=='long':
        g.potentials(.15,.05 if network else 0,.4,.001,imu=imu)
        if imu:
            from turns import long_factor
            g.obs*=np.exp(-.08*long_factor(g,35))
    else: raise ValueError(variant)
