"""One-way independent magnetic proposer, closed-loop 15-state navigation filter."""
import sys
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
OUT=D/'results'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(D.parent/'ins'))
sys.path.insert(0,str(D.parent/'repeatability'))
from strapdown import run,exp,skew
from common import load,TRAIN,TEST

class Feedback:
    def __init__(self,pos,conf,ids,start=None,fixed=False,threshold=.7,primary=False,diffuse=False,robust=False,heading=False):
        self.xy=pos
        self.conf=conf
        self.start=start
        self.cold=start is None
        self.fixed=fixed
        self.threshold=threshold
        self.primary=primary
        self.diffuse=diffuse
        self.robust=robust
        self.heading=heading
        self.yaw=np.concatenate([load(k).yaw[9::10] for k in TRAIN])[ids]
        self.locked=False
        self.last=-100
        self.streak=0
        self.log=[]
    def sigma(self,c):
        if self.fixed:return 3.
        return 1.5+(9 if self.diffuse else 15)*(1-c)
    def __call__(self,s,p,v,R,bg,ba,P):
        def align(xy,yaw,sd,angle):
            Q=exp([0.,0.,yaw-np.arctan2(R[1,0],R[0,0])])
            J=np.eye(15)
            for i in [0,3,6]:J[i:i+3,i:i+3]=Q
            cov=J@P@J.T
            for i,var in [(0,sd**2),(1,sd**2),(8,angle**2)]:
                cov[i]=0;cov[:,i]=0;cov[i,i]=var
            self.locked=True
            return np.r_[xy,p[2]],Q@v,Q@R,bg,ba,cov
        if s==0 and not self.cold:return align(*self.start,.1,.015)
        if self.diffuse and self.locked:
            # Unmodelled speed and heading drift, injected per elapsed second.
            P=P.copy()
            P[0,0]+=.7**2
            P[1,1]+=.7**2
            P[8,8]+=.018**2
        t=s-19
        prior=p,v,R,bg,ba,P
        if t<0:return prior
        xy=self.xy[t]
        c=self.conf[t]
        # Three consecutive consistent leading hypotheses to obtain first absolute fix.
        stable=c[0]>=max(.7,self.threshold)
        if t and np.linalg.norm(xy[0]-self.xy[t-1,0])>4:self.streak=0
        self.streak=self.streak+1 if stable else 0
        def log(event,h=-1,nis=0.,sigma=0.):
            self.log.append((event,h+1,nis,sigma,t-self.last if self.locked else -1))
        if not self.locked:
            if self.streak<3:
                log('search')
                return prior
            self.last=t
            result=align(xy[0],self.yaw[t,0],self.sigma(c[0]),.18)
            log('lock',0,0,self.sigma(c[0]))
            return result
        if t-self.last<4:
            log('cooldown')
            return prior
        choices=[]
        for j in range(1 if self.primary else 3):
            if c[j]<self.threshold:continue
            sd=self.sigma(c[j])
            S=P[:2,:2]+np.eye(2)*sd**2
            r=xy[j]-p[:2]
            nis=r@np.linalg.solve(S,r)
            angle=np.angle(np.exp(1j*(self.yaw[t,j]-np.arctan2(R[1,0],R[0,0]))))
            cost=angle**2/(P[8,8]+.35**2) if self.heading else 0.
            if nis<=11.83 and cost<=9:
                choices.append((nis+cost+np.linalg.slogdet(S)[1]-2*np.log(max(c[j],1.e-8)),j,nis,sd))
        if not choices:
            # Cold starts can be wrong. Only a persistent high-quality lead can relocalize.
            if (self.cold or self.robust) and t-self.last>=25 and self.streak>=6 and c[0]>=.9:
                self.last=t
                log('relock',0,0,self.sigma(c[0]))
                return align(xy[0],self.yaw[t,0],self.sigma(c[0]),.18)
            log('reject' if c[:1 if self.primary else 3].max()>=self.threshold else 'coast')
            return prior
        _,j,nis,sd=min(choices)
        K=np.linalg.solve(P[:2,:2]+sd**2*np.eye(2),P[:2]).T
        if self.robust:
            # Bound leverage of correlated magnetic fixes on tilt and bias estimates.
            K[9:]=0
            K[6:8]*=.1
            K[8]*=min(1.,.04/(1.e-9+abs(K[8]@(xy[j]-p[:2]))))
        dx=K@(xy[j]-p[:2])
        A=np.eye(15);A[:,:2]-=K
        B=A@P@A.T+sd**2*K@K.T
        J=np.eye(15);J[6:9,6:9]+=.5*skew(dx[6:9])
        B=J@B@J.T
        self.last=t
        log('update',j,nis,sd)
        return p+dx[:3],v+dx[3:6],exp(dx[6:9])@R,bg+dx[9:12],ba+dx[12:],(B+B.T)/2

def solve(times,imu,pos,conf,ids,**kw):
    fb=Feedback(pos,conf,ids,**kw)
    nav=run(times,imu,feedback=fb)
    xy=nav[19:,:2].copy()
    assert len(xy)==len(fb.log)==len(pos)
    for i,r in enumerate(fb.log):
        if r[0]=='search':xy[i]=pos[i,0]
    return xy,fb.log,nav
