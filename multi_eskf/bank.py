"""Three independent strapdown propagators with common raw increments."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'closed_loop'))
from loop import Feedback,exp,TRAIN,TEST,load
from strapdown import blocks,propagate,Rotation
import numpy as np
OUTDIR=ROOT/'results'
OUTDIR.mkdir(exist_ok=True)

def seed(state,xy,yaw):
    # Reseed one slot only. Retain its own sensor calibration and tilt.
    p,v,R,bg,ba,P=state
    Q=exp([0.,0.,yaw-np.arctan2(R[1,0],R[0,0])])
    J=np.eye(15)
    for i in [0,3,6]:J[i:i+3,i:i+3]=Q
    B=J@P@J.T
    for i,var in [(0,36.),(1,36.),(8,.22**2)]:
        B[i]=0;B[:,i]=0;B[i,i]=var
    return np.r_[xy,p[2]],Q@v,Q@R,bg,ba,B

def infer(times,imu,pos,conf,ids,start=None,guard=True,exclusive=False):
    n=len(pos)
    if pos.shape!=(n,3,2) or ids.shape!=conf.shape or conf.shape!=(n,3) or n!=len(times)//10-19:
        raise ValueError('Unaligned IMU and graph')
    shared=blocks(times,imu)
    streams=[propagate(*shared) for _ in range(3)]
    post=[next(g)[0] for g in streams]
    fb=[Feedback(pos,conf,ids,start=start,diffuse=True,threshold=.3) for _ in streams]
    if exclusive:
        for f in fb:f.conf=conf.copy()
    yaw=fb[0].yaw
    warm=start is not None
    age=np.zeros(3,int)
    value=np.zeros(3)
    current=0
    trusted=warm
    history=[]
    for s in range(n+19):
        if s:post=[g.send(z)[0] for g,z in zip(streams,post)]
        t=s-19
        if t<0:
            post=[f(s,*z) for f,z in zip(fb,post)]
            continue
        x=pos[t];c=conf[t]
        prior=np.array([z[0][:2] for z in post])
        heading=np.array([np.arctan2(z[2][1,0],z[2][0,0]) for z in post])
        d=np.linalg.norm(prior[:,None]-x,axis=-1)
        da=np.angle(np.exp(1j*(heading[:,None]-yaw[t])))
        # Score before correction. Weak support from a consistent low-confidence peak.
        evidence=(.18+.82*c)*np.array([1.,.84,.75])*np.exp(-.5*((d/11)**2+(da/.7)**2))
        value=.91*value+evidence.max(1)
        age+=1
        reset={}
        if t==0:
            if warm:
                value[0]=6
                order=np.argsort(d[0])[::-1]
                reset={1:order[0],2:order[1]}
            else:
                reset={j:j for j in range(3)}
        elif t>=3:
            # At most one replacement. Never replace the output or the known-start anchor.
            near=np.linalg.norm(prior[:,None]-prior,axis=-1)
            for j in np.argsort(-c):
                if c[j]<.14 or d[:,j].min()<18:continue
                if any(np.linalg.norm(pos[t-h]-x[j],axis=1).min()>4+2*h for h in (1,2,3)):continue
                available=[i for i in range(3) if i!=current and not(warm and i==0) and age[i]>12
                           and (value[i]<1.4 or near[i,current]<12)]
                if available:
                    reset[min(available,key=lambda i:value[i])]=j
                    break
        events=['']*3;assoc=[0]*3
        claimed=set()
        order=sorted(range(3),key=lambda i:(not (warm and i==0),i!=current,-value[i]))
        for i in order:
            f=fb[i]
            if i in reset:
                j=reset[i]
                post[i]=seed(post[i],x[j],yaw[t,j])
                f.locked=True;f.cold=False;f.last=t
                age[i]=0
                value[i]=(.35 if j==0 else .05) if t==0 else 0
                events[i]='seed';assoc[i]=j+1
            else:
                if exclusive and claimed:f.conf[t,list(claimed)]=0
                post[i]=f(s,*post[i])
                ev,j,_,_,_=f.log[-1]
                events[i]=ev;assoc[i]=j
                if j:claimed.add(j-1)
        # Hysteresis prevents replacing the selected track on one isolated peak.
        track=np.array([z[0][:2] for z in post])
        jump=np.linalg.norm(track-track[current],axis=1)
        allowed=age>=4
        if guard and warm:
            allowed&=(jump<=50)
        if guard and not warm and trusted:
            allowed&=(jump<=50)|(value>=3.5)
        allowed[current]=True
        best=int(np.argmax(np.where(allowed,value,-1))) if guard else int(value.argmax())
        if best!=current and age[best]>=4 and value[best]>value[current]+(2.6 if warm else 1.15):
            current=best
        trusted=trusted or value[current]>=3
        states=np.stack([np.r_[p,v,Rotation.from_matrix(R).as_quat(),bg,ba] for p,v,R,bg,ba,P in post])
        cov=np.stack([z[-1] for z in post])
        history.append((states,cov,value.copy(),current,events,assoc,age.copy(),evidence.max(1),prior))
    return {k:np.asarray(v) for k,v in zip(['state','cov','score','selected','event','association','age','evidence','prior'],zip(*history))}
