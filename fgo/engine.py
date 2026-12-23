"""Causal candidate selection and feedback into the existing Mag4D ESKF."""
import numpy as np
from ins.strapdown import blocks, propagate, exp
from .window import Window, get


def choose(state, xy, conf):
    p, _, _, _, _, P = state
    choices = []
    for j,c in enumerate(conf):
        if c < .3:
            continue
        sigma = 1.5 + 9*(1-c)
        S = P[:2,:2]+np.eye(2)*sigma**2
        r = xy[j]-p[:2]
        nis = float(r @ np.linalg.solve(S,r))
        if nis <= 11.83:
            cost = nis + np.linalg.slogdet(S)[1] - 2*np.log(c)
            choices.append((cost,j,nis,sigma))
    return min(choices)[1:] if choices else None


def initialize(state, yaw, sd, yaw_sd):
    _,v,R,bg,ba,P = state
    Q = exp(np.array([0.,0.,yaw-np.arctan2(R[1,0],R[0,0])]))
    J = np.eye(15)
    for i in (0,3,6):
        J[i:i+3,i:i+3] = Q
    P = J @ P @ J.T
    for i,s in [(0,sd),(1,sd),(8,yaw_sd)]:
        P[i,:] = 0
        P[:,i] = 0
        P[i,i] = s*s
    return np.zeros(3),Q@v,Q@R,bg,ba,P


def map_heading(point):
    # Archived CSV has XY, but no original candidate ID. Approximate the
    # course using the closest pose on the six training routes only.
    from repeatability.common import TRAIN, load
    matches = []
    for name in TRAIN:
        r = load(name)
        d = np.linalg.norm(r.xy-point,axis=1)
        j = d.argmin()
        matches.append((d[j],float(r.yaw[j])))
    return min(matches)[1]


def motion_obs(std,w,bg):
    stopped = std[0]<.014 and np.linalg.norm(std[1:])<.035 and np.linalg.norm(w-bg)<.035
    if stopped:
        return np.zeros(3), np.full(3,.045)
    speed = 1.24*np.clip((std[0]-.012)/.05,0,1)
    return np.array([speed,0.,0.]),np.array([.85,.35,.42])


def solve(times,imu,xy,conf,start,lag=20):
    n = len(times)//10 - 19
    if lag<1 or n<1 or xy.shape!=(n,3,2) or conf.shape!=(n,3):
        raise ValueError('Expected three candidates per second after the first 20 s')
    if (imu.ndim!=2 or imu.shape[1]!=7 or not all(np.isfinite(a).all() for a in (times,imu,xy,conf))
        or np.any(np.diff(imu[:,0])<0) or np.any(abs(np.diff(times)-.1)>.01)
        or np.any((conf<0)|(conf>1))):
        raise ValueError('Invalid timestamps, IMU or candidate data')
    stamps = times[9::10]
    end = np.searchsorted(imu[:,0],stamps,side='right')-1
    first,steps = blocks(times[:len(stamps)*10],imu)
    stream = propagate(first,steps)
    state,_ = next(stream)
    live = np.full((n,3),np.nan)
    delayed = live.copy()
    available = np.full(n,np.nan)
    choice = np.zeros(n,dtype=int)
    nis = np.full(n,np.nan)
    sigma = np.full(n,np.nan)
    window = None
    streak = 0
    last = -100
    def output(k):
        pose = get(window.values,k)[0]
        return np.r_[origin+pose.translation()[:2],pose.rotation().yaw()]
    for k,stamp in enumerate(stamps):
        if k:
            state,_ = stream.send(state)
        t = k-19
        if window is None:
            if start is not None:
                origin,yaw = start
                state = initialize(state,yaw,.1,.015)
            else:
                if t<0:
                    continue
                if t and np.linalg.norm(xy[t,0]-xy[t-1,0])>4:
                    streak = 0
                streak = streak+1 if conf[t,0]>=.7 else 0
                if streak<3:
                    continue
                origin = xy[t,0].copy()
                sigma[t] = 1.5+9*(1-conf[t,0])
                choice[t] = 1
                state = initialize(state,map_heading(origin),sigma[t],.5)
                last = k
            window = Window(k,state,lag)
        else:
            fix = None
            if t>=0 and k-last>=4:
                match = choose(state,xy[t]-origin,conf[t])
                if match is not None:
                    j,nis[t],sigma[t] = match
                    choice[t] = j+1
                    fix = (xy[t,j]-origin,sigma[t])
                    last = k
            samples = imu[end[k-1]:end[k]+1]
            i = k*10-1
            motion = motion_obs(steps[4][i],steps[5][i],state[3])
            # ESKF prediction seeds LM and gates candidates; it is not a
            # second measurement of motion. Feed back the entire posterior.
            state = window.advance(k,state,samples,motion,fix)
        if t>=0:
            live[t] = output(k)
        if k-window.left>=lag:
            old = window.left
            if old>=19:
                delayed[old-19] = output(old)
                available[old-19] = stamp
            window.retire()
    if window is not None:
        for old in range(max(19,window.left),len(stamps)):
            delayed[old-19] = output(old)
            available[old-19] = stamps[-1]
    return dict(live=live,delayed=delayed,available=available,choice=choice,nis=nis,sigma=sigma)
