"""An error-state Kalman predictor and a sliding-window factor graph."""
import numpy as np
from ins.strapdown import blocks, propagate, exp
from .window import Window, get


def initialize(state, yaw):
    _,v,R,bg,ba,P = state
    Q = exp(np.array([0.,0.,yaw-np.arctan2(R[1,0],R[0,0])]))
    J = np.eye(15)
    for i in (0,3,6):
        J[i:i+3,i:i+3] = Q
    P = J @ P @ J.T
    for i,sd in [(0,.1),(1,.1),(8,.015)]:
        P[i,:] = 0
        P[:,i] = 0
        P[i,i] = sd**2
    return np.zeros(3),Q@v,Q@R,bg,ba,P


def motion_obs(std,w,bg):
    stopped = std[0]<.014 and np.linalg.norm(std[1:])<.035 and np.linalg.norm(w-bg)<.035
    if stopped:
        return np.zeros(3), np.full(3,.045)
    speed = 1.24*np.clip((std[0]-.012)/.05,0,1)
    return np.array([speed,0.,0.]),np.array([.85,.35,.42])


def solve(times,imu,anchors,start,*,lag,sigma,gate,interval,select=None,field=None):
    stamps = times[9::10]
    n = len(stamps)-19
    observations = anchors if field is None else field.values
    expected = (n,2) if field is None else (n,)
    if n<1 or observations.shape!=expected or lag<1 or interval<1 or sigma<=0 or gate<=0:
        raise ValueError('Invalid anchors or graph settings')
    if (imu.ndim!=2 or imu.shape[1]!=7
            or not all(np.isfinite(a).all() for a in (times,imu,observations))
            or np.any(np.diff(imu[:,0])<0) or np.any(abs(np.diff(times)-.1)>.01)):
        raise ValueError('Invalid magnetometer or IMU sampling')
    end = np.searchsorted(imu[:,0],stamps,side='right')-1
    first,steps = blocks(times[:len(stamps)*10],imu)
    # Use the graph's velocity factor once per second. No duplicate
    # measurement update in the ESKF predictor.
    stream = propagate(first,steps,aided=False)
    initial,_ = next(stream)
    origin,yaw = start
    state = initialize(initial,yaw)
    window = Window(0,state,lag)
    live = np.empty((n,3))
    nis = np.full(n,np.nan)
    accepted = np.zeros(n,bool)
    last = -interval
    for k in range(1,len(stamps)):
        state,_ = stream.send(state)
        t = k-19
        fix = None
        if t>=0 and t-last>=interval and field is not None:
            fix, nis[t] = field.factor(k, t, state, origin)
            if fix is not None:
                accepted[t] = True
                last = t
        elif t>=0 and t-last>=interval:
            forecast = state[0][:2]
            covariance = state[-1][:2,:2]
            S = covariance + np.eye(2)*sigma**2
            candidate = anchors[t] if select is None else select(t, origin+forecast, covariance, S)
            if candidate is not None:
                xy = candidate-origin
                r = xy-forecast
                nis[t] = r @ np.linalg.solve(S,r)
                if nis[t]<=gate:
                    fix = (xy,sigma)
                    accepted[t] = True
                    last = t
        samples = imu[end[k-1]:end[k]+1]
        i = k*10-1
        state = window.advance(k,state,samples,motion_obs(steps[4][i],steps[5][i],state[3]),fix)
        if t>=0:
            pose = get(window.values,k)[0]
            live[t] = np.r_[origin+pose.translation()[:2],pose.rotation().yaw()]
        if k-window.left>=lag:
            window.retire()
    return live,nis,accepted
