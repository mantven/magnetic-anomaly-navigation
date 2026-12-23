"""Causal candidate selection and feedback into the existing Mag4D ESKF."""
import numpy as np
import gtsam as gt
from .field import build_field, Mixture
from ins.strapdown import blocks, propagate, exp
from .window import Window, get


def admissible(state, xy, conf, policy=None):
    p, _, _, _, _, P = state
    choices = []
    for j,c in enumerate(conf):
        if policy is not None and j and not policy.multi:
            break
        if c < (.3 if policy is None else policy.threshold):
            continue
        sigma = 1.5 + 9*(1-c) if policy is None else policy.sigma
        S = P[:2,:2]+np.eye(2)*sigma**2
        r = xy[j]-p[:2]
        nis = float(r @ np.linalg.solve(S,r))
        if policy is not None or nis <= 11.83:
            cost = nis + np.linalg.slogdet(S)[1] - 2*np.log(c)
            choices.append((cost,j,nis,sigma))
    return choices


def choose(state, xy, conf):
    choices = admissible(state,xy,conf)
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


def solve(times,imu,xy,conf,start,lag=20,*,field_map=None,mag=None,
          field_mode='off',mag_bias=None,association='fixed',gru=None,experiment=None,policy=None):
    n = len(times)//10 - 19
    if lag<1 or n<1 or xy.shape!=(n,3,2) or conf.shape!=(n,3):
        raise ValueError('Expected three candidates per second after the first 20 s')
    if (imu.ndim!=2 or imu.shape[1]!=7 or not all(np.isfinite(a).all() for a in (times,imu,xy,conf))
        or np.any(np.diff(imu[:,0])<0) or np.any(abs(np.diff(times)-.1)>.01)
        or np.any((conf<0)|(conf>1))):
        raise ValueError('Invalid timestamps, IMU or candidate data')
    stamps = times[9::10]
    alpha = np.full(n,np.nan)
    field_nis = np.full(n,np.nan)
    if experiment is not None and (experiment not in ('G','H','I','J') or
            field_mode!='delta' or association!='fixed' or gru is not None):
        raise ValueError('G/H/I/J require delta, fixed and no GRU')
    scale = None
    if experiment in ('G','H','I'):
        def scale(k,g,s):
            alpha[k-19] = {'G':.5,'H':2.,'I':5.}[experiment]
            return alpha[k-19]
    if gru is not None:
        if field_mode!='delta':
            raise ValueError('GRU requires delta')
        from .gru import features
        history = features(stamps,mag,imu)
        def scale(k,g,s):
            alpha[k-19] = gru(history,k,g,s)
            return alpha[k-19]
    if field_mode not in ('off','vector','delta') or association not in ('fixed','mixture'):
        raise ValueError('Unknown field or association mode')
    bias = np.zeros(3) if mag_bias is None else np.asarray(mag_bias,float)
    if field_mode!='off':
        mag = np.asarray(mag,float)
        if (field_map is None or mag.shape!=(len(stamps),3) or bias.shape!=(3,)
                or not np.isfinite(mag).all() or not np.isfinite(bias).all()):
            raise ValueError('Expected training map, one XYZ per second and XYZ bias')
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
    last_field = -100
    mixtures = {}
    alternatives = np.zeros_like(choice)
    delayed_choice = np.zeros_like(choice)
    status = np.full(n,'off' if field_mode=='off' else 'unlocked',dtype='U16')
    gradient,field_sigma,residual = np.full((3,n),np.nan)
    def output(k):
        pose = get(window.values,k)[0]
        return np.r_[origin+pose.translation()[:2],pose.rotation().yaw()]
    def publish(old,stamp):
        i = old-19
        delayed[i] = output(old)
        available[i] = stamp
        mix = mixtures.pop(old,None)
        delayed_choice[i] = choice[i] if mix is None else mix.ids[mix.select(get(window.values,old)[0])[0]]+1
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
                alternatives[t] = 1
                if field_mode!='off':
                    status[t] = 'initial'
                state = initialize(state,map_heading(origin),sigma[t],.5)
                last = k
            window = Window(k,state,lag)
        else:
            fix = mix = extra = None
            if t>=0 and k-last>=(4 if policy is None else policy.interval):
                options = admissible(state,xy[t]-origin,conf[t],policy)
                alternatives[t] = len(options)
                if options:
                    j,nis[t],sigma[t] = min(options)[1:]
                    choice[t] = j+1
                    if association=='mixture':
                        mix = Mixture(xy[t]-origin,conf[t],options)
                        mixtures[k] = mix
                    else:
                        fix = (xy[t,j]-origin,sigma[t])
                    last = k
            if t>=0 and field_mode!='off':
                if k==last:
                    status[t] = 'candidate'
                elif field_mode=='delta' and k-max(last,last_field)<2:
                    status[t] = 'spacing'
                else:
                    previous = get(window.values,k-1)[0]
                    current = gt.Pose3(gt.Rot3(state[2]),state[0])
                    def record(value,multiplier,index=t):
                        field_nis[index],alpha[index] = value,multiplier
                    extra,diag = build_field(k,field_mode,field_map,origin,previous,current,mag,bias,
                                             scale,record if experiment=='J' else None)
                    status[t],gradient[t],field_sigma[t],residual[t] = diag
                    if extra is not None:
                        last_field = k
            samples = imu[end[k-1]:end[k]+1]
            i = k*10-1
            motion = motion_obs(steps[4][i],steps[5][i],state[3])
            # ESKF prediction seeds LM and gates candidates; it is not a
            # second measurement of motion. Feed back the entire posterior.
            adaptive = extra if experiment=='J' else None
            state = window.advance(k,state,samples,motion,fix,adaptive=adaptive,
                                   field_factor=None if adaptive is not None else extra,
                                   field_pair=field_mode=='delta',mixture=mix)
            if mix is not None:
                j,_ = mix.select(get(window.values,k)[0])
                choice[t],nis[t],sigma[t] = mix.ids[j]+1,mix.nis[j],mix.sd[j]
        if t>=0:
            live[t] = output(k)
        if k-window.left>=lag:
            old = window.left
            if old>=19:
                publish(old,stamp)
            window.retire()
    if window is not None:
        for old in range(max(19,window.left),len(stamps)):
            publish(old,stamps[-1])
    if gru is None and experiment is None:
        alpha[status=='used'] = 1.
    return dict(field_nis=field_nis,field_alpha=alpha,field_effective_sigma=field_sigma*np.sqrt(alpha),
                live=live,delayed=delayed,available=available,choice=choice,nis=nis,sigma=sigma,
                alternatives=alternatives,delayed_choice=delayed_choice,field_status=status,
                field_gradient=gradient,field_sigma=field_sigma,field_residual=residual)
