"""Mag4D processed streams. Positions are targets only, never input channels."""
from pathlib import Path
import numpy as np
from dataclasses import dataclass

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "Mag4D"
TRAIN = ("campus_day_fwd_01","campus_day_fwd_04","campus_day_rev_05",
         "campus_day_rev_07","circle_day_fwd_rev_02","circle_day_fwd_rev_06")
VALID = ("campus_day_fwd_08",)
TEST = ("campus_day_fwd_09","campus_night_fwd_00","campus_night_rev_11",
        "circle_day_fwd_rev_10","circle_night_fwd_rev_00",
        "campus_circle_night_rev_12","library_day_fwd_03")
assert len(set(TRAIN+VALID+TEST)) == len(TRAIN+VALID+TEST) == 14
WINDOW, STEP, BLOCK = 200, 10, 5

@dataclass
class Run:
    x: np.ndarray
    xy: np.ndarray
    t: np.ndarray

def windows(mag, angles=None):
    """Causal, non-overlapping 0.5 s blocks inside a 20 s sliding window."""
    assert mag.shape[1] in (1, 4)
    if angles is not None:
        assert angles.shape == (len(mag),3)
        mag = np.column_stack((mag, angles[:,:2], np.sin(angles[:,2]), np.cos(angles[:,2])))
    if len(mag) < WINDOW or not np.isfinite(mag).all():
        raise ValueError("Invalid input stream")
    end = np.arange(WINDOW-1, len(mag), STEP)
    x = mag[end[:,None] + np.arange(1-WINDOW,1)].reshape(len(end),-1,BLOCK,mag.shape[1])
    return x.mean(axis=2).astype('f'), end

def load(name, attitude):
    m = np.loadtxt(DATA/'mag_datas'/(name+'.csv'), delimiter=',',skiprows=1)
    p = np.loadtxt(DATA/'poses'/(name+'.csv'), delimiter=',',skiprows=1)
    assert np.array_equal(m[:,0],p[:,0]) and np.isfinite(p).all()
    assert np.abs(np.diff(m[:,0])-.1).max()<.01
    assert np.abs(m[:,1:4]-p[:,2:5]).max()<.002
    x,end = windows(m[:,4:8],p[:,-3:] if attitude else None)
    return Run(x,p[end,2:4],m[end,0])

def normalize(x, mean, scale):
    raw = np.clip((x-mean)/scale,-5,5)
    centered = (x-x.mean(1,keepdims=True))/(x.std(1,keepdims=True)+0.05*scale)
    return np.concatenate((raw,centered),axis=2).astype('f')

def features(x):
    return np.column_stack((x.reshape(len(x),8,5,-1).mean(2).reshape(len(x),-1),
                            x.mean(1),x.std(1),x[:,-1]-x[:,0]))

def robust_raw(raw, rng=None):
    """Causal alternative for sessions with changed sensor offsets."""
    v=raw[:,:,:3].copy()
    if rng is not None:
        v*=rng.uniform(.85,1.15,(len(v),1,1)).astype('f')
        v+=rng.normal(0,4,(len(v),1,3)).astype('f')
    v[:,:,2]-=v[:,:,2].mean(1,keepdims=True)
    return np.concatenate([v,np.linalg.norm(v,axis=2,keepdims=True)],axis=2)
