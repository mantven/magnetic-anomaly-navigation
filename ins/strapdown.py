"""Local Cartesian strapdown, body to navigation rotation, left attitude errors."""
import numpy as np
from scipy.spatial.transform import Rotation
G=9.80665
I=np.eye(3)
def skew(v):
    x,y,z=v
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
def exp(v):
    return Rotation.from_rotvec(v).as_matrix()

def increments(a,idx):
    # Preintegrate measured increments in each block's initial body frame.
    # Bias correction below is first order over a 0.1 s interval.
    count=np.diff(idx)
    if count.min()<1 or count.max()>80:raise ValueError('IMU gap or burst')
    u=np.arange(count.max())
    j=idx[:-1,None]+np.minimum(u,count[:,None]-1)+1
    dt=(a[j,0]-a[j-1,0])*(u<count[:,None])
    if dt.min()<0 or dt.max()>.08:raise ValueError('Invalid IMU time')
    mid=(a[j,1:]+a[j-1,1:])*.5
    dr=exp((mid[:,:,:3]*dt[:,:,None]).reshape(-1,3)).reshape(*j.shape,3,3)
    r=np.broadcast_to(I,(len(count),3,3))
    v=np.zeros((len(count),3))
    p=v.copy()
    for b in range(len(u)):
        h=dt[:,b,None]
        new=r@dr[:,b]
        dv=((r+new)@mid[:,b,3:,None])[:,:,0]*(G*.5)*h
        p+=(v+.5*dv)*h
        v+=dv
        r=new
    # Activity and stationary detection over trailing 0.6 seconds.
    k=idx[1:]+1
    l=np.searchsorted(a[:,0],a[k-1,0]-.6)
    z=np.column_stack([np.linalg.norm(a[:,4:],axis=1),a[:,1:4]])
    def mean(x):
        c=np.vstack([np.zeros(4),x.cumsum(0)])
        return (c[k]-c[l])/(k-l)[:,None]
    avg=mean(z)
    std=np.sqrt(np.maximum(mean(z*z)-avg**2,0))
    return r,v,p,dt.sum(1),std,avg[:,1:]

def blocks(times,a):
    # times are magnetometer timestamps at 10 Hz. First output after 10 samples.
    times=times[9:]
    idx=np.searchsorted(a[:,0],times,side='right')-1
    if idx.min()<20 or (times-a[idx,0]).max()>.09:raise ValueError('IMU coverage')
    first=a[:idx[0]+1]
    return first,increments(a,idx)

def propagate(first,steps,aided=True):
    """Yield the prior at 1 Hz and receive the corrected nominal state and covariance."""
    g=first[:,4:].mean(0)
    x,y,z=g
    R=Rotation.from_euler('xyz',[np.arctan2(y,z),np.arctan2(-x,np.hypot(y,z)),0]).as_matrix()
    static=np.linalg.norm(first[:,4:],axis=1).std()<.014 and np.linalg.norm(first[:,1:4].std(0))<.035 and np.linalg.norm(first[:,1:4].mean(0))<.04
    bg=first[:,1:4].mean(0) if static else np.zeros(3)
    ba=np.zeros(3)
    p=np.zeros(3)
    odo=np.zeros(3)
    v=R@np.array([0 if static else 1.24,0.,0.])
    P=np.diag(np.repeat([.01,.5,.065,.012,.12],3)**2)
    unit=np.eye(15)
    noise=np.repeat([0,.32,.009,.00008,.001],3)**2
    gravity=np.array([0,0,-G])
    p,v,R,bg,ba,P=yield (p,v,R,bg,ba,P),odo
    for i,(dr,dv,dp,h,std,w) in enumerate(zip(*steps)):
        mid=R@exp(-bg*h*.5)
        acc=mid@(dv/h-ba)
        previous=v
        p=p+v*h+mid@(dp-.5*h*h*ba)+.5*gravity*h*h
        v=v+(acc+gravity)*h
        F=np.zeros((15,15))
        F[:3,3:6]=I
        F[3:6,6:9]=-skew(acc)
        F[3:6,12:]=-R
        F[6:9,9:12]=-R
        A=unit+h*F+(.5*h*h)*(F@F)
        P=A@P@A.T+np.diag(noise*h)
        R=mid@dr@exp(-bg*h*.5)
        if aided:
            stopped=std[0]<.014 and np.linalg.norm(std[1:])<.035 and np.linalg.norm(w-bg)<.035
            H=np.zeros((6 if stopped else 3,15))
            if stopped:
                H[:3,3:6]=I
                H[3:,9:12]=I
                innov=np.r_[-v,w-bg]
                sig=np.repeat([.045,.006],3)
            else:
                H[:,3:6]=R.T
                H[:,6:9]=R.T@skew(v)
                target=1.24*np.clip((std[0]-.012)/.05,0,1)
                innov=np.array([target,0,0])-R.T@v
                sig=np.array([.85,.35,.42])
            K=np.linalg.solve(H@P@H.T+np.diag(sig**2),H@P).T
            d=K@innov
            p+=d[:3]
            v+=d[3:6]
            R=exp(d[6:9])@R
            bg+=d[9:12]
            ba+=d[12:]
            B=unit-K@H
            P=B@P@B.T+(K*sig**2)@K.T
            J=unit.copy()
            J[6:9,6:9]+=.5*skew(d[6:9])
            P=J@P@J.T
            P=(P+P.T)*.5
        odo+=.5*h*(previous+v)
        if (i+1)%10==0:
            p,v,R,bg,ba,P=yield (p,v,R,bg,ba,P),odo

def run(times,a,aided=True,feedback=None):
    stream=propagate(*blocks(times,a),aided=aided)
    state,odo=next(stream)
    out=[]
    while True:
        if feedback is not None:state=feedback(len(out),*state)
        p,v,R,bg,ba,P=state
        out.append(np.r_[p,v,Rotation.from_matrix(R).as_quat(),bg,ba,np.diag(P),odo])
        try:state,odo=stream.send(state)
        except StopIteration:break
    out=np.asarray(out)
    assert np.isfinite(out).all() and (out[:,16:31]>=0).all()
    return out
