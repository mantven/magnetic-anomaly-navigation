"""Local vector field from the six reference tracks. All lengths are in m."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
import gtsam as gt
from ins.strapdown import skew
from .window import keys


@dataclass
class Patch:
    anchor: np.ndarray      # local XY in graph coordinates
    offsets: np.ndarray    # reference XY relative to anchor
    field: np.ndarray      # world-frame training vectors
    projection: np.ndarray
    sigma: float
    bandwidth: float = 1.5

    def evaluate(self, xy):
        # Fixed neighbourhood during LM. Smoothly bound extrapolation away
        # from the linearization point. Ignore unsupported cross-track motion.
        d = self.projection @ (xy-self.anchor)
        scale = np.sqrt(1 + d@d/9.)
        q = d/scale
        dq = (np.eye(2)-np.outer(q,q)/9.) @ self.projection/scale
        diff = self.offsets-q
        w = np.exp(-.5*np.sum(diff*diff,axis=1)/self.bandwidth**2)
        w /= w.sum()
        B = w @ self.field
        grad = ((self.field-B).T*w) @ diff @ dq / self.bandwidth**2
        return B,grad

    def predict(self, pose):
        R = pose.rotation().matrix()
        world,G = self.evaluate(pose.translation()[:2])
        body = R.T @ world
        # Pose3.retract uses right perturbations in rotation,translation order.
        J = np.column_stack((skew(body), R.T @ G @ R[:2,:]))
        return body,J


class FieldMap:
    def __init__(self, xy, yaw, world):
        self.xy = np.asarray(xy,float)
        self.yaw = np.asarray(yaw,float)
        self.world = np.asarray(world,float)
        self.tree = cKDTree(self.xy)

    @classmethod
    def from_train(cls,exclude=None):
        from repeatability.common import TRAIN, load
        rows = []
        for name in TRAIN:
            if name==exclude:
                continue
            r = load(name)
            # One median per spatial/heading bin per run. Stops must not
            # outweigh other passes merely because more samples were recorded.
            world = np.einsum('nij,nj->ni',r.rot,r.v)
            angle = np.floor((r.yaw % (2*np.pi))*18/np.pi)
            bins = np.column_stack((np.floor(r.xy/.4),angle))
            _,ids = np.unique(bins,axis=0,return_inverse=True)
            ids = ids.ravel()
            order = np.argsort(ids)
            for ii in np.split(order,np.flatnonzero(np.diff(ids[order]))+1):
                rows.append(np.r_[r.xy[ii].mean(0),r.yaw[ii[0]],np.median(world[ii],axis=0)])
        data = np.asarray(rows)
        return cls(data[:,:2],data[:,2],data[:,3:])

    def patch(self, origin, pose):
        anchor = pose.translation()[:2].copy()
        point = origin + anchor
        ii = np.asarray(self.tree.query_ball_point(point,6.),dtype=int)
        ii = ii[np.cos(self.yaw[ii]-pose.rotation().yaw())>=np.cos(np.deg2rad(25))]
        if len(ii)<5:
            return None
        offsets = self.xy[ii]-point
        dist2 = np.sum(offsets**2,axis=1)
        if dist2.min()>9.:
            return None
        w = np.exp(-.5*dist2/1.5**2)
        w /= w.sum()
        centered = offsets-w@offsets
        eig,U = np.linalg.eigh((centered.T*w)@centered)
        if eig[-1]<.16 or 1/(w@w)<3:
            return None
        projection = np.eye(2) if eig[0]>.25 else np.outer(U[:,-1],U[:,-1])
        fields = self.world[ii]
        variance = w@np.mean((fields-w@fields)**2,axis=1)
        sigma = np.sqrt(3.**2+variance+.5*dist2.min())
        return Patch(anchor,offsets,fields,projection,float(sigma))


def robust(dim,sigma):
    return gt.noiseModel.Robust.Create(gt.noiseModel.mEstimator.Huber.Create(1.5),
                                     gt.noiseModel.Isotropic.Sigma(dim,float(sigma)))


def vector_factor(k, patch, measurement, sigma):
    key = keys(k)[0]
    def error(_,values,H):
        pred,J = patch.predict(values.atPose3(key))
        if H is not None:
            H[0] = J
        return pred-measurement
    return gt.CustomFactor(robust(3,sigma),[key],error)


def delta_factor(k, previous, current, measurement, sigma):
    left,right = keys(k-1)[0],keys(k)[0]
    def error(_,values,H):
        a,Ja = previous.predict(values.atPose3(left))
        b,Jb = current.predict(values.atPose3(right))
        if H is not None:
            H[0],H[1] = -Ja,Jb
        return (b-a)-measurement
    return gt.CustomFactor(robust(3,sigma),[left,right],error)


def innovation(r,H,P,sigma):
    S = H @ ((P+P.T)*.5) @ H.T + sigma**2*np.eye(3)
    nis = float(r @ np.linalg.solve(S,r))
    if not np.isfinite(nis) or nis<0:
        raise ArithmeticError('Invalid magnetic NIS')
    return nis,float(np.clip(nis/3.,1.,10.))


def build_field(k,mode,field_map,origin,previous,current,mag,bias,scale=None,record=None):
    # Return diagnostic values at the prior, before optimization. A rejected
    # measurement never changes the graph's topology during optimization.
    now = field_map.patch(origin,current)
    old = field_map.patch(origin,previous) if mode=='delta' else None
    if now is None or (mode=='delta' and old is None):
        return None,('no_support',np.nan,np.nan,np.nan)
    pred,J = now.predict(current)
    gradient = np.linalg.norm(J[:,3:])
    sigma = now.sigma
    measurement = mag[k]-bias
    if mode=='delta':
        a,Ja = old.predict(previous)
        pred = pred-a
        measurement = mag[k]-mag[k-1]
        gradient = np.hypot(gradient,np.linalg.norm(Ja[:,3:]))
        sigma = np.hypot(sigma,old.sigma)
    residual = float(np.linalg.norm(pred-measurement))
    diag = (float(gradient),float(sigma),residual)
    if gradient<.08:
        return None,('flat',*diag)
    if residual>4*sigma:
        return None,('outlier',*diag)
    if mode=='delta':
        if record is not None:
            def adaptive(left,right,P):
                u,U = old.predict(left)
                v,V = now.predict(right)
                nis,alpha = innovation(v-u-measurement,np.column_stack((-U,V)),P,sigma)
                record(nis,alpha)
                return delta_factor(k,old,now,measurement,sigma*np.sqrt(alpha))
            return adaptive,('used',*diag)
        if scale is not None:
            alpha = float(scale(k,gradient,sigma))
            if not np.isfinite(alpha) or alpha<=0:
                raise ValueError('Invalid covariance scale')
            sigma *= np.sqrt(alpha)
        factor = delta_factor(k,old,now,measurement,sigma)
    else:
        factor = vector_factor(k,now,measurement,sigma)
    return factor,('used',*diag)


class Mixture:
    """Robust max-mixture on the candidates admitted by the initial NIS gate."""
    def __init__(self,xy,conf,options):
        self.ids = np.array([j for _,j,_,_ in options])
        self.xy = xy[self.ids].copy()
        self.sd = np.array([s for _,_,_,s in options])
        self.nis = np.array([v for _,_,v,_ in options])
        # -2 log(p / sigma^2) up to a shared constant, in two dimensions.
        penalty = 4*np.log(self.sd)-2*np.log(conf[self.ids])
        self.offset = np.sqrt(np.maximum(penalty-penalty.min(),0))

    def select(self,pose):
        r = (pose.translation()[:2]-self.xy)/self.sd[:,None]
        j = int(np.argmin(np.sum(r*r,axis=1)+self.offset**2))
        return j,np.r_[r[j],self.offset[j]]

    def factor(self,k):
        key = keys(k)[0]
        def error(_,values,H):
            pose = values.atPose3(key)
            j,r = self.select(pose)
            if H is not None:
                J = np.zeros((3,6))
                J[:2,3:] = pose.rotation().matrix()[:2]/self.sd[j]
                H[0] = J
            return r
        return gt.CustomFactor(robust(3,1.),[key],error)
