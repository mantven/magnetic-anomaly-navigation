"""Fixed-lag pose, velocity and IMU bias estimation. Coordinates are local ENU."""
import numpy as np
import gtsam as gt
from ins.strapdown import G, skew

# Natural integer key order makes the tangent vector [rotation, translation,
# world velocity, accelerometer bias, gyro bias] for each consecutive frame.
def keys(k):
    return [3*k, 3*k+1, 3*k+2]


def insert(values, k, state):
    p, v, R, bg, ba, _ = state
    x, u, b = keys(k)
    values.insert(x, gt.Pose3(gt.Rot3(R), p))
    values.insert(u, np.asarray(v, dtype=float))
    values.insert(b, gt.imuBias.ConstantBias(ba, bg))


def get(values, k):
    x, u, b = keys(k)
    return values.atPose3(x), values.atVector(u), values.atConstantBias(b)


def tangent_map(R):
    """GTSAM right-local error to the ESKF world-left error."""
    M = np.zeros((15, 15))
    M[:3, 3:6] = R
    M[3:6, 6:9] = np.eye(3)
    M[6:9, :3] = R
    M[9:12, 12:15] = np.eye(3)
    M[12:15, 9:12] = np.eye(3)
    return M


def inverse_right_jacobian(w):
    a = np.linalg.norm(w)
    W = skew(w)
    c = 1/12 if a < 1e-5 else (1 - .5*a/np.tan(.5*a))/(a*a)
    return np.eye(3) + .5*W + c*(W@W)


def boundary(k, anchor, A, rhs):
    """Square-root prior at a fixed linearization point; retain all cross terms."""
    pose0, v0, b0 = anchor
    R0 = pose0.rotation().matrix()
    def error(_, values, H):
        pose, v, b = get(values, k)
        rot = R0.T @ pose.rotation().matrix()
        w = gt.Rot3.Logmap(gt.Rot3(rot))
        delta = np.r_[w, R0.T@(pose.translation()-pose0.translation()),
                      v-v0, b.vector()-b0.vector()]
        if H is not None:
            J = np.eye(6)
            J[:3,:3] = inverse_right_jacobian(w)
            J[3:,3:] = rot
            H[0] = A[:,:6] @ J
            H[1] = A[:,6:9].copy()
            H[2] = A[:,9:].copy()
        return A@delta - rhs
    return gt.CustomFactor(gt.noiseModel.Unit.Create(len(rhs)), keys(k), error)


def velocity_factor(k, target, sigmas):
    x, u, _ = keys(k)
    def error(_, values, H):
        R = values.atPose3(x).rotation().matrix()
        body = R.T @ values.atVector(u)
        if H is not None:
            H[0] = np.column_stack((skew(body), np.zeros((3,3))))
            H[1] = R.T.copy()
        return body - target
    return gt.CustomFactor(gt.noiseModel.Diagonal.Sigmas(sigmas), [x,u], error)


def magnetic_factor(k, xy, sigma):
    x = keys(k)[0]
    def error(_, values, H):
        pose = values.atPose3(x)
        if H is not None:
            H[0] = np.column_stack((np.zeros((2,3)),pose.rotation().matrix()[:2]))
        return pose.translation()[:2]-xy
    noise = gt.noiseModel.Robust.Create(gt.noiseModel.mEstimator.Huber.Create(1.5),
                                        gt.noiseModel.Isotropic.Sigma(2,float(sigma)))
    return gt.CustomFactor(noise,[x],error)


def links(k, samples, previous_bias):
    """Integrate exactly the IMU intervals used by strapdown.blocks."""
    x0,v0,b0 = keys(k-1)
    x,v,b = keys(k)
    params = gt.PreintegrationParams.MakeSharedU(G)
    params.setAccelerometerCovariance(np.eye(3)*.32**2)
    params.setGyroscopeCovariance(np.eye(3)*.009**2)
    params.setIntegrationCovariance(np.eye(3)*1e-6)
    pim = gt.PreintegratedImuMeasurements(params,previous_bias)
    dt = np.diff(samples[:,0])
    mid = .5*(samples[1:,1:]+samples[:-1,1:])
    for d, m in zip(dt,mid):
        if d>0:
            pim.integrateMeasurement(m[3:]*G,m[:3],float(d))
    walk = np.repeat([.001,.00008],3)*np.sqrt(dt.sum())
    return [gt.ImuFactor(x0,v0,x,v,b0,pim),
            gt.BetweenFactorConstantBias(b0,b,gt.imuBias.ConstantBias(),
                                         gt.noiseModel.Diagonal.Sigmas(walk))]


def graph_of(factors):
    graph = gt.NonlinearFactorGraph()
    for factor in factors:
        graph.add(factor)
    return graph


def pair_linearization(factors, values, k):
    """Whitened columns ordered by the six numeric keys of the pair."""
    linear = graph_of(factors).linearize(values)
    order = gt.Ordering()
    for key in keys(k)+keys(k+1):
        order.push_back(key)
    try:
        A,b = linear.jacobian(order)
    except TypeError:
        # Older Python bindings expose only the default sorted-key order.
        A,b = linear.jacobian()
    if A.shape[1]!=30 or not np.isfinite(A).all():
        raise ValueError('Invalid pair Jacobian')
    return A,b


class Window:
    def __init__(self, k, state, lag):
        self.left = self.right = k
        self.lag = lag
        self.values = gt.Values()
        insert(self.values,k,state)
        M = tangent_map(state[2])
        L = np.linalg.cholesky(M.T@state[-1]@M)
        self.prior = boundary(k,get(self.values,k),np.linalg.solve(L,np.eye(15)),np.zeros(15))
        self.obs = {k:[]}
        self.edges = {}
        self.params = gt.LevenbergMarquardtParams()
        self.params.setMaxIterations(6)

    def advance(self, k, state, imu, motion, fix, *, field_factor=None, field_pair=False, mixture=None, adaptive=None):
        if k != self.right+1:
            raise ValueError('Missing graph frame')
        self.edges[k] = links(k,imu,get(self.values,k-1)[2])
        self.obs[k] = [velocity_factor(k,*motion)]
        if fix is not None:
            self.obs[k].append(magnetic_factor(k,*fix))
        if mixture is not None:
            self.obs[k].append(mixture.factor(k))
        if field_factor is not None:
            # A delta must leave with the earlier of its two poses.
            (self.edges if field_pair else self.obs)[k].append(field_factor)
        self.right = k
        insert(self.values,k,state)
        factors = [self.prior]+self.obs[self.left]
        for j in range(self.left+1,k+1):
            factors.extend(self.edges[j]+self.obs[j])
        graph = graph_of(factors)
        if adaptive is not None:
            # Condition on IMU and motion only, before adding this observation.
            prior = gt.LevenbergMarquardtOptimizer(graph,self.values,self.params).optimize()
            pair = [keys(k-1)[0],keys(k)[0]]
            P = gt.Marginals(graph,prior).jointMarginalCovariance(pair).fullMatrix().copy()
            factor = adaptive(prior.atPose3(pair[0]),prior.atPose3(pair[1]),P)
            self.edges[k].append(factor)
            graph.add(factor)
        self.values = gt.LevenbergMarquardtOptimizer(graph,self.values,self.params).optimize()
        pose,v,bias = get(self.values,k)
        R = pose.rotation().matrix()
        # Full covariance, including position/velocity/bias couplings.
        marginals = gt.Marginals(graph,self.values)
        cov = marginals.jointMarginalCovariance(keys(k))
        # Pose, velocity and bias keys are increasing in both elimination
        # and requested block order for the joint marginal.
        P = cov.fullMatrix()
        M = tangent_map(R)
        P = M @ ((P+P.T)*.5) @ M.T
        if not np.isfinite(P).all():
            raise ArithmeticError('Non-finite graph covariance')
        return pose.translation(),v,R,bias.gyroscope(),bias.accelerometer(),P

    def retire(self):
        # Only consume factors incident to the expired frame. Never recycle
        # a posterior containing the observations still active in the window.
        k = self.left
        factors = [self.prior]+self.obs.pop(k)+self.edges.pop(k+1)
        A,b = pair_linearization(factors,self.values,k)
        Q,R = np.linalg.qr(A,mode='reduced')
        self.prior = boundary(k+1,get(self.values,k+1),R[15:,15:].copy(),(Q.T@b)[15:].copy())
        for key in keys(k):
            self.values.erase(key)
        self.left += 1
