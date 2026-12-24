"""Direct scalar magnetic measurement and analytic gradient in map coordinates."""
import hashlib
import numpy as np
import gtsam as gt
from scipy.spatial import cKDTree
from .window import keys
from .engine import solve


class Field:
    def __init__(self, model, values):
        self.values = values
        self.support = cKDTree(model['xy'])
        self.sigma = float(model['sigma'])
        self.center = model['center']
        self.wave = model['wave']
        self.w, self.b = model['w'], model['b']
        self.out, self.offset = model['out'], float(model['offset'])
        self.distance = np.full(len(values), np.nan)

    def evaluate(self, xy):
        phase = (xy-self.center) @ self.wave
        sine, cosine = np.sin(phase), np.cos(phase)
        hidden = np.tanh(self.w @ np.concatenate([sine,cosine]) + self.b)
        value = self.offset + self.out @ hidden
        ds, dc = np.split((self.out*(1-hidden**2)) @ self.w, 2)
        gradient = self.wave @ (ds*cosine - dc*sine)
        return value, gradient

    def factor(self, k, t, state, origin):
        forecast = origin + state[0][:2]
        self.distance[t] = self.support.query(forecast)[0]
        if self.distance[t] > 5.:
            return None, np.nan
        measurement = self.values[t]
        prediction, gradient = self.evaluate(forecast)
        variance = self.sigma**2 + gradient @ state[-1][:2,:2] @ gradient
        nis = (prediction-measurement)**2 / variance
        if nis > 9.:
            return None, nis
        key = keys(k)[0]

        def residual(_, values, H):
            pose = values.atPose3(key)
            field, grad = self.evaluate(origin + pose.translation()[:2])
            if H is not None:
                # Pose3 retracts translation in the local body frame.
                jac = np.zeros((1,6))
                jac[0,3:] = grad @ pose.rotation().matrix()[:2]
                H[0] = jac
            return np.array([field-measurement])

        noise = gt.noiseModel.Robust.Create(gt.noiseModel.mEstimator.Huber.Create(1.5),
                                            gt.noiseModel.Isotropic.Sigma(1,self.sigma))
        return gt.CustomFactor(noise,[key],residual), nis


def run(folder, seed, route, mag_path, times, imu, start, settings):
    source = folder/f'map_{seed}.npz'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    values = np.loadtxt(mag_path, delimiter=',', skiprows=1, usecols=7)[199::10]
    with np.load(source) as model:
        field = Field(model, values)
    path, nis, used = solve(times, imu, None, start, field=field, **settings)
    tmp = folder/f'{seed}_{route}.tmp.npz'
    np.savez(tmp, timestamp=times[199::10], NIM_FGO=path, nis=nis, accepted=used,
             support_m=field.distance, digest=digest)
    tmp.replace(folder/f'{seed}_{route}.npz')
    print(seed, route, 'used', used.sum(), 'outside', (field.distance>5).sum(),
          'rejected', (nis>9).sum(), flush=True)
