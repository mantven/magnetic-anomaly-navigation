import unittest
import numpy as np
from .engine import solve
from .local import Selector
from .implicit import Field
from scipy.spatial import cKDTree


class GraphTest(unittest.TestCase):
    def test_field_gradient_and_support(self):
        rng = np.random.default_rng(42)
        model = dict(xy=np.zeros((1,2)), center=np.zeros(2), sigma=1.,
                     wave=rng.normal(size=(2,4)), w=rng.normal(size=(5,8)),
                     b=rng.normal(size=5), out=rng.normal(size=5), offset=30.)
        field = Field(model, np.array([30.]))
        point = np.array([1.,2.])
        step = 1e-5
        numerical = [(field.evaluate(point+d)[0]-field.evaluate(point-d)[0])/(2*step)
                     for d in np.eye(2)*step]
        np.testing.assert_allclose(field.evaluate(point)[1], numerical, atol=1e-7)
        factor, _ = field.factor(0, 0, (np.zeros(3), np.eye(15)), np.array([6.,0.]))
        self.assertIsNone(factor)

    def test_local_selection(self):
        tree = cKDTree([[1.,0.], [5.,0.], [6.,0.]])
        bank = np.array([[0.,1.], [.8,.6], [1.,0.]])
        query = np.array([[1.,0.]])
        for mode, expected in zip(("M1","M2","M3","M4","M5","M6"), (5,6,6,6,6,1)):
            selector = Selector(mode, tree, bank, query)
            point = selector(0, np.zeros(2), np.eye(2)*4, np.eye(2)*29)
            np.testing.assert_array_equal(point, [expected,0.])
        empty = Selector("M1", tree, bank, query)
        self.assertIsNone(empty(0, np.array([50.,0.]), np.eye(2), np.eye(2)*26))
        self.assertEqual(empty.count[0], 0)

    def test_stationary_and_far_anchor(self):
        times = np.arange(270)*.1
        imu = np.zeros((5404,7))
        imu[:,0] = np.arange(len(imu))*.005
        imu[:,6] = 1.
        origin = np.array([45.,393.])
        anchors = np.tile(origin,(8,1))
        anchors[0,0] += 500.
        trajectory,nis,accepted = solve(times,imu,anchors,(origin,.2),
                                        lag=3,sigma=5.,gate=11.83,interval=4)
        self.assertGreater(nis[0],11.83)
        np.testing.assert_array_equal(np.flatnonzero(accepted),[1,5])
        np.testing.assert_allclose(trajectory,np.tile([*origin,.2],(8,1)),atol=1e-6)


if __name__=='__main__':
    unittest.main()
