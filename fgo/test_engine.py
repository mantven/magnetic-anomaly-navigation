import unittest
import numpy as np
from .engine import solve


class GraphTest(unittest.TestCase):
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
