import unittest
from unittest.mock import patch
import numpy as np
from .engine import solve, choose
from .window import tangent_map, Window
from ins.strapdown import exp


def stationary(n=9):
    t = np.arange(10*(19+n))*.1
    imu = np.zeros((int(t[-1]*200)+4,7))
    imu[:,0] = np.arange(len(imu))*.005
    imu[:,6] = 1.
    xy = np.zeros((n,3,2))
    conf = np.zeros((n,3))
    return t,imu,xy,conf


class GraphTest(unittest.TestCase):
    def test_covariance_conversion(self):
        M = tangent_map(exp(np.array([.5,.1,-1.])))
        np.testing.assert_allclose(M.T@M,np.eye(15),atol=1e-12)
        np.testing.assert_array_equal(M[9:12,12:15],np.eye(3))

    def test_gate_rejects_far_and_low_confidence(self):
        state = (np.zeros(3),None,None,None,None,np.eye(15))
        xy = np.array([[500.,0.],[1.,0.],[0.,0.]])
        self.assertIsNone(choose(state,xy,[.99,.1,.2]))
        self.assertEqual(choose(state,xy,[.99,.8,.2])[0],1)

    def test_lag_and_stationary_solution(self):
        t,imu,xy,p = stationary()
        xy[:] = [2.,3.]
        p[:,1] = .8
        out = solve(t,imu,xy,p,(np.array([2.,3.]),.2),3)
        for key in ('live','delayed'):
            np.testing.assert_allclose(out[key],np.tile([2.,3.,.2],(9,1)),atol=1e-6)
        np.testing.assert_array_equal(out['choice'],[2,0,0,0,2,0,0,0,2])
        np.testing.assert_allclose(out['available'],t[199::10][np.minimum(np.arange(9)+3,8)])

    def test_future_only_changes_smoothed_prefix(self):
        t,imu,xy,p = stationary()
        start = (np.zeros(2),0.)
        p[4,0] = .95
        base = solve(t,imu,xy,p,start,3)
        xy[4,0,0] = 2.
        changed = solve(t,imu,xy,p,start,3)
        np.testing.assert_allclose(base['live'][:4],changed['live'][:4],atol=1e-8)
        np.testing.assert_allclose(base['delayed'][0],changed['delayed'][0],atol=1e-8)
        self.assertGreater(changed['delayed'][3,0],.001)
        self.assertGreater(changed['live'][-1,0],.001)

    def test_cold_waits_for_stable_peak(self):
        t,imu,xy,p = stationary()
        p[:3,0] = .9
        with patch('fgo.engine.map_heading',return_value=0.):
            out = solve(t,imu,xy,p,None,3)
        self.assertTrue(np.isnan(out['live'][:2]).all())
        self.assertTrue(np.isfinite(out['live'][2:]).all())

    def test_marginalization_retains_uncertainty(self):
        state = (np.zeros(3),np.zeros(3),np.eye(3),np.zeros(3),np.zeros(3),np.eye(15)*.01)
        a,b = Window(0,state,2),Window(0,state,20)
        imu = stationary()[1][:201]
        for k in range(1,6):
            args = (k,state,imu,(np.zeros(3),np.full(3,.045)),None)
            short = a.advance(*args)
            full = b.advance(*args)
            np.testing.assert_allclose(short[-1],full[-1],atol=1e-7,rtol=1e-5)
            if k-a.left>=2:
                a.retire()


if __name__ == '__main__':
    unittest.main()
