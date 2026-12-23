import unittest
import numpy as np
from .engine import solve
from .field import innovation
from .test_engine import stationary
from .test_field import line


class Controls(unittest.TestCase):
    def test_cross_covariance(self):
        H = np.column_stack((-np.eye(3),np.zeros((3,3)),np.eye(3),np.zeros((3,3))))
        P = np.kron([[1.,.5],[.5,1.]],np.eye(6))
        nis,a = innovation(np.array([6.,0.,0.]),H,P,1.)
        self.assertAlmostEqual(nis,18.)
        self.assertAlmostEqual(a,6.)
        self.assertEqual(innovation(np.zeros(3),H,P,1.)[1],1.)
        self.assertEqual(innovation(np.full(3,100.),H,P,1.)[1],10.)

    def test_controls_and_retirement(self):
        t,imu,xy,p = stationary()
        mag = np.zeros((len(t)//10,3))
        mag[19:,0] = 12.
        for mode,expected in [('G',.5),('H',2.),('I',5.),('J',None)]:
            out = solve(t,imu,xy,p,(np.zeros(2),0.),3,field_map=line(),
                        field_mode='delta',mag=mag,experiment=mode)
            used = out['field_status']=='used'
            self.assertTrue(used[0])
            self.assertTrue(np.isfinite(out['delayed']).all())
            if mode=='J':
                expected = np.clip(out['field_nis'][used]/3.,1.,10.)
                self.assertGreater(expected[0],1.)
            np.testing.assert_allclose(out['field_alpha'][used],expected)
            np.testing.assert_allclose(out['field_effective_sigma'][used],
                                       out['field_sigma'][used]*np.sqrt(expected))
