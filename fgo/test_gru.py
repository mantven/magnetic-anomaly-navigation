import unittest
import numpy as np
import torch
from .gru import features, example, Scale, loss
from .test_engine import stationary
from .test_field import line
from .engine import solve


class AdaptiveTest(unittest.TestCase):
    def test_prefix(self):
        t,imu,_,_ = stationary()
        stamps = t[9::10]
        m = np.arange(len(stamps)*3.).reshape(-1,3)
        a = features(stamps,m,imu)
        imu[imu[:,0]>stamps[20],1:] += 100
        m[21:] *= -1
        b = features(stamps,m,imu)
        np.testing.assert_array_equal(example(a,20,1,2),example(b,20,1,2))

    def test_identity_and_nll(self):
        a = Scale()(torch.zeros(2,10,12))
        torch.testing.assert_close(a,torch.ones(2))
        y = torch.full((2,),6.)
        self.assertLess(loss(2*a,y).item(),loss(a,y).item())

    def test_closed_loop(self):
        t,imu,xy,p = stationary()
        mag = np.zeros((len(t)//10,3))
        mag[19:,0] = 3.
        def replay(gru):
            return solve(t,imu,xy,p,(np.zeros(2),0.),3,field_map=line(),
                         field_mode='delta',mag=mag,gru=gru)
        base = replay(None)
        same = replay(lambda *args:1.)
        weak = replay(lambda *args:4.)
        np.testing.assert_allclose(base['live'],same['live'],atol=1e-8)
        self.assertEqual(weak['field_status'][0],'used')
        self.assertAlmostEqual(weak['field_effective_sigma'][0],2*weak['field_sigma'][0])
        self.assertGreater(np.linalg.norm(base['live'][0]-weak['live'][0]),1e-10)
