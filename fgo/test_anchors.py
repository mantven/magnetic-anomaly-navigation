import unittest
import numpy as np
from .anchors import Policy, calibrate, gaps
from .engine import admissible, solve
from .test_engine import stationary


class Anchors(unittest.TestCase):
    def test_graph_rank_and_nis(self):
        state = (np.zeros(3),None,None,None,None,np.eye(15))
        xy = np.array([[200.,0.],[0.,0.],[0.,0.]])
        p = Policy(.8,1,2.)
        self.assertEqual(admissible(state,xy,[.79,.99,.9],p),[])
        options = admissible(state,xy,[.8,.99,.9],p)
        self.assertEqual([x[1] for x in options],[0])
        self.assertGreater(options[0][2],11.83)
        self.assertEqual(len(admissible(state,xy,[.8,.99,.9],Policy(.8,1,2.,True))),3)

    def test_gaps_and_scale(self):
        np.testing.assert_array_equal(gaps([False,True,True,False,False]),[1,0,2])
        np.testing.assert_array_equal(gaps([False,False]),[2])
        self.assertAlmostEqual(calibrate(np.full(20,2*np.sqrt(2*np.log(2)))),2.)

    def test_interval(self):
        t,imu,xy,p = stationary()
        p[:,0] = .8
        out = solve(t,imu,xy,p,(np.zeros(2),0.),3,policy=Policy(.8,2,2.))
        np.testing.assert_array_equal(out['choice'],[1,0,1,0,1,0,1,0,1])
        self.assertTrue(np.isfinite(out['live']).all())
