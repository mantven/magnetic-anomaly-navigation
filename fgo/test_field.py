import unittest
import gtsam as gt
import numpy as np
from .engine import solve
from .field import FieldMap, Mixture, build_field
from .test_engine import stationary
from .window import keys


def line(slope=2.):
    x = np.linspace(-6,6,31)
    return FieldMap(np.column_stack((x,0*x)),0*x,
                    np.column_stack((10+slope*x,0*x+15,0*x-4)))


def pose(x):
    return gt.Pose3(gt.Rot3(),np.array([float(x),0.,0.]))


class FieldTest(unittest.TestCase):
    def test_right_jacobian(self):
        patch = line().patch(np.zeros(2),pose(0))
        p = gt.Pose3(gt.Rot3.Ypr(.2,.1,-.15),np.array([.5,.1,0.]))
        _,J = patch.predict(p)
        def f(d):
            return patch.predict(p.retract(d))[0]
        numeric = np.column_stack([(f(d)-f(-d))/2e-6 for d in np.eye(6)*1e-6])
        np.testing.assert_allclose(J,numeric,atol=1e-6)
        self.assertGreater(np.linalg.norm(J[:,3:]),.1)
        np.testing.assert_allclose(patch.evaluate(np.zeros(2))[1][:,1],0,atol=1e-10)

    def test_rejections_and_vector_bias(self):
        field = line()
        p = pose(0)
        bias = np.array([4.,0.,-44.])
        mag = np.tile([10.,15.,-4.],(2,1))+bias
        def build(m, b=bias):
            return build_field(1,'vector',m,np.zeros(2),p,p,mag,b)
        self.assertEqual(build(line(0))[1][0],'flat')
        self.assertIsNone(field.patch(np.zeros(2),pose(20)))
        self.assertEqual(build(field,np.zeros(3))[1][0],'outlier')
        factor,diag = build(field)
        self.assertEqual(diag[0],'used')
        values = gt.Values()
        values.insert(keys(1)[0],p)
        self.assertAlmostEqual(factor.error(values),0.)

    def test_reassociation(self):
        mix = Mixture(np.array([[0.,0.],[8.,0.]]),np.full(2,.8),
                      [(0.,0,1.,3.),(1.,1,2.,3.)])
        self.assertEqual(mix.select(pose(1))[0],0)
        self.assertEqual(mix.select(pose(7))[0],1)

    def test_delta_feedback_and_retirement(self):
        t,imu,xy,p = stationary()
        p[:,:2] = [.9,.7]
        xy[:,1,0] = 2.
        def replay(m):
            return solve(t,imu,xy,p,(np.zeros(2),0.),3,field_map=line(),
                         mag=m,field_mode='delta',association='mixture')
        mag = np.zeros((len(t)//10,3))
        a = replay(mag)
        mag += [1.,2.,-44.]
        b = replay(mag)
        for key in ('live','delayed'):
            np.testing.assert_allclose(a[key],b[key],atol=1e-8)
        self.assertEqual(list(a['field_status'][:4]),['candidate','spacing','used','spacing'])
        self.assertEqual(a['alternatives'][0],2)
        self.assertEqual(a['delayed_choice'][0],1)
        mag[-3,0] += 2.
        c = replay(mag)
        np.testing.assert_allclose(a['live'][:-3],c['live'][:-3],atol=1e-8)
        self.assertGreater(c['field_residual'][-3],1.)
