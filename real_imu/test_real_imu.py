import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from real_imu.experiment import centered_sums, imu_features, reference_field, skill


def record(x, angles, vectors):
    angles = np.asarray(angles, dtype=float).reshape(-1, 1)
    return SimpleNamespace(
        t=np.arange(len(x)),
        xy=np.column_stack((x, np.zeros(len(x)))),
        rot=Rotation.from_euler("z", angles, degrees=True).as_matrix(),
        v=np.asarray(vectors, dtype=float),
    )


def bank(item):
    return SimpleNamespace(
        record=item,
        tree=cKDTree(item.xy),
        world=np.einsum("ijk,ik->ij", item.rot, item.v),
    )


class CausalFeaturesTests(unittest.TestCase):
    def test_includes_current_sample_and_ignores_future_values(self):
        times = np.arange(501) / 100
        imu = np.column_stack((times, np.zeros((len(times), 6))))
        imu[times == 3, 1] = 26
        future_changed = imu.copy()
        future_changed[times > 3, 1:] = 9999
        features = imu_features(np.array([3.0]), imu)
        self.assertAlmostEqual(features[0, 0], 1)
        np.testing.assert_array_equal(features, imu_features(np.array([3.0]), future_changed))

    def test_rejects_truncated_or_interrupted_windows(self):
        times = np.arange(501) / 100
        times = times[(times <= 2.7) | (times >= 2.8)]
        imu = np.column_stack((times, np.ones((len(times), 6))))
        features = imu_features(np.array([1.5, 3.1, 5.1]), imu)
        self.assertTrue(np.isnan(features[0, -16:]).all())
        self.assertTrue(np.isfinite(features[1, :16]).all())
        self.assertTrue(np.isnan(features[1, 16:]).all())
        self.assertTrue(np.isnan(features[2]).all())

    def test_feature_validity_does_not_depend_on_samples_after_query(self):
        times = np.arange(501) / 100
        imu = np.column_stack((times, np.ones((len(times), 6))))
        query = np.array([3.005])
        features = imu_features(query, imu)
        self.assertTrue(np.isfinite(features).all())
        np.testing.assert_array_equal(features, imu_features(query, imu[times <= query[0]]))


class ReferenceTests(unittest.TestCase):
    def test_nearest_admissible_sample_per_source_and_body_frame(self):
        query = record([0, 10], [90, 90], [[0, 0, 0], [0, 0, 0]])
        first = bank(record([0.1, 0.3, 0.4], [135, 80, 90], [[100, 0, 0], [2, 0, 0], [20, 0, 0]]))
        second = bank(record([0.2], [100], [[4, 0, 0]]))
        field, count = reference_field(query, [first, second], 1, 25, 2)
        angle = np.deg2rad(10.0)
        expected = np.array([3 * np.cos(angle), np.sin(angle), 0.0])
        np.testing.assert_allclose(field[0], expected)
        np.testing.assert_array_equal(count, [2, 0])
        self.assertTrue(np.isnan(field[1]).all())


class ShiftTests(unittest.TestCase):
    def test_uses_predictions_from_unmatched_rows_and_recenters(self):
        y = np.array([[np.nan] * 3, [np.nan] * 3, [100, 0, 0], [120, 0, 0], [np.nan] * 3])
        prediction = np.array([[1, 0, 0], [10, 0, 0], [30, 0, 0], [20, 0, 0], [5, 0, 0]])
        data = {"A": SimpleNamespace(y=y, imu_valid=np.ones(len(y), dtype=bool))}
        predictions = {"A": {"model": prediction}}
        self.assertEqual(skill(*centered_sums("A", data, predictions, "model", 1)), 1.0)
        self.assertLess(skill(*centered_sums("A", data, predictions, "model", 0)), 1.0)


if __name__ == "__main__":
    unittest.main()
