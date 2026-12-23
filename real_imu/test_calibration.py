import unittest
from types import SimpleNamespace

import numpy as np

from real_imu.calibration import common_tails, startup_biases


class CalibrationTests(unittest.TestCase):
    def test_strict_calibration_cutoffs_with_componentwise_median(self):
        elapsed = np.arange(61, dtype=float)
        target = np.ones((61, 3))
        target[30:60] = [3, 5, 7]
        target[60] = [999, 999, 999]
        biases, counts = startup_biases(target, elapsed)
        self.assertEqual(counts, {30: 30, 60: 60})
        np.testing.assert_array_equal(biases[30], [1, 1, 1])
        np.testing.assert_array_equal(biases[60], [2, 3, 4])

    def test_common_tail_requires_both_calibrations_and_removes_prefix(self):
        t = 1000 + np.arange(65, dtype=float)
        y = np.ones((len(t), 3))
        y[60:] = 5
        valid = np.ones(len(t), dtype=bool)
        valid[60] = False
        good = SimpleNamespace(x=np.ones((len(t), 2)), y=y, valid=valid, imu_valid=valid)
        missing_y = y.copy()
        missing_y[0] = np.nan
        bad = SimpleNamespace(x=good.x, y=missing_y, valid=valid, imu_valid=valid)
        tails, coverage = common_tails({"F8": good, "L3": bad}, {"F8": t, "L3": t})
        self.assertEqual(coverage[0]["matched_tail_used"], 4)
        self.assertEqual(coverage[1]["status"], "insufficient_startup_matches")
        for seconds, group in tails.items():
            run = group["F8"]
            np.testing.assert_array_equal(np.flatnonzero(run.valid), [61, 62, 63, 64])
            self.assertTrue(np.isnan(run.y[:60]).all())
            self.assertFalse(run.imu_valid[:60].any())
            np.testing.assert_array_equal(run.y[61], np.full(3, 5 if seconds == 0 else 4))
            self.assertFalse(group["L3"].valid.any())
            self.assertTrue(np.isnan(group["L3"].y).all())


if __name__ == "__main__":
    unittest.main()
