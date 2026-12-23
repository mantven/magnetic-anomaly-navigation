import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from compensate import (
    MAGNETIC, REFERENCE, MotorNet, check_splits, check_timing, correction,
    main, read_table, reference_field, windows, write_rows,
)


class CausalityTest(unittest.TestCase):
    def test_past_window_contains_current_and_prior_samples(self):
        x = np.arange(10).reshape(5, 2)
        np.testing.assert_array_equal(windows(x, 3), [x[:3], x[1:4], x[2:]])

    def test_prefix_and_zero_history(self):
        net = MotorNet(3).eval()
        cfg = {"bounds": [[-2.0], [2.0]], "window": 3,
               "motor_scale": [2.0], "target_scale": [1.0, 1.0, 1.0]}
        x = np.array([-.5, 0, .4, 0, 0, 0, 2.5, 0, .4, .4])[:, None]
        full, flags = correction(x, cfg, net)
        prefix, short_flags = correction(x[:6], cfg, net)
        np.testing.assert_allclose(full[:6], prefix, atol=1e-7, rtol=0)
        np.testing.assert_array_equal(flags[:6], short_flags)
        self.assertEqual(flags.tolist(), [
            "warmup", "warmup", "applied", "off", "off", "off",
            "out_of_range", "off", "out_of_range", "applied",
        ])
        np.testing.assert_array_equal(full[flags != "applied"], 0)
        np.testing.assert_array_equal(net(torch.zeros(1, 3)).detach().numpy(), 0)

    def test_reject_gap_and_duplicate_timestamps(self):
        check_timing(np.array([0, .10, .208]), "valid", .1, .2)
        with self.assertRaisesRegex(ValueError, "interval"):
            check_timing(np.array([0, .10, .30]), "gap", .1, .2)
        with self.assertRaisesRegex(ValueError, "increase"):
            check_timing(np.array([0, .1, .1]), "duplicate", .1, .2)

    def test_zero_bypass_without_zero_in_training_range(self):
        cfg = {"bounds": [[10.0], [20.0]], "window": 2,
               "motor_scale": [20.0], "target_scale": [1.0, 1.0, 1.0]}
        x = np.array([10, 5, 0, 15, 15])[:, None]
        y, flags = correction(x, cfg, MotorNet(2).eval())
        self.assertEqual(flags.tolist(), [
            "warmup", "out_of_range", "off", "out_of_range", "applied",
        ])
        np.testing.assert_array_equal(y[:4], np.zeros((4, 3)))


class FilesTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)

    def make_csv(self, name, seed, labels=True):
        rng = np.random.default_rng(seed)
        current = rng.choice([-2.0, -1.0, 1.0, 2.0], 24)
        current[:4] = 0
        current[4:6] = [-2.0, 2.0]
        clean = np.array([3.0, -8.0, 14.0])
        target = current[:, None] * np.array([1.0, -2.0, 1.5])
        magnetic = clean + target
        fields = ["timestamp", "x", "y", "z", *MAGNETIC, "|M|", "motor_A"]
        rows = []
        for i, vector in enumerate(magnetic):
            row = dict(zip(fields, (seed * 100 + i * .1, 6, 9, 1, *vector,
                                    np.linalg.norm(vector), current[i])))
            if labels:
                row.update(dict(zip(REFERENCE, clean)))
            rows.append(row)
        path = self.path / name
        write_rows(path, [*fields, *REFERENCE] if labels else fields, rows)
        return path

    def test_initial_off_target(self):
        source = self.make_csv("off.csv", 22, labels=False)
        table = read_table(source)
        motors = table.numeric(("motor_A",))
        magnetic = table.numeric(MAGNETIC)
        expected = np.tile([3.0, -8.0, 14.0], (len(magnetic), 1))
        np.testing.assert_array_equal(reference_field(table, motors, magnetic, 4), expected)
        with self.assertRaisesRegex(ValueError, "must be zero"):
            reference_field(table, motors, magnetic, 5)

    def test_duplicate_split_fails(self):
        first = self.make_csv("first.csv", 18)
        copy = self.path / "copy.csv"
        copy.write_bytes(first.read_bytes())
        with self.assertRaisesRegex(ValueError, "provided twice"):
            check_splits([first, copy])

    def test_train_and_apply_preserves_csv_and_needs_no_reference(self):
        train = self.make_csv("train.csv", 1)
        val = self.make_csv("val.csv", 2)
        test = self.make_csv("test.csv", 3)
        plain = self.make_csv("input.csv", 3, labels=False)
        model = self.path / "motor.pt"
        report = self.path / "report.json"
        main(["train", "--train", str(train), "--val", str(val), "--test", str(test),
              "--motor-cols", "motor_A", "--model", str(model), "--report", str(report),
              "--window", "3", "--epochs", "2"])
        stats = json.loads(report.read_text(encoding="utf-8"))["test"]["pooled"]
        self.assertEqual(stats["all"]["neural"]["rows"], 24)
        self.assertLess(stats["all"]["linear"]["rmse_vector"], 1e-6)
        output = self.path / "applied.csv"
        audit = self.path / "audit.csv"
        main(["apply", "--model", str(model), "--input", str(plain),
              "--output", str(output), "--audit", str(audit)])
        source, corrected = read_table(plain), read_table(output)
        labelled_output = self.path / "with_reference.csv"
        main(["apply", "--model", str(model), "--input", str(test),
              "--output", str(labelled_output)])
        ref_corrected = read_table(labelled_output)
        np.testing.assert_array_equal(corrected.numeric(MAGNETIC), ref_corrected.numeric(MAGNETIC))
        self.assertEqual(source.fields, corrected.fields)
        self.assertEqual(source.rows[:4], corrected.rows[:4])
        for old, new in zip(source.rows, corrected.rows):
            for name in ("timestamp", "motor_A", "x", "y", "z"):
                self.assertEqual(old[name], new[name])
        np.testing.assert_allclose(
            np.linalg.norm(corrected.numeric(MAGNETIC), axis=1), corrected.numeric(("|M|",))[:, 0]
        )
        with audit.open(encoding="utf-8", newline="") as handle:
            flags = [row["status"] for row in csv.DictReader(handle)]
        self.assertEqual(flags[:4], ["warmup", "warmup", "off", "off"])
        self.assertEqual(flags.count("applied"), 20)
        with self.assertRaises(SystemExit):
            main(["apply", "--model", str(model), "--input", str(plain), "--output", str(output)])


if __name__ == "__main__":
    unittest.main()
