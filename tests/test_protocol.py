"""Run with python -m unittest discover -s tests. Requires only NumPy."""
import csv
import json
import unittest

import numpy as np

from qm9.data import angles, indices, pointer
from qm9.protocol import Spec, TARGETS, MAIN, GROUPS, gap_comparison, score, REF
from qm9.results import REFERENCE


class TestGeometry(unittest.TestCase):
    def test_reordered_molecules(self):
        idx, size, base = indices(pointer([3, 2, 5]), np.array([2, 0]))
        np.testing.assert_array_equal(idx, [5, 6, 7, 8, 9, 0, 1, 2])
        np.testing.assert_array_equal(size, [5, 3])
        np.testing.assert_array_equal(base, [0, 5])

    def test_angle_direction_and_invariance(self):
        # A center with three incoming bonds and three terminals. Each target has two partners.
        xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0]], dtype=float)
        src, dst = np.array([0, 0, 0, 1, 2, 3]), np.array([1, 2, 3, 0, 0, 0])
        idx, count, cos, taper = angles(xyz, src, dst, np.ones(6))
        np.testing.assert_array_equal(idx, [3, 4, 5])
        np.testing.assert_array_equal(count, [2, 2, 2])
        np.testing.assert_allclose(cos, [0, -1, 0, 0, -1, 0])
        np.testing.assert_allclose(taper, 0.75**2)
        rotated = xyz[:, [2, 0, 1]] + 7
        for a, b in zip(angles(rotated, src, dst, np.ones(6)), (idx, count, cos, taper)):
            np.testing.assert_allclose(a, b)


class TestResults(unittest.TestCase):
    def test_gap_by_id(self):
        ids = np.array([10, 17, 18])
        targets = np.array([2., 3., 5.])
        predictions = dict(homo=(ids, np.array([-1., -3., -4.])),
                           lumo=(ids[::-1], np.array([1., 0., 1.])),
                           gap=(ids, targets+0.1))
        stats = gap_comparison(ids, targets, predictions)
        self.assertEqual(stats["better"], 3)
        self.assertEqual(stats["difference_meV"], 0.)
        predictions["gap"] = (np.array([10, 17, 17]), targets)
        with self.assertRaises(ValueError):
            gap_comparison(ids, targets, predictions)

    def test_protocol(self):
        self.assertEqual(len(GROUPS["all"]), 25)
        self.assertEqual(len(MAIN), 18)
        self.assertEqual(Spec("branched").weight, 0.1)
        self.assertEqual(Spec("orbital").weight, 0.)
        self.assertAlmostEqual(score(REF), 1.)
        self.assertIsNone(Spec("independent").patience)
        self.assertEqual(Spec("distance").patience, 15)
        with self.assertRaises(ValueError):
            Spec("orbital", weight=0.01)

    def test_reference(self):
        reference = json.loads((REFERENCE/"metrics.json").read_text())
        self.assertEqual(set(reference), {s.name for s in MAIN} | {"derived_meV"})
        self.assertEqual(sum(len(reference[s.name]["mae_meV"]) for s in MAIN), 24)
        with (REFERENCE/"readout.csv").open() as f:
            readout = list(csv.DictReader(f))
        self.assertEqual(len(readout), 50)
        for mode, epoch in (("sum", 49), ("mean", 47)):
            best = min(readout, key=lambda r: float(r[mode+"_valid_meV"]))
            self.assertEqual(int(best["epoch"]), epoch)
        self.assertEqual(tuple(Spec("orbital").names), TARGETS)


class TestSelection(unittest.TestCase):
    def test_select_uses_validation_score(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from qm9.suite import select
        with TemporaryDirectory() as root:
            for weight, value in [(0, 1.05), (0.01, 0.93), (0.1, 0.95)]:
                folder = Path(root)/Spec("branched", weight=weight).name
                folder.mkdir()
                (folder/"train.json").write_text(json.dumps(dict(score=value)))
            self.assertEqual(select(Path(root), "branched").weight, 0.01)

    def test_timing(self):
        import contextlib
        import io
        from qm9.comparisons import compare
        with contextlib.redirect_stdout(io.StringIO()):
            r = compare(REFERENCE, reference=True)
        for key, ratio in zip(["train_s", "valid_s", "test_s"], [36.50, 63.81, 57.07]):
            self.assertAlmostEqual(r["speedup"][key], ratio, places=2)
