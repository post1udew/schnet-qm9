"""只依赖 NumPy 的快速测试，覆盖数据、对照设计、选模、评测与结果复核。"""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from config import GROUPS, MAIN, REF, REFERENCE, TARGETS, Spec
from scripts.summarize import compare, costs, measure, select
from utils import save_npz, write_json
from utils.geometry import angles, indices, pointer
from utils.metrics import gap_comparison, mae_eV, score


class GeometryTest(unittest.TestCase):
    def test_reordered_molecules(self):
        idx, size, base = indices(pointer([3, 2, 5]), np.array([2, 0]))
        np.testing.assert_array_equal(idx, [5, 6, 7, 8, 9, 0, 1, 2])
        np.testing.assert_array_equal(size, [5, 3])
        np.testing.assert_array_equal(base, [0, 5])

    def test_angle_direction_and_invariance(self):
        # 中心有三个成键邻居，每条入边配两个角。三个末端原子无法构角。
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


class ProtocolTest(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len({s.name for s in GROUPS["all"]}), 25)
        self.assertEqual(len(MAIN), 18)
        self.assertEqual(Spec("branched").weight, 0.1)
        self.assertEqual(Spec("orbital").weight, 0.)
        self.assertAlmostEqual(score(REF), 1.)
        self.assertIsNone(Spec("independent").patience)
        self.assertEqual(Spec("distance").patience, 15)
        self.assertEqual(Spec("online").batch_size(True), 8)
        self.assertEqual(Spec("distance").batch_size(False), 512)
        with self.assertRaises(ValueError):
            Spec("orbital", weight=0.01)

    def test_reference(self):
        reference = json.loads((REFERENCE / "metrics.json").read_text())
        self.assertEqual(set(reference), {s.name for s in MAIN} | {"derived_meV"})
        self.assertEqual(sum(len(reference[s.name]["mae_meV"]) for s in MAIN), 24)
        self.assertEqual(Spec("orbital").names, TARGETS)

    def test_select_uses_validation_score(self):
        with TemporaryDirectory() as root:
            for weight, value in [(0, 1.05), (0.01, 0.93), (0.1, 0.95)]:
                folder = Path(root) / Spec("branched", weight=weight).name
                folder.mkdir()
                write_json(folder / "train.json", dict(score=value))
            self.assertEqual(select(Path(root), "branched").weight, 0.01)

    def test_cli_without_gpu(self):
        for script in ("train.py", "evaluate.py", "utils/dataset.py",
                       "scripts/run_experiments.py", "scripts/summarize.py"):
            with self.subTest(entry=script):
                subprocess.run([sys.executable, "-B", script, "--help"], check=True,
                               cwd=REFERENCE.parent, stdout=subprocess.DEVNULL)


class MetricsTest(unittest.TestCase):
    def test_gap_by_molecule_id(self):
        ids = np.array([10, 17, 18])
        targets = np.array([2., 3., 5.])
        predictions = dict(homo=(ids, np.array([-1., -3., -4.])),
                           lumo=(ids[::-1], np.array([1., 0., 1.])),
                           gap=(ids, targets + 0.1))
        stats = gap_comparison(ids, targets, predictions)
        self.assertEqual(stats["better"], 3)
        self.assertEqual(stats["difference_meV"], 0.)
        predictions["gap"] = (np.array([10, 17, 17]), targets)
        with self.assertRaises(ValueError):
            gap_comparison(ids, targets, predictions)

    def test_reject_nonfinite_and_broadcast(self):
        with self.assertRaises(FloatingPointError):
            mae_eV(np.array([[np.nan]]), np.zeros((1, 1)))
        with self.assertRaises(ValueError):
            mae_eV(np.ones((2, 1)), np.zeros((2,)))

    def test_check_orbital_gap_is_computed(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pred = np.array([[-6.0, 1.0, 7.0]])
            arrays = dict(ids=np.array([17]), pred=pred, truth=pred.copy())
            write_json(folder / "test.json", dict(targets=TARGETS, n=1, mae_meV=[0, 0, 0]))
            save_npz(folder / "predictions.npz", arrays)
            measure(folder, Spec("orbital"))
            pred[0, 2] = 6.5
            arrays["truth"] = pred.copy()
            save_npz(folder / "predictions.npz", arrays)
            with self.assertRaises(AssertionError):
                measure(folder, Spec("orbital"))

    def test_cost_aggregation(self):
        test = dict(inference_s=1.5, parameters=100)
        training = [dict(peak_MiB=x, train_s=8, val_s=1) for x in (120, 100, 110)]
        result = costs([(test, t) for t in training])
        self.assertEqual(result, dict(train_s=24, valid_s=3, peak_MiB=120,
                                      inference_s=4.5, parameters=300))
        self.assertIsNone(costs([(test, {})])["train_s"])

    def test_timing_and_readout(self):
        with contextlib.redirect_stdout(io.StringIO()):
            r = compare(REFERENCE, reference=True)
        for key, ratio in zip(["train_s", "valid_s", "test_s"], [36.50, 63.81, 57.07]):
            self.assertAlmostEqual(r["speedup"][key], ratio, places=2)
        for mode, epoch in (("sum", 49), ("mean", 47)):
            self.assertEqual(r[mode]["epochs"], 50)
            self.assertEqual(r[mode]["best_epoch"], epoch)
