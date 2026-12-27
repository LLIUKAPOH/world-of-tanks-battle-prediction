import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit import aligned
from demo import generate
from evaluation import metrics, paired, report
from features import (
    TEST,
    VAL,
    designs,
    features,
    load_battles,
)
from study import run


class StudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name) / "demo"
        generate(cls.root)
        with threadpool_limits(limits=2):
            cls.b, cls.s = run(cls.root, 3)

    def test_end_to_end(self):
        d = report(self.b, self.s)
        self.assertEqual(d["train"], len(self.b[self.b.day < TEST]))
        self.assertEqual(d["validation"]["n"], 14 * 12)
        self.assertEqual(d["test"]["n"], 15 * 12)
        self.assertEqual(self.s.day.min(), VAL)
        self.assertTrue((self.s.y == self.s.winner.eq(1)).all())
        self.assertEqual(d["decisive"]["n"], 180 - d["test"]["draws"])
        self.assertEqual(self.s.constant.nunique(), 2)
        self.assertEqual(len(d["test"]["models"]), 11)

    @unittest.skipUnless(find_spec("catboost"), "Optional CatBoost dependency")
    def test_extended(self):
        with threadpool_limits(limits=2):
            b, s = run(self.root, 3, extended=True)
        pd.testing.assert_frame_equal(s[self.s.columns], self.s)
        np.testing.assert_allclose(
            s.blend_both, (s.cat_both + s.mlp_both + s.logit_both) / 3
        )
        self.assertIn("blend_both vs logit_both", report(b, s)["paired"])

    def test_reversed_sides_and_missing_slot(self):
        r = pd.read_parquet(self.root / "rosters/field0.parquet").iloc[:60]
        b = self.b.loc[r.arena.unique()]
        t, s = features(r, b)
        u, v = features(r.assign(team=3 - r.team), b)
        np.testing.assert_allclose(t, -u)
        np.testing.assert_allclose(s[:, :25], -v[:, :25])
        with self.assertRaises(ValueError):
            features(r.iloc[1:], b)

    def test_future_tanks_do_not_pass_cutoff(self):
        b = self.b.iloc[:3]
        x = designs(
            b,
            np.array([[1, 0], [1, 0], [0, 8]]),
            np.ones((3, 2)),
            np.array([True, True, False]),
            2,
        )
        np.testing.assert_array_equal(x["tank"][:, 2:], [[1], [1], [0]])

    def test_duplicates_and_dates(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for b in [
                pd.concat([self.b, self.b.iloc[:1]]),
                self.b.assign(day="2026-01-01"),
            ]:
                b.to_csv(root / "battles.csv.gz")
                with self.assertRaises(ValueError):
                    load_battles(root)

    def test_archive_alignment(self):
        path = self.root / "scores.csv"
        d = self.s[["y"]].iloc[:10].rename_axis("arena")
        d.iloc[::-1].to_csv(path)
        pd.testing.assert_frame_equal(aligned(path, d), d)
        for bad in [d.assign(y=1 - d.y), d.iloc[1:], pd.concat([d, d])]:
            bad.to_csv(path)
            with self.assertRaises(ValueError):
                aligned(path, d)

    def test_threshold_and_pairing(self):
        m = metrics(np.array([0, 1, 1]), np.array([-0.1, 0.5, 1.1]), True)
        self.assertEqual((m["correct"], m["outside"]), (3, 2))
        self.assertAlmostEqual(m["brier"], 0.25 / 3)
        self.assertEqual(paired(self.s, "ols_base", "ols_base")["interval"], [0.0, 0.0])
