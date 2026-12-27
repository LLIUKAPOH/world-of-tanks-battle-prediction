"""Consistency checks for the published aggregate artifact."""

import json
import unittest
from pathlib import Path


class AggregateTest(unittest.TestCase):
    def test_reconstruction(self):
        d = json.loads(
            (Path(__file__).resolve().parents[1] / "docs/results.json").read_text()
        )
        test = d["test"]
        self.assertEqual(d["train"] + test["n"], d["total"])
        self.assertEqual(
            test["wins"] + test["models"]["constant"]["correct"], test["n"]
        )
        self.assertEqual(test["n"] - test["draws"], d["decisive"]["n"])
        for stage in ["test", "validation", "historical", "decisive"]:
            group = d[stage]
            for name, m in group["models"].items():
                self.assertEqual(sum(b[1] for b in m["bins"]), group["n"])
                self.assertAlmostEqual(
                    sum(b[1] * b[3] for b in m["bins"]), group["wins"]
                )
                self.assertAlmostEqual(m["correct"] / group["n"], m["accuracy"])
                if stage == "historical" and name.startswith("ols_"):
                    self.assertEqual(m["correct"], test["models"][name]["correct"])
        for contrast, pair in d["paired"].items():
            a, b = contrast.split(" vs ")
            self.assertEqual(
                pair["gains"] - pair["losses"],
                test["models"][a]["correct"] - test["models"][b]["correct"],
            )
