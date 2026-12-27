import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from features import features, load_battles
from prepare import prepare


class PrepareTest(unittest.TestCase):
    def test_patch_snapshots(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, (patch, day) in enumerate(
                [("1.44", "2026-08-01"), ("1.45", "2026-10-07")]
            ):
                folder = root / patch
                folder.mkdir()
                pd.DataFrame(
                    {
                        "pid": [1, 2],
                        "cls": ["HT", "HT"],
                        "n": [100, 100],
                        "recent_n": [100, 100],
                        "xp_total": [150, 50],
                        "recent_xp": [150, 50],
                        "damage_total": [100, 100],
                    }
                ).to_parquet(folder / "history")
                pd.DataFrame(
                    {
                        "arena_id": [i + 1],
                        "day": [day],
                        "winner": [1],
                        "hp1": [31000],
                        "hp2": [30000],
                        "pids": [list(range(1, 31))],
                        "sides": [[1] * 15 + [2] * 15],
                        "models": [["A"] * 30],
                        "classes": [["HT"] * 30],
                        "map_tag": ["spaces/field"],
                    }
                ).to_parquet(folder / "rosters")
            prepare(root, root / "data")
            b = load_battles(root / "data")
            self.assertEqual(b.known_HT.tolist(), [2, 2])
            self.assertEqual(b.top_HT.tolist(), [1, 1])
            r = pd.read_parquet(root / "data/rosters/field.parquet")
            self.assertNotIn("pid", r)
            self.assertEqual(r.skill.iloc[:3].tolist(), [1.5, 0.5, 1.0])
            features(r, b)
