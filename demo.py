"""Generate fictional balanced rosters without network access."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from features import CLASSES, STATS


def generate(root):
    if root.exists():
        raise FileExistsError("Choose a fresh output directory")
    (root / "rosters").mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(7)
    battles = []
    for i in range(2):
        slots = []
        for j, day in enumerate(pd.date_range("2026-08-20", "2026-10-21").repeat(6)):
            key = 1000 * (i + 1) + j
            row = {
                "arena_id": key,
                "day": str(day.date()),
                "map": f"Field {i}",
                "patch": 1.44 if day < pd.Timestamp("2026-09-02") else 1.45,
                "hp_gap_1000": rng.normal(),
            }
            advantage = 0.1 * i
            for cls in CLASSES:
                known = top = 0
                for team, sign in [(1, 1), (2, -1)]:
                    for _ in range(3):
                        variant = rng.integers(4)
                        skill = rng.normal()
                        complete = rng.random() < 0.9
                        known += sign * int(complete)
                        top += sign * int(complete and skill > 1.28)
                        advantage += sign * (0.15 * skill + 0.1 * (variant == 0))
                        stats = 1 + 0.12 * skill + rng.normal(0, 0.04, len(STATS))
                        if not complete:
                            stats[0] = 1.0
                        slots.append([key, team, f"{cls}-{variant}", cls, *stats])
                row["known_" + cls] = known
                row["top_" + cls] = top
            row["winner"] = (
                0
                if rng.random() < 0.04
                else (1 if rng.random() < 1 / (1 + np.exp(-advantage)) else 2)
            )
            battles.append(row)
        pd.DataFrame(
            slots, columns=["arena", "team", "tank", "cls", *STATS]
        ).to_parquet(root / "rosters" / f"field{i}.parquet", index=False)
    pd.DataFrame(battles).to_csv(root / "battles.csv.gz", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    generate(parser.parse_args().directory)
