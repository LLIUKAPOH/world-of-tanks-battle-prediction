"""Temporal, map-specific comparisons on local precomputed rosters."""

import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from evaluation import report
from features import TEST, VAL, features, load_battles, require
from models import predict


def run(root, minimum=80, extended=False):
    b = load_battles(root)
    seen = set()
    out = []
    for path in sorted((root / "rosters").glob("*.parquet")):
        r = pd.read_parquet(path)
        g = b.loc[r.arena.unique()]
        require(
            g["map"].nunique() == 1 and g["map"].iloc[0] not in seen,
            "Expected one file per map",
        )
        seen.add(g["map"].iloc[0])
        require(len(g) == b["map"].eq(g["map"].iloc[0]).sum(), "Incomplete map")
        t, s = features(r, g)
        out.append(predict(g, t, s, minimum, extended))
    require(len(seen) == b["map"].nunique(), "Missing map")
    scores = pd.concat(out, verify_integrity=True)
    require(set(scores.index) == set(b.index[b.day >= VAL]), "Incomplete evaluation")
    for split, start in [("validation", VAL), ("test", TEST)]:
        scores.loc[scores.split == split, "constant"] = (
            b.loc[b.day < start, "winner"].eq(1).mean()
        )
    return b, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "--demo", action="store_true", help="Lower the tank support cutoff to 3"
    )
    parser.add_argument(
        "--saved",
        type=Path,
        help="Directory with the two optional historical score files",
    )
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Fit CatBoost, a neural network and the three-way blend",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        battles, scores = run(args.data, 3 if args.demo else 80, args.extended)
        result = report(battles, scores)
        if args.saved:
            from audit import verify

            result["historical"] = verify(scores[scores.split == "test"], args.saved)
        print(json.dumps(result, indent=2, allow_nan=False))
