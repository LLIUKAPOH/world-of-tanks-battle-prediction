"""Temporal, map-specific comparisons on local precomputed rosters."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

STATS = ["skill", "long", "form", "special", "hit"]
CLASSES = ["AT", "HT", "LT", "MT", "SPG"]
KNOWN = ["known_" + c for c in CLASSES]
TOP = ["top_" + c for c in CLASSES]
VAL = "2026-09-23"
TEST = "2026-10-07"
WINDOWS = {1.44: ("2026-07-22", "2026-09-02"), 1.45: ("2026-09-02", "2026-10-21")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_battles(root):
    b = pd.read_csv(root / "battles.csv.gz").set_index("arena_id")
    require(
        b.index.is_unique
        and b.index.notna().all()
        and (b.index != 0).all()
        and not b.isna().any().any(),
        "Duplicate or invalid battle key, or missing battle fields",
    )
    require(
        b.winner.isin([0, 1, 2]).all() and b.patch.isin(WINDOWS).all(),
        "Invalid outcome or patch",
    )
    require(
        np.isfinite(b[KNOWN + TOP + ["hp_gap_1000"]]).all().all(), "Invalid controls"
    )
    dates = pd.to_datetime(b.day, format="%Y-%m-%d")
    require((dates.dt.strftime("%Y-%m-%d") == b.day).all(), "Invalid day")
    for patch, g in b.groupby("patch"):
        require(g.day.between(*WINDOWS[patch]).all(), "Outside patch window")
    return b


def features(r, b):
    require(
        not r.isna().any().any() and np.isfinite(r[STATS]).all().all(),
        "Missing roster fields",
    )
    require(
        r.team.isin([1, 2]).all()
        and r.cls.isin(CLASSES).all()
        and r.tank.str.strip().ne("").all(),
        "Bad slot",
    )
    sign = np.where(r.team == 1, 1, -1)
    r = r.assign(sign=sign)
    require(
        r.groupby("arena").size().eq(30).all()
        and r.groupby(["arena", "cls"]).sign.sum().eq(0).all(),
        "Unbalanced roster",
    )
    tanks = r.pivot_table(
        index="arena", columns="tank", values="sign", aggfunc="sum", fill_value=0
    )
    require(set(tanks.index) == set(b.index), "Roster mismatch")
    r[STATS] = r[STATS].mul(sign, axis=0)
    sums = r.groupby(["arena", "cls"])[STATS].sum().unstack(fill_value=0)
    sums = sums.reindex(
        columns=pd.MultiIndex.from_product([STATS, CLASSES]), fill_value=0
    )
    return tanks.loc[b.index].to_numpy(), np.column_stack([sums.loc[b.index], b[KNOWN]])


def designs(b, tanks, players, fit, minimum):
    base = np.column_stack([np.ones(len(b)), b.patch == 1.45])
    t = tanks[:, np.abs(tanks[fit]).sum(axis=0) >= minimum]
    return {
        "base": base,
        "tank": np.column_stack([base, t]),
        "skill": np.column_stack([base, players]),
        "both": np.column_stack([base, players, t]),
    }


def ols(x, y, fit, evaluate):
    return x[evaluate] @ np.linalg.lstsq(x[fit], y[fit], rcond=1e-10)[0]


def predict(b, tanks, players, minimum):
    y = b.winner.eq(1).to_numpy(dtype=int)
    out = []
    for split, start, end in [("validation", VAL, TEST), ("test", TEST, "2026-10-22")]:
        fit = (b.day < start).to_numpy()
        ev = ((b.day >= start) & (b.day < end)).to_numpy()
        require(ev.any() and np.unique(y[fit]).size == 2, "Insufficient map history")
        o = b.loc[ev, ["day", "winner", "map"]].assign(y=y[ev], split=split)
        for name, x in designs(b, tanks, players, fit, minimum).items():
            o["ols_" + name] = ols(x, y, fit, ev)
            # Fixed raw-unit ridge penalty. The first column is the intercept.
            model = LogisticRegression(
                alpha=1.0, solver="lbfgs", max_iter=600, tol=1e-7
            )
            model.fit(x[fit, 1:], y[fit])
            o["logit_" + name] = model.predict_proba(x[ev, 1:])[:, 1]
            if name == "both":
                tree = HistGradientBoostingClassifier(
                    max_iter=80,
                    max_leaf_nodes=15,
                    learning_rate=0.08,
                    l2_regularization=5,
                    early_stopping=False,
                    random_state=42,
                )
                o["tree_both"] = tree.fit(x[fit], y[fit]).predict_proba(x[ev])[:, 1]
        simple = np.column_stack(
            [np.ones(len(b)), b.patch == 1.45, b[TOP + KNOWN + ["hp_gap_1000"]]]
        )
        o["ols_coarse"] = ols(simple, y, fit, ev)
        out.append(o)
    return pd.concat(out)


def run(root, minimum=80):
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
        out.append(predict(g, t, s, minimum))
    require(len(seen) == b["map"].nunique(), "Missing map")
    scores = pd.concat(out, verify_integrity=True)
    require(set(scores.index) == set(b.index[b.day >= VAL]), "Incomplete evaluation")
    for split, start in [("validation", VAL), ("test", TEST)]:
        scores.loc[scores.split == split, "constant"] = (
            b.loc[b.day < start, "winner"].eq(1).mean()
        )
    return b, scores


META = ["day", "winner", "map", "y", "split"]


def metrics(y, p, is_ols):
    require(np.isfinite(p).all(), "Nonfinite predictions")
    result = {
        "correct": int(((p >= 0.5) == y).sum()),
        "accuracy": float(((p >= 0.5) == y).mean()),
        "auc": float(roc_auc_score(y, p)),
    }
    outside = int(((p < 0) | (p > 1)).sum())
    if is_ols:
        result["outside"] = outside
        p = np.clip(p, 0, 1)
    else:
        require(not outside, "Invalid probability")
    result["brier"] = float(np.mean((p - y) ** 2))
    result["mean_score"] = float(p.mean())
    result["bins"] = []
    for i in range(10):
        mask = np.minimum((p * 10).astype(int), 9) == i
        if mask.any():
            result["bins"].append(
                [i, int(mask.sum()), float(p[mask].mean()), float(y[mask].mean())]
            )
    return result


def paired(d, a, b, block=3):
    delta = ((d[a] >= 0.5) == d.y).astype(int) - ((d[b] >= 0.5) == d.y).astype(int)
    daily = delta.groupby(d.day).agg(["sum", "size"]).to_numpy()
    n = len(daily)
    require(
        n >= block and len(pd.date_range(d.day.min(), d.day.max())) == n,
        "Need consecutive days",
    )
    starts = np.random.default_rng(42).integers(
        n, size=(10000, (n + block - 1) // block)
    )
    idx = (starts[:, :, None] + np.arange(block)).reshape(len(starts), -1)[:, :n] % n
    total = daily[idx].sum(axis=1)
    return {
        "gains": int((delta == 1).sum()),
        "losses": int((delta == -1).sum()),
        "difference": float(delta.mean()),
        "interval": np.quantile(total[:, 0] / total[:, 1], [0.025, 0.975]).tolist(),
    }


def summarize(d):
    return {
        "n": len(d),
        "wins": int(d.y.sum()),
        "draws": int(d.winner.eq(0).sum()),
        "models": {
            c: metrics(d.y.to_numpy(), d[c].to_numpy(), c.startswith("ols_"))
            for c in d.columns
            if c not in META
        },
    }


def report(b, scores):
    test = scores[scores.split == "test"]
    comparisons = [
        (m + a, m + b)
        for m in ["ols_", "logit_"]
        for a, b in [
            ("tank", "base"),
            ("skill", "tank"),
            ("both", "skill"),
            ("both", "tank"),
        ]
    ]
    comparisons.extend([("logit_both", "ols_both"), ("tree_both", "logit_both")])
    return {
        "total": len(b),
        "maps": b["map"].nunique(),
        "train": int((b.day < TEST).sum()),
        "validation": summarize(scores[scores.split == "validation"]),
        "test": summarize(test),
        "decisive": summarize(test[test.winner != 0]),
        "paired": {a + " vs " + b: paired(test, a, b) for a, b in comparisons},
    }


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
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        battles, scores = run(args.data, 3 if args.demo else 80)
        result = report(battles, scores)
        if args.saved:
            from audit import verify

            result["historical"] = verify(scores[scores.split == "test"], args.saved)
        print(json.dumps(result, indent=2, allow_nan=False))
