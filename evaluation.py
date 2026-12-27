"""Aggregate metrics and paired time-block uncertainty."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from features import TEST, require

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
    comparisons.extend(
        (name, "logit_both")
        for name in ["cat_both", "mlp_both", "blend_both"]
        if name in test
    )
    return {
        "total": len(b),
        "maps": b["map"].nunique(),
        "train": int((b.day < TEST).sum()),
        "validation": summarize(scores[scores.split == "validation"]),
        "test": summarize(test),
        "decisive": summarize(test[test.winner != 0]),
        "paired": {a + " vs " + b: paired(test, a, b) for a, b in comparisons},
    }
