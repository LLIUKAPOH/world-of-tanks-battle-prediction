"""Map-specific estimators with fixed chronological cutoffs."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from features import KNOWN, STATS, TEST, TOP, VAL, designs, require


def ols(x, y, fit, evaluate):
    return x[evaluate] @ np.linalg.lstsq(x[fit], y[fit], rcond=1e-10)[0]


def predict(b, tanks, players, minimum, extended=False):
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
                if extended:
                    cat = catboost_scores(x[:, 1:], y, fit, ev)
                    mlp = mlp_scores(x[:, 1:], y, fit, ev)
                    o["cat_both"] = cat
                    o["mlp_both"] = mlp
                    o["blend_both"] = (cat + mlp + o["logit_both"]) / 3
        simple = np.column_stack(
            [np.ones(len(b)), b.patch == 1.45, b[TOP + KNOWN + ["hp_gap_1000"]]]
        )
        o["ols_coarse"] = ols(simple, y, fit, ev)
        out.append(o)
    return pd.concat(out)


def catboost_scores(x, y, fit, ev):
    """Fit a small CPU-only CatBoost classifier without filesystem output."""
    from catboost import CatBoostClassifier

    cat = CatBoostClassifier(
        iterations=240,
        depth=6,
        learning_rate=0.08,
        l2_leaf_reg=8,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=2,
    )
    cat.fit(x[fit], y[fit])
    return cat.predict_proba(x[ev], thread_count=2)[:, 1]


def mlp_scores(x, y, fit, ev):
    """Scale player gaps using only the fitting period."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    # After removing the intercept, patch precedes the player block.
    z = x.copy()
    block = slice(1, 1 + len(KNOWN) * (len(STATS) + 1))
    scale = StandardScaler().fit(x[fit, block])
    z[:, block] = scale.transform(x[:, block]).clip(-8, 8)
    mlp = MLPClassifier(
        hidden_layer_sizes=(48, 16),
        batch_size=min(512, int(fit.sum())),
        alpha=0.5,
        learning_rate_init=0.001,
        random_state=42,
    )
    train = z[fit]
    for _ in range(10):
        mlp.partial_fit(train, y[fit], classes=[0, 1])
    return mlp.predict_proba(z[ev])[:, 1]
