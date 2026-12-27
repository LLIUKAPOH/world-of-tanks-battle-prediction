"""Compare archived scores with a fresh fit, retaining only summary statistics."""

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from evaluation import paired, summarize
from features import require


def aligned(path, test):
    frame = pd.read_csv(path).set_index("arena")
    require(
        frame.index.is_unique
        and len(frame) == len(test)
        and frame.index.isin(test.index).all(),
        "Arena mismatch",
    )
    frame = frame.loc[test.index]
    require((frame.y == test.y).all(), "Label mismatch")
    return frame


def verify(test, root):
    original = aligned(root / "ols_information_test.csv.gz", test)
    other = aligned(root / "predictions.csv.gz", test)
    require(
        (original.day == test.day).all() and (original["map"] == test["map"]).all(),
        "Map or day mismatch",
    )
    names = ["base", "tank", "skill", "both"]
    fresh = test[["ols_" + c for c in names]].to_numpy()
    saved = original[names].to_numpy()
    np.testing.assert_allclose(fresh, saved, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(fresh >= 0.5, saved >= 0.5)
    # The MLP originally emitted float32. Restore it before averaging.
    nn = other.nn.astype(np.float32).astype(float)
    np.testing.assert_allclose(
        other.ensemble, (nn + other.boost + other.logit) / 3, rtol=0, atol=1e-12
    )
    results = summarize(
        test[["day", "winner", "map", "y", "split"]]
        .join(other[["logit", "boost", "nn", "ensemble"]])
        .join(original[names].add_prefix("ols_"))
    )
    results["max_ols_error"] = float(np.max(abs(fresh - saved)))
    results["paired"] = {}
    for a, b in [("tank", "base"), ("skill", "tank"), ("both", "skill")]:
        comp = paired(original, a, b)
        n = comp["gains"] + comp["losses"]
        comp["iid_exact_p"] = float(binomtest(comp["gains"], n).pvalue) if n else 1.0
        results["paired"][a + " vs " + b] = comp
    return results
