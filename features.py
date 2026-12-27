"""Snapshot schema, input checks and training-only feature eligibility."""

import numpy as np
import pandas as pd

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
