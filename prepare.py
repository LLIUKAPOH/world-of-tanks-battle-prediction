"""Convert private Parquet exports of the SQL templates to the study schema."""

import argparse
from pathlib import Path

import pandas as pd

from features import CLASSES, STATS, WINDOWS, require


def history(h):
    require(
        not h.duplicated(["pid", "cls"]).any() and not h.isna().any().any(),
        "Invalid history keys or nulls",
    )
    require(
        h.cls.isin(CLASSES).all()
        and h.pid.ne(0).all()
        and h.n.gt(0).all()
        and h.recent_n.between(0, h.n).all(),
        "Invalid history counts",
    )
    h = h.copy()
    sums = h.groupby("cls")[["xp_total", "damage_total", "n"]].sum()
    for field in ["xp_total", "recent_xp", "damage_total"]:
        ref = "xp_total" if field == "recent_xp" else field
        h[field] = h[field] / h.cls.map(sums[ref] / sums.n)
    a = h.groupby("pid")[
        ["n", "recent_n", "xp_total", "recent_xp", "damage_total"]
    ].sum()
    require(a.recent_n.eq(a.n.clip(upper=100)).all(), "Incomplete recent history")
    a["long"] = (a.xp_total + 20) / (a.n + 20)
    a["form"] = (a.recent_xp + 15) / (a.recent_n + 15)
    a["skill"] = (a.recent_xp / 100).where(a.recent_n == 100)
    require(a.skill.notna().any(), "No complete histories")
    h["special"] = (h.xp_total + 30 * h.pid.map(a.long)) / (h.n + 30)
    h["hit"] = (h.damage_total + 30 * h.pid.map((a.damage_total + 20) / (a.n + 20))) / (
        h.n + 30
    )
    return a[["long", "form", "skill"]], h.set_index(["pid", "cls"])[["special", "hit"]]


def merge(g, accounts, classes):
    g = g.set_index("arena_id")
    require(
        g.index.is_unique
        and g.pids.map(
            lambda ids: len(ids) == len(set(ids)) == 30 and 0 not in ids
        ).all(),
        "Invalid roster keys",
    )
    r = (
        g[["pids", "sides", "classes", "models"]]
        .explode(["pids", "sides", "classes", "models"])
        .rename(
            columns={"pids": "pid", "sides": "team", "classes": "cls", "models": "tank"}
        )
    )
    r = (
        r.astype({"pid": "int64", "team": "int64"})
        .join(accounts, on="pid")
        .join(classes, on=["pid", "cls"])
    )
    sign = r.team.map({1: 1, 2: -1})
    r["known"] = sign * r.skill.notna()
    r["top"] = sign * r.skill.ge(accounts.skill.quantile(0.9))
    controls = (
        r.groupby(["arena_id", "cls"])[["known", "top"]]
        .sum()
        .unstack(fill_value=0)
        .reindex(
            columns=pd.MultiIndex.from_product([["known", "top"], CLASSES]),
            fill_value=0,
        )
    )
    controls.columns = ["_".join(col) for col in controls]
    b = (
        g[["day", "winner", "patch", "map_tag"]]
        .rename(columns={"map_tag": "map"})
        .join(controls)
    )
    b["hp_gap_1000"] = (g.hp1.astype(float) - g.hp2.astype(float)) / 1000
    r["special"] = r.special.fillna(r.long)
    r[STATS] = r[STATS].fillna({"skill": accounts.skill.median()}).fillna(1.0)
    return b, r[["team", "tank", "cls", *STATS]].rename_axis("arena").reset_index()


def prepare(source, target):
    require(not target.exists(), "Choose a fresh output directory")
    out = target / "rosters"
    out.mkdir(parents=True, exist_ok=False)
    battles = []
    for patch, (start, end) in WINDOWS.items():
        folder = source / str(patch)
        accounts, classes = history(pd.read_parquet(folder / "history"))
        data = pd.read_parquet(folder / "rosters")
        data["day"] = pd.to_datetime(data.day).dt.strftime("%Y-%m-%d")
        require(
            data.day.between(start, end).all() and data.map_tag.notna().all(),
            "Invalid patch or map",
        )
        for tag, g in data.groupby("map_tag"):
            name = tag.removeprefix("spaces/")
            require(
                name and all(c.isalnum() or c == "_" for c in name),
                "Unexpected map tag",
            )
            b, r = merge(g.assign(patch=patch), accounts, classes)
            battles.append(b)
            path = out / (name + ".parquet")
            if path.exists():
                r = pd.concat([pd.read_parquet(path), r], ignore_index=True)
            r.to_parquet(path, index=False)
        del accounts, classes
    pd.concat(battles, verify_integrity=True).to_csv(target / "battles.csv.gz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.target)
