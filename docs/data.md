# Data access and provenance

[WotStat](https://wotstat.info/session/results) describes SQL access to its database. The historical study used ClickHouse data from the RU PC game [Mir Tankov](https://tanki.su/ru/update-1-45/). No redistribution rights for the database or game artwork are assumed. Check current access terms, usage limits, privacy obligations and permission for the intended use with the provider. Do not publish extracts, identifiers, row-level predictions or individual histories. This repository contains aggregate measurements, original code and a synthetic generator. No script contacts a server.

## Replaying a snapshot

Supply a private directory outside the checkout with these files.

| File | Required fields |
|---|---|
| `battles.csv.gz` | Unique `arena_id`, ISO `day`, `map`, numeric `patch`, `winner`, `hp_gap_1000`, five `known_*` and five `top_*` gaps |
| `rosters/*.parquet` | One file per map covering both patches. Each slot has `arena`, `team` (1 or 2), `tank`, `cls`, `skill`, `long`, `form`, `special`, `hit` |

Classes are AT, HT, LT, MT and SPG. Each gap is Team 1 minus Team 2. The optional score directory holds `ols_information_test.csv.gz` (arena, map, day, y, base, tank, skill, both) and `predictions.csv.gz` (arena, logit, boost, nn, ensemble, y). A new database snapshot will generally differ from the original, so use the score audit only for matching snapshots.

```sh
python study.py ../private/data > estimates.json
python -m pip install -r requirements-extended.txt
python study.py ../private/data --extended --saved ../private/scores > audited.json
```

The [published aggregate file](results.json) was computed in stages using the same functions as the final command. The base and MLP scores were retained privately while CatBoost was fitted, then all metrics were computed together. All paths here are examples. Reproducing the exact results requires the original private snapshot. The offline demo checks the workflow independently.

## Reconstructing from authorized exports

The [roster query](../sql/rosters.sql) and [history query](../sql/history.sql) reconstruct the original selection and sufficient statistics. They are reference templates, untested against the live service. They can be expensive. Confirm permission and available resources first. Export Parquet with native arrays, preserving integer keys. Never pass identifiers through floating point.

| Folder | version | start | end inclusive | history inclusive | Battles |
|---|---|---|---|---|---:|
| 1.44 | ru_1.44.0 | 2026-07-22 | 2026-09-02 | 2025-07-22 to 2026-07-21 | 182,298 |
| 1.45 | ru_1.45.0 | 2026-09-02 | 2026-10-21 | 2025-09-02 to 2026-09-01 | 137,654 |

For each row, bind version, start and end in the roster query. Save the result under `../private/raw/<patch>/rosters/`. Bind start and each shard from 0 to 31 in the history query. Save all 32 parts under `../private/raw/<patch>/history/`. Validate dates and shard completeness at export time. Audit duplicate player–arena observations in the source before aggregation. Aggregated exports cannot recover those keys. Supply a fresh destination.

```sh
python prepare.py ../private/raw ../private/rebuilt
python study.py ../private/rebuilt > rebuilt.json
```

[Preparation](../prepare.py) loads a patch of aggregated history into memory and joins one map at a time. This path was tested on synthetic exports. The real refits start from prepared rosters. The original calculation aggregated within vehicle and class before summing within class. Direct class aggregation gives the same totals up to numeric precision. A different tie order or a revised database may change results.

## Selection and timing

Both queries restrict region to RU, battle mode to REGULAR and gameplay to ctf. The arena query selects nine fixed maps, two teams of 15, all Tier X, valid model tags and matching class counts. It requires two class arrays containing only allowed classes. A class can be absent. The earliest source event by ID per map and arena is joined to the event roster. Exactly 30 distinct nonzero participants and agreement of both sorted class–model rosters are required. The source uses 0 for draws and 1 or 2 for the winning team.

The query checks duration, outcome code, kills, survivor array length and positive team health. Some checks need final records. They select which battles are observable and can introduce bias. These values never enter the main predictors. Roster data also come from after-battle records. The forecast assumes that the same lineups and identities could be known at start. Actual pre-battle access, anonymization and reporting delays remain unverified.

History ends the day before each patch begins. Both versions occur on September 2 and the version string disambiguates them. Patch 1.45 history can include earlier 1.44 training battles. No validation or evaluation date enters either planned snapshot. Source timestamps, backfills and duplicate history rows could not be independently checked in the prepared data.
