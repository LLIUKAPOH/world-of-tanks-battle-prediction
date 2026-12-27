<picture>
  <source media="(max-width: 640px) and (prefers-reduced-motion: reduce)" srcset="assets/malinovka-mobile.svg#still">
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/malinovka.svg#still">
  <source media="(max-width: 640px)" srcset="assets/malinovka-mobile.svg">
  <img src="assets/malinovka.svg" width="100%" alt="Malinovka before the first shot. Two teams of 15 deploy. Across 199 selected battles, the mean Team 1 win estimate rises from 48.2% to 51.2% with tank models and to 66.6% with player history.">
</picture>

# Can you predict the winner before the battle starts?

**Ordinary least squares (OLS) got 29,330 of 43,553 battles right (67.34%).** The model predicted whether Team 1 would win, counting a draw as a non-win. Adding player history to the tank lineup gave 4,842 more correct calls. Adding tank models to player history gave 270.

<details>
<summary>How to read the Malinovka forecast · Why 66.6%?</summary>

The map shows the most common Tier X lineup on Malinovka in this study. Each side has 4 heavy tanks, 4 medium tanks, 2 light tanks, 3 tank destroyers and 2 artillery vehicles. This combination occurred in 2,816 of 37,863 battles on the map. The markers illustrate deployment near the bases. The model never uses individual tank positions.

Of 400 October test battles with that lineup on Malinovka, the combined model favoured Team 1 in 199. The animation averages three OLS estimates over those same 199 battles. The map-specific baseline for Team 1 includes a patch indicator (48.2%). Adding tank models brings the mean to 51.2%. Including player history brings it to 66.6%.

Selection by the combined score makes this an illustration of a favourable matchup. The 66.6% figure is a mean prediction for this subset. The 67.34% accuracy above counts correct calls across the entire October comparison.

</details>

[Study design](docs/methods.md) · [Data and access](docs/data.md) · [Aggregate results](docs/results.json) · [Quickstart](#quickstart)

## What matters more?

![OLS accuracy by information set, from 51.53% with map and patch to 67.34% with both blocks](assets/accuracy.svg)

The sample covers 319,952 standard 15v15 battles in [Mir Tankov (Мир танков)](https://tanki.su/ru/update-1-45/), the RU PC game, across nine maps and patches 1.44–1.45. Every vehicle was Tier X and the two teams had equal counts by class. These results describe this selected sample.

We fit separate equations by map on 276,399 earlier battles. Each equation includes an intercept for Team 1 and a patch indicator. The table compares the same inputs and threshold across two model families on **7–21 October 2026**. This period was used repeatedly during development. All comparisons are exploratory.

| Inputs | OLS correct | OLS accuracy | Logit accuracy | OLS / logit ROC-AUC | OLS / logit Brier ↓ |
|---|---:|---:|---:|---:|---:|
| Training win rate | 22,482 | 51.62% | 51.62% | .5000 / .5000 | .2497 / .2497 |
| Map + patch | 22,445 | 51.53% | 51.53% | .5217 / .5217 | .2494 / .2494 |
| + Tank models | 24,488 | 56.23% | 56.21% | .5849 / .5848 | .2443 / .2443 |
| + Player history | 29,060 | 66.72% | 66.72% | .7314 / .7314 | .2096 / .2092 |
| + Both | **29,330** | **67.34%** | **67.37%** | .7365 / .7366 | .2078 / .2074 |

Every row marked + includes map and patch. The constant predicts a non-win throughout. OLS uses raw scores for classification and ranking. For Brier and calibration we clip OLS to [0, 1], affecting 733 combined scores.

**The information made the largest difference.** In OLS, player history added 11.12 percentage points given tanks, while tanks added 0.62 points given history. The latter gain has an approximate paired 95% interval of 0.35 to 0.86 points. Logit gained 11 correct calls over combined OLS (+0.025 points, interval −0.032 to +0.086). A histogram gradient booster scored 66.95% on the combined inputs.

Player history includes experience, damage, class specialization and coverage. It can reflect vehicle choice and playing frequency. These comparisons measure predictive value, without identifying a causal effect of skill.

## Do more complex models help?

| Same combined inputs | Validation accuracy | October correct | October accuracy | ROC-AUC | Brier |
|---|---:|---:|---:|---:|---:|
| OLS | 67.06% | 29,330 | 67.34% | 0.7365 | 0.2078 |
| Logit | 67.05% | 29,341 | 67.37% | 0.7366 | 0.2074 |
| Histogram boosting | 66.74% | 29,157 | 66.95% | 0.7307 | 0.2096 |
| CatBoost | 66.75% | 29,155 | 66.94% | 0.7323 | 0.2089 |
| MLP | 66.87% | 29,141 | 66.91% | 0.7309 | 0.2096 |
| Mean of logit, CatBoost and MLP | 67.11% | 29,273 | 67.21% | 0.7366 | 0.2074 |

The blend led on validation and trailed logit by 68 calls in October. Its paired accuracy difference was −0.16 percentage points (approximate 95% interval −0.43 to +0.13). With these features and fixed settings, the extra complexity gave no clear accuracy gain.

## Quickstart

Use Python 3.12. After dependency installation the demo and tests run offline. Choose a fresh output directory.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py demo-data
python study.py demo-data --demo > demo-results.json
python -m unittest discover -s tests
```

The demo creates fictional battles on two maps. It exercises the same pipeline with a lower vehicle frequency cutoff. The real snapshot and individual predictions stay private. With appropriately licensed local inputs, follow the [data instructions](docs/data.md) to reproduce the estimates. The [audit](audit.py) checks saved predictions against fresh OLS fits and recomputes historical metrics.

For the optional CatBoost, MLP and ensemble comparison, run the following commands in the same environment.

```sh
python -m pip install -r requirements-extended.txt
python study.py demo-data --demo --extended > extended-results.json
```

## Code guide

| Task | Module |
|---|---|
| Build snapshots from [roster](sql/rosters.sql) and [history](sql/history.sql) exports | [prepare.py](prepare.py) |
| Check inputs, aggregate team gaps and filter tanks | [features.py](features.py) |
| Fit map-specific models on two chronological splits | [models.py](models.py) |
| Compute metrics, calibration and paired intervals | [evaluation.py](evaluation.py) |
| Run the study and optionally verify archived scores | [study.py](study.py) · [audit.py](audit.py) |
| Generate offline fixtures | [demo.py](demo.py) |

## Why did earlier estimates differ?

A coarser linear regression used counts of top-decile players, coverage and starting hit points. It reached **61.10%**. The **67.51%** historical ensemble used additional features including player experience on specific vehicles. See [the reconstruction and limitations](docs/methods.md) for the distinction between refits and archived scores.

## License

The project code and documentation are available under the [MIT License](LICENSE). The [source data](docs/data.md) and third-party game assets are outside its scope.
