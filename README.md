# Can you predict the winner before the battle starts?

**Ordinary least squares got 29,330 of 43,553 battles right (67.34%).** The question was whether Team 1 would win. Adding player history to the tank lineup gave 4,842 more correct calls. Adding tanks to player history gave 270.

![OLS accuracy by information set, from 51.53% with map and patch to 67.34% with both blocks](assets/accuracy.svg)

[Study design](docs/methods.md) · [Data and access](docs/data.md) · [Aggregate results](docs/results.json) · [Quickstart](#quickstart)

## What matters more?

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

## Why did earlier estimates differ?

A coarser linear regression used counts of top-decile players, coverage and starting hit points. It reached **61.10%**. The **67.51%** historical ensemble used additional features including player experience on specific vehicles. See [the reconstruction and limitations](docs/methods.md) for the distinction between refits and archived scores.
