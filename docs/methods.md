# From class effects to pre-battle prediction

The original econometric question was how an extra top-decile player in a given class relates to Team 1's win rate on different maps. Separate map regressions controlled for the coverage gap by class, starting hit-point gap in thousands and a patch shift. The coefficients are conditional associations. Team assignments, platoons and vehicle choice can confound them. The prediction study asks how much information survives on later days.

## Features available in principle at battle start

All specifications fix the orientation to Team 1. A map-specific intercept estimates the Team 1 win rate on the reference patch, with draws coded as zero. It cannot separate spawn effects from other differences in how the sides are recorded. A patch indicator allows a level change. No team swap is used because both teams fail to win in a draw.

* **Tanks** are signed model counts. Retain a model when the sum of absolute count gaps on that map reaches 80 in the fit period. Recompute eligibility at each cutoff. A model present equally on both teams contributes zero.
* **Players** contribute five continuous scores summed by class and differenced across sides, plus the five gaps in complete-history counts. The scores use only earlier Tier X records under the [snapshot rules](data.md). The block includes coverage and class experience. A pure measure of innate ability is unavailable.
* **Coarse OLS** uses top-decile counts per class in place of continuous scores, plus coverage and starting HP. We reproduced 26,609 correct (61.10%) with the patch indicator. Dropping that indicator gave 26,589. The difference from the full model combines changes in multiple inputs.

Normalize each historical XP and damage observation by its patch-history class mean. Rank observations within account by descending day and arena ID. ID breaks same-day ties without guaranteeing exact time order. Let N be account battles, X and D normalized totals, R the number among the latest 100 and Z their normalized XP sum.

| Score | Definition | Missing history |
|---|---|---|
| skill | Z / 100 when R = 100 | Median across complete accounts |
| long | (X + 20) / (N + 20) | 1 |
| form | (Z + 15) / (R + 15) | 1 |
| special | (class X + 30 × long) / (class N + 30) | long |
| hit | (class D + 30 × (D + 20) / (N + 20)) / (class N + 30) | 1 for an unseen class |

The top group includes complete scores at or above their patch-specific 90th percentile. These thresholds, averages and imputations use all eligible accounts in the earlier window. Saved coverage totals show 8,632,815 of 9,598,560 slots (89.94%) with complete scores. The prepared rosters already contain imputations. Missing original histories cannot be identified reliably from an imputed score.

## Protocol

| Stage | Fit through | Evaluation | Fit size | Evaluation size |
|---|---|---|---:|---:|
| Temporal validation | Sep 22 | Sep 23 – Oct 6 | 235,127 | 41,272 |
| Refit and retrospective comparison | Oct 6 | Oct 7–21 | 276,399 | 43,553 |

All dates are in 2026. The positive class is a Team 1 victory. The final period contains 21,071 wins, 21,754 losses and 728 draws. The constant is the global training win fraction. Every model predicts a win at a score of at least 0.5. The threshold and model settings stay fixed across both windows. Validation is a temporal stability check. The historical feature choices already reflect reuse of the October comparison.

[OLS and logit](../models.py) use the same columns. OLS fits the binary response by least squares. Logit uses an unpenalized intercept and L2 regularization with alpha 1 on raw units, so shrinkage depends on scale. The combined histogram booster uses 80 iterations, 15 leaves, learning rate 0.08, L2 penalty 5 and no early stopping. We did no hyperparameter search. Combined validation accuracy was 67.06% for OLS, 67.05% for logit and 66.74% for boosting.

## Extended comparison

The optional run uses exactly the combined columns and the same map and time splits. CatBoost fits 240 depth-six trees with learning rate 0.08 and L2 leaf regularization 8. The MLP has hidden widths 48 and 16, uses Adam with learning rate 0.001 and alpha 0.5, and runs ten epochs with batches of 512. We standardize the 30 player columns on the fitting period and clip them at eight standard deviations. The patch indicator and tank counts stay in their original units. Both models use seed 42. The blend averages logit, CatBoost and MLP probabilities with equal weights. These fixed settings give one comparison per model family. Other settings or seeds can change their order.

## Paired uncertainty and calibration

Resample 10,000 sets of circular three-day blocks with replacement, retaining 15 days per replicate. All maps and both predictions travel together. Divide the sum of daily differences in correct calls by the resampled battle count. Intervals are percentile ranges conditional on the fitted models.

| OLS contrast | Gained | Lost | Change in accuracy, percentage points | Approx. 95% interval |
|---|---:|---:|---:|---:|
| Tanks vs map + patch | 10,342 | 8,299 | +4.69 | 4.08 to 5.27 |
| Players vs tanks | 11,602 | 7,030 | +10.50 | 9.89 to 11.22 |
| Both vs tanks | 10,309 | 5,467 | +11.12 | 10.56 to 11.70 |
| Both vs players | 2,122 | 1,852 | +0.62 | 0.35 to 0.86 |

Only 15 days are available. Blocks preserve short-range dependence but can miss longer player overlap, and wrapping connects distant endpoints. Account keys are absent, so we cannot cluster by player or measure repeat-player overlap. The historical exact McNemar checks in [results](results.json) assume independent battles and serve only as replication checks. No interval adjusts for adaptive model selection.

Brier is the mean squared probability error. ROC-AUC uses unmodified scores. Calibration bins in the JSON contain the zero-based tenth, count, mean forecast and observed fraction. The last bin includes 1. Combined logit averaged 48.54% against 48.38% observed. In the 70–80% bin it predicted 74.70% against 73.51% observed over 4,666 battles. Mean agreement can hide local errors.

Removing draws only at scoring time leaves 42,825 decisive battles. Combined OLS reaches 67.53% and logit 67.55%. This is conditional performance with unchanged training labels. Draw status is unknown before play.

## What was verified

The reconstructed table has 319,952 unique arena keys, no missing fields, balanced 30-slot rosters and matching slot totals for all 18 map–patch groups. Neither chronological split has overlapping battle IDs. The [audit](../audit.py) aligned both original score tables by unique key, checked labels and compared maps and dates where present. All four OLS classifications matched fresh fits for every battle. Maximum absolute score discrepancy was below 1.5 × 10⁻¹³.

| Historical model | Correct from saved scores | Accuracy | ROC-AUC | Brier |
|---|---:|---:|---:|---:|
| Logistic regression | 29,370 | 67.44% | .7407 | .2060 |
| CatBoost | 29,308 | 67.29% | .7380 | .2069 |
| MLP | 29,267 | 67.20% | .7383 | .2069 |
| Equal-weight ensemble | 29,401 | 67.51% | .7405 | .2060 |

These counts agree with the training log. We verified the arithmetic mean after restoring the MLP's original float32 precision. These models were scored from files without refitting. The historical pipeline also used platoons, HP, vehicle-specific history and different interactions, scaling and regularization. Its MLP used internal random early stopping. The ranking does not isolate architecture effects. Earlier experiments with 36,043 and 32,893 evaluation battles belong to separate runs and are excluded.

WotStat reporting, nine selected maps, balanced classes, full event records and prior model selection constrain generalization. A stronger next test would freeze the pipeline, verify real-time inputs and evaluate a previously unseen patch with a privacy-preserving repeat-player audit.
