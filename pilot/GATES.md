# Gate for candidate A (label-error filtering and predicted probabilities)
Written after DEV (18 sets) and before any model was fitted on TEST (36 sets, pilot/SPLIT.json).
Data: 36 TEST sets, seeds 0 and 1, learners random forest / LightGBM / logistic regression, five label conditions
(no added noise, 10% and 20% symmetric, one-sided 30%/5%, boundary-dependent 15%). Clean test labels. Audit budget 200 rows for every audited method.
Unit = data set (all its cells averaged first). Tests: one-sided Wilcoxon signed-rank. "cl" = confident learning filter, then refit.

- B1 No added noise: cl has higher log loss than no filtering on >= 80% of sets, median rise >= 10%, p < 0.001; and p < 0.001 for each learner alone.
- B2 No added noise: cl has higher log loss than deleting the same number of random rows on >= 80% of sets, p < 0.001.
- B3 No added noise: the median accuracy change from cl is within 0.5 points (accuracy does not show the damage).
- B4 Mechanism: over sets, Spearman correlation between the share of correct rows deleted and the rise in calibration error >= 0.6, p < 0.001.
- B5 Repair: over all conditions, the proposed method has lower log loss than each of raw, cl, cl+iso, raw+platt, cl+platt, stack, rates, irbl on >= 75% of sets, Holm-adjusted p < 0.001 for all eight.
- B6 Repair, each learner alone: lower log loss than raw+platt, cl+platt and stack, p < 0.001 for all nine tests.
- B7 Decisions: as B5 for expected decision cost (thresholds .05 .1 .2 .3 .7 .8 .9 .95), >= 70% of sets, Holm-adjusted p < 0.001 for all eight.
- B8 No harm: with no added noise, log loss within 2% of no filtering on >= 90% of sets.

One missed bar = the candidate is rejected. A set that cannot be scored counts as a miss in every share. No bar, method or set changes after the hash.
