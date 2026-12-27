# Exploratory extensions, fixed before any run

Date: 26 December 2026. These analyses are **not** part of the locked study. They follow the confirmatory results, carry no verdicts and cannot change H1a to H9. The 15 locked files are imported unchanged.

Everything listed here is reported, whatever the result.

**Learners.** Logistic regression, random forest, LightGBM and XGBoost. CatBoost is left out because Windows stopped loading its library on the study computer on 26 December 2026, before any of these runs. The confirmatory results with CatBoost were complete by then.

## Data
- **Natural binary (26 sets).** Rule: active OpenML tables, 2,001 to 60,000 rows, 5 to 200 features, a target with two classes at the source, smaller class at least 3%. Left out: binarised regression or multiclass targets, simulated data, anonymised challenge data of unknown origin, other versions of a source already used in the 90 earlier sets, and sparse files. One version per source. Identifiers, columns the source marks as ignored and columns recorded after the outcome are dropped (`build.py`). Missing values are filled with medians of the training rows.
- **Natural multiclass (10 sets).** 3 to 10 classes, 1,400 to 14,000 rows; seven from OpenML and three already on disk.
- **CIFAR-10N, five label versions** (`aggre`, `random1`, `random2`, `random3`, `worse`) on the five locked class pairs, and the 10-class problem.
- **CIFAR-100N, 20 coarse classes.** Pairs by the locked rule (`real_tasks.pairs`), and the 20-class problem. Same platform and project as CIFAR-10N, but other images, classes and annotation tasks.

## Stages
| Stage | Question | Design |
|---|---|---|
| NATB | Do the main findings hold on natural binary data? | locked `cell`, 26 sets, 6 noise settings, 4 learners, 3 seeds, all methods |
| CALIB | Slope, intercept, adaptive bins, reliability, clipping at 1e-4, 1e-3 and 1e-2 | locked `cell`, main sets (seed 0) and the 30 real tasks (seeds 0-4), selected methods |
| HUMAN | Deletion and repair by label version and on CIFAR-100N | locked `cell`, 4 learners, 3 seeds |
| EM | Would a richer error model close the gap to IRBL? | 3-feature model (locked), + standardised features with ridge chosen by cross-validation on the audit, + log-odds of a model trained on the audit, random forest, and the one of these with the lowest cross-validated loss on the audit; all without averaging, plus the locked repair and IRBL. 30 real tasks, CIFAR-100N pairs (3 seeds), natural binary sets with sym20, asym and bnd (rf, lgb, 2 seeds) |
| DET | Other detectors | out-of-fold loss, in-sample loss (small-loss selection), area under the margin; same number of rows as confident learning, and the true noise share; the repair with these flags as strata. Main sets, 6 noise settings, lr/lgb/xgb, 2 seeds; real tasks, 3 seeds |
| AUD | Audit size and quality | 12 sweep sets, rf/lgb, sym20, 3 seeds, 3 audit draws; M = 25, 50, 100, 150, 200, 400, 800; wrong answers 0, 1, 2.5, 5, 10, 15%, at random or concentrated where the model is unsure |
| HAUD | An audit made by another person | CIFAR-10N: train on `random1`; audit answers from `random2`, `random3`, `aggre` or the truth |
| MC | Multiclass | 10 tabular sets (none, sym20, sym40, pair20), CIFAR-10N (`aggre`, `random1`, `worse`), CIFAR-100N coarse; lr/rf/lgb, 3 seeds |
| COST | Fits and time | one processor core, 3 main sets, 4 learners |

## Statistics
Unit: the dataset or task, averaged over learners, noise settings and seeds. For each rival: wins, median relative gain, 95% percentile bootstrap interval over datasets (10,000 resamples), Hodges-Lehmann estimate of the log-ratio, matched-pairs rank-biserial correlation and the one-sided Wilcoxon p value (descriptive here). The same effect sizes are added to the confirmatory comparisons; their verdicts and p values stay as they are.
