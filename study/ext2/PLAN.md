# Post hoc checks for the revision (27 December 2026)

Written before either check was run. They carry no verdicts and change no locked file.

## 1. Does anything depend on the Bayes-error estimator?
The locked estimate is the mean of min(p, 1 - p), with p from out-of-fold LightGBM and a beta map fitted to the original labels (up to 2,500 training rows, seed 0).
Alternatives on the same rows, all reported:
- `rf`: random forest, 300 trees, at least 3 rows per leaf, out-of-bag probabilities, beta map
- `knn`: 25 nearest neighbours on standardised features, five folds, beta map
- `lr`: logistic regression on standardised features, five folds, beta map
- `err`: out-of-fold error rate of LightGBM, with no probability model
Each replaces the locked estimate in H1b (cut at 0.10), H4, H8 and the crossover rule, for the main datasets, the replication, the natural binary datasets and the real-error tasks.

## 2. LWCal
The code is compared with Eqs. 1, 2 and 5 of the LWCal paper. Then random forests with their settings (160 trees, two rows per leaf) are calibrated on a held-out split with 0 to 40% symmetric noise, on nine generated datasets and three seeds, with plain isotonic calibration and with LWCal. Expected from the paper: a lower calibration error than plain isotonic at 10 to 30%, and no gain at 40%.
