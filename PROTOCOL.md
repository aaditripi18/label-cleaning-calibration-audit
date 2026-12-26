# PROTOCOL

**Title:** The Calibration Cost of Cleaning: Why Deleting Label Errors Distorts Predicted Probabilities, and an Audit-Based Repair
**Target:** Neurocomputing (Elsevier), subscription route
**Status:** approved on 25 December 2026 and locked by the hashes in `study/HASHES.txt`. When it was locked, no model had been fitted on a FRESH or REAL set.

## 1. Question

Label-cleaning tools flag rows whose label disagrees with a model. The usual next step is to delete those rows and refit. We ask:

1. What does deletion do to predicted probabilities, as opposed to accuracy?
2. When does it hurt, and when does it help?
3. Can a small set of hand-checked labels repair the damage?

## 2. What is already known, and what this study adds

| Prior work (read in full) | What it shows | What it leaves open |
|---|---|---|
| George et al. 2024 (arXiv 2410.15772) | With a clean validation set to tune the threshold, detect-and-filter often improves log loss on weakly labelled data | No calibration measure, no mechanism, no repair |
| Chibane et al. 2025 (2511.02738) | Calibrating the detector first makes filtering better | Calibration of the final classifier |
| LWCal 2026 (2609.26839) | Calibration maps fitted on noisy labels can be made robust | Avoids filtering; hurts log loss under uneven noise |
| Eisenbürger et al. 2024 (2409.08647) | Detection, removal and relabelling for boosted trees, four sets | Test-time probability quality |
| Li et al. 2026 (2611.22449) | Removal raises accuracy a lot in deep models that memorised wrong labels | Accuracy only, no probability measure |
| TrainRef (ICLR 2026) | A small clean reference set and soft labels improve accuracy and calibration on images | States in one sentence that discarding uncertain samples weakens calibration; no isolated test, no theory, no tabular data |
| Ali et al. 2026 (2609.32976), Pickler et al. 2025 (2510.16211), Nazaretyan et al. 2025 | Benchmarks of error detection | Score the detection step only |
| Jackson et al. 2025 (PVLDB 19(4)) | Noise and shift on 15 tabular sets | No cleaning step, no log loss or calibration |

**Contribution.** (a) An isolated measurement of what deletion does to probabilities on tabular data. (b) A theory of its size, of the noise level at which it changes sign, and of why it cannot be fixed without checked labels. (c) A model-agnostic repair that needs 200 checked labels.

We will not claim that nobody had noticed the effect, because TrainRef mentions it.

## 3. Theory to be proved

Binary Y, η(x) = P(Y=1|x), observed label Ỹ, ambiguity m(x) = min(η, 1−η). An *ideal filter* keeps a row only when Ỹ equals the more likely class h(x).

- **Theorem 1 (size of the damage).** After an ideal filter and an exact refit, the prediction at x is 0 or 1, and its error is P(Y≠h(x)|x) = m(x), whatever the noise. When label flips do not depend on the class, this equals the share of correct labels that were deleted. *Proof outline:* Bayes' rule on the kept rows; the general form for any keep rule k(x,ỹ) is q = η̃k₁ / (η̃k₁ + (1−η̃)k₀), with η̃ the observed-label probability.
- **Theorem 2 (when deletion hurts).** Under symmetric noise at rate r < 1/2, leaving the data alone gives error r(1−2m). Deletion is therefore worse at x exactly when m(x) > r/(1+2r). Both errors are linear in m, so the same rule holds on average with the Bayes error in place of m: about 8.3% at r = 10%, 14.3% at 20% and 22.2% at 40%. *Proof outline:* compare the two errors and solve for m.
- **Theorem 3 (why checked labels are needed).** Noise and genuine ambiguity cannot be told apart from observed data. A population with true probabilities in [0.1, 0.9] and no noise has the same observed law as one with true probabilities in [0, 1] and 10% flips. No filter can be right in both. *Proof outline:* the explicit pair of populations.
- **Proposition 4 (the audit works).** With known sampling probabilities, the inverse-probability-weighted audit gives unbiased estimates of the error rate among flagged and unflagged rows. *Proof outline:* Horvitz–Thompson.

Theorem 1, the crossover rule and the pair of populations in Theorem 3 agree with simulation (`pilot/theory_check.py`, `pilot/crossover.py`). Real learners are not exact refits, and the rule carries over only in part. On DEV, the predicted direction for calibration error was right on 15 of 18 sets at 0%, 10% and 20% noise, but on 12 of 18 at 40%. For log loss it was right on 16, 16, 13 and 8. We will therefore present the rule as a guide to direction, not as a forecast for a given learner.

## 4. Method (fixed as in the pilot code)

1. Get out-of-fold probabilities and flag rows with confident learning.
2. Check 200 labels: half from flagged rows, half from the rest, each with its sampling weight.
3. Fit a weighted logistic model of P(label is wrong) from the out-of-fold probability, the observed class and their product.
4. Give each row a fractional label (checked rows keep their true label). Refit. Repeat once.
5. Average the log-odds with the model fitted on the untouched data.
6. Fit a beta calibration map on the fractional labels.

Nothing in the method will be tuned further.

## 5. Data

| Pool | Sets | Use |
|---|---|---|
| DEV | 18 | Already used for design |
| TEST | 36 | **Already used** for the Phase 1 gate. Reported as a replication with new seeds and learners, never as fresh evidence |
| **FRESH** | **36** | Main confirmatory pool. Already on disk; no model in this project has used them. Some were used in unrelated earlier pilots on other questions, whose results play no part here |
| REAL | see 5.2 | Confirmatory for real human errors, subject to approval |

### 5.1 FRESH pool
Listed in `pilot/FRESH_proposed.json`. Inclusion: at least 1,000 rows, at least 10% in the smaller class, not a duplicate of a DEV or TEST set, and no repeated subjects, speakers, videos or sensor batches. Five sets are multi-class (largest class against the rest). 31 are regression sets split at the median. The median split is our construction and will be stated in the paper; results will also be given for the five natural classification sets separately.

Only names, sizes and class shares have been looked at. Loading keeps the pilot rule: training at most 6,000 rows (or 60%), test at most 4,000. The class rule in 5.1 is applied before that split.

### 5.2 Real label errors

| Dataset | What it is | Size | Licence | Decision |
|---|---|---|---|---|
| **AlleNoise** | 502,310 product titles with the seller's category and an expert-checked category; 15% wrong | 34 MB | MIT | **Use.** Binary tasks from category pairs, chosen by row counts only; text turned into TF-IDF and SVD features |
| **CIFAR-10N** | Human labels for 50,000 images, 9% to 40% wrong | 2.4 MB labels, about 170 MB images, about 45 MB for a pretrained feature model | CC BY-NC 4.0 (labels) | **Use** as a second source of human error |
| WRENCH tabular | Rule-made labels with true labels | about 85 MB | Apache-2.0 | Optional. Not human error, and some sources overlap DEV/TEST; useful for comparison with George et al. |
| ClinVar revisions | Expert labels later revised (Nazaretyan et al. 2025) | authors' file not found | article CC BY 4.0 | Not proposed. Rebuilding it needs a 35 MB and a 459 MB NCBI release plus feature annotation |

AlleNoise and CIFAR-10N were downloaded on 25 December 2026, and their checksums match the published ones (`data_real/SHA256SUMS.txt`). WRENCH and ClinVar are not used.

**Tasks.** `study/real_tasks.py` lists them from row counts and error rates alone. A task is a pair of classes, and a row belongs to it when both its given and its true label lie in the pair. Each task needs at least 1,000 rows, at least 10% correctly labelled rows in the smaller class, and at least 3% wrong labels. Pairs are taken from the highest error rate down, and each class is used once, so no two tasks share a row. This gives **30 tasks: 25 from AlleNoise** (categories cut at the fourth level) **and 5 from CIFAR-10N**.

The paper will state three points about these tasks. They were chosen for having enough errors, so their error rates are not typical. For CIFAR-10N we use the "worse" label, which is a wrong answer whenever any of the three annotators gave one. In AlleNoise, the correct rows are popular listings that its authors treat as curated, not rows checked one by one.

**Features.** Titles become TF-IDF (one and two words) reduced to 50 dimensions by SVD. Images become ResNet-18 features (ImageNet weights) reduced to 50 by PCA. Both reductions are fitted on training rows only, without labels.

## 6. Design

- **Learners:** random forest, LightGBM, XGBoost, CatBoost, logistic regression.
- **Noise:** none; symmetric 10%, 20%, 40%; uneven (30% of positives, 5% of negatives); boundary (15%, concentrated where classes overlap).
- **Seeds:** 5 per cell.
- **Primary measure:** log loss. **Also reported:** Brier score, calibration error (15 bins), decision cost over eight thresholds, accuracy, AUC.
- **Unit of analysis:** the dataset. Values are averaged over learners, noise types and seeds first.

**Compared methods.** All audit-based methods get the same number of checked labels.

| Group | Methods |
|---|---|
| References | Untouched data; true labels (upper bound); random deletion of the same number of rows |
| Deletion and relabelling | Confident learning; classification filter; margin filter; nearest-neighbour vote; relabelling flagged rows |
| Deletion tuned on the audit | Share removed (0% to 40%) chosen on checked labels; the same with a calibrated detector |
| Calibration | Confident learning then isotonic; Platt scaling of the untouched and the cleaned model on checked labels; LWCal |
| Learning with checked labels | Stacking on checked labels; noise-rate inversion; importance reweighting (IRBL) |
| Ablations | No averaging; no corrected labels; no calibration map; simple random audit; one round |

**Secondary sweeps** (first 12 FRESH sets in locked order, random forest and LightGBM, 3 seeds): audits of 50, 100, 200, 400 and 800 labels; audit answers that are themselves wrong 5% and 10% of the time; noise confined to one subgroup.

**Details fixed before the lock**
- *Margin filter:* removes the same number of rows as confident learning, lowest margin first. In a two-class problem a margin cut at zero is the same as the classification filter, so this version tests which rows are removed, not how many.
- *Random deletion:* the same number of rows as confident learning.
- *Share of correct labels deleted (H3):* rows that were correct and deleted, as a share of all training rows, as in the pilot.
- *Audit size:* 200, or half the training rows if that is smaller (this only matters in the sweeps).
- *Subgroup noise (sweep only):* 40% flips inside the top quarter of the column with the most distinct values, none elsewhere.
- *Sweeps* use symmetric 20% noise, apart from the subgroup condition.
- *Seeds:* 0 to 4 for FRESH and REAL, 10 to 14 for the TEST replication (the gate used 0 and 1), 0 to 2 for the sweeps.
- *Identical rows:* four FRESH sets (superconductivity, wine, campus gym, CPS 1988) have 22% to 71% of test rows with the same feature values as some training row. They stay in. A sensitivity result without them will be reported next to H1 to H7 and changes no verdict.
- *Failed cells:* fixed and rerun with the same settings. The judging script refuses to give verdicts until every cell is present.

## 7. Hypotheses and bars

All on the FRESH pool unless stated. Tests are one-sided Wilcoxon signed-rank on dataset averages. "Holm" means corrected within that hypothesis.

| | Claim | Supported only if |
|---|---|---|
| **H1a** | With no added noise, deleting confident-learning flags worsens log loss | Worse than untouched data on at least 27 of 36 sets and p < 0.001 |
| **H1b** | Over all noise types, deletion worsens log loss where classes really overlap | Among sets with estimated Bayes error of at least 0.10: worse on at least 80% and p < 0.001. Needs at least 15 such sets, otherwise not supported |
| **H2** | Accuracy hides it | Median accuracy change between −1 and +1 points |
| **H3** | The damage tracks correct labels deleted | Spearman correlation between the share of correct labels deleted and the rise in calibration error at least 0.6, p < 0.001 |
| **H4** | The damage grows with genuine ambiguity (Theorem 2) | Spearman correlation between estimated Bayes error and relative log-loss change at least 0.5, p < 0.001 |
| **H5** | The repair beats untouched data, plain deletion, and both audit-tuned deletion methods | Each comparison: at least 27 of 36 sets and Holm p < 0.001 |
| **H6** | The repair beats the calibration and learning rivals (Platt on both models, LWCal, stacking, noise-rate inversion, IRBL) | Each comparison: at least 24 of 36 sets and Holm p < 0.001 |
| **H7** | The repair is safe when labels are clean | With no added noise, median log loss at most 1% above untouched data |
| **H8** | The link with ambiguity (H4) holds for real human errors | Spearman correlation at least 0.5, p < 0.001, over REAL tasks |
| **H9** | The repair helps on real human errors | Beats untouched data, plain deletion and audit-tuned deletion on at least 75% of REAL tasks, each Holm p < 0.001 |

Rules:
- Each hypothesis gets one verdict, *supported* or *not supported*, and every verdict appears in the paper.
- No bar, dataset, method or measure changes after the lock. Any later analysis is labelled exploratory.
- Bayes error for H1b, H4 and H8 is estimated once, from a calibrated model fitted on true labels, before the main run.
- H8 and H9 need at least 20 REAL tasks. With fewer, they are reported descriptively and not tested.

**Reported without a bar:** how often deletion hurts over all 36 sets, including the easy sets where it helps; results by learner, noise type and filter; the size of each gain; the crossover prediction at each noise level; the five natural classification sets; the TEST replication.

## 8. DEV evidence behind the bars

Source: `results/feasDEV_*.csv` (18 DEV sets, four learners, six noise types, one seed, 2,500 training rows). CatBoost was not part of this run; the check below covers it.

| Method | Mean log loss | Sets where it is worse than untouched data | Sets where the repair beats it | Median gain of the repair |
|---|---|---|---|---|
| True labels (upper bound) | 0.316 | 0/18 | 2/18 | |
| **Repair** | **0.334** | **0/18** | | |
| Stacking on checked labels | 0.346 | 0/18 | 18/18 | 3.7% |
| Tuned deletion, calibrated detector | 0.353 | 3/18 | 18/18 | 5.5% |
| Tuned deletion | 0.357 | 3/18 | 18/18 | 6.8% |
| Noise-rate inversion | 0.413 | 10/18 | 18/18 | 26.8% |
| Untouched data | 0.415 | | 18/18 | 18.3% |
| LWCal | 0.425 | 9/18 | 18/18 | 19.1% |
| Nearest-neighbour vote | 0.440 | 12/18 | 18/18 | |
| Confident learning, deleted | 0.507 | 12/18 | 18/18 | 32.8% |
| Relabelling flagged rows | 0.541 | 15/18 | 18/18 | |
| Classification filter | 0.576 | 13/18 | 18/18 | |

**Deletion does not always hurt.** This run changed H1 and H8 before any lock.
- It worsened log loss on 12 of 18 DEV sets: all 10 with estimated Bayes error above 0.10, but only 2 of the 8 easier ones.
- By learner it was worse on 15 (logistic regression), 12 (LightGBM), 10 (XGBoost) and 6 (random forest) of 18 sets. With random forests the median change was an improvement of 4.9%.
- The original DEV gate run shows the same pattern (13 of 18). The 34 of 36 on TEST probably reflects a harder mix of sets.
- An unconditional bar, as first drafted for H1, would have overstated the effect. The 0.10 cut in H1b was chosen after seeing DEV.

**Against the other bars on DEV:** H1a 16 of 18 sets. H2 +0.05 points. H3 correlation 0.94. H4 correlation 0.75 (p = 3.2e-4 with 18 sets; the bar needs p < 0.001). H5 and H6 18 of 18 against each rival tested here; Platt scaling and IRBL were tested in the Phase 1 gate. H7 improvement of 1.7%. H8 and H9 have no pilot evidence and carry the most risk.

**Smallest margin:** stacking on checked labels is the closest rival. The gain over it is real but modest, and the paper will say so.

**Check of the final code on DEV** (`study/study.py`, all five learners, no noise and symmetric 20%, up to 6,000 training rows).
- All 180 cells ran without errors. The 1,404 values shared with the pilot are identical.
- The repair beat every H5 and H6 rival on 17 or 18 of 18 sets. The smallest median gain was 3.1%, over stacking.
- By learner the margins are thinner. Against stacking the repair won on 14 (random forest), 14 (CatBoost), 17 (LightGBM), 17 (logistic regression) and 18 (XGBoost) of 18 sets.
- Deletion was worse than untouched data on 17 of 18 sets with clean labels, and on all 10 sets with estimated Bayes error of at least 0.10.
- Averaging with the untouched model adds almost nothing (0.3055 against 0.3058 without it). It stays because the method is fixed.

## 9. Order of work

1. Review and approval (done).
2. Download of approved data and the count-only task list (done).
3. Study code tested on DEV only (done).
4. Lock: SHA-256 of this file, the code, the pool lists and the judging script, with a timestamp.
5. Run FRESH, then REAL, then the TEST replication. Judge each once.
6. Sweeps and ablations, then the manuscript.

**Compute:** about 7 hours for FRESH on 12 CPU workers, the same for the TEST replication, and a few more for REAL and the sweeps. This is scaled up from DEV timings, and it will be longer if other jobs share the machine.

## 10. Reproducibility

Fixed seeds, one environment file with exact versions, raw results as CSV with hashes, and one script that rebuilds every table and figure. Dataset sources and licences are listed per set. Data that may not be redistributed is fetched by script.
