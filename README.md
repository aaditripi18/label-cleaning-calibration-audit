# Probability distortion from label-error deletion

Protocol, code and results for the paper *Probability Distortion from Label-Error Deletion: Theory, Empirical Evidence, and an Audit-Based Repair* by Aaditya Tripathi and Parthiban Krishnamoorthy (Vellore Institute of Technology).

Label-cleaning tools flag rows whose labels look wrong, and the flagged rows are usually deleted before a classifier is refitted. This study measures what the deletion does to predicted probabilities on tabular data, and tests a repair that uses 200 checked labels.

## Results of the locked study

5,400 runs on 36 datasets and 750 runs on 30 tasks with real annotation errors. Log loss, lower is better.

| | Hypothesis | Result | Verdict |
|---|---|---|---|
| H1a | With no added noise, deletion worsens the log loss | 36 of 36 datasets, median +11.9% | supported |
| H1b | Over all noise settings, deletion worsens it where classes overlap | 16 of 24 datasets | **not supported** |
| H2 | Accuracy hardly changes | +1.24 points, limit 1 | **not supported** |
| H3 | Calibration change follows the share of correct rows deleted | rank correlation 0.98 | supported |
| H4 | Harm grows with ambiguity | rank correlation 0.84 | supported |
| H5 | The repair beats four main rivals | 36 of 36 each | supported |
| H6 | The repair beats six further rivals | 34 to 36 of 36 | supported |
| H7 | The repair does no harm on clean labels | 1.9% better | supported |
| H8 | H4 holds for real errors | rank correlation 0.24 | **not supported** |
| H9 | The repair beats the four main rivals on real errors | 30, 30, 22 and 22 of 30 tasks | **not supported** |

On real errors an existing method, importance reweighting (IRBL), was better than the repair on 18 of 30 tasks. With 10% of the audit answers wrong, the repair beat plain deletion on 5 of 12 datasets only. `RESULTS.md` has the replication and the sweeps.

The title of the paper was changed after these results were known. `PROTOCOL.md` is unchanged and carries the first title. Versions 1.0.0 and 1.1.0 of this repository carry a second one, "When Does Deleting Label Errors Distort Predicted Probabilities? Theory, Evidence, and an Audit-Based Repair".

## Exploratory extensions (version 1.1.0)

These 6,750 runs were planned after the results above were known (`study/ext/PLAN.md`). They carry no verdicts and change none. The 15 locked files are the same as in version 1.0.0.

| Question | Result |
|---|---|
| 26 new natural binary datasets | The repair beats each of its ten rivals on 25 or 26 of them. Median gain over stacking 2.9%. |
| Multiclass data | The repair **does not beat stacking**: better on 5 of 10 natural datasets, worse on 3 of 4 image problems |
| Why IRBL wins on AlleNoise | The sellers' errors are systematic, and the model learns 80% of them as if they were true |
| Error model with all features | Beats IRBL on 25 of 25 AlleNoise tasks, but is worse than the fixed error model on 25 of 26 natural datasets |
| Wrong answers in the audit | About 2.5% are tolerated |
| Other detectors | Deletion does about the same harm with each of them |

CatBoost was not used in these runs, because its library could no longer be loaded on the study computer. CIFAR-100N comes from the same project as CIFAR-10N and is only partly independent.

## Later checks (version 1.2.0)

Two checks were added after all other results were known (`study/ext2/PLAN.md`). They carry no verdicts and change none.

- **Bayes error.** With four other estimators the verdicts on H1b, H4 and H8 stay the same. The accuracy of the crossover rule depends on the estimator: at 10% symmetric noise it is right on 28 of 36 datasets with the locked estimate, and on 22 or 23 with nearest neighbours or logistic regression.
- **LWCal.** The code gives the same predictions as a second implementation written from the equations of its paper. The authors' own code was not run.

## Contents

| Path | Content |
|---|---|
| `PROTOCOL.md` | Protocol fixed before the main study |
| `study/HASHES.txt`, `study/LOCK_TIME.txt` | SHA-256 of the 15 locked files, and the time of the lock |
| `study/` | Study code, task list, verdict script (`judge.py`) and later breakdowns (`report*.py`) |
| `pilot/` | Method code used by the study, dataset lists, and the criteria and verdict of the early run |
| `study/ext/` | Plan, code, dataset lists and hashes of the exploratory extensions |
| `study/ext2/`, `results/ext2/` | Plan, code and results of the two later checks |
| `data/` | Scripts that download the source data and rebuild the tables |
| `results/archives/`, `results/ext/archives/` | Per-run results of the study and of the extensions, packed |
| `results/study/` | Verdicts, estimated Bayes errors, breakdowns, and hashes of all result files |
| `analysis/` | Tables and figures of the paper, and the numerical check of the theory |

In the code, `prop` is the repair, `raw` is untouched data, `cl` is deletion by confident learning, and `clean` is training on the true labels. Datasets are grouped as DEV (design), TEST (early run, later the replication), FRESH (main study) and REAL (annotation errors).

## Reproduce the verdicts, tables and figures

This needs no data download. Python 3.12.

```
pip install -r study/requirements.txt matplotlib --extra-index-url https://download.pytorch.org/whl/cpu
python results/unpack.py
python study/check_hashes.py
python study/judge.py
python analysis/theory_clip.py
python analysis/tables.py
python analysis/figures.py
python analysis/ext_tables.py
python analysis/ext_figures.py
python analysis/compare.py
python analysis/bayes_sens.py
python analysis/workflow.py
python analysis/theory_numeric.py
python analysis/theory_check2.py
```

`judge.py` prints the same text as `results/study/verdict.txt`. It stops if a locked file has changed or a run is missing. The figures use Arial and fall back to another font where it is not installed.

## Repeat the study

```
pip install xlrd openpyxl
python data/get_tables.py
python data/get_real.py
python study/cifar_features.py
python study/ambiguity.py FRESH
python study/ambiguity.py REAL
python study/study.py FRESH 12
python study/study.py REAL 12
python study/study.py TEST 12
python study/study.py SWEEP 12
```

The last number is the count of parallel workers. Set `OMP_NUM_THREADS=1` first. Finished runs are kept, so an interrupted stage can be restarted, and `study.py` skips every run that `results/unpack.py` has already restored. The main study took about 70 processor-hours. No GPU is needed.

The locked dataset lists contain absolute paths to `C:/Projects/q1-paper5-phase1/data_raw`. They cannot be edited without breaking the hashes, so `get_tables.py` writes the tables to that folder. On Linux and macOS the name is a relative path and the folder is made inside the repository.

`data/CONTENT_SHA256.txt` holds a hash of the features and target of each table, and `get_tables.py` compares its output with it. With the package versions in `study/requirements.txt` all 90 tables match. Other pandas versions may read a few decimals differently in the last digits (`bankruptcy` and `supercon` with pandas 3.0.6, relative difference below 1e-12). The hashes in `study/DATA_SHA256.txt` cover the original files, which also contain time stamps, so rebuilt files will not match those.

To repeat the extensions, run the steps above first, then:

```
python data/get_ext.py
python study/ext/cifar100_features.py
python study/ext/hygiene.py
python study/ext/ext.py NATB,CALIB,HUMAN,EM,DET,AUD,HAUD,MC 12
python study/ext/ext.py COST 1
python study/ext2/bayes_check.py 12
python study/ext2/lwcal_check.py
```

## Data

No source data are copied here. `data/sources.json` lists the address of every dataset: 24 from the UCI Machine Learning Repository, 65 from OpenML, one from ASlib, and AlleNoise (MIT), CIFAR-10N (CC BY-NC 4.0) and CIFAR-10. The extensions add 33 OpenML tables, three UCI tables, CIFAR-100 and CIFAR-100N (`study/ext/EXT.json`, `data/get_ext.py`). Each has its own terms of use.

## License

MIT, see `LICENSE`. It covers the code and documents in this repository.
