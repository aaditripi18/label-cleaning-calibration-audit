# When does deleting label errors distort predicted probabilities?

Protocol, code and results for the paper *When Does Deleting Label Errors Distort Predicted Probabilities? Theory, Evidence, and an Audit-Based Repair* by Aaditya Tripathi and Parthiban Krishnamoorthy (Vellore Institute of Technology).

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

The title of the paper was changed after these results were known. `PROTOCOL.md` is unchanged and carries the earlier title.

## Contents

| Path | Content |
|---|---|
| `PROTOCOL.md` | Protocol fixed before the main study |
| `study/HASHES.txt`, `study/LOCK_TIME.txt` | SHA-256 of the 15 locked files, and the time of the lock |
| `study/` | Study code, task list, verdict script (`judge.py`) and later breakdowns (`report*.py`) |
| `pilot/` | Method code used by the study, dataset lists, and the criteria and verdict of the early run |
| `data/` | Scripts that download the source data and rebuild the tables |
| `results/archives/` | Per-run results, packed |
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
python analysis/tables.py
python analysis/figures.py
python analysis/theory_numeric.py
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

## Data

No source data are copied here. `data/sources.json` lists the address of every dataset: 24 from the UCI Machine Learning Repository, 65 from OpenML, one from ASlib, and AlleNoise (MIT), CIFAR-10N (CC BY-NC 4.0) and CIFAR-10. Each has its own terms of use.

## License

MIT, see `LICENSE`. It covers the code and documents in this repository.
