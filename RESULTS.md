# Confirmatory results (judged once, 25 December 2026)

Verdicts come from `study/judge.py` on 5,400 FRESH and 750 REAL cells, no errors, all locked hashes matching. **6 of 10 supported.** Source: `results/study/verdict.txt`.

| | Bar | Result | Verdict |
|---|---|---|---|
| H1a | No added noise: deletion worse on at least 27/36, p < .001 | 36/36, p 1.5e-11, median log loss +11.9% | Supported |
| H1b | Bayes error at least 0.10: worse on at least 80%, p < .001 | 16/24 (67%), p 0.011 | Not supported |
| H2 | Median accuracy change within 1 point | +1.24 points (deletion raised accuracy) | Not supported |
| H3 | Correct labels deleted vs calibration change, rho at least .6 | 0.98 | Supported |
| H4 | Ambiguity vs harm, rho at least .5 | 0.84 | Supported |
| H5 | Repair beats raw, cl, tuned, caltuned on at least 27/36 | 36/36 each | Supported |
| H6 | Repair beats six further rivals on at least 24/36 | 34 to 36 of 36 | Supported |
| H7 | No added noise: repair costs at most 1% | 1.86% better | Supported |
| H8 | REAL: ambiguity vs harm, rho at least .5, p < .001 | 0.24, p 0.20 | Not supported |
| H9 | REAL: repair beats four rivals on at least 75%, p < .001 | raw 30/30, cl 30/30, tuned 22/30 (p .011), caltuned 22/30 (p .038) | Not supported |

## Reported without a bar

- Over all noise types, deletion worsened log loss on 17 of 36 FRESH sets (median -0.8%), calibration error on 10 and Brier score on 8.
- Crossover rule: right on 28, 30 and 28 of 36 sets at 10%, 20% and 40% symmetric noise. At 40% it predicts harm on 6 sets; 14 were harmed.
- Without the four sets with many repeated rows: H1a 32/32, H1b 14/21, repair beats every rival on 30 to 32 of 32.

## Exploratory (chosen after seeing the results)

- AlleNoise: deletion worse on 25/25 tasks (median +10.5%). CIFAR-10N: better on 5/5 (median -15.7%).
- Repair against stacking: 25/25 on AlleNoise, 1/5 on CIFAR-10N.

## TEST replication (36 sets already used in the Phase 1 gate; new seeds; no verdict)

5,400 cells, no errors. Same measures as the hypotheses above.

| Measure | FRESH | TEST replication |
|---|---|---|
| Deletion worse, no added noise | 36/36 | 34/36 (median +13.1%) |
| Deletion worse, Bayes error at least 0.10 | 16/24 | 19/20 (median +24.0%) |
| Deletion worse, all noise types | 17/36 | 23/36 (median +6.7%) |
| Calibration error worse, all noise types | 10/36 | 18/36 |
| Median accuracy change | +1.24 points | +1.03 points |
| Correct labels deleted vs calibration change | rho 0.98 | rho 0.96 |
| Ambiguity vs harm | rho 0.84 | rho 0.65 |
| Repair beats each of the ten rivals | 34 to 36 of 36 | 34 to 36 of 36 |
| Median gain over stacking | 2.7% | 1.8% |

## Sweeps (12 FRESH sets, random forest and LightGBM, 3 seeds; 576 cells, no errors; descriptive)

| Condition | Repair beats raw / plain deletion / tuned deletion / stacking, of 12 |
|---|---|
| Audit 50 | 11 / 10 / 11 / 10 |
| Audit 100 | 11 / 12 / 12 / 9 |
| Audit 200 | 11 / 12 / 12 / 10 |
| Audit 400 | 12 / 12 / 12 / 10 |
| Audit 800 | 12 / 12 / 12 / 12 |
| Audit 200, 5% of answers wrong | 11 / 9 / 11 / 10 |
| Audit 200, 10% of answers wrong | 11 / 5 / 10 / 9 |
| Noise in one subgroup, audit 200 | 12 / 12 / 12 / 12 |

All but the last row use symmetric 20% noise. Audits are capped at half the training rows, which affects three small sets (airfoil and ctg at 800, asp at 400 and 800).

Full breakdowns: `results/study/breakdown.txt`, `breakdown2.txt`, `breakdown3.txt`.
