# Claims Ledger: Heart Disease Risk Check

Comparison run 12 December 2026 with
`python3 scripts/run_comparison.py`, scikit-learn 1.10.0. Earlier
stored tables from 3 December 2026 used scikit-learn 1.9.1 and differ
in the second decimal in places. The numbers below are the
12 December run.

| Claim | Evidence | Status |
| --- | --- | --- |
| 920 patients, 10 features, 184 held out per split | `results/comparison.json` | supported |
| B0 Decision Tree 10-seed accuracy 72.55%, std 5.35 | `results/comparison.json`, `results/comparison.csv` | supported |
| P1 Random Forest 10-seed accuracy 78.42%, std 1.64 | `results/comparison.json`, `results/comparison.csv` | supported |
| P2 Gradient Boosting 10-seed accuracy 78.70%, std 1.68 | `results/comparison.json`, `results/comparison.csv` | supported |
| Seed 42 accuracies: DT 77.17%, RF 79.89%, tuned RF 80.43%, GB 82.61% | `results/comparison.json` | supported |
| Tuned Random Forest best parameters: 200 trees, no depth limit, min_samples_split 5 | `results/comparison.json` | supported |
| Accuracy on modern or Pakistani patients | no such validation data | not claimed |
| Clinical diagnosis | screening aid only, stated in README | not claimed |
