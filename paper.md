# Heart Disease Prediction: A Comparative Study of Decision Tree, Random Forest and Gradient Boosting Classifiers on the UCI Heart Disease Dataset

**Author:** Malahil Ghauri, The Islamia University of Bahawalpur

**Dataset:** UCI Heart Disease Dataset (920 patients, Cleveland, Hungarian, Switzerland and Long Beach VA combined)

**Code:** https://github.com/malahilghauri-design/heart-disease-decision-tree-random-forest

**Note on numbers.** This write-up reports the rerun in this repo (`evaluate.py`, scikit-learn 1.9.1), not the original Kaggle run. The original run reported a Decision Tree accuracy of 76.63% and a Random Forest accuracy of 80.43%. The rerun gives 77.17% and 79.89% on the same 920 patients; the small shift comes from the scikit-learn version. The conclusion is unchanged. A full account of the earlier numbers is in `README.md`.

## Abstract

Cardiovascular disease is a leading cause of death worldwide, and early risk prediction can help people get checked sooner. This study compares three tree-based classifiers on the combined multi-site UCI Heart Disease dataset (920 patients): a Decision Tree baseline, a Random Forest ensemble (default and tuned), and a Gradient Boosting classifier. After preprocessing, the models were evaluated on a single stratified 80/20 split (seed 42, 184 held-out patients) and across 10 random seeds. On the single split, Gradient Boosting scored best (82.61% accuracy, 84.47% F1). Across 10 seeds, Gradient Boosting and Random Forest tied (78.91% vs 78.75% accuracy; 81.06% vs 81.23% F1), so the steadier Random Forest is the model served in the demo app. Chest pain type, cholesterol and maximum heart rate were the most important features. The work is a screening aid, not a diagnosis: the served model missed 16 of 102 diseased patients on the held-out set.

## 1. Introduction

Heart disease covers coronary artery disease, arrhythmias and heart failure. Diagnosis normally relies on patient history, examination, electrocardiograms and blood tests. Machine learning on routine clinical measurements offers a fast, low-cost screening step that can flag high-risk people for proper testing.

This study asks three questions:

1. How much accuracy does an ensemble method (Random Forest) gain over a single Decision Tree on this dataset?
2. Does hyperparameter tuning improve Random Forest further?
3. Does Gradient Boosting beat Random Forest, and if so, is the lead stable across data splits?

The UCI Heart Disease dataset, collected from four hospitals, is a standard benchmark for binary classification in medical machine learning, which makes the results easy to compare with other work.

## 2. Dataset

The dataset combines four sources: Cleveland, Hungarian, Switzerland and Long Beach VA. It has 920 rows and 16 columns. The target column `num` records disease severity on a 0 to 4 scale and was binarised to 0 (no disease, 411 patients) and 1 (disease present, 509 patients).

| Column | Type | Meaning |
|---|---|---|
| age | Numeric | Age in years |
| sex | Categorical | Sex |
| cp | Categorical | Chest pain type (0 to 3) |
| trestbps | Numeric | Resting blood pressure (mm Hg) |
| chol | Numeric | Serum cholesterol (mg/dl) |
| fbs | Categorical | Fasting blood sugar above 120 mg/dl |
| restecg | Categorical | Resting ECG result (0 to 2) |
| thalch | Numeric | Maximum heart rate achieved |
| exang | Categorical | Exercise induced angina |
| oldpeak | Numeric | ST depression induced by exercise |
| slope | Numeric | Slope of the peak exercise ST segment |
| ca | Numeric | Number of major vessels coloured by fluoroscopy (0 to 3) |
| thal | Categorical | Thalassemia status |
| dataset | Categorical | Collection site (a data leakage risk, dropped) |
| id | Numeric | Patient identifier (dropped) |
| num | Integer | Target: disease severity (0 to 4) |

Source: UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/45/heart+disease (Detrano et al., 1989). The file `data/heart_disease_uci.csv` in this repo was rebuilt from the UCI archive by `build_data.py`; it is the same 920 patients, same columns and same missing-value pattern as the Kaggle copy at https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data.

## 3. Method

### 3.1 Preprocessing

1. Dropped `id` and `dataset` (identifiers, not clinical measurements).
2. Dropped `ca`, `thal` and `slope`, which are missing for most patients.
3. Filled remaining missing values with the median (numeric columns) and the mode (categorical columns). Since 9 Dec 2026 the medians, modes and label encoding are fitted on the training split only, inside each split, and then applied to the test split. Earlier versions fitted them on all 920 patients before the split, which leaked a little test information into training. Section 4 reports the leak-free re-run of 11 Dec 2026 (see the note at the start of Section 4).
4. Label encoded the categorical columns (`sex`, `cp`, `fbs`, `restecg`, `exang`).
5. Binarised the target: `num` 0 stays 0, `num` 1 to 4 becomes 1.
6. Kept 10 features for modelling.

### 3.2 Models

- **Decision Tree** (baseline), default settings, `random_state=42`.
- **Random Forest**, 100 trees, `random_state=42`.
- **Random Forest (Tuned)**, GridSearchCV over `n_estimators` [100, 200], `max_depth` [5, 10, None] and `min_samples_split` [2, 5], 5-fold cross-validation, scored on F1. Best params: 200 trees, no max depth, `min_samples_split` 5.
- **Gradient Boosting**, 200 trees, learning rate 0.1, max depth 3, `random_state=42`.

### 3.3 Evaluation

Single stratified 80/20 split (seed 42, 184 held-out patients: 102 diseased, 82 healthy), reporting accuracy, F1, ROC-AUC, sensitivity (share of diseased patients flagged) and specificity (share of healthy patients cleared), plus the confusion matrix, Brier score and log loss. Then a 10-seed robustness check (seeds 0 to 9, same pipeline) reporting mean and standard deviation for each metric. The full evaluation is `evaluate.py`; it writes `results/results.csv`, `results/multi_seed_results.csv`, `results/multi_seed_summary.png`, `results/paired_tests.csv`, `results/calibration.csv`, `results/thresholds.csv`, `results/heldout_predictions.csv` and `results/error_analysis.csv`, and saves the served model to `model.pkl`.

The served model is chosen by a fixed rule in `evaluate.py`: Gradient Boosting replaces Random Forest only if it beats it on both accuracy and F1 in the 10-seed means. Otherwise Random Forest stays, so the app serves exactly the model whose numbers are reported here.

## 4. Results

**Status 11 Dec 2026: leak-free re-run done.** The tables in 4.1 and
4.2 are from the corrected evaluation run on 11 Dec 2026, with
preprocessing fitted on the training split only. The single-split
numbers did not change from the pre-fix run. The 10-seed means moved
slightly (Random Forest accuracy 78.42% to 78.75%, Gradient Boosting
78.64% to 78.91%) and the conclusion is unchanged. Calibration,
threshold and error-analysis numbers from the same run are in 4.5.

### 4.1 Single split (seed 42, 184 held-out patients)

| Model | Accuracy | F1 | ROC-AUC | Sensitivity | Specificity | Confusion (TN / FP / FN / TP) |
|---|---|---|---|---|---|---|
| Decision Tree | 77.17% | 79.61% | 0.768 | 80.39% | 73.17% | 60 / 22 / 20 / 82 |
| Random Forest | 79.89% | 82.30% | 0.902 | 84.31% | 74.39% | 61 / 21 / 16 / 86 |
| Random Forest (Tuned) | 80.43% | 82.86% | 0.908 | 85.29% | 74.39% | 61 / 21 / 15 / 87 |
| Gradient Boosting | 82.61% | 84.47% | 0.892 | 85.29% | 79.27% | 65 / 17 / 15 / 87 |

### 4.2 Ten-seed robustness check (seeds 0 to 9, mean and std)

| Model | Accuracy | F1 | ROC-AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Decision Tree | 72.55% ± 4.73% | 74.78% ± 5.08% | 0.724 ± 0.045 | 73.92% ± 7.31% | 70.85% ± 4.08% |
| Random Forest | 78.75% ± 1.48% | 81.23% ± 1.28% | 0.867 ± 0.022 | 82.94% ± 1.86% | 73.54% ± 2.88% |
| Gradient Boosting | 78.91% ± 1.33% | 81.06% ± 1.26% | 0.859 ± 0.016 | 81.47% ± 2.67% | 75.73% ± 3.42% |

Measured on 11 December 2026 in the leak-free re-run (Python 3.12, scikit-learn 1.9.1). Against the pre-fix numbers, the 10-seed accuracy means moved from 78.42% to 78.75% (Random Forest) and 78.64% to 78.91% (Gradient Boosting); the values above are the leak-free ones.

![Accuracy across 10 seeds](results/multi_seed_summary.png)

![Single-split accuracy, F1 and ROC-AUC](results/single_split.png)

### 4.3 Feature importances (served Random Forest)

| Feature | Importance |
|---|---|
| Chest pain type (cp) | 16.5% |
| Cholesterol (chol) | 16.5% |
| Maximum heart rate (thalch) | 15.2% |
| Age | 13.9% |
| ST depression (oldpeak) | 11.9% |
| Resting blood pressure (trestbps) | 9.0% |
| Exercise induced angina (exang) | 7.9% |
| Sex | 4.1% |
| Resting ECG (restecg) | 3.3% |
| Fasting blood sugar (fbs) | 1.7% |

![Feature importances of the served Random Forest](results/feature_importances.png)

### 4.4 Significance tests (paired t-tests, 10 seeds, leak-free run)

| Comparison | Mean difference | 95% CI | t (df 9) | p |
|---|---|---|---|---|
| GB minus RF, accuracy | +0.16 points | -1.57 to +1.89 points | 0.21 | 0.84 |
| GB minus RF, F1 | -0.16 points | -1.73 to +1.40 points | -0.24 | 0.82 |
| RF minus DT, accuracy | +6.20 points | +2.94 to +9.45 points | 4.30 | 0.002 |
| RF minus DT, F1 | +6.45 points | +2.95 to +9.94 points | 4.17 | 0.002 |

The GB vs RF tie is not significant: the 0.16 point accuracy gap is
far smaller than its confidence interval, and the interval covers zero
comfortably. The RF vs Decision Tree lead is significant on both
accuracy and F1. These tests are recomputed by `evaluate.py` from the
leak-free run and written to `results/paired_tests.csv`, with a
McNemar test for RF vs GB on the single split (RF correct and GB wrong
on 6 patients, RF wrong and GB correct on 11, chi2 0.94, p 0.33, also
not significant). Per-patient paired predictions are saved in
`results/heldout_predictions.csv`.

### 4.5 Calibration, threshold and error analysis

Measured in the leak-free run of 11 Dec 2026. Served Random Forest on
the held-out split: Brier score 0.1250, log loss 0.3919 (Gradient
Boosting: 0.1273 and 0.4290). Reliability bins are in
`results/calibration.csv`; calibration is reasonable at the extremes
and noisier in the middle bins, which hold only 12 to 15 patients
each. Threshold sweep in `results/thresholds.csv`: at threshold 0.4,
accuracy 82.07%, sensitivity 94.12%, specificity 67.07%; sensitivity
at 90% specificity is 75.49% (threshold 0.69, specificity 91.46%).
The app still uses the fixed 0.5 threshold. Error analysis in
`results/error_analysis.csv`: 13 of the 16 false negatives are mild
disease (severity level 1), and accuracy varies by site (Switzerland
92.9% on 28 patients, VA Long Beach 75.7% on 37), so site shift is a
real risk for this model.

## 5. Discussion

**Random Forest beats the Decision Tree and is far more stable.** On the single split it gained 2.72 points of accuracy and 2.69 points of F1, and across 10 seeds its accuracy standard deviation was 1.48% against the tree's 4.73%. Bagging and feature randomisation reduce variance, which is exactly what a small clinical dataset needs.

**Tuning helped a little, not a lot.** The tuned Random Forest (200 trees, no max depth, `min_samples_split` 5) scored 80.43% accuracy against 79.89% for the default 100-tree model on the single split, a gain of 0.54 points. Tuning is worth doing, but the default ensemble was already close to its best on 736 training patients.

**Gradient Boosting won the single split but tied across seeds.** It had the best single-split accuracy (82.61%), F1 (84.47%) and specificity (79.27%). Across 10 seeds it led Random Forest on accuracy by only 0.16 points (78.91% vs 78.75%) and trailed on F1 by 0.16 points (81.06% vs 81.23%). A paired t-test confirms the tie is not significant (accuracy p 0.84, F1 p 0.82). Because it did not beat Random Forest on both, the fixed serving rule keeps Random Forest as the served model. Random Forest also kept the best 10-seed ROC-AUC (0.867 vs 0.859) and sensitivity (82.94% vs 81.47%).

**The clinical reading matters more than the headline accuracy.** The served model missed 16 of 102 diseased patients (sensitivity 84.31%) and falsely flagged 21 of 82 healthy patients (specificity 74.39%). A missed case is the more dangerous error, which is why the demo app states on every result that it is not a diagnosis.

## 6. Limitations

- The model was trained on 920 patients from four hospitals in the 1980s. It has not been validated on modern patients or on Pakistani patients, so its accuracy on a new population is unknown.
- Accuracy near 80% means about 1 in 5 predictions is wrong. This is a screening aid, not a diagnosis.
- Three informative columns (`ca`, `thal`, `slope`) were dropped because most of their values are missing; a model that could use them might do better.
- The demo app uses the seed-42 model trained on 736 patients. A model trained on all 920 patients would use more data.
- Preprocessing is fitted on the training split only (leak fix 9 Dec 2026, leak-free re-run 11 Dec 2026). The 10-seed means moved slightly from the pre-fix numbers; the single-split numbers and the conclusion did not change.
- The app explanation is per-patient by perturbation, which is an approximation, not an exact decomposition of the model output.
- The 10-seed Gradient Boosting numbers shifted slightly between two runs in different environments (see Section 4.2), so small differences in the second decimal should not be over-read.

## 7. Conclusion

On the UCI Heart Disease dataset, the Random Forest ensemble clearly beats a single Decision Tree and is far more stable across data splits. Tuning adds a small gain. Gradient Boosting looks best on a single split but does not hold its lead across 10 seeds, so Random Forest is the model served in the app. The most predictive measurements are chest pain type, cholesterol and maximum heart rate. With accuracy near 80% and 16 missed cases in 102 diseased patients, the result is useful only as a screening aid that sends people to a doctor, never as a diagnosis.

## 8. How to reproduce

```bash
pip install -r requirements.txt
python build_data.py    # rebuilds data/heart_disease_uci.csv from the UCI archive
python evaluate.py      # single split + 10-seed check; writes results/ and model.pkl
python -m pytest tests/ -q
python app.py           # demo app on http://127.0.0.1:5000
```

The served model file `model.pkl` has md5 `fe916636408f634c028df87d6e598e5b`. Rerunning `evaluate.py` in the pinned environment reproduces it byte for byte. That md5 is for the pre-fix model; after the leak-free re-run the file will change, and the new md5 must be recorded from the actual re-run output, not guessed.

The original Kaggle pipeline is kept for reference as `notebookd680b1b91c.ipynb` and `multi_seed_evaluation.py`. They report the original Kaggle numbers, which differ slightly from the rerun above; the rerun numbers are the ones this paper and the README report.

## References

- Detrano, R., et al. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *American Journal of Cardiology*, 64(5), 304-310. Dataset: https://archive.ics.uci.edu/dataset/45/heart+disease
- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5-32. https://doi.org/10.1023/A:1010933404324
- Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 1189-1232. https://doi.org/10.1214/aos/1013203451
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830. https://jmlr.csail.mit.edu/papers/v12/pedregosa11a.html
