# Devpost description — Heart Disease Risk Check (paste into Devpost)

Title: Heart Disease Risk Check: Decision Tree vs Random Forest vs Gradient Boosting
Tagline: A Random Forest screening aid for heart disease risk, evaluated
on 920 patients across 10 random seeds.

---

## The problem

Heart disease is the world's leading cause of death, and it is often
caught late. In Pakistan, where this project was built, a full cardiac
workup is expensive and far from many communities — but the 10 basic
measurements used here (age, blood pressure, cholesterol, ECG, exercise
response) are already taken in any basic clinic. The people with this
problem are patients with undiagnosed heart disease and the clinicians
who see them first, often without a cardiologist nearby.

## What we built

A working screening aid: a small web app where a clinician enters 10
routine measurements and gets a risk estimate — higher or lower risk,
with a probability and a plain-language explanation of the three
measurements that drove the result. Behind it is a Random Forest
classifier (100 trees) trained on the UCI Heart Disease dataset
(920 patients from four hospitals), compared against a Decision Tree
baseline and a Gradient Boosting model (200 trees, learning rate 0.1,
max depth 3). The app serves the exact model that was evaluated — it is
not a mockup, and it runs with one command.

## Method

- Data: UCI Heart Disease, 920 records (Cleveland 303, Hungarian 294,
  Switzerland 123, Long Beach VA 200). Columns with excessive missing
  values (ca, thal, slope) dropped; remaining missing values filled
  with the median (numeric) or mode (categorical); categorical
  variables label-encoded; the 5-level severity score binarised
  (0 = no disease, 1 = disease).
- Split: 80/20 stratified train/test, seed 42 (736 train, 184 test).
- Models: Decision Tree baseline; Random Forest, 100 trees; tuned
  Random Forest via GridSearchCV (5-fold CV, F1 scoring); Gradient
  Boosting, 200 trees, learning rate 0.1, max depth 3.
- Demo: Flask app serving the evaluated seed-42 Random Forest,
  with the model's feature importances shown as the explanation.

## Evaluation

Metric: accuracy, F1, ROC-AUC, sensitivity (share of diseased
patients flagged) and specificity (share of healthy patients
cleared) on a held-out test set, with confusion matrices, plus a
10-seed robustness check (seeds 0–9) reporting mean and standard
deviation. The test set was never used for training or tuning.

Measurement method: `python evaluate.py` reproduces everything from
the public UCI archive — it rebuilds the dataset (`build_data.py`),
runs the single 80/20 split (seed 42) and the 10-seed check, and
writes `results/results.csv` and `results/multi_seed_results.csv`.
Anyone can rerun it with `pip install -r requirements.txt` and
`python evaluate.py`.

Measured results (scikit-learn 1.9.1, Python 3.12.3, 3 December 2026):

Single split, seed 42, 184 held-out patients (102 diseased, 82 healthy):

| Model | Accuracy | F1 | ROC-AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Decision Tree | 77.2% | 79.6% | 0.768 | 80.4% | 73.2% |
| Random Forest | 79.9% | 82.3% | 0.902 | 84.3% | 74.4% |
| Random Forest (tuned) | 80.4% | 82.9% | 0.908 | 85.3% | 74.4% |
| Gradient Boosting | 82.6% | 84.5% | 0.892 | 85.3% | 79.3% |

Ten seeds (0–9), mean ± std:

| Model | Accuracy | F1 | ROC-AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Decision Tree | 72.6% ± 5.4% | 74.9% ± 5.7% | 0.723 ± 0.051 | 74.7% ± 8.5% | 69.9% ± 4.6% |
| Random Forest | 78.4% ± 1.6% | 81.0% ± 1.4% | 0.867 ± 0.021 | 82.9% ± 2.2% | 72.8% ± 3.6% |
| Gradient Boosting | 78.8% ± 1.8% | 81.0% ± 1.5% | 0.857 ± 0.020 | 81.6% ± 2.4% | 75.2% ± 3.9% |

What this means: Random Forest beats the single tree and is far more
stable across splits (accuracy std 1.6% vs 5.4%). Gradient Boosting
won the single split (82.6% accuracy, 84.5% F1) but only tied Random
Forest across 10 seeds (accuracy +0.33 points, F1 −0.03 points: 80.97%
vs 81.00%), so the app serves the Random Forest. The served model
missed 16 of 102 diseased patients on the held-out set (sensitivity
84.3%) — false reassurance is the most dangerous failure. The result
stops being useful outside the population it was trained on — 920
patients from four hospitals in the 1980s — and accuracy near 80%
means about 1 in 5 predictions is wrong, so this is a triage aid,
not a diagnosis.

## Who benefits, and who could be harmed

Who benefits: patients whose risk is flagged early and get referred
for proper testing; clinicians in low-resource settings who get a
second opinion from data they already collect; students learning how
model evaluation, not just accuracy on one split, decides whether a
clinical model is trustworthy.

Who could be harmed: a patient who is wrongly reassured by a "lower
risk" result and skips care they needed — the model is wrong about
1 in 5 times, and false reassurance is the most dangerous failure.
A patient wrongly flagged "higher risk" could face anxiety and
unnecessary tests. The model was never validated on Pakistani or
modern patients, so its error rate on a new population is unknown.
That is why the app states on every result that it is not a diagnosis
and that a higher-risk result means "get checked", nothing more.

## Limitations

- Trained on 1980s data from four hospitals; not validated on modern
  or Pakistani patients.
- About 1 in 5 predictions is wrong; no calibration or confidence
  intervals yet.
- The served model missed 16 of 102 diseased patients on the held-out
  set (sensitivity 84.3%), so a lower-risk result can falsely reassure.
- Three informative columns (ca, thal, slope) were dropped because
  most values are missing.
- The demo model was trained on 736 patients only (the 80% train
  split); the 184 test patients were held out for evaluation.
- No fairness check across sex or age groups yet.

## What I would do with another month

- Validate on a recent, larger dataset and report accuracy separately
  for men/women and age groups.
- Add probability calibration and show a confidence range instead of
  a single number.
- Train the deployed model on all 920 patients after evaluation, and
  test whether keeping the dropped columns (with proper imputation)
  helps.
- Put the app behind a proper deployment with a clinician feedback
  loop, so wrong predictions can be reported and tracked.

## Attribution

- Dataset: UCI Heart Disease dataset (Detrano et al., 1989),
  UCI Machine Learning Repository,
  https://archive.ics.uci.edu/dataset/45/heart+disease
  (also mirrored on Kaggle as redwankarimsony/heart-disease-data).
- Models and evaluation: scikit-learn (Pedregosa et al., 2011).
- Random Forest method: Breiman (2001).
- Gradient Boosting method: Friedman (2001).
- Demo app: Flask. All code in this repository is the author's own
  work except the libraries above; no other code was reused.
- The original single-split analysis and notebook are the author's
  own earlier work in this same repository.
