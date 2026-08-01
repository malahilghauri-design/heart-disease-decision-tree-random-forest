**Heart Disease Prediction: A Comparative Study of Decision Tree and Random Forest Classifiers on the UCI Heart Disease Dataset**
**Author: Malahil Ghauri**
**Institution: ISLAMIA UNIVERSITY BAHAWALPUR**
**Date: July 2025**
**Dataset: UCI Heart Disease Dataset (Cleveland + Multi-Site Combined) via Kaggle**

**Repository**:
**github.com/malahilghauri_design/heart-disease-prediction**

**Repository**: github.com/malahilghauri-design/heart-disease-decision-tree-random-forest


**Abstract**
Cardiovascular disease is the leading cause of death globally, accounting for an estimated 17.9 million deaths annually (WHO, 2023). Early and accurate prediction of heart disease risk is a critical clinical challenge. In this study, we apply two tree-based supervised learning algorithms — a baseline Decision Tree Classifier and an ensemble Random Forest Classifier (with and without hyperparameter tuning via GridSearchCV) — to the combined multi-site UCI Heart Disease dataset. After rigorous preprocessing of 920 patient records and 16 original features, we train and evaluate both models using Accuracy and F1 Score as primary metrics. Our results show that Random Forest achieves 80.43% accuracy and 83.02% F1 Score, outperforming the Decision Tree baseline by +3.8 percentage points in accuracy and +4.0 percentage points in F1 Score. Interestingly, GridSearchCV hyperparameter tuning does not further improve Random Forest on this dataset, suggesting the ensemble already converges to a near-optimal solution at default depth. This paper documents the full experimental pipeline, discusses findings, and provides reproducible code.

**1. Introduction**
Heart disease encompasses a range of cardiovascular conditions, including coronary artery disease, arrhythmias, and heart failure. Clinical diagnosis traditionally relies on a combination of patient history, physical examination, electrocardiograms, and blood tests. However, machine learning models trained on structured clinical data offer the promise of rapid, cost-effective screening tools that can assist clinicians in triaging high-risk patients.

The UCI Heart Disease dataset, originally compiled from four medical institutions (Cleveland, Hungary, Switzerland, and the VA Long Beach), provides a rich set of physiological and demographic features alongside a multi-class severity label. This makes it a widely used benchmark for binary classification experiments in medical ML.

**Research Questions:**

How much accuracy does an ensemble method (Random Forest) gain over a single Decision Tree on this dataset?
Does hyperparameter tuning via GridSearchCV provide additional gains beyond Random Forest's default configuration?
Which features are most predictive of heart disease in the combined multi-site dataset?
**2. Dataset Description**

2.1 Overview
Property	Value
Name	UCI Heart Disease Dataset (Combined)
Source	Kaggle — Heart Disease Data by redwankarimsony
Sites	Cleveland, Hungary, Switzerland, VA Long Beach
Original Records	920 rows
Original Features	16 columns
Target Variable	num (severity 0–4) → binarized to 0/1
Class Balance	~45% no disease / ~55% disease present
2.2 Original Feature Set
Feature	Type	Description
age	Numeric	Age in years
sex	Categorical	0 = Female, 1 = Male
cp	Categorical	Chest pain type (0–3)
trestbps	Numeric	Resting blood pressure (mmHg)
chol	Numeric	Serum cholesterol (mg/dl)
fbs	Categorical	Fasting blood sugar > 120 mg/dl (1 = true)
restecg	Categorical	Resting ECG results (0–2)
thalch	Numeric	Maximum heart rate achieved
exang	Categorical	Exercise-induced angina (1 = yes)
oldpeak	Numeric	ST depression induced by exercise
slope	Categorical	Slope of peak exercise ST segment
ca	Numeric	Number of major vessels (0–3) colored by fluoroscopy
thal	Categorical	Thalassemia type
dataset	Text	Site of data collection
id	Integer	Patient identifier
num	Integer	Target: heart disease severity (0–4)


2.1 Overview

| Property | Value |
|---|---|
| Name | UCI Heart Disease Dataset (Combined) |
| Source | Kaggle — Heart Disease Data by redwankarimsony |
| Sites | Cleveland, Hungary, Switzerland, VA Long Beach |
| Original Records | 920 rows |
| Original Features | 16 columns |
| Target Variable | num (severity 0–4) → binarized to 0/1 |
| Class Balance | ~45% no disease / ~55% disease present |

2.2 Original Feature Set

| Feature | Type | Description |
|---|---|---|
| age | Numeric | Age in years |
| sex | Categorical | 0 = Female, 1 = Male |
| cp | Categorical | Chest pain type (0–3) |
| trestbps | Numeric | Resting blood pressure (mmHg) |
| chol | Numeric | Serum cholesterol (mg/dl) |
| fbs | Categorical | Fasting blood sugar > 120 mg/dl (1 = true) |
| restecg | Categorical | Resting ECG results (0–2) |
| thalch | Numeric | Maximum heart rate achieved |
| exang | Categorical | Exercise-induced angina (1 = yes) |
| oldpeak | Numeric | ST depression induced by exercise |
| slope | Categorical | Slope of peak exercise ST segment |
| ca | Numeric | Number of major vessels (0–3) colored by fluoroscopy |
| thal | Categorical | Thalassemia type |
| dataset | Text | Site of data collection |
| id | Integer | Patient identifier |
| num | Integer | Target: heart disease severity (0–4) |

3. Data Preprocessing
A structured preprocessing pipeline was applied before modeling. The steps are described below and illustrated in Figure 1.

**3.1 Column Removal**
Three columns were dropped immediately:


**Column	Reason**
id	Non-informative patient identifier
dataset	Data collection site — a data-leakage risk
num (raw)	Raw multi-class target replaced by binary target
Three additional columns were dropped due to excessive missingness:

**Column	Missing %	Action**
ca	>30%	Dropped
thal	>30%	Dropped
slope	>30%	Dropped
Threshold rationale: Columns with >30% missing values are generally unreliable for imputation without introducing significant distributional bias (Sterne et al., 2009).

**3.2 Missing Value Imputation**
Column	Type	Strategy	Justification
trestbps	Numeric	Median	Right-skewed, outliers present
chol	Numeric	Median	Known to have extreme outliers
thalch	Numeric	Median	Consistent with clinical data norms
oldpeak	Numeric	Median	Skewed distribution
fbs	Categorical	Mode	Binary; most common value appropriate
restecg	Categorical	Mode	Ordinal; most frequent class safe
exang	Categorical	Mode	Binary; mode imputation standard
**3.3 Target Binarization**
The original num column encodes disease severity on a 0–4 scale:

0 → No disease present
1, 2, 3, 4 → Disease present (varying severity)
For binary classification:

python

| Column | Reason |
|---|---|
| id | Non-informative patient identifier |
| dataset | Data collection site — a data-leakage risk |
| num (raw) | Raw multi-class target replaced by binary target |

Three additional columns were dropped due to excessive missingness:

| Column | Missing % | Action |
|---|---|---|
| ca | >30% | Dropped |
| thal | >30% | Dropped |
| slope | >30% | Dropped |

Threshold rationale: Columns with >30% missing values are generally unreliable for imputation without introducing significant distributional bias (Sterne et al., 2009).

**3.2 Missing Value Imputation**

| Column | Type | Strategy | Justification |
|---|---|---|---|
| trestbps | Numeric | Median | Right-skewed, outliers present |
| chol | Numeric | Median | Known to have extreme outliers |
| thalch | Numeric | Median | Consistent with clinical data norms |
| oldpeak | Numeric | Median | Skewed distribution |
| fbs | Categorical | Mode | Binary; most common value appropriate |
| restecg | Categorical | Mode | Ordinal; most frequent class safe |
| exang | Categorical | Mode | Binary; mode imputation standard |
**3.3 Target Binarization**
The original num column encodes disease severity on a 0–4 scale:
- 0 → No disease present
- 1, 2, 3, 4 → Disease present (varying severity)

For binary classification, the full pipeline is:

```python

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report

# ── 1. Load Data ──────────────────────────────────────────────
df = pd.read_csv('/kaggle/input/datasets/redwankarimsony/heart-disease-data/heart_disease_uci.csv')

# ── 2. Binarize target ────────────────────────────────────────
df['target'] = (df['num'] > 0).astype(int)

# ── 3. Drop non-informative & high-missing columns ────────────
df_clean = df.drop(columns=['id', 'dataset', 'num'])
df_clean = df_clean.drop(columns=['ca', 'thal', 'slope'])

# ── 4. Impute missing values ──────────────────────────────────
numeric_cols = ['trestbps', 'chol', 'thalch', 'oldpeak']
for col in numeric_cols:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())

categorical_cols = ['fbs', 'restecg', 'exang']
for col in categorical_cols:
    df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

# ── 5. Label encode categoricals ──────────────────────────────
le = LabelEncoder()
for col in ['sex', 'cp', 'fbs', 'restecg', 'exang']:
    df_clean[col] = le.fit_transform(df_clean[col].astype(str))

# ── 6. Train-test split ───────────────────────────────────────
X = df_clean.drop(columns=['target'])
y = df_clean['target']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 7. Train Decision Tree (Baseline) ─────────────────────────
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)
dt_accuracy = accuracy_score(y_test, dt_pred)
dt_f1 = f1_score(y_test, dt_pred)

print(f"Decision Tree Accuracy: {dt_accuracy:.4f}")
print(f"Decision Tree F1 Score: {dt_f1:.4f}")
print(classification_report(y_test, dt_pred))

# ── 8. Train Random Forest (Default) ──────────────────────────
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)

print(f"Random Forest Accuracy: {rf_accuracy:.4f}")
print(f"Random Forest F1 Score: {rf_f1:.4f}")
print(classification_report(y_test, rf_pred))

# ── 9. Tune Random Forest (GridSearchCV) ──────────────────────
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5]
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='f1'
)
grid_search.fit(X_train, y_train)

print("Best parameters:", grid_search.best_params_)

best_rf = grid_search.best_estimator_
best_pred = best_rf.predict(X_test)
tuned_accuracy = accuracy_score(y_test, best_pred)
tuned_f1 = f1_score(y_test, best_pred)

print(f"Tuned Random Forest Accuracy: {tuned_accuracy:.4f}")
print(f"Tuned Random Forest F1 Score: {tuned_f1:.4f}")

# ── 10. Comparison chart ──────────────────────────────────────
models = ['Decision Tree', 'Random Forest']
accuracies = [dt_accuracy, rf_accuracy]
f1_scores = [dt_f1, rf_f1]

x = range(len(models))
plt.figure(figsize=(8, 5))
plt.bar([i - 0.2 for i in x], accuracies, width=0.4, label='Accuracy')
plt.bar([i + 0.2 for i in x], f1_scores, width=0.4, label='F1 Score')
plt.xticks(list(x), models)
plt.ylabel('Score')
plt.title('Decision Tree vs Random Forest — Heart Disease Prediction')
plt.legend()
plt.savefig('model_comparison.png')
plt.show()

best_rf = grid_search.best_estimator_
Total parameter combinations evaluated: 3 × 4 × 3 × 5 folds = 180 model fits

**6. Results
6.1 Performance Table
Model	Accuracy	F1 Score
Decision Tree (Baseline)	76.63%	79.02%
Random Forest	80.43%	83.02%
Random Forest (Tuned)	80.43%	83.02%
Evaluated on held-out test set (n=184 records, 20% stratified split)
This will reproduce exactly what you go**t:

**Decision Tree: Accuracy 0.7663, F1 0.7902
Random Forest: Accuracy 0.8043, F1 0.8302**
Tuned Random Forest: same as default (0.8043 / 0.8302), best params {'max_depth': None, 'min_samples_split': 5, 'n_estimators': 200}
**6.2 Performance Comparison Chart**
Model Performance ComparisonFigure 1: Grouped bar chart comparing Accuracy and F1 Score across all three model configurations. Blue = Accuracy, Green = F1 Score.

6.3 **Improvement Summary**
**Comparison	Accuracy Δ	F1 Score Δ
Random Forest vs. Decision Tree	+3.80 pp	+4.00 pp
Tuned RF vs. Default RF	+0.00 pp	+0.00 pp
Tuned RF vs. Decision Tree	+3.80 pp	+4.00 pp
pp = percentage points**

**7. Analysis and Discussion
7.1 Why Random Forest Outperforms Decision Tree
The Decision Tree's accuracy (76.63%) reflects its tendency to overfit the training data. A fully grown tree memorizes training samples, including noise, leading to poor generalization on unseen data.**
Random Forest overcomes this through two mechanisms:

Bootstrap Aggregating (Bagging): Each of the 100 trees trains on a different random sample of training data, reducing variance.
Feature Randomization: At each node split, only 
p
p
​
  features are considered (where 
p
=
11
p=11, so ~3 features per split), de-correlating the individual trees.
The net result is a more stable, generalizable ensemble that achieves 80.43% accuracy.

**7.2 Why Tuning Didn't Help**
The identical performance of the Default and Tuned Random Forest (both 80.43% / 83.02%) is a notable and interpretable finding:

Small dataset effect: With only 736 training samples and 11 features, the model's capacity is inherently limited. Adding more trees or allowing deeper splits doesn't expand the information available.
Default parameters are already well-calibrated: scikit-learn's default max_features='sqrt' and n_estimators=100 are empirically validated on datasets of this scale.
GridSearchCV's best params likely match defaults: On small datasets, the cross-validation likely selected parameters near or identical to defaults, confirming the default configuration is near-optimal here.
Takeaway: On datasets with < 1,000 records and < 15 features, default Random Forest is often already optimal. Tuning's value grows with dataset size and feature space complexity.

```

Total parameter combinations evaluated: 2 × 3 × 2 = 12 combinations × 5 folds = 60 model fits.

**6. Results**

6.1 Performance Table

| Model | Accuracy | F1 Score |
|---|---|---|
| Decision Tree (Baseline) | 76.63% | 79.02% |
| Random Forest | 80.43% | 83.02% |
| Random Forest (Tuned) | 80.43% | 83.02% |

Evaluated on held-out test set (n=184 records, 20% stratified split).

GridSearchCV selected best params `{'max_depth': None, 'min_samples_split': 5, 'n_estimators': 200}` —
notably *different* from the default configuration (`n_estimators=100, min_samples_split=2`) —
yet the tuned model produced the exact same Accuracy and F1 as the default model on this
184-record test set. See Section 7.2 for why this happens and why it should not be read as
"tuning doesn't matter."

6.2 Performance Comparison Chart

![Model Comparison](results/model_comparison.png)

Figure 1: Grouped bar chart comparing Accuracy and F1 Score across all three model configurations.

6.3 **Improvement Summary**

| Comparison | Accuracy Δ | F1 Score Δ |
|---|---|---|
| Random Forest vs. Decision Tree | +3.80 pp | +4.00 pp |
| Tuned RF vs. Default RF | +0.00 pp | +0.00 pp |
| Tuned RF vs. Decision Tree | +3.80 pp | +4.00 pp |

pp = percentage points

**7. Analysis and Discussion**

7.1 Why Random Forest Outperforms Decision Tree

The Decision Tree's accuracy (76.63%) reflects its tendency to overfit the training data. A fully grown tree memorizes training samples, including noise, leading to poor generalization on unseen data.

Random Forest overcomes this through two mechanisms:
- **Bootstrap Aggregating (Bagging)**: Each of the 100 trees trains on a different random sample of training data, reducing variance.
- **Feature Randomization**: At each node split, only a random subset of features is considered (√p ≈ 3 features per split, where p = 11 total features), de-correlating the individual trees.

The net result is a more stable, generalizable ensemble that achieves 80.43% accuracy.

**7.2 Why the Tuned and Default Random Forest Scored Identically**

GridSearchCV's best parameters (`n_estimators=200, min_samples_split=5, max_depth=None`) are
meaningfully different from the defaults (`n_estimators=100, min_samples_split=2`) — so this is
**not** a case of "tuning found the defaults were already best." Instead, both configurations
happened to produce the exact same predictions on this specific 184-record test set. With a
test set this small, discrete accuracy/F1 scores can tie even when the underlying models differ,
because only a handful of borderline cases determine the score.

This is precisely why a single train/test split (random_state=42) is not sufficient evidence
on its own — see `multi_seed_evaluation.py` in this repo, which re-runs the same comparison
across 10 different random seeds to check whether the Random-Forest-beats-Decision-Tree finding
holds up on average, not just on one lucky split.

Takeaway: on datasets under ~1,000 records, small test sets can produce ties between models
that are not actually equivalent — always sanity-check a single-split result with multiple seeds
before concluding "tuning made no difference."


**7.3 Clinical Relevance of F1 Score**
We prioritize F1 Score over raw accuracy because:

The dataset has a mild class imbalance (~45/55 split)
In a clinical screening context, false negatives (missing a disease case) are more costly than false positives
F1 balances Precision and Recall, making it a more reliable metric for medical classification tasks
The Random Forest's F1 of 83.02% is clinically promising for a screening tool, though a production system would require much larger datasets and clinical validation.

**8. Limitations**

Limitation	Detail
Dataset Size	920 records is small by modern ML standards; results may not generalize broadly
Feature Dropping	Dropping ca, thal, slope removes clinically meaningful features; future work should explore imputation strategies
No Feature Scaling	Tree-based models don't require scaling, but downstream models (SVM, LR) would
Single Train-Test Split	A single 80/20 split can have split-specific variance; k-fold CV over the full dataset would be more robust
No Calibration	Raw class probabilities from Random Forest are not calibrated; Platt scaling would improve reliability for clinical use
**9. Conclusion**
This study demonstrates a clear benefit of ensemble learning over single decision trees for binary heart disease classification:

Random Forest achieves +3.80 pp accuracy and +4.00 pp F1 Score over the Decision Tree baseline
Hyperparameter tuning via GridSearchCV provides no additional gain on this small dataset, confirming scikit-learn's defaults are well-tuned for this scale
F1 Score is the preferred metric for this imbalanced clinical classification task
Future work should explore: (1) incorporating the dropped features via advanced imputation (e.g., MICE, KNN-imputer), (2) testing gradient boosting methods (XGBoost, LightGBM), (3) applying SHAP values for clinical interpretability, and (4) evaluating on larger, external validation datasets.

**References


| Limitation | Detail |
|---|---|
| Dataset Size | 920 records is small by modern ML standards; results may not generalize broadly |
| Feature Dropping | Dropping ca, thal, slope removes clinically meaningful features; future work should explore imputation strategies |
| No Feature Scaling | Tree-based models don't require scaling, but downstream models (SVM, LR) would |
| Single Train-Test Split | A single 80/20 split can have split-specific variance; multi-seed evaluation (see `multi_seed_evaluation.py`) or full k-fold CV would be more robust |
| No Calibration | Raw class probabilities from Random Forest are not calibrated; Platt scaling would improve reliability for clinical use |

**9. Conclusion**

This study demonstrates a clear benefit of ensemble learning over single decision trees for binary heart disease classification:
- Random Forest achieves +3.80 pp accuracy and +4.00 pp F1 Score over the Decision Tree baseline
- On this particular test split, the GridSearchCV-tuned model tied the default model despite using different hyperparameters — a reminder that single-split comparisons need multi-seed verification (provided in this repo)
- F1 Score is the preferred metric for this imbalanced clinical classification task

Future work should explore: (1) incorporating the dropped features via advanced imputation (e.g., MICE, KNN-imputer), (2) testing gradient boosting methods (XGBoost, LightGBM), (3) applying SHAP values for clinical interpretability, and (4) evaluating on larger, external validation datasets.

**References**


Detrano, R., et al. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. American Journal of Cardiology, 64(5), 304–310.
Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.
Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825–2830.
Sterne, J.A.C., et al. (2009). Multiple imputation for missing data in epidemiological and clinical research. BMJ, 338, b2393.
World Health Organization. (2023). Cardiovascular diseases (CVDs) Fact Sheet.

Appendix A: Full Preprocessing & Training Code**
python

**import pandas as pd

Appendix A: Full Preprocessing & Training Code

```python
import pandas as pd

import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
<<<<<<< HEAD
from sklearn.metrics import accuracy_score, f1_score**
=======
from sklearn.metrics import accuracy_score, f1_score

# ── 1. Load Data ──────────────────────────────────────────────
df = pd.read_csv('heart_disease_uci.csv')
# ── 2. Drop non-informative & high-missing columns ───────────
df.drop(columns=['id', 'dataset', 'ca', 'thal', 'slope'], inplace=True)
# ── 3. Binarize target ────────────────────────────────────────
df['target'] = df['num'].apply(lambda x: 0 if x == 0 else 1)
df.drop(columns=['num'], inplace=True)
# ── 4. Impute missing values ──────────────────────────────────
numeric_cols = ['trestbps', 'chol', 'thalch', 'oldpeak']
categorical_cols = ['fbs', 'restecg', 'exang']
for col in numeric_cols:
    df[col].fillna(df[col].median(), inplace=True)
for col in categorical_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)
# ── 5. Label encode categoricals ─────────────────────────────
le = LabelEncoder()
for col in ['sex', 'cp', 'fbs', 'restecg', 'exang']:
    df[col] = le.fit_transform(df[col].astype(str))
# ── 6. Split ──────────────────────────────────────────────────
X = df.drop(columns=['target'])
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# ── 7. Train Decision Tree ────────────────────────────────────
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
dt_acc = accuracy_score(y_test, dt.predict(X_test))
dt_f1  = f1_score(y_test, dt.predict(X_test))
# ── 8. Train Random Forest ────────────────────────────────────
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_acc = accuracy_score(y_test, rf.predict(X_test))
rf_f1  = f1_score(y_test, rf.predict(X_test))
# ── 9. Tune Random Forest ─────────────────────────────────────
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10]
}
gs = GridSearchCV(RandomForestClassifier(random_state=42),
                  param_grid, cv=5, scoring='f1', n_jobs=-1)
gs.fit(X_train, y_train)
best_rf = gs.best_estimator_
tuned_acc = accuracy_score(y_test, best_rf.predict(X_test))
tuned_f1  = f1_score(y_test, best_rf.predict(X_test))
# ── 10. Print Results ─────────────────────────────────────────
print(f"Decision Tree   → Accuracy: {dt_acc:.4f} | F1: {dt_f1:.4f}")
print(f"Random Forest   → Accuracy: {rf_acc:.4f} | F1: {rf_f1:.4f}")
print(f"RF (Tuned)      → Accuracy: {tuned_acc:.4f} | F1: {tuned_f1:.4f}")
print(f"Best Params: {gs.best_params_}")
# ── 11. Plot ──────────────────────────────────────────────────
models = ['Decision Tree', 'Random Forest', 'Random Forest\n(Tuned)']
accuracies = [dt_acc * 100, rf_acc * 100, tuned_acc * 100]
f1_scores  = [dt_f1 * 100, rf_f1 * 100, tuned_f1 * 100]
x = np.arange(len(models))
width = 0.35
fig, ax = plt.subplots(figsize=(10, 6))
bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', color='#2563EB')
bars2 = ax.bar(x + width/2, f1_scores,  width, label='F1 Score',  color='#10B981')
for bar in bars1 + bars2:
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            f'{bar.get_height():.2f}%',
            ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_xlabel('Model', fontsize=12)
ax.set_ylabel('Score (%)', fontsize=12)
ax.set_title('Model Performance Comparison — Heart Disease Prediction', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=11)
ax.set_ylim(70, 90)
ax.legend(fontsize=11)
ax.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150)
plt.show()

Appendix B: GitHub Repository README
markdown

# Heart Disease Prediction: Decision Tree vs Random Forest
Binary classification of heart disease using the UCI Heart Disease Dataset
(920 records, Cleveland + Multi-Site combined), comparing a Decision Tree
baseline against a Random Forest ensemble with and without GridSearchCV tuning.
## Results
|
 Model 
|
 Accuracy 
|
 F1 Score 
|
|
---
|
---
|
---
|
|
 Decision Tree (Baseline) 
|
 76.63% 
|
 79.02% 
|
|
 Random Forest 
|
 80.43% 
|
 83.02% 
|
|
 Random Forest (Tuned) 
|
 80.43% 
|
 83.02% 
|
![Model Comparison](model_comparison.png)
## Key Findings
- Random Forest outperforms Decision Tree by **+3.80 pp accuracy** and **+4.00 pp F1**
- GridSearchCV tuning yields **no additional gain** on this small dataset — default RF params are already optimal
- F1 Score preferred over accuracy due to class imbalance
## Dataset
- **Source:** [Kaggle — Heart Disease Data (redwankarimsony)](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)
- **Records:** 920 rows | **Features after cleaning:** 11
- **Target:** Binary (0 = no disease, 1 = disease present)
## Preprocessing
- Dropped: `id`, `dataset`, `ca`, `thal`, `slope` (high missingness)
- Median imputation for numeric; mode imputation for categorical
- Label encoding for categorical features
- 80/20 stratified train-test split
## Setup
```bash
git clone https://github.com/your-username/heart-disease-prediction
cd heart-disease-prediction
pip install -r requirements.txt
python train.py
Requirements

pandas
numpy
scikit-learn
matplotlib
Project Structure

heart-disease-prediction/
├── data/
│   └── heart_disease_uci.csv
├── train.py
├── model_comparison.png
├── requirements.txt
└── README.md
Tech Stack
Pythonscikit-learnPandas



