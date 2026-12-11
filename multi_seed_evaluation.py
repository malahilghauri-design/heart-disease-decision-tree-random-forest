"""
multi_seed_evaluation.py
-------------------------
Runs the SAME preprocessing + Decision Tree / Random Forest pipeline as
notebook.ipynb, but across 10 different random seeds instead of just one
(random_state=42). This checks whether the "Random Forest beats Decision
Tree" finding holds up in general, or whether it was a lucky split.

Run this INSIDE your Kaggle notebook (same environment where you loaded
heart_disease_uci.csv), by pasting it into a new cell after your data
cleaning steps - or as a standalone script if you download the CSV locally.

Output: results/multi_seed_results.csv + results/multi_seed_summary.png
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

# ── 1. Load & clean data (same steps as notebook.ipynb) ───────────────
df = pd.read_csv('/kaggle/input/datasets/redwankarimsony/heart-disease-data/heart_disease_uci.csv')

df['target'] = (df['num'] > 0).astype(int)
df_clean = df.drop(columns=['id', 'dataset', 'num'])
df_clean = df_clean.drop(columns=['ca', 'thal', 'slope'])

numeric_cols = ['trestbps', 'chol', 'thalch', 'oldpeak']
for col in numeric_cols:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())

categorical_cols = ['fbs', 'restecg', 'exang']
for col in categorical_cols:
    df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

le = LabelEncoder()
for col in ['sex', 'cp', 'fbs', 'restecg', 'exang']:
    df_clean[col] = le.fit_transform(df_clean[col].astype(str))

X = df_clean.drop(columns=['target'])
y = df_clean['target']

# ── 2. Run across 10 different seeds ───────────────────────────────────
SEEDS = list(range(10))  # 0,1,2,...,9  (instead of only 42)
rows = []

for seed in SEEDS:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    dt = DecisionTreeClassifier(random_state=seed)
    dt.fit(X_train, y_train)
    dt_pred = dt.predict(X_test)

    rf = RandomForestClassifier(n_estimators=100, random_state=seed)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    rows.append({
        'seed': seed,
        'dt_accuracy': accuracy_score(y_test, dt_pred),
        'dt_f1': f1_score(y_test, dt_pred),
        'rf_accuracy': accuracy_score(y_test, rf_pred),
        'rf_f1': f1_score(y_test, rf_pred),
    })

results = pd.DataFrame(rows)
results.to_csv('results/multi_seed_results.csv', index=False)

# ── 3. Summary: mean ± std across seeds ────────────────────────────────
summary = pd.DataFrame({
    'Model': ['Decision Tree', 'Random Forest'],
    'Accuracy (mean)': [results['dt_accuracy'].mean(), results['rf_accuracy'].mean()],
    'Accuracy (std)': [results['dt_accuracy'].std(), results['rf_accuracy'].std()],
    'F1 (mean)': [results['dt_f1'].mean(), results['rf_f1'].mean()],
    'F1 (std)': [results['dt_f1'].std(), results['rf_f1'].std()],
})
print(summary.round(4))

# ── 4. Plot with error bars ─────────────────────────────────────────────
models = ['Decision Tree', 'Random Forest']
acc_means = [results['dt_accuracy'].mean(), results['rf_accuracy'].mean()]
acc_stds = [results['dt_accuracy'].std(), results['rf_accuracy'].std()]

plt.figure(figsize=(6, 4))
plt.bar(models, acc_means, yerr=acc_stds, capsize=8, color=['#888888', '#2b6cb0'])
plt.ylabel('Accuracy')
plt.title(f'Accuracy Across {len(SEEDS)} Random Seeds\n(mean ± std)')
plt.ylim(0.6, 0.9)
plt.tight_layout()
plt.savefig('results/multi_seed_summary.png', dpi=150)
print("\nSaved results/multi_seed_results.csv and results/multi_seed_summary.png")
