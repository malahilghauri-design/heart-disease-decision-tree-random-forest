"""evaluate.py — reproduce the repo's evaluation on the local dataset.

Same preprocessing, models and splits as notebookd680b1b91c.ipynb and
multi_seed_evaluation.py, but reading data/heart_disease_uci.csv
(rebuilt from the UCI archive, see build_data.py) instead of the Kaggle
input path, so it runs anywhere without a Kaggle login.

What it does:
  1. Single 80/20 stratified split, random_state=42:
     Decision Tree, Random Forest (100 trees), tuned Random Forest
     (GridSearchCV over the notebook's grid), Gradient Boosting
     (200 trees, lr 0.1, depth 3) -> results/results.csv
  2. 10-seed robustness check (seeds 0-9), same pipeline:
     -> results/multi_seed_results.csv and results/multi_seed_summary.png
  3. Saves the evaluated seed-42 model to model.pkl for the demo app.
     Gradient Boosting replaces Random Forest as the served model only
     if it beats it on BOTH accuracy and F1 in the 10-seed means;
     otherwise Random Forest stays. The app therefore serves exactly
     the model whose numbers are reported here, not a retrained one.

Run: python3 evaluate.py
Outputs are printed and written under results/.
"""
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

GB_SETTINGS = {"n_estimators": 200, "learning_rate": 0.1, "max_depth": 3}
GB_LABEL = "Gradient Boosting (200 trees, lr 0.1, depth 3)"

# ── 1. Load & clean (same steps as the notebook) ────────────────────────
df = pd.read_csv("data/heart_disease_uci.csv")

df["target"] = (df["num"] > 0).astype(int)
df_clean = df.drop(columns=["id", "dataset", "num"])
df_clean = df_clean.drop(columns=["ca", "thal", "slope"])

numeric_cols = ["trestbps", "chol", "thalch", "oldpeak"]
for col in numeric_cols:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())

categorical_cols = ["fbs", "restecg", "exang"]
for col in categorical_cols:
    df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

le = LabelEncoder()
for col in ["sex", "cp", "fbs", "restecg", "exang"]:
    df_clean[col] = le.fit_transform(df_clean[col].astype(str))

X = df_clean.drop(columns=["target"])
y = df_clean["target"]
FEATURES = list(X.columns)

print(f"rows: {len(df)}  features: {FEATURES}")
print(f"target distribution: {y.value_counts().to_dict()}")


def clinical_metrics(y_true, y_pred, y_proba):
    """Accuracy, F1, ROC-AUC, sensitivity (recall, disease class),
    specificity (recall, no-disease class) and the confusion matrix."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "sensitivity": recall_score(y_true, y_pred, pos_label=1),
        "specificity": recall_score(y_true, y_pred, pos_label=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def _fit_metrics(model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)[:, 1]
    return clinical_metrics(y_te, pred, proba), model


# ── 2. Single split, seed 42 (the repo's headline result) ───────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

dt_m, dt = _fit_metrics(DecisionTreeClassifier(random_state=42),
                        X_train, y_train, X_test, y_test)
rf_m, rf = _fit_metrics(RandomForestClassifier(n_estimators=100,
                                              random_state=42),
                        X_train, y_train, X_test, y_test)
gb_m, gb = _fit_metrics(GradientBoostingClassifier(random_state=42,
                                                   **GB_SETTINGS),
                        X_train, y_train, X_test, y_test)

param_grid = {"n_estimators": [100, 200], "max_depth": [5, 10, None],
              "min_samples_split": [2, 5]}
grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid,
                    cv=5, scoring="f1")
grid.fit(X_train, y_train)
tuned_m = clinical_metrics(y_test, grid.best_estimator_.predict(X_test),
                           grid.best_estimator_.predict_proba(X_test)[:, 1])

results = pd.DataFrame([
    {"Model": "Decision Tree", **dt_m},
    {"Model": "Random Forest", **rf_m},
    {"Model": "Random Forest (Tuned)", **tuned_m},
    {"Model": "Gradient Boosting", **gb_m},
])
results.to_csv("results/results.csv", index=False)
print("\nSingle split (seed 42, 184 held-out):")
print(results.round(4).to_string(index=False))
print("best tuned params:", grid.best_params_)

# ── 3. Ten-seed robustness check (seeds 0-9) ────────────────────────────
rows = []
for seed in range(10):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    dt_s, _ = _fit_metrics(DecisionTreeClassifier(random_state=seed),
                           X_tr, y_tr, X_te, y_te)
    rf_s, _ = _fit_metrics(RandomForestClassifier(n_estimators=100,
                                                 random_state=seed),
                           X_tr, y_tr, X_te, y_te)
    gb_s, _ = _fit_metrics(GradientBoostingClassifier(random_state=seed,
                                                      **GB_SETTINGS),
                           X_tr, y_tr, X_te, y_te)
    row = {"seed": seed}
    for prefix, m in [("dt", dt_s), ("rf", rf_s), ("gb", gb_s)]:
        for key in ["accuracy", "f1", "roc_auc", "sensitivity",
                    "specificity"]:
            row[f"{prefix}_{key}"] = m[key]
    rows.append(row)

multi = pd.DataFrame(rows)
multi.to_csv("results/multi_seed_results.csv", index=False)


def _mean_std(prefix, metric):
    col = multi[f"{prefix}_{metric}"]
    return col.mean(), col.std()


summary_rows = []
for label, prefix in [("Decision Tree", "dt"), ("Random Forest", "rf"),
                      ("Gradient Boosting", "gb")]:
    row = {"Model": label}
    for metric in ["accuracy", "f1", "roc_auc", "sensitivity",
                   "specificity"]:
        mean, std = _mean_std(prefix, metric)
        row[f"{metric} (mean)"] = mean
        row[f"{metric} (std)"] = std
    summary_rows.append(row)
summary = pd.DataFrame(summary_rows)
print("\nTen seeds (0-9), mean ± std:")
print(summary.round(4).to_string(index=False))

plt.figure(figsize=(7, 4))
models = ["Decision Tree", "Random Forest", "Gradient Boosting"]
means = [summary.loc[summary["Model"] == m, "accuracy (mean)"].iloc[0]
         for m in models]
stds = [summary.loc[summary["Model"] == m, "accuracy (std)"].iloc[0]
        for m in models]
plt.bar(models, means, yerr=stds, capsize=8,
        color=["#888888", "#2b6cb0", "#2f855a"])
plt.ylabel("Accuracy")
plt.title("Accuracy Across 10 Random Seeds\n(mean \u00b1 std)")
plt.ylim(0.6, 0.9)
plt.tight_layout()
plt.savefig("results/multi_seed_summary.png", dpi=150)

# ── 4. Best-model rule and save the served model ────────────────────────
# Gradient Boosting replaces Random Forest only if it beats it on BOTH
# accuracy and F1 in the 10-seed means (the robust estimate).
rf_row = summary[summary["Model"] == "Random Forest"].iloc[0]
gb_row = summary[summary["Model"] == "Gradient Boosting"].iloc[0]
gb_wins = (gb_row["accuracy (mean)"] > rf_row["accuracy (mean)"]
           and gb_row["f1 (mean)"] > rf_row["f1 (mean)"])
print("\nBest-model rule (10-seed means):")
print(f"  Random Forest:     accuracy {rf_row['accuracy (mean)']:.4f}, "
      f"F1 {rf_row['f1 (mean)']:.4f}")
print(f"  Gradient Boosting: accuracy {gb_row['accuracy (mean)']:.4f}, "
      f"F1 {gb_row['f1 (mean)']:.4f}")
if gb_wins:
    served_name, served_model, served_m = (
        "Gradient Boosting", gb, gb_m)
    print("  -> Gradient Boosting wins on both: it becomes the served model.")
else:
    served_name, served_model, served_m = (
        "Random Forest", rf, rf_m)
    print("  -> Gradient Boosting does not beat Random Forest on both: "
          "Random Forest stays the served model.")

with open("model.pkl", "wb") as f:
    pickle.dump({"model": served_model, "features": FEATURES,
                 "model_name": served_name,
                 "model_blurb": ("Gradient Boosting, 200 trees, lr 0.1, "
                                 "depth 3" if gb_wins else
                                 "Random Forest, 100 trees"),
                 "feature_importances": dict(
                     zip(FEATURES, served_model.feature_importances_)),
                 "metrics": served_m,
                 "metrics_10seed": {
                     "accuracy_mean": float(
                         summary[summary["Model"] == served_name]
                         ["accuracy (mean)"].iloc[0]),
                     "accuracy_std": float(
                         summary[summary["Model"] == served_name]
                         ["accuracy (std)"].iloc[0])}}, f)
print(f"\nserved model: {served_name}")
print("saved: results/results.csv, results/multi_seed_results.csv, "
      "results/multi_seed_summary.png, model.pkl")
