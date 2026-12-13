"""Compare heart disease classifiers without writing any model file.

Same preprocessing and splits as evaluate.py: 920 UCI patients, 10
features, stratified 80/20 splits. Conditions:
  B0 Decision Tree
  P1 Random Forest, 100 trees
  P2 Gradient Boosting, 200 trees, learning rate 0.1, depth 3
  P3 tuned Random Forest by 5-fold GridSearchCV, seed 42 split only

Reports the seed 42 split (184 held-out patients) and 10 seeds, 0 to
9, for B0, P1 and P2. Writes results/comparison.json,
results/comparison.csv and results/comparison.png. No model file is
saved by this script. Run from the repo root:
python3 scripts/run_comparison.py
"""
import json
import os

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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load():
    df = pd.read_csv(os.path.join(ROOT, "data", "heart_disease_uci.csv"))
    df["target"] = (df["num"] > 0).astype(int)
    clean = df.drop(columns=["id", "dataset", "num", "ca", "thal", "slope"])
    for col in ["trestbps", "chol", "thalch", "oldpeak"]:
        clean[col] = clean[col].fillna(clean[col].median())
    for col in ["fbs", "restecg", "exang"]:
        clean[col] = clean[col].fillna(clean[col].mode()[0])
    encoder = LabelEncoder()
    for col in ["sex", "cp", "fbs", "restecg", "exang"]:
        clean[col] = encoder.fit_transform(clean[col].astype(str))
    return clean.drop(columns=["target"]), clean["target"]


def metrics(y_true, pred, proba):
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {"accuracy": round(float(accuracy_score(y_true, pred)), 4),
            "f1": round(float(f1_score(y_true, pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
            "sensitivity": round(float(recall_score(y_true, pred)), 4),
            "specificity": round(float(
                recall_score(y_true, pred, pos_label=0)), 4),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def models(seed):
    return {
        "B0 Decision Tree": DecisionTreeClassifier(random_state=seed),
        "P1 Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=seed),
        "P2 Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.1, max_depth=3,
            random_state=seed),
    }


def fit_score(model, x_train, x_test, y_train, y_test):
    model.fit(x_train, y_train)
    return metrics(y_test, model.predict(x_test),
                   model.predict_proba(x_test)[:, 1])


def main():
    x, y = load()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y)
    seed42 = {name: fit_score(model, x_train, x_test, y_train, y_test)
              for name, model in models(42).items()}
    grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        {"n_estimators": [100, 200], "max_depth": [5, 10, None],
         "min_samples_split": [2, 5]}, cv=5, scoring="f1")
    grid.fit(x_train, y_train)
    seed42["P3 tuned Random Forest"] = metrics(
        y_test, grid.best_estimator_.predict(x_test),
        grid.best_estimator_.predict_proba(x_test)[:, 1])
    per_seed = []
    for seed in range(10):
        x_tr, x_te, y_tr, y_te = train_test_split(
            x, y, test_size=0.2, random_state=seed, stratify=y)
        for name, model in models(seed).items():
            row = {"seed": seed, "condition": name}
            row.update(fit_score(model, x_tr, x_te, y_tr, y_te))
            per_seed.append(row)
    frame = pd.DataFrame(per_seed)
    summary = []
    for name, group in frame.groupby("condition", sort=False):
        entry = {"condition": name, "seeds": len(group)}
        for metric in ["accuracy", "f1", "roc_auc", "sensitivity",
                       "specificity"]:
            entry[metric + "_mean"] = round(float(group[metric].mean()), 4)
            entry[metric + "_std"] = round(float(group[metric].std()), 4)
        summary.append(entry)
    result = {"patients": int(len(y)), "features": int(x.shape[1]),
              "seed42_held_out": int(len(y_test)),
              "seed42": seed42,
              "tuned_best_params": {k: str(v) for k, v in
                                    grid.best_params_.items()},
              "ten_seed_summary": summary}
    with open(os.path.join(ROOT, "results", "comparison.json"), "w") as f:
        json.dump(result, f, indent=2)
    frame.to_csv(os.path.join(ROOT, "results", "comparison.csv"),
                 index=False)
    labels = [s["condition"] for s in summary]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, [s["accuracy_mean"] for s in summary],
           yerr=[s["accuracy_std"] for s in summary], capsize=6)
    ax.set_ylabel("Accuracy, mean over 10 seeds")
    ax.set_ylim(0, 1.0)
    ax.set_title("Heart disease accuracy, 10 seeds, 184 held out per seed")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results", "comparison.png"), dpi=150)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
