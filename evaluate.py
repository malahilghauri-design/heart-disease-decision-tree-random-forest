"""evaluate.py: reproduce the repo's evaluation on the local dataset.

Same preprocessing, models and splits as notebookd680b1b91c.ipynb and
multi_seed_evaluation.py, but reading data/heart_disease_uci.csv
(rebuilt from the UCI archive, see build_data.py) instead of the Kaggle
input path, so it runs anywhere without a Kaggle login.

Leak fix (9 Dec 2026): medians, modes and the label encoding are now
fitted on the training split only, inside each split, and then applied
to the test split. Earlier versions fitted them on all 920 patients
before the split, so the test set leaked a little into training.

What it does:
  1. Single 80/20 stratified split, random_state=42:
     Decision Tree, Random Forest (100 trees), tuned Random Forest
     (GridSearchCV over the notebook's grid), Gradient Boosting
     (200 trees, lr 0.1, depth 3) -> results/results.csv
  2. 10-seed robustness check (seeds 0-9), same pipeline:
     -> results/multi_seed_results.csv and results/multi_seed_summary.png
  3. Paired t-tests (Random Forest vs Gradient Boosting, Random Forest
     vs Decision Tree) on the per-seed accuracy and F1 differences,
     with a 95 percent confidence interval, plus a McNemar test for
     Random Forest vs Gradient Boosting on the single split.
     -> results/paired_tests.csv
  4. Calibration (Brier score, log loss, binned reliability) and a
     threshold sweep for the served Random Forest, plus sensitivity
     at 90 percent specificity.
     -> results/calibration.csv, results/thresholds.csv
  5. Error analysis on the single split: held-out predictions joined
     back to site, sex, age band and severity.
     -> results/heldout_predictions.csv, results/error_analysis.csv
  6. Saves the evaluated seed-42 model to model.pkl for the demo app.
     Gradient Boosting replaces Random Forest as the served model only
     if it beats it on BOTH accuracy and F1 in the 10-seed means;
     otherwise Random Forest stays. The app therefore serves exactly
     the model whose numbers are reported here, not a retrained one.
     The bundle also stores the training reference values (median for
     numeric features, mode for categorical features) that app.py
     uses for its per-patient explanation.

Run: python3 evaluate.py
Outputs are printed and written under results/.
"""
import math
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, log_loss,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier

GB_SETTINGS = {"n_estimators": 200, "learning_rate": 0.1, "max_depth": 3}
GB_LABEL = "Gradient Boosting (200 trees, lr 0.1, depth 3)"

# ── 1. Load raw data; preprocessing is fitted per split, below ─────────
df = pd.read_csv("data/heart_disease_uci.csv")
df["target"] = (df["num"] > 0).astype(int)

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalch", "exang", "oldpeak"]
NUMERIC_COLS = ["trestbps", "chol", "thalch", "oldpeak"]
CATEGORICAL_COLS = ["fbs", "restecg", "exang"]
ENCODE_COLS = ["sex", "cp", "fbs", "restecg", "exang"]


def fit_preprocess(train):
    """Fit imputation and encoding on the training rows only.

    Returns medians (numeric), modes (categorical) and a mapping
    {column: {value string: code}} in LabelEncoder order, which is
    alphabetical order of the string values.
    """
    medians = {col: float(train[col].median()) for col in NUMERIC_COLS}
    modes = {}
    for col in CATEGORICAL_COLS:
        modes[col] = train[col].mode(dropna=True).iloc[0]
    encoders = {}
    for col in ENCODE_COLS:
        # Missing values are mode-filled in apply_preprocess before
        # encoding, so they are not a category. Drop them explicitly:
        # pandas 3 keeps NaN as a float through astype(str), which
        # cannot be sorted against the string categories.
        values = sorted({str(v) for v in train[col].dropna().unique()})
        encoders[col] = {value: code for code, value in enumerate(values)}
    return {"medians": medians, "modes": modes, "encoders": encoders}


def apply_preprocess(rows, stats):
    """Apply fitted preprocessing to any rows. Unseen categories get -1."""
    out = rows.copy()
    for col in NUMERIC_COLS:
        out[col] = out[col].fillna(stats["medians"][col])
    for col in CATEGORICAL_COLS:
        out[col] = out[col].fillna(stats["modes"][col])
    for col in ENCODE_COLS:
        mapping = stats["encoders"][col]
        labels = out[col].apply(
            lambda v: "nan" if pd.isna(v) else str(v))
        out[col] = labels.map(mapping).fillna(-1).astype(int)
    X = out[FEATURES]
    y = (rows["num"] > 0).astype(int)
    return X, y


def reference_values(X_train):
    """Training median (numeric) or mode code (categorical) per feature.

    app.py replaces each patient value with this reference to measure
    how much that feature moved this patient's probability.
    """
    ref = {}
    for col in FEATURES:
        if col in NUMERIC_COLS or col == "age":
            ref[col] = float(X_train[col].median())
        else:
            ref[col] = int(X_train[col].mode().iloc[0])
    return ref


print(f"rows: {len(df)}  features: {FEATURES}")
print(f"target distribution: {df['target'].value_counts().to_dict()}")


def clinical_metrics(y_true, y_pred, y_proba):
    """Accuracy, F1, ROC-AUC, sensitivity (recall, disease class),
    specificity (recall, no-disease class), Brier score, log loss
    and the confusion matrix."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "sensitivity": recall_score(y_true, y_pred, pos_label=1),
        "specificity": recall_score(y_true, y_pred, pos_label=0),
        "brier": brier_score_loss(y_true, y_proba),
        "log_loss": log_loss(y_true, y_proba),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def _t_two_sided_p(t_value, dof):
    """Two-sided p-value for a t statistic, without scipy.

    Uses the regularised incomplete beta function (continued fraction).
    """
    x = dof / (dof + t_value * t_value)
    a = dof / 2.0
    b = 0.5
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    log_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
              + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        result = bt * _beta_cf(x, a, b) / a
    else:
        result = 1.0 - bt * _beta_cf(1.0 - x, b, a) / b
    return max(0.0, min(1.0, result))


def _beta_cf(x, a, b):
    """Continued fraction for the incomplete beta function."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-7:
            break
    return h


def paired_test(diffs, label):
    """Paired t-test on per-seed differences. t critical value for
    9 degrees of freedom at 95 percent two-sided is 2.262."""
    series = pd.Series(diffs, dtype=float)
    mean = float(series.mean())
    std = float(series.std(ddof=1))
    se = std / math.sqrt(len(series))
    t_value = mean / se if se else 0.0
    half = 2.262 * se
    return {
        "comparison": label,
        "mean_diff": mean,
        "std_diff": std,
        "t": t_value,
        "p_value": _t_two_sided_p(t_value, len(series) - 1),
        "ci_low": mean - half,
        "ci_high": mean + half,
    }


def _fit_metrics(model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)[:, 1]
    return clinical_metrics(y_te, pred, proba), model


# ── 2. Single split, seed 42 (the repo's headline result) ───────────────
# Split the raw rows first, then fit preprocessing on train only.
train_raw, test_raw = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["target"]
)
stats42 = fit_preprocess(train_raw)
X_train, y_train = apply_preprocess(train_raw, stats42)
X_test, y_test = apply_preprocess(test_raw, stats42)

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

# ── 2b. Calibration, threshold sweep and error analysis (Random Forest) ─
# Probabilities are from the seed-42 held-out set only.
rf_proba = rf.predict_proba(X_test)[:, 1]
gb_proba = gb.predict_proba(X_test)[:, 1]
rf_pred = rf.predict(X_test)

cal_rows = []
for low in [i / 10 for i in range(10)]:
    high = low + 0.1
    mask = (rf_proba >= low) & (rf_proba < high if high < 1.0
                                else rf_proba <= high)
    if mask.sum() == 0:
        continue
    cal_rows.append({
        "bin_low": low, "bin_high": high, "n": int(mask.sum()),
        "mean_predicted": float(rf_proba[mask].mean()),
        "observed_rate": float(y_test[mask].mean()),
    })
pd.DataFrame(cal_rows).to_csv("results/calibration.csv", index=False)
print("\nCalibration (Random Forest, 10 bins):")
print(pd.DataFrame(cal_rows).round(3).to_string(index=False))
print(f"Random Forest Brier {rf_m['brier']:.4f}, log loss "
      f"{rf_m['log_loss']:.4f}; Gradient Boosting Brier "
      f"{gb_m['brier']:.4f}, log loss {gb_m['log_loss']:.4f}")

thresh_rows = []
for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
    pred_t = (rf_proba >= threshold).astype(int)
    thresh_rows.append({
        "threshold": threshold,
        **clinical_metrics(y_test, pred_t, rf_proba),
    })
pd.DataFrame(thresh_rows).to_csv("results/thresholds.csv", index=False)
print("\nThreshold sweep (Random Forest):")
print(pd.DataFrame(thresh_rows).round(4).to_string(index=False))

fpr, tpr, roc_thresholds = roc_curve(y_test, rf_proba)
spec_at = 1.0 - fpr
ok = spec_at >= 0.90
if ok.any():
    best = int(tpr[ok].argmax())
    print(f"Sensitivity at 90 percent specificity: "
          f"{tpr[ok][best]:.4f} at threshold "
          f"{roc_thresholds[ok][best]:.4f} "
          f"(specificity {spec_at[ok][best]:.4f})")
else:
    print("No threshold reaches 90 percent specificity.")

heldout = test_raw[["dataset", "sex", "age", "num"]].copy()
heldout["y_true"] = y_test.values
heldout["y_pred_rf"] = rf_pred
heldout["y_pred_gb"] = gb.predict(X_test)
heldout["proba_rf"] = rf_proba
heldout["proba_gb"] = gb_proba
heldout["correct_rf"] = heldout["y_true"] == heldout["y_pred_rf"]
heldout["error"] = "correct"
heldout.loc[(heldout["y_true"] == 1)
            & (heldout["y_pred_rf"] == 0), "error"] = "false_negative"
heldout.loc[(heldout["y_true"] == 0)
            & (heldout["y_pred_rf"] == 1), "error"] = "false_positive"
heldout["age_band"] = pd.cut(heldout["age"], [0, 49, 65, 200],
                             labels=["under 50", "50 to 65", "over 65"])
heldout.to_csv("results/heldout_predictions.csv", index=False)


def _error_table(frame, group_col, label):
    out = []
    for name, group in frame.groupby(group_col, observed=True):
        diseased = group[group["y_true"] == 1]
        healthy = group[group["y_true"] == 0]
        out.append({
            "group_by": label, "group": str(name), "n": len(group),
            "false_negatives": int((group["error"] == "false_negative").sum()),
            "false_positives": int((group["error"] == "false_positive").sum()),
            "accuracy": float(group["correct_rf"].mean()),
            "sensitivity": (float(diseased["correct_rf"].mean())
                            if len(diseased) else float("nan")),
            "specificity": (float(healthy["correct_rf"].mean())
                            if len(healthy) else float("nan")),
        })
    return out


error_rows = []
error_rows += _error_table(heldout, "dataset", "site")
error_rows += _error_table(heldout, "sex", "sex")
error_rows += _error_table(heldout, "age_band", "age_band")
severity = heldout[heldout["y_true"] == 1]
for name, group in severity.groupby("num"):
    error_rows.append({
        "group_by": "severity (num, diseased only)", "group": str(int(name)),
        "n": len(group),
        "false_negatives": int((group["error"] == "false_negative").sum()),
        "false_positives": 0,
        "accuracy": float(group["correct_rf"].mean()),
        "sensitivity": float(group["correct_rf"].mean()),
        "specificity": float("nan"),
    })
pd.DataFrame(error_rows).to_csv("results/error_analysis.csv", index=False)
print("\nError analysis (Random Forest, single split):")
print(pd.DataFrame(error_rows).round(3).to_string(index=False))

# ── 3. Ten-seed robustness check (seeds 0-9) ────────────────────────────
rows = []
for seed in range(10):
    train_s, test_s = train_test_split(
        df, test_size=0.2, random_state=seed, stratify=df["target"]
    )
    stats_s = fit_preprocess(train_s)
    X_tr, y_tr = apply_preprocess(train_s, stats_s)
    X_te, y_te = apply_preprocess(test_s, stats_s)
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

# ── 3b. Paired significance tests (10 seeds) and McNemar (single split) ─
paired_rows = []
for label, diffs in [
        ("GB minus RF, accuracy", multi["gb_accuracy"] - multi["rf_accuracy"]),
        ("GB minus RF, F1", multi["gb_f1"] - multi["rf_f1"]),
        ("RF minus DT, accuracy", multi["rf_accuracy"] - multi["dt_accuracy"]),
        ("RF minus DT, F1", multi["rf_f1"] - multi["dt_f1"])]:
    paired_rows.append({"metric": label, **paired_test(diffs, label)})
paired = pd.DataFrame(paired_rows)
print("\nPaired t-tests (10 seeds, df 9):")
print(paired.round(4).to_string(index=False))

rf_correct = heldout["y_true"] == heldout["y_pred_rf"]
gb_correct = heldout["y_true"] == heldout["y_pred_gb"]
b_disc = int((rf_correct & ~gb_correct).sum())
c_disc = int((~rf_correct & gb_correct).sum())
if b_disc + c_disc > 0:
    chi2 = (abs(b_disc - c_disc) - 1) ** 2 / (b_disc + c_disc)
    mcnemar_p = 1.0 - math.erf(math.sqrt(chi2 / 2.0))
else:
    chi2, mcnemar_p = 0.0, 1.0
paired_rows.append({
    "metric": "McNemar, RF vs GB (single split)",
    "comparison": "McNemar, RF vs GB (single split)",
    "mean_diff": float(b_disc - c_disc) / len(heldout),
    "std_diff": float("nan"),
    "t": float(chi2),
    "p_value": float(mcnemar_p),
    "ci_low": float("nan"),
    "ci_high": float("nan"),
})
pd.DataFrame(paired_rows).to_csv("results/paired_tests.csv", index=False)
print(f"\nMcNemar RF vs GB (single split): RF correct and GB wrong {b_disc}, "
      f"RF wrong and GB correct {c_disc}, chi2 {chi2:.4f}, "
      f"p {mcnemar_p:.4f}")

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
                 "reference_values": reference_values(X_train),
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
      "results/multi_seed_summary.png, results/paired_tests.csv, "
      "results/calibration.csv, results/thresholds.csv, "
      "results/heldout_predictions.csv, results/error_analysis.csv, "
      "model.pkl")
