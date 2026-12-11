"""Heart-disease risk demo app (Devpost AI for Medicine hackathon).

Loads model.pkl, the model evaluated in evaluate.py (Random Forest,
100 trees, random_state=42, trained on the 80% train split of the
UCI Heart Disease data; Gradient Boosting was also evaluated and did
not beat it on both accuracy and F1 across 10 seeds), and serves a
small form: enter the 10 clinical features, get a risk prediction
with probability and a plain-language explanation. The clinical
metrics shown (ROC-AUC, sensitivity, specificity) are the measured
seed-42 held-out values stored in model.pkl, not typed-in numbers.

Run:
    pip install -r requirements.txt
    python app.py
Then open http://127.0.0.1:5000

This is a screening aid for demonstration. It is not a diagnosis
and must not replace a doctor.
"""
import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

with open(Path(__file__).resolve().parent / "model.pkl", "rb") as f:
    BUNDLE = pickle.load(f)
MODEL = BUNDLE["model"]
FEATURES = BUNDLE["features"]
IMPORTANCES = BUNDLE["feature_importances"]
MODEL_NAME = BUNDLE["model_name"]
MODEL_BLURB = BUNDLE["model_blurb"]
# Training reference values (median for numeric, mode code for
# categorical), saved by evaluate.py. Used for the per-patient
# explanation. Older bundles do not have them; see below.
REFERENCE = BUNDLE.get("reference_values", {})
# Measured seed-42 held-out metrics of the served model, plus the
# 10-seed accuracy mean/std. Loaded from the bundle so the numbers
# the app shows are always the measured ones.
METRICS = BUNDLE["metrics"]
METRICS_10SEED = BUNDLE["metrics_10seed"]

# Human-readable labels. The codes are the LabelEncoder mapping fitted
# in evaluate.py on the dataset's word-valued columns; they must match
# exactly, or the model sees different numbers than it was trained on.
SEX = {"Female": 0, "Male": 1}
CP = {"asymptomatic": 0, "atypical angina": 1,
      "non-anginal": 2, "typical angina": 3}
FBS = {"No (120 mg/dl or less)": 0, "Yes (over 120 mg/dl)": 1}
RESTECG = {"ST-T abnormality": 0, "lv hypertrophy": 1, "normal": 2}
EXANG = {"No": 0, "Yes": 1}

# Top features by importance, with plain-language labels, for the
# explanation shown with each prediction.
FEATURE_LABELS = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest pain type",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar over 120 mg/dl",
    "restecg": "Resting ECG result",
    "thalch": "Maximum heart rate reached (bpm)",
    "exang": "Exercise-induced angina",
    "oldpeak": "ST depression after exercise (oldpeak)",
}
FEATURE_VALUE_LABELS = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {0: "asymptomatic", 1: "atypical angina",
           2: "non-anginal", 3: "typical angina"},
    "fbs": {0: "No", 1: "Yes"},
    "restecg": {0: "ST-T abnormality", 1: "lv hypertrophy", 2: "normal"},
    "exang": {0: "No", 1: "Yes"},
}

# Two real patients from the held-out test set (seed 42), for the
# one-click demo. Both were correctly classified by the model.
EXAMPLES = {
    "higher": {"age": 50, "sex": "Male", "cp": "asymptomatic",
               "trestbps": 130, "chol": 233, "fbs": "No (120 mg/dl or less)",
               "restecg": "normal", "thalch": 121, "exang": "Yes",
               "oldpeak": 2.0},
    "lower": {"age": 41, "sex": "Female", "cp": "atypical angina",
              "trestbps": 126, "chol": 306, "fbs": "No (120 mg/dl or less)",
              "restecg": "normal", "thalch": 163, "exang": "No",
              "oldpeak": 0.0},
}


def per_patient_explanation(features, proba):
    """Per-patient explanation by perturbation.

    For each feature, replace this patient's value with the training
    reference value (median for numbers, mode for categories) and
    re-run the model. The change in probability is that feature's
    effect for this patient. Positive means it raises this patient's
    risk, negative means it lowers it. Returns the top 3 features by
    size of change, with the patient's own value shown for each.
    This is an approximation, not an exact decomposition, and it is
    labelled as such in the template. If the bundle has no reference
    values (a model saved before the 9 Dec 2026 fix), it falls back
    to the global top 3 importances, labelled as global.
    """
    order = ["age", "sex", "cp", "trestbps", "chol",
             "fbs", "restecg", "thalch", "exang", "oldpeak"]
    if not REFERENCE:
        top = sorted(IMPORTANCES.items(), key=lambda kv: -kv[1])[:3]
        out = []
        for name, weight in top:
            raw = features[order.index(name)]
            shown = FEATURE_VALUE_LABELS.get(name, {}).get(raw, raw)
            out.append({
                "label": FEATURE_LABELS[name], "value": shown,
                "change": None, "direction": "global",
                "weight": round(weight * 100),
            })
        return out, True
    scored = []
    for i, name in enumerate(order):
        changed = list(features)
        changed[i] = REFERENCE[name]
        ref_proba = float(MODEL.predict_proba(
            pd.DataFrame([changed], columns=FEATURES))[0][1])
        scored.append((name, (proba - ref_proba) * 100))
    scored.sort(key=lambda kv: -abs(kv[1]))
    out = []
    for name, change in scored[:3]:
        raw = features[order.index(name)]
        shown = FEATURE_VALUE_LABELS.get(name, {}).get(raw, raw)
        out.append({
            "label": FEATURE_LABELS[name], "value": shown,
            "change": round(change, 1),
            "direction": "raises" if change >= 0 else "lowers",
            "weight": round(abs(change), 1),
        })
    return out, False


def _float(form, name, lo, hi):
    value = float(form[name])
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return value


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    values = dict(request.form) if request.method == "POST" else {}
    if request.method == "POST":
        try:
            features = [
                _float(request.form, "age", 20, 100),
                SEX[request.form["sex"]],
                CP[request.form["cp"]],
                _float(request.form, "trestbps", 80, 220),
                _float(request.form, "chol", 100, 600),
                FBS[request.form["fbs"]],
                RESTECG[request.form["restecg"]],
                _float(request.form, "thalch", 60, 220),
                EXANG[request.form["exang"]],
                _float(request.form, "oldpeak", 0, 6.2),
            ]
            proba = float(MODEL.predict_proba(
                pd.DataFrame([features], columns=FEATURES))[0][1])
            explanation, is_global = per_patient_explanation(features, proba)
            result = {
                "risk": "Higher risk" if proba >= 0.5 else "Lower risk",
                "proba": round(proba * 100, 1),
                "explanation": explanation,
                "explanation_global": is_global,
                "accuracy": round(METRICS["accuracy"] * 100, 1),
                "roc_auc": round(METRICS["roc_auc"], 3),
                "sensitivity": round(METRICS["sensitivity"] * 100, 1),
                "specificity": round(METRICS["specificity"] * 100, 1),
            }
        except (KeyError, ValueError) as exc:
            error = f"Please check the inputs: {exc}"
    importances = [{
        "label": FEATURE_LABELS[name],
        "weight": round(weight * 100, 1),
    } for name, weight in sorted(IMPORTANCES.items(),
                                 key=lambda kv: -kv[1])]
    return render_template(
        "index.html", result=result, error=error, values=values,
        examples=EXAMPLES, model_name=MODEL_NAME,
        model_blurb=MODEL_BLURB,
        metrics={
            "accuracy": round(METRICS["accuracy"] * 100, 1),
            "f1": round(METRICS["f1"] * 100, 1),
            "roc_auc": round(METRICS["roc_auc"], 3),
            "sensitivity": round(METRICS["sensitivity"] * 100, 1),
            "specificity": round(METRICS["specificity"] * 100, 1),
        },
        accuracy_10seed=(round(METRICS_10SEED["accuracy_mean"] * 100, 1),
                         round(METRICS_10SEED["accuracy_std"] * 100, 1)),
        importances=importances)


if __name__ == "__main__":
    # Bind 0.0.0.0 and honour $PORT so the app also runs on a host
    # (Render, etc.); locally it still defaults to port 5000.
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
