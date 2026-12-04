"""Tests for the served model in model.pkl."""
import math
import pickle
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

# Encoded rows for the two held-out examples in app.py, in the bundle's
# feature order. The encoding matches app.py (LabelEncoder order).
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalch", "exang", "oldpeak"]
HIGHER = [50, 1, 0, 130, 233, 0, 2, 121, 1, 2.0]
LOWER = [41, 0, 1, 126, 306, 0, 2, 163, 0, 0.0]


def _load_bundle():
    with open(ROOT / "model.pkl", "rb") as f:
        return pickle.load(f)


def test_model_loads():
    bundle = _load_bundle()
    assert bundle["model_name"] == "Random Forest"
    assert bundle["features"] == FEATURES
    assert bundle["model"] is not None


def test_predict_proba_on_examples():
    bundle = _load_bundle()
    model = bundle["model"]
    features = bundle["features"]
    proba_high = float(
        model.predict_proba(pd.DataFrame([HIGHER], columns=features))[0][1])
    proba_low = float(
        model.predict_proba(pd.DataFrame([LOWER], columns=features))[0][1])
    assert round(proba_high * 100, 1) == 99.0
    assert round(proba_low * 100, 1) == 0.0


def test_metrics_are_finite():
    bundle = _load_bundle()
    for key in ["accuracy", "f1", "roc_auc", "sensitivity", "specificity"]:
        assert math.isfinite(bundle["metrics"][key]), key
    for key, value in bundle["metrics_10seed"].items():
        assert math.isfinite(value), key
