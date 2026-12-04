"""Tests for the Flask demo app, using the test client."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import app

HIGHER = {
    "age": "50", "sex": "Male", "cp": "asymptomatic",
    "trestbps": "130", "chol": "233", "fbs": "No (120 mg/dl or less)",
    "restecg": "normal", "thalch": "121", "exang": "Yes", "oldpeak": "2.0",
}
LOWER = {
    "age": "41", "sex": "Female", "cp": "atypical angina",
    "trestbps": "126", "chol": "306", "fbs": "No (120 mg/dl or less)",
    "restecg": "normal", "thalch": "163", "exang": "No", "oldpeak": "0.0",
}


def test_homepage_loads():
    client = app.test_client()
    response = client.get("/")
    assert response.status_code == 200
    assert b"Heart Disease Risk Check" in response.data


def test_higher_risk_example():
    client = app.test_client()
    response = client.post("/", data=HIGHER)
    assert response.status_code == 200
    assert b"Higher risk" in response.data
    assert b"99.0%" in response.data


def test_lower_risk_example():
    client = app.test_client()
    response = client.post("/", data=LOWER)
    assert response.status_code == 200
    assert b"Lower risk" in response.data
    assert b"0.0%" in response.data


def test_invalid_input_shows_error():
    client = app.test_client()
    bad = dict(HIGHER)
    bad["age"] = "5"  # below the allowed 20-100 range
    response = client.post("/", data=bad)
    assert response.status_code == 200
    assert b"Please check the inputs" in response.data
