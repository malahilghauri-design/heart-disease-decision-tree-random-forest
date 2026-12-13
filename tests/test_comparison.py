"""Checks for the comparison script data loading and conditions."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from run_comparison import load, models  # noqa: E402


def test_dataset_shape():
    x, y = load()
    assert len(y) == 920
    assert x.shape[1] == 10
    assert set(y.unique()) == {0, 1}


def test_condition_names():
    assert list(models(42)) == [
        "B0 Decision Tree", "P1 Random Forest", "P2 Gradient Boosting"]
