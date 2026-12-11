"""Make the evaluation figures for the README from the measured results.

Reads results/results.csv (single split, seed 42) and model.pkl (served
Random Forest feature importances) and writes:
  results/single_split.png        grouped bars: accuracy, F1, ROC-AUC
  results/feature_importances.png horizontal bars: served model importances

Run: python3 make_plots.py  (after python3 evaluate.py)
Only uses numbers already measured by evaluate.py; it invents nothing.
"""

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
COLORS = ["#888888", "#2b6cb0", "#2f855a", "#975a16"]
MODELS = ["Decision Tree", "Random Forest",
          "Random Forest (Tuned)", "Gradient Boosting"]
SHORT = ["Decision Tree", "Random Forest", "RF (Tuned)",
         "Gradient Boosting"]


def single_split_plot():
    results = pd.read_csv(ROOT / "results" / "results.csv")
    results = results.set_index("Model").loc[MODELS].reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = range(len(MODELS))
    width = 0.25
    for i, metric in enumerate(["accuracy", "f1", "roc_auc"]):
        values = results[metric].values
        bars = ax.bar([p + (i - 1) * width for p in x], values, width,
                      label=metric.replace("_", "-").upper())
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(SHORT, fontsize=10)
    ax.set_ylabel("Score")
    ax.set_ylim(0.6, 1.0)
    ax.set_title("Single split (seed 42, 184 held-out patients)")
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "single_split.png", dpi=150)
    plt.close(fig)


def importances_plot():
    with open(ROOT / "model.pkl", "rb") as f:
        bundle = pickle.load(f)
    importances = bundle["feature_importances"]
    labels = {
        "age": "Age", "sex": "Sex", "cp": "Chest pain type",
        "trestbps": "Resting blood pressure", "chol": "Cholesterol",
        "fbs": "Fasting blood sugar", "restecg": "Resting ECG",
        "thalch": "Maximum heart rate", "exang": "Exercise angina",
        "oldpeak": "ST depression",
    }
    items = sorted(importances.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh([labels[name] for name, _ in items],
            [value * 100 for _, value in items], color="#2b6cb0")
    for bar, (_, value) in zip(ax.patches, items):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{value * 100:.1f}%", va="center", fontsize=9)
    ax.set_xlabel("Importance (%)")
    ax.set_xlim(0, 19)
    ax.set_title("Feature importances: served Random Forest (seed 42)")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "feature_importances.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    single_split_plot()
    importances_plot()
    print("wrote: results/single_split.png, results/feature_importances.png")
