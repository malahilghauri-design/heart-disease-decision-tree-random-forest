# Architecture

![Architecture](architecture.svg)

## Overview
Heart Disease Risk Check is a small Flask app that serves a Random Forest
classifier trained on the UCI Heart Disease dataset (920 patients). A user
enters 10 routine clinical measurements, the app returns a risk estimate
(higher or lower risk) with a probability and the three measurements that
drove the result. The served model is the exact model evaluated in
`evaluate.py`, stored in `model.pkl`.

## Components

- `build_data.py`: rebuilds `data/heart_disease_uci.csv` (920 rows) from the
  public UCI archive (`data/heart_disease.zip`). No Kaggle login needed.
- `evaluate.py`: runs the full evaluation. Single 80/20 stratified split
  (seed 42, 184 held-out patients) and a 10-seed robustness check (seeds 0-9).
  Trains Decision Tree, Random Forest (100 trees), tuned Random Forest
  (GridSearchCV), and Gradient Boosting (200 trees, lr 0.1, depth 3). Writes
  `results/results.csv`, `results/multi_seed_results.csv`,
  `results/multi_seed_summary.png`, and saves the served model to `model.pkl`.
- `model.pkl`: the evaluated seed-42 Random Forest (100 trees), plus the
  feature list, feature importances, and the measured metrics (single split
  and 10-seed) used by the app.
- `app.py`: Flask app, one route (`/`). GET shows the form. POST validates
  the 10 inputs, calls `model.predict_proba`, and renders the result with
  the top 3 feature importances as the explanation.
- `templates/index.html`: the app page (form, result card, metrics,
  disclaimer, feature importances).
- `tests/`: pytest checks for the app and the model.

## Data flow
1. `build_data.py` turns the UCI archive into `data/heart_disease_uci.csv`.
2. `evaluate.py` reads the CSV, cleans it (drops `ca`, `thal`, `slope`;
   median/mode imputation; label encoding), splits 80/20, trains and
   evaluates the models, and writes `model.pkl`.
3. `app.py` loads `model.pkl` once at startup. Each POST sends the 10
   measurements through the model and returns the probability and
   explanation. No data is stored; nothing leaves the server.

## Why Random Forest is served
Gradient Boosting won the single split (82.61% accuracy, 84.47% F1) but
only tied Random Forest across 10 seeds (accuracy 78.64% ± 1.68% vs
78.42% ± 1.64%, F1 80.89% ± 1.46% vs 81.00% ± 1.40%). The rule in
`evaluate.py` is that Gradient Boosting replaces Random Forest only if it
beats it on both accuracy and F1 in the 10-seed means. It did not, so
Random Forest stays the served model. Random Forest also kept the best
10-seed ROC-AUC (0.867 vs 0.857) and sensitivity (82.94% vs 81.57%).

## How to run
Local:
```
pip install -r requirements.txt
python app.py
```
Then open http://127.0.0.1:5000.

Docker:
```
docker build -t heart-disease-risk-check .
docker run -p 5000:5000 heart-disease-risk-check
```

Hosted: the app binds 0.0.0.0 and honours the `PORT` environment variable,
so it runs on a host like Render with the start command `python app.py`.

Tests:
```
pip install -r requirements-dev.txt
pytest
```

## Limitations
- Trained on 920 patients from four hospitals in the 1980s. Not validated
  on modern or Pakistani patients.
- Accuracy near 80% means about 1 in 5 predictions is wrong. This is a
  screening aid, not a diagnosis.
- The served model missed 16 of 102 diseased patients on the held-out set
  (sensitivity 84.31%). A lower-risk result can falsely reassure.
- Three columns (`ca`, `thal`, `slope`) were dropped because most values
  are missing.
- The demo model was trained on 736 patients only (the 80% train split).

## Documentation pass 17 Dec 2026
Heart disease: Gradient Boosting 78.70%, Random Forest 78.42%, Decision Tree 72.55%, UCI 920 patients.
