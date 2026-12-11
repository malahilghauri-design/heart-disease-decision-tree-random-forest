# Heart Disease Risk Check: Decision Tree vs Random Forest vs Gradient Boosting

A comparative study and a working screening aid. Three classifiers predict
heart disease from 10 routine clinical measurements, using the UCI Heart
Disease dataset (920 patients, Cleveland + Hungarian + Switzerland +
Long Beach VA combined).

📄 **[Read the full paper →](./paper.md)**

## Try it: the demo app

```bash
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000. Enter the 10 measurements (or click
"Load example") and get a risk prediction with a probability and a
plain-language explanation of what drove the result. The app serves
`model.pkl`, the exact Random Forest evaluated below, not a retrained one.

## Architecture

![Architecture](architecture.svg)

Training runs offline in `evaluate.py` (single split plus 10-seed check)
and saves the served Random Forest to `model.pkl`. The Flask app in
`app.py` loads that exact model once at startup. Full detail:
[ARCHITECTURE.md](./ARCHITECTURE.md).

## Author
Malahil Ghauri, The Islamia University of Bahawalpur

## Dataset
UCI Heart Disease Dataset (920 records, 10 features after preprocessing).
Original source: UCI Machine Learning Repository,
https://archive.ics.uci.edu/dataset/45/heart+disease
(Detrano et al., 1989). The same data is also mirrored on Kaggle:
[Heart Disease Data](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data).

`data/heart_disease_uci.csv` in this repo was rebuilt from the UCI archive
(see `build_data.py`); it is the same 920 patients, same columns, same
missing-value pattern as the Kaggle copy.

## Methodology

1. **Data Cleaning**: Dropped columns with excessive missing values (`ca`, `thal`, `slope`).
   Filled remaining missing values using median (numeric) and mode (categorical).
   Since 9 Dec 2026 the medians, modes and label encoding are fitted on the
   training split only, then applied to the test split. The tables below
   are from the leak-free re-run on 11 Dec 2026.
2. **Feature Encoding**: Converted categorical variables (sex, chest pain type, etc.)
   to numeric using Label Encoding.
3. **Target**: Converted multi-class severity (`num`) to binary classification
   (0 = no disease, 1 = disease present).
4. **Train/Test Split**: 80/20 split, stratified by target class.
5. **Models**:
   - Baseline Decision Tree Classifier
   - Random Forest Classifier (100 estimators, tuned via GridSearchCV)
   - Gradient Boosting Classifier (200 estimators, learning rate 0.1,
     max depth 3)

## Results

**Status 11 Dec 2026: leak-free re-run done.** The preprocessing leak
was fixed in `evaluate.py` on 9 Dec 2026 (medians, modes and encoding
fitted on the training split only) and the corrected evaluation was run
on 11 Dec 2026. The single-split numbers did not change. The 10-seed
means moved slightly: Random Forest accuracy 78.42% to 78.75%, Gradient
Boosting 78.64% to 78.91%. The conclusion is unchanged: Gradient
Boosting still does not beat Random Forest on both accuracy and F1
across seeds, so Random Forest stays the served model. The run also
wrote `results/paired_tests.csv`, `results/calibration.csv`,
`results/thresholds.csv`, `results/heldout_predictions.csv` and
`results/error_analysis.csv`, and saved a new `model.pkl` with the
training reference values the per-patient explanation needs.

Measured by rerunning `evaluate.py` on 11 December 2026
(Python 3.12, scikit-learn 1.9.1). Single 80/20 split,
seed 42, 184 held-out patients (102 diseased, 82 healthy).
Sensitivity is the share of diseased patients correctly flagged;
specificity is the share of healthy patients correctly cleared.

| Model | Accuracy | F1 Score | ROC-AUC | Sensitivity | Specificity | Confusion (TN / FP / FN / TP) |
|-------|----------|----------|---------|-------------|-------------|-------------------------------|
| Decision Tree (Baseline) | 77.17% | 79.61% | 0.768 | 80.39% | 73.17% | 60 / 22 / 20 / 82 |
| Random Forest | 79.89% | 82.30% | 0.902 | 84.31% | 74.39% | 61 / 21 / 16 / 86 |
| Random Forest (Tuned) | 80.43% | 82.86% | 0.908 | 85.29% | 74.39% | 61 / 21 / 15 / 87 |
| Gradient Boosting | 82.61% | 84.47% | 0.892 | 85.29% | 79.27% | 65 / 17 / 15 / 87 |

Ten-seed robustness check (seeds 0-9, same pipeline, mean ± std):

| Model | Accuracy | F1 Score | ROC-AUC | Sensitivity | Specificity |
|-------|----------|----------|---------|-------------|-------------|
| Decision Tree | 72.55% ± 4.73% | 74.78% ± 5.08% | 0.724 ± 0.045 | 73.92% ± 7.31% | 70.85% ± 4.08% |
| Random Forest | 78.75% ± 1.48% | 81.23% ± 1.28% | 0.867 ± 0.022 | 82.94% ± 1.86% | 73.54% ± 2.88% |
| Gradient Boosting | 78.91% ± 1.33% | 81.06% ± 1.26% | 0.859 ± 0.016 | 81.47% ± 2.67% | 75.73% ± 3.42% |

![Accuracy across 10 seeds](results/multi_seed_summary.png)

![Single-split accuracy, F1 and ROC-AUC](results/single_split.png)

![Feature importances of the served Random Forest](results/feature_importances.png)

The figures are made from the measured files by `make_plots.py`
(`python make_plots.py` after `python evaluate.py`).

## Significance test, calibration, threshold and error analysis

**Paired t-tests (10 seeds, leak-free run, `results/paired_tests.csv`).**
The GB vs RF tie is not significant, and the RF vs Decision Tree lead
is significant:

| Comparison | Mean difference | 95% CI | t (df 9) | p |
|-------|----------|----------|---------|-------------|
| GB minus RF, accuracy | +0.16 points | -1.57 to +1.89 points | 0.21 | 0.84 |
| GB minus RF, F1 | -0.16 points | -1.73 to +1.40 points | -0.24 | 0.82 |
| RF minus DT, accuracy | +6.20 points | +2.94 to +9.45 points | 4.30 | 0.002 |
| RF minus DT, F1 | +6.45 points | +2.95 to +9.94 points | 4.17 | 0.002 |

McNemar test for RF vs GB on the single split: RF correct and GB wrong
on 6 patients, RF wrong and GB correct on 11, chi2 0.94, p 0.33. Also
not significant. Per-patient paired predictions are saved in
`results/heldout_predictions.csv`.

**Calibration, threshold and error analysis (measured 11 Dec 2026).**
Served Random Forest on the held-out split: Brier score 0.1250, log
loss 0.3919 (Gradient Boosting: 0.1273 and 0.4290). Reliability bins
are in `results/calibration.csv`; the model is roughly calibrated at
the extremes and noisier in the middle bins, where each bin holds only
12 to 15 patients. Threshold sweep in `results/thresholds.csv`: at
threshold 0.4, accuracy 82.07%, sensitivity 94.12%, specificity
67.07%; sensitivity at 90% specificity is 75.49% (threshold 0.69,
specificity 91.46%). The app still uses the fixed 0.5 threshold.
Error analysis in `results/error_analysis.csv`: false negatives
concentrate in mild disease (13 of 16 missed cases are severity
level 1), and accuracy varies by site (Switzerland 92.9% on 28
patients, VA Long Beach 75.7% on 37), so site shift is a real risk
for this model.

**Per-patient explanation (fixed 9 Dec 2026).** The app no longer shows
the same global top 3 importances for every patient. For each patient
it replaces each measurement in turn with the training median or mode,
re-runs the model, and shows the three measurements that moved that
patient's probability most, with the direction (raises or lowers risk).
The global importances are still shown separately, labelled as global.
The reference values are saved in `model.pkl` by the leak-free
`evaluate.py` run of 11 Dec 2026. If `model.pkl` is missing, run
`python evaluate.py` first to regenerate it; the model file itself is
not committed to this repo.

## Key Findings

- Random Forest beat the single Decision Tree on the held-out split
  (**+2.7% accuracy, +2.7% F1**) and was far more stable across seeds
  (accuracy std 1.48% vs 4.73%), confirming that the ensemble reduces
  overfitting and generalises better on clinical data.
- Gradient Boosting won the single split outright (82.61% accuracy,
  84.47% F1, the best of the four models) and had the best specificity
  (79.27%), but across 10 seeds it only tied Random Forest: accuracy
  78.91% ± 1.33% vs 78.75% ± 1.48% (+0.16 points) and F1 81.06% ± 1.26%
  vs 81.23% ± 1.28% (-0.16 points). Random Forest also kept the best
  10-seed ROC-AUC (0.867 vs 0.859) and sensitivity (82.94% vs 81.47%).
  Because Gradient Boosting did not beat Random Forest on both accuracy
  and F1 across seeds, Random Forest stays the served model in the app.
- The tuned Random Forest (best params: 200 trees, no max depth,
  min_samples_split 5) scored 80.43% accuracy on this split, only
  slightly above the default 100-tree model.
- The most important features for the Random Forest were chest pain
  type (16.5%), cholesterol (16.5%), maximum heart rate (15.2%),
  age (13.9%) and ST depression (11.9%).
- Clinically, the served model missed 16 of 102 diseased patients on
  the held-out set (sensitivity 84.31%) and falsely flagged 21 of 82
  healthy patients (specificity 74.39%). A missed case (false
  reassurance) is the more dangerous error, which is why the app
  states on every result that it is not a diagnosis.

### A note on the earlier numbers
The original Kaggle run of this project reported a single-split
Decision Tree accuracy of 76.63% and Random Forest 80.43%, and a
10-seed Random Forest mean of 79.4% ± 1.92%. The rerun above gives
slightly different numbers (77.17% / 79.89% single split;
78.75% ± 1.48% across seeds). The data is the same 920 patients; the
small shift comes from the scikit-learn version (the Kaggle run used
an older release, this rerun uses 1.9.1). The conclusion is unchanged:
Random Forest beats the Decision Tree and is more stable. The numbers
in the tables above are the ones measured by `evaluate.py` in this repo,
and anyone can reproduce them exactly with the commands below.

## Limitations

- The model was trained on 920 patients from four hospitals in the
  1980s. It has not been validated on modern patients or on Pakistani
  patients, so its accuracy on a new population is unknown.
- Accuracy near 80% means about 1 in 5 predictions is wrong. This is a
  screening aid, not a diagnosis: a "higher risk" result means "get
  checked by a doctor", nothing more.
- On the held-out set the served model missed 16 of 102 diseased
  patients (sensitivity 84.31%). A "lower risk" result can therefore
  falsely reassure, which is the most dangerous failure of a screening
  aid.
- Three informative columns (`ca`, `thal`, `slope`) were dropped because
  most of their values are missing; a model that could use them might do
  better.
- The demo app uses the seed-42 model trained on 736 patients. It is the
  evaluated model, but a model trained on all 920 patients would use more
  data.
- Preprocessing is fitted on the training split only (leak fix,
  9 Dec 2026; leak-free re-run 11 Dec 2026). The 10-seed means moved
  slightly from the pre-fix numbers; the single-split numbers and the
  conclusion did not change.

## Repository Structure

```
heart-disease-decision-tree-random-forest/
├── README.md                    # this file
├── ARCHITECTURE.md              # how the app, model, and data fit together
├── architecture.svg             # architecture diagram
├── CONTRIBUTING.md              # how to run, test, and propose a change
├── LICENSE                      # MIT License
├── paper.md                     # full write-up (leak-free rerun numbers, 11 Dec 2026)
├── notebookd680b1b91c.ipynb     # original training/evaluation pipeline (Kaggle)
├── multi_seed_evaluation.py     # original 10-seed check (Kaggle paths)
├── app.py                       # demo web app (Flask)
├── templates/index.html         # demo app page
├── model.pkl                    # evaluated Random Forest (seed 42, 100 trees)
├── evaluate.py                  # reruns the full evaluation locally
├── make_plots.py                # makes the README figures from results/
├── build_data.py                # rebuilds the dataset from the UCI archive
├── requirements.txt             # pinned dependencies
├── requirements-dev.txt         # test dependency (pytest)
├── Dockerfile                   # container image for the demo app
├── .dockerignore                # files left out of the image
├── .gitignore                   # files git ignores
├── run_app.sh                   # shortcut: python3 app.py
├── devpost_description.md       # Devpost description, ready to paste
├── SUBMIT_GUIDE.md              # hackathon submission guide
├── data/
│   ├── heart_disease_uci.csv   # the 920-patient dataset
│   └── heart_disease.zip       # UCI archive it was built from
├── results/
│   ├── results.csv             # single-split clinical metrics (measured)
│   ├── multi_seed_results.csv  # per-seed metrics, all three models
│   ├── paired_tests.csv        # paired t-tests and McNemar (measured)
│   ├── calibration.csv         # reliability bins (measured)
│   ├── thresholds.csv          # threshold sweep (measured)
│   ├── heldout_predictions.csv # held-out predictions (measured)
│   ├── error_analysis.csv      # errors by site, sex, age, severity (measured)
│   ├── multi_seed_summary.png  # accuracy across 10 seeds
│   ├── single_split.png        # accuracy, F1, ROC-AUC per model (measured)
│   └── feature_importances.png # served Random Forest importances (measured)
├── tests/
│   ├── test_app.py             # app tests (Flask test client)
│   ├── test_explanation.py     # per-patient explanation tests
│   └── test_model.py           # model tests (load, predict, metrics)
└── .github/workflows/ci.yml     # GitHub Actions: install, test, evaluate
```

## How to Reproduce

No Kaggle account needed. The dataset is rebuilt from the public UCI
archive, then the evaluation reruns locally:

```bash
pip install -r requirements.txt
python build_data.py    # rebuilds data/heart_disease_uci.csv from the UCI archive
python evaluate.py      # single split (seed 42) + 10-seed check; writes results/ and model.pkl
python make_plots.py    # figures in results/ from the measured files
python app.py           # demo app on http://127.0.0.1:5000
```

The leak-free re-run on 11 Dec 2026 saved a new `model.pkl`
(md5 `36141535a764ade957025b45820db895`, recorded from the actual run
output). The model file is not committed to this repo; run
`python evaluate.py` to regenerate it before starting the app.

To reproduce the original Kaggle numbers instead, download the dataset
from [Kaggle](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)
and run `notebookd680b1b91c.ipynb` and `multi_seed_evaluation.py` in the
Kaggle environment.

## References
Detrano, R., et al. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *American Journal of Cardiology*, 64(5), 304-310. Dataset: https://archive.ics.uci.edu/dataset/45/heart+disease
Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5-32. https://doi.org/10.1023/A:1010933404324
Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 1189-1232. https://doi.org/10.1214/aos/1013203451
Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825-2830. https://jmlr.csail.mit.edu/papers/v12/pedregosa11a.html
