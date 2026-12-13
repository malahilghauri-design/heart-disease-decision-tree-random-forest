# Heart Disease Risk Check: Decision Tree vs Random Forest vs Gradient Boosting

A comparative study and a working screening aid. Three classifiers predict
heart disease from 10 routine clinical measurements, using the UCI Heart
Disease dataset (920 patients, Cleveland + Hungarian + Switzerland +
Long Beach VA combined).

📄 **[Read the full paper →](./paper.md)**

## Headline comparison

Question: which classifier is most accurate and most stable on the
same patients? Measured 12 December 2026 with
`python3 scripts/run_comparison.py`: 920 UCI patients, 10 features,
stratified 80/20 splits, 184 held-out patients per split, seeds 0 to
9 for the stability table. Full data: `results/comparison.json` and
`results/comparison.csv`. Figure: `results/comparison.png`.

| Condition | Accuracy, 10 seeds mean and std | F1, 10 seeds | ROC-AUC, 10 seeds | Sensitivity | Specificity |
| --- | --- | --- | --- | --- | --- |
| B0 Decision Tree | 72.55% (std 5.35) | 74.93% | 0.723 | 74.71% | 69.88% |
| P1 Random Forest, 100 trees | 78.42% (std 1.64) | 80.99% | 0.867 | 82.94% | 72.80% |
| P2 Gradient Boosting, 200 trees | 78.70% (std 1.68) | 80.93% | 0.857 | 81.57% | 75.12% |

Seed 42 single split, 184 held-out patients: Decision Tree 77.17%,
Random Forest 79.89%, tuned Random Forest 80.43%, Gradient Boosting
82.61%. Honest reading: Gradient Boosting leads mean accuracy by
0.28 points over Random Forest across seeds, while Random Forest
leads F1, ROC-AUC and sensitivity. The single split flatters every
model against the 10-seed mean. Claims and evidence:
`docs/CLAIMS_LEDGER.md`. Reproduction steps: `REPRODUCIBILITY.md`.

## Try it: the demo app

```bash
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000. Enter the 10 measurements (or click
"Load example") and get a risk prediction with a probability and a
plain-language explanation of what drove the result. The app serves
`model.pkl`, the exact Random Forest evaluated below, not a retrained one.

## Author
Malahil Ghauri — The Islamia University of Bahawalpur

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

Measured by rerunning the comparison on 12 December 2026 with
`scripts/run_comparison.py` (Python 3.12.3, scikit-learn 1.10.0).
The stored 3 December 2026 tables used scikit-learn 1.9.1 and differ
in the second decimal in places. Single 80/20 split,
seed 42, 184 held-out patients (102 diseased, 82 healthy).
Sensitivity is the share of diseased patients correctly flagged;
specificity is the share of healthy patients correctly cleared.

| Model | Accuracy | F1 Score | ROC-AUC | Sensitivity | Specificity | Confusion (TN / FP / FN / TP) |
|-------|----------|----------|---------|-------------|-------------|-------------------------------|
| Decision Tree (Baseline) | 77.17% | 79.61% | 0.768 | 80.39% | 73.17% | 60 / 22 / 20 / 82 |
| Random Forest | 79.89% | 82.30% | 0.902 | 84.31% | 74.39% | 61 / 21 / 16 / 86 |
| Random Forest (Tuned) | 80.43% | 82.86% | 0.908 | 85.29% | 74.39% | 61 / 21 / 15 / 87 |
| Gradient Boosting | 82.61% | 84.47% | 0.890 | 85.29% | 79.27% | 65 / 17 / 15 / 87 |

Ten-seed robustness check (seeds 0–9, same pipeline, mean ± std):

| Model | Accuracy | F1 Score | ROC-AUC | Sensitivity | Specificity |
|-------|----------|----------|---------|-------------|-------------|
| Decision Tree | 72.55% ± 5.35% | 74.93% ± 5.71% | 0.723 ± 0.051 | 74.71% ± 8.51% | 69.88% ± 4.64% |
| Random Forest | 78.42% ± 1.64% | 80.99% ± 1.40% | 0.867 ± 0.021 | 82.94% ± 2.23% | 72.80% ± 3.59% |
| Gradient Boosting | 78.70% ± 1.68% | 80.93% ± 1.47% | 0.857 ± 0.020 | 81.57% ± 2.39% | 75.12% ± 3.69% |

![Accuracy across 10 seeds](results/multi_seed_summary.png)

## Key Findings

- Random Forest beat the single Decision Tree on the held-out split
  (**+2.7% accuracy, +2.7% F1**) and was far more stable across seeds
  (accuracy std 1.64% vs 5.35%), confirming that the ensemble reduces
  overfitting and generalises better on clinical data.
- Gradient Boosting won the single split outright (82.61% accuracy,
  84.47% F1, the best of the four models) and had the best specificity
  (79.27%), but across 10 seeds it only tied Random Forest: accuracy
  78.70% ± 1.68% vs 78.42% ± 1.64% (+0.28 points) and F1 80.93% ± 1.47%
  vs 80.99% ± 1.40% (-0.06 points). Random Forest also kept the best
  10-seed ROC-AUC (0.867 vs 0.857) and sensitivity (82.94% vs 81.57%).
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
78.42% ± 1.64% across seeds). The data is the same 920 patients; the
small shift comes from the scikit-learn version (the Kaggle run used
an older release, this rerun uses 1.9.1). The conclusion is unchanged:
Random Forest beats the Decision Tree and is more stable. The numbers
in the tables above are the ones measured by `evaluate.py` in this repo,
and anyone can reproduce them exactly with the commands below.

## Limitations

- Missing-value filling and label encoding are computed on the full
  dataset before the train and test split, matching the original
  notebook pipeline. That ordering can leak a small amount of test
  information into training, so the accuracies here are best read as
  an upper estimate for this pipeline.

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

## Repository Structure

```
heart-disease-decision-tree-random-forest/
├── README.md                    # this file
├── paper.md                     # full write-up
├── notebookd680b1b91c.ipynb     # original training/evaluation pipeline (Kaggle)
├── multi_seed_evaluation.py     # original 10-seed check (Kaggle paths)
├── app.py                       # demo web app (Flask)
├── templates/index.html         # demo app page
├── model.pkl                    # evaluated Random Forest (seed 42, 100 trees)
├── evaluate.py                  # reruns the full evaluation locally
├── build_data.py                # rebuilds the dataset from the UCI archive
├── requirements.txt             # pinned dependencies
├── run_app.sh                   # shortcut: python3 app.py
├── data/
│   ├── heart_disease_uci.csv   # the 920-patient dataset
│   └── heart_disease.zip       # UCI archive it was built from
├── results/
│   ├── results.csv             # single-split clinical metrics (measured)
│   ├── multi_seed_results.csv  # per-seed metrics, all three models
│   └── multi_seed_summary.png  # accuracy across 10 seeds
└── results.csv                  # single-split Accuracy/F1 (original Kaggle run)
```

## How to Reproduce

No Kaggle account needed. The dataset is rebuilt from the public UCI
archive, then the evaluation reruns locally:

```bash
pip install -r requirements.txt
python build_data.py    # rebuilds data/heart_disease_uci.csv from the UCI archive
python evaluate.py      # single split (seed 42) + 10-seed check; writes results/ and model.pkl
python app.py           # demo app on http://127.0.0.1:5000
```

To reproduce the original Kaggle numbers instead, download the dataset
from [Kaggle](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)
and run `notebookd680b1b91c.ipynb` and `multi_seed_evaluation.py` in the
Kaggle environment.

## References
Detrano, R., et al. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *American Journal of Cardiology*, 64(5), 304–310.
Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
