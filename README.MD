# Heart Disease Prediction: Decision Tree vs Random Forest

A comparative study evaluating Decision Tree and Random Forest classifiers
for predicting heart disease using the UCI Heart Disease dataset (920 records,
Cleveland + Multi-Site combined).

📄 **[Read the full paper →](./paper.md)**

## Author
Malahil Ghauri — The Islamia University of Bahawalpur

## Dataset
UCI Heart Disease Dataset (920 records, 11 features after preprocessing) —
sourced from Kaggle: [Heart Disease Data](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)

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

## Results

| Model | Accuracy | F1 Score |
|-------|----------|----------|
| Decision Tree (Baseline) | 76.63% | 79.02% |
| Random Forest | 80.43% | 83.02% |
| Random Forest (Tuned) | 80.43% | 83.02% |

![Model Comparison](results/model_comparison.png)

## Key Findings
- **Multi-seed validation (10 seeds)**: Random Forest averaged 79.4% accuracy (±1.92% std)
  vs Decision Tree's 71.9% (±4.94% std) — confirming Random Forest is both more
  accurate AND more stable across different data splits.

- Random Forest outperformed the single Decision Tree by **+3.8% accuracy**
  and **+4.0% F1 score**, confirming that ensemble methods reduce overfitting
  and generalize better on clinical data.
- The tuned and default Random Forest tied on this test split despite using
  *different* hyperparameters — a small-test-set coincidence, not evidence that
  tuning doesn't matter. See `multi_seed_evaluation.py` for a robustness check
  across 10 random seeds.

## Repository Structure

```
heart-disease-decision-tree-random-forest/
├── README.md                    # this file
├── paper.md                     # full write-up
├── notebookd680b1b91c.ipynb     # original training/evaluation pipeline
├── multi_seed_evaluation.py     # NEW: robustness check across 10 seeds
├── results.csv                  # Accuracy/F1 for both models (single split)
└── results/
    ├── model_comparison.png
    └── multi_seed_results.csv   # generated after running multi_seed_evaluation.py
```

## How to Reproduce

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)
2. Run `notebookd680b1b91c.ipynb` end-to-end for the original single-split result
3. Run `multi_seed_evaluation.py` inside the same Kaggle environment for the
   multi-seed robustness check (10 seeds, mean ± std reported)

## References
Detrano, R., et al. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *American Journal of Cardiology*, 64(5), 304–310.
Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
