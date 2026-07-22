# heart-disease-decision-tree-random-forest
"Comparing Decision Tree and Random Forest classifiers for heart disease prediction"
# Heart Disease Prediction: Decision Tree vs Random Forest

A comparative study evaluating Decision Tree and Random Forest classifiers 
for predicting heart disease using the UCI Heart Disease dataset.

## Author
Malahil Ghauri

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

- Random Forest outperformed the single Decision Tree by **+3.8% accuracy** 
  and **+4.0% F1 score**, confirming that ensemble methods reduce overfitting 
  and generalize better on clinical data.
- Hyperparameter tuning (GridSearchCV over `n_estimators`, `max_depth`, 
  `min_samples_split`) did not improve beyond the default configuration, 
  suggesting the default Random Forest settings were already well-suited 
  to this dataset size.

## Repository Structure
