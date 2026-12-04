"""Build heart_disease_uci.csv from the UCI Machine Learning Repository
archive (no login needed), so the evaluation can be reproduced locally.

Source: https://archive.ics.uci.edu/dataset/45/heart+disease
File:  heart_disease.zip -> processed.{cleveland,hungarian,switzerland,va}.data

The four processed files hold the same 14 columns as the Kaggle copy
(redwankarimsony/heart-disease-data, heart_disease_uci.csv), in the same
order the combined file uses: Cleveland (303), Hungarian (294),
Switzerland (123), VA Long Beach (200) = 920 rows.

IMPORTANT: the Kaggle file stores the categorical columns as words
('Male'/'Female', 'typical angina', 'True'/'False', ...), not the numeric
codes in the .data files. That matters because the pipeline Label-encodes
them: the integer each category gets depends on alphabetical order of the
words. So we translate the numeric codes back to the Kaggle words using
the UCI codebook (heart-disease.names), verified against the first rows
of the Kaggle file as quoted in public write-ups:
  sex: 0 Female, 1 Male
  cp: 1 typical angina, 2 atypical angina, 3 non-anginal, 4 asymptomatic
  fbs: 0 False, 1 True
  restecg: 0 normal, 1 ST-T abnormality, 2 lv hypertrophy
  exang: 0 False, 1 True
  slope: 1 upsloping, 2 flat, 3 downsloping
  thal: 3 normal, 6 fixed defect, 7 reversable defect

We add `id` (row number) and `dataset` (site name) to match the Kaggle
file's layout; both are dropped by the pipeline before modelling.

Run: python3 build_data.py
"""
import zipfile

import pandas as pd

COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalch", "exang", "oldpeak", "slope", "ca", "thal", "num"]

SITES = [
    ("processed.cleveland.data", "Cleveland"),
    ("processed.hungarian.data", "Hungarian"),
    ("processed.switzerland.data", "Switzerland"),
    ("processed.va.data", "VA Long Beach"),
]

CODEBOOK = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {1: "typical angina", 2: "atypical angina",
           3: "non-anginal", 4: "asymptomatic"},
    "fbs": {0: "False", 1: "True"},
    "restecg": {0: "normal", 1: "ST-T abnormality", 2: "lv hypertrophy"},
    "exang": {0: "False", 1: "True"},
    "slope": {1: "upsloping", 2: "flat", 3: "downsloping"},
    "thal": {3: "normal", 6: "fixed defect", 7: "reversable defect"},
}

frames = []
with zipfile.ZipFile("data/heart_disease.zip") as z:
    for fname, site in SITES:
        df = pd.read_csv(z.open(fname), header=None, names=COLS,
                         na_values=["?"])
        df["dataset"] = site
        frames.append(df)

combined = pd.concat(frames, ignore_index=True)
for col, mapping in CODEBOOK.items():
    combined[col] = combined[col].map(mapping)

combined.insert(0, "id", range(1, len(combined) + 1))
combined = combined[["id", "age", "sex", "dataset", "cp", "trestbps",
                     "chol", "fbs", "restecg", "thalch", "exang",
                     "oldpeak", "slope", "ca", "thal", "num"]]

combined.to_csv("data/heart_disease_uci.csv", index=False)
print(f"rows: {len(combined)}")
print(combined["dataset"].value_counts())
print(f"missing values:\n{combined.isnull().sum()}")
print("saved: data/heart_disease_uci.csv")
