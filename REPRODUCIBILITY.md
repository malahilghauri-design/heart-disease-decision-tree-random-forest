# Reproducibility: Heart Disease Risk Check

- Python 3.12.3, scikit-learn 1.10.0, matplotlib 3.11.2 on the
  measurement machine, 12 December 2026. `requirements.txt` pins the
  app environment, including scikit-learn 1.9.1 for the stored
  3 December 2026 tables. Small second-decimal differences between
  the two runs come from the library version.
- Data: `data/heart_disease_uci.csv`, 920 patients, rebuilt from the
  UCI archive by `build_data.py`. Target is disease present or not.
  Columns ca, thal and slope are dropped. Missing numeric values use
  the median and missing categorical values use the mode, computed
  on the full dataset before splitting, matching the original
  notebook pipeline. That ordering is a known weakness and is stated
  in the README limitations.
- Comparison: `python3 scripts/run_comparison.py`. It trains B0
  Decision Tree, P1 Random Forest and P2 Gradient Boosting on seeds
  0 to 9 plus a tuned Random Forest on seed 42, and writes
  `results/comparison.json`, `results/comparison.csv` and
  `results/comparison.png`. It saves no model file.
- Original evaluation: `evaluate.py` also writes the served model
  file for the demo app. Run it only when that file should change.
- Tests: `python3 -m pytest tests/ -q`.
