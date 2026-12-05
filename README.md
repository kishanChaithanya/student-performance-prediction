# Student Performance Prediction Using Machine Learning

An end-to-end Python & Machine Learning regression application that predicts a student's final academic grade (`G3`, scale `0–20`) using the **UCI Student Performance Dataset** (`student-mat.csv` and `student-por.csv`).

## Project Overview

- **Objective**: Predict final academic grades (`G3`) from study habits, attendance, family background, educational support, and prior term grades (`G1`, `G2`).
- **Dataset Separation**: Mathematics (`n = 395`) and Portuguese (`n = 649`) are modeled separately because **382 students appear in both datasets** (verified via UCI's `student-merge.R` keys). Keeping them separate prevents duplicate-student leakage across train/test splits.
- **Two-Experiment Design**:
  1. **Full-Feature Model (`full`)**: Includes `G1` and `G2` alongside engineered momentum/average features. Best suited for mid-to-late semester grade forecasting.
  2. **Early Prediction Model (`early`)**: Excludes `G1` and `G2`, relying exclusively on information available prior to examinations. Best suited for early-warning academic advising.

## Project Structure

```text
student-performance-prediction/
  data/
    student-mat.csv
    student-por.csv
    student-merge.R
    student.txt
  models/
    math/
      full/    # trained pipelines + preprocessor.joblib + best_model.joblib
      early/
    por/
      full/
      early/
    training_manifest.json
    evaluation_summary.json
  notebooks/
    student_performance_eda_and_modeling.ipynb
  reports/
    figures/   # EDA & diagnostic plots
    evaluation_report.md
  src/
    __init__.py
    data_preprocessing.py
    train.py
    evaluate.py
    predict.py
  app.py
  requirements.txt
  README.md
```

## Methodology

- **Leakage-Free Preprocessing (`src/data_preprocessing.py`)**:
  - Reproducible `80/20` train-test split (`random_state=42`) performed prior to any fitting.
  - Row-wise engineered features (`parent_edu_avg`, `parent_edu_max`, `total_alcohol`, `study_to_freetime_ratio`, `has_past_failures`, `absences_log`, plus `prev_grade_avg` and `grade_trend` in `full` mode).
  - `ColumnTransformer` with `SimpleImputer` (median/most-frequent), `StandardScaler` (for linear/regularized models), and `OneHotEncoder(handle_unknown="ignore")`.
- **Models Compared (`src/train.py`)**:
  1. Simple Linear Regression (single strongest training-set numeric predictor)
  2. Multiple Linear Regression
  3. Ridge Regression (`GridSearchCV` 5-fold CV tuning `alpha`)
  4. Lasso Regression (`GridSearchCV` 5-fold CV tuning `alpha`)
  5. Random Forest Regressor (`GridSearchCV` 5-fold CV tuning tree depth, estimators, leaf size, and feature sampling)
- **Evaluation Metrics (`src/evaluate.py`)**: MAE, MSE, RMSE, R², and 5-fold cross-validated RMSE & R².

## Model Evaluation Summary

| Subject | Scenario | Best Model | Test MAE | Test RMSE | Test R² |
|---|---|---|---:|---:|---:|
| Mathematics | Full-Feature (with G1 & G2) | Random Forest Regressor | 1.1620 | 1.9347 | 0.8174 |
| Mathematics | Early Prediction (without G1 & G2) | Random Forest Regressor | 3.1931 | 3.9571 | 0.2363 |
| Portuguese | Full-Feature (with G1 & G2) | Simple Linear Regression (`G2`) | 0.7306 | 1.1311 | 0.8688 |
| Portuguese | Early Prediction (without G1 & G2) | Random Forest Regressor | 1.9701 | 2.7547 | 0.2219 |

Full comparison tables and diagnostic figures are saved in [evaluation_report.md](reports/evaluation_report.md).

## Installation & Setup

```bash
cd student-performance-prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training & Evaluation Commands

1. **Train all Scikit-learn pipelines and save Joblib artifacts:**
   ```bash
   python -m src.train
   ```
2. **Evaluate models, generate EDA & diagnostic plots, and write reports:**
   ```bash
   python -m src.evaluate
   ```
3. **Run sample CLI inference check:**
   ```bash
   python -m src.predict
   ```

## Launch Streamlit Application

```bash
streamlit run app.py
```

> **Educational Disclaimer**: This application is an educational prediction tool intended to support academic exploration and early-warning insights. It is **not** a definitive assessment of a student's ability or potential.
