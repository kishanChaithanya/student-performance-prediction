# Student Performance Prediction — Model Evaluation Report

## 1. Dataset Overview & Subject Separation
- **Mathematics (`student-mat.csv`)**: 395 students, 33 columns, 0 missing values, Mean G3 = 10.415 (SD = 4.581).
- **Portuguese (`student-por.csv`)**: 649 students, 33 columns, 0 missing values, Mean G3 = 11.906 (SD = 3.231).
- **Cross-Subject Overlap**: 382 students appear in both datasets (verified using UCI `student-merge.R` keys). Keeping Mathematics and Portuguese separate prevents duplicate-student data leakage.

## 2. Two-Experiment Design
1. **Full-Feature Model (`full`)**: Includes `G1` and `G2` plus engineered momentum/average features. Best suited for mid-to-late semester grade forecasting.
2. **Early Prediction Model (`early`)**: Excludes `G1` and `G2`. Best suited for early-warning academic advising before graded exams take place.

## 3. Results — Mathematics
### Full-Feature Model (with G1 & G2)
- **Best Model**: **Random Forest Regressor** (Test RMSE = 1.9347, Test R² = 0.8174)
- **Simple Linear Predictor**: `G2` (|r| = 0.9079)

| Model | MAE | MSE | RMSE | R² | 5-Fold CV RMSE | 5-Fold CV R² |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest Regressor | 1.1620 | 3.7432 | 1.9347 | 0.8174 | 1.5161 ± 0.3933 | 0.8858 |
| Lasso Regression | 1.3929 | 4.1835 | 2.0454 | 0.7960 | 1.7197 ± 0.3554 | 0.8515 |
| Simple Linear Regression | 1.2087 | 4.2162 | 2.0533 | 0.7944 | 1.8793 ± 0.4430 | 0.8229 |
| Ridge Regression | 1.5204 | 4.7129 | 2.1709 | 0.7702 | 1.7707 ± 0.3209 | 0.8427 |
| Multiple Linear Regression | 1.6688 | 5.0545 | 2.2482 | 0.7535 | 1.8968 ± 0.2550 | 0.8198 |

### Early Prediction Model (without G1 & G2)
- **Best Model**: **Random Forest Regressor** (Test RMSE = 3.9571, Test R² = 0.2363)
- **Simple Linear Predictor**: `failures` (|r| = 0.3738)

| Model | MAE | MSE | RMSE | R² | 5-Fold CV RMSE | 5-Fold CV R² |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest Regressor | 3.1931 | 15.6588 | 3.9571 | 0.2363 | 3.9416 ± 0.3384 | 0.2093 |
| Ridge Regression | 3.2861 | 16.7444 | 4.0920 | 0.1834 | 4.1322 ± 0.3828 | 0.1363 |
| Multiple Linear Regression | 3.3774 | 17.0116 | 4.1245 | 0.1704 | 4.4296 ± 0.3654 | -0.0251 |
| Lasso Regression | 3.3395 | 17.1138 | 4.1369 | 0.1654 | 4.1663 ± 0.3806 | 0.1201 |
| Simple Linear Regression | 3.4755 | 18.8756 | 4.3446 | 0.0795 | 4.2632 ± 0.5304 | 0.0881 |

## 3. Results — Portuguese
### Full-Feature Model (with G1 & G2)
- **Best Model**: **Simple Linear Regression** (Test RMSE = 1.1311, Test R² = 0.8688)
- **Simple Linear Predictor**: `G2` (|r| = 0.9148)

| Model | MAE | MSE | RMSE | R² | 5-Fold CV RMSE | 5-Fold CV R² |
|---|---:|---:|---:|---:|---:|---:|
| Simple Linear Regression | 0.7306 | 1.2793 | 1.1311 | 0.8688 | 1.2938 ± 0.2612 | 0.8360 |
| Lasso Regression | 0.7014 | 1.2891 | 1.1354 | 0.8678 | 1.2809 ± 0.2737 | 0.8398 |
| Ridge Regression | 0.7163 | 1.3629 | 1.1674 | 0.8602 | 1.3034 ± 0.2763 | 0.8336 |
| Multiple Linear Regression | 0.7805 | 1.5324 | 1.2379 | 0.8429 | 1.3324 ± 0.2523 | 0.8259 |
| Random Forest Regressor | 0.7583 | 1.5851 | 1.2590 | 0.8375 | 1.2529 ± 0.2327 | 0.8438 |

### Early Prediction Model (without G1 & G2)
- **Best Model**: **Random Forest Regressor** (Test RMSE = 2.7547, Test R² = 0.2219)
- **Simple Linear Predictor**: `failures` (|r| = 0.3995)

| Model | MAE | MSE | RMSE | R² | 5-Fold CV RMSE | 5-Fold CV R² |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest Regressor | 1.9701 | 7.5881 | 2.7547 | 0.2219 | 2.6487 ± 0.3559 | 0.3139 |
| Ridge Regression | 2.0412 | 7.7610 | 2.7859 | 0.2041 | 2.7163 ± 0.3093 | 0.2696 |
| Lasso Regression | 2.0609 | 7.8246 | 2.7972 | 0.1976 | 2.7190 ± 0.3094 | 0.2652 |
| Multiple Linear Regression | 2.1633 | 8.4007 | 2.8984 | 0.1385 | 2.7517 ± 0.3074 | 0.2452 |
| Simple Linear Regression | 2.2554 | 8.7222 | 2.9533 | 0.1056 | 2.9746 ± 0.3352 | 0.1327 |
