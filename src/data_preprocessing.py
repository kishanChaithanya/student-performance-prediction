"""Data loading, schema definitions, feature engineering, and leakage-free preprocessing pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SubjectType = Literal["math", "por"]
ExperimentType = Literal["full", "early"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

DATASET_FILES: dict[SubjectType, Path] = {
    "math": DATA_DIR / "student-mat.csv",
    "por": DATA_DIR / "student-por.csv",
}

SUBJECT_LABELS: dict[SubjectType, str] = {
    "math": "Mathematics",
    "por": "Portuguese",
}

EXPERIMENT_LABELS: dict[ExperimentType, str] = {
    "full": "Full-Feature Model (with G1 & G2)",
    "early": "Early Prediction Model (without G1 & G2)",
}

TARGET_COL = "G3"
GRADE_HISTORY_COLS = ["G1", "G2"]

# Keys from UCI's student-merge.R identifying overlapping students across Math & Portuguese
OVERLAP_MERGE_KEYS = [
    "school",
    "sex",
    "age",
    "address",
    "famsize",
    "Pstatus",
    "Medu",
    "Fedu",
    "Mjob",
    "Fjob",
    "reason",
    "nursery",
    "internet",
]

BASE_NUMERIC_FEATURES = [
    "age",
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
]

BASE_CATEGORICAL_FEATURES = [
    "school",
    "sex",
    "address",
    "famsize",
    "Pstatus",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
]

ENGINEERED_NUMERIC_EARLY = [
    "parent_edu_avg",
    "parent_edu_max",
    "total_alcohol",
    "study_to_freetime_ratio",
    "has_past_failures",
    "absences_log",
]

ENGINEERED_NUMERIC_FULL = ENGINEERED_NUMERIC_EARLY + [
    "prev_grade_avg",
    "grade_trend",
]

# Sensible defaults (dataset-aligned modal/median baseline) for optional background attributes
DEFAULT_STUDENT_PROFILE: dict[str, str | int] = {
    "school": "GP",
    "sex": "F",
    "age": 17,
    "address": "U",
    "famsize": "GT3",
    "Pstatus": "T",
    "Medu": 2,
    "Fedu": 2,
    "Mjob": "other",
    "Fjob": "other",
    "reason": "course",
    "guardian": "mother",
    "traveltime": 1,
    "studytime": 2,
    "failures": 0,
    "schoolsup": "no",
    "famsup": "yes",
    "paid": "no",
    "activities": "yes",
    "nursery": "yes",
    "higher": "yes",
    "internet": "yes",
    "romantic": "no",
    "famrel": 4,
    "freetime": 3,
    "goout": 3,
    "Dalc": 1,
    "Walc": 2,
    "health": 4,
    "absences": 4,
    "G1": 11,
    "G2": 11,
}


def load_dataset(subject: SubjectType) -> pd.DataFrame:
    """Load either the Mathematics or Portuguese UCI Student Performance dataset."""
    if subject not in DATASET_FILES:
        raise ValueError(f"Unknown subject '{subject}'. Choose from {list(DATASET_FILES)}.")
    path = DATASET_FILES[subject]
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at {path}")
    df = pd.read_csv(path, sep=";")
    return df


def analyze_subject_overlap() -> dict[str, int]:
    """Count overlapping students across student-mat.csv and student-por.csv using student-merge.R keys."""
    df_mat = load_dataset("math")
    df_por = load_dataset("por")
    merged = pd.merge(df_mat, df_por, on=OVERLAP_MERGE_KEYS, suffixes=("_mat", "_por"))
    return {
        "math_rows": int(len(df_mat)),
        "por_rows": int(len(df_por)),
        "overlap_rows": int(len(merged)),
    }


def get_raw_feature_columns(experiment: ExperimentType) -> list[str]:
    """Return raw input column names expected for the specified experiment."""
    cols = BASE_NUMERIC_FEATURES + BASE_CATEGORICAL_FEATURES
    if experiment == "full":
        return cols + GRADE_HISTORY_COLS
    if experiment == "early":
        return cols
    raise ValueError(f"Unknown experiment '{experiment}'. Choose 'full' or 'early'.")


def get_split_data(
    subject: SubjectType,
    experiment: ExperimentType,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load dataset, separate features/target for the experiment, and perform a reproducible train-test split."""
    df = load_dataset(subject)
    feature_cols = get_raw_feature_columns(experiment)
    X = df[feature_cols].copy()
    y = df[TARGET_COL].astype(float).copy()
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


class StudentFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain-driven features row-wise without any target or cross-row leakage."""

    def __init__(self, experiment: ExperimentType = "full") -> None:
        self.experiment = experiment

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "StudentFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        medu = pd.to_numeric(df["Medu"], errors="coerce")
        fedu = pd.to_numeric(df["Fedu"], errors="coerce")
        dalc = pd.to_numeric(df["Dalc"], errors="coerce")
        walc = pd.to_numeric(df["Walc"], errors="coerce")
        studytime = pd.to_numeric(df["studytime"], errors="coerce")
        freetime = pd.to_numeric(df["freetime"], errors="coerce")
        failures = pd.to_numeric(df["failures"], errors="coerce")
        absences = pd.to_numeric(df["absences"], errors="coerce").clip(lower=0)

        df["parent_edu_avg"] = (medu + fedu) / 2.0
        df["parent_edu_max"] = np.maximum(medu, fedu)
        df["total_alcohol"] = (dalc * 5.0 + walc * 2.0) / 7.0
        df["study_to_freetime_ratio"] = studytime / (freetime + 1.0)
        df["has_past_failures"] = (failures > 0).astype(float)
        df["absences_log"] = np.log1p(absences)

        if self.experiment == "full":
            g1 = pd.to_numeric(df["G1"], errors="coerce")
            g2 = pd.to_numeric(df["G2"], errors="coerce")
            df["prev_grade_avg"] = (g1 + g2) / 2.0
            df["grade_trend"] = g2 - g1

        return df


def build_preprocessor(
    experiment: ExperimentType,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a leakage-free ColumnTransformer for numerical and categorical features."""
    if experiment == "full":
        numeric_cols = BASE_NUMERIC_FEATURES + GRADE_HISTORY_COLS + ENGINEERED_NUMERIC_FULL
    elif experiment == "early":
        numeric_cols = BASE_NUMERIC_FEATURES + ENGINEERED_NUMERIC_EARLY
    else:
        raise ValueError(f"Unknown experiment '{experiment}'.")

    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, BASE_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_preprocessing_pipeline(
    experiment: ExperimentType,
    scale_numeric: bool = True,
) -> Pipeline:
    """Combine feature engineering and column preprocessing into one Scikit-learn Pipeline."""
    return Pipeline(
        steps=[
            ("feature_engineering", StudentFeatureEngineer(experiment=experiment)),
            ("preprocessor", build_preprocessor(experiment=experiment, scale_numeric=scale_numeric)),
        ]
    )


def build_single_feature_preprocessor(feature_name: str) -> ColumnTransformer:
    """Build a ColumnTransformer for Simple Linear Regression on one selected numeric feature."""
    single_num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("single_num", single_num_pipeline, [feature_name])],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def select_best_single_numeric_feature(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    experiment: ExperimentType,
) -> tuple[str, float]:
    """Identify the single numeric feature most strongly correlated with target on training data only."""
    candidate_cols = list(BASE_NUMERIC_FEATURES)
    if experiment == "full":
        candidate_cols.extend(GRADE_HISTORY_COLS)

    best_feature = candidate_cols[0]
    best_abs_corr = -1.0
    for col in candidate_cols:
        series = pd.to_numeric(X_train[col], errors="coerce")
        corr = series.corr(y_train)
        if pd.notna(corr) and abs(corr) > best_abs_corr:
            best_abs_corr = abs(float(corr))
            best_feature = col
    return best_feature, best_abs_corr


def rank_features_f_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    experiment: ExperimentType,
    top_k: int = 15,
) -> pd.DataFrame:
    """Compute univariate F-regression scores on training data only to guide feature selection analysis."""
    prep = build_preprocessing_pipeline(experiment=experiment, scale_numeric=True)
    X_transformed = prep.fit_transform(X_train, y_train)
    feature_names = prep.named_steps["preprocessor"].get_feature_names_out()

    selector = SelectKBest(score_func=f_regression, k="all")
    selector.fit(X_transformed, y_train)

    ranking = pd.DataFrame(
        {
            "feature": feature_names,
            "f_score": selector.scores_,
            "p_value": selector.pvalues_,
        }
    ).sort_values("f_score", ascending=False, na_position="last")

    return ranking.head(top_k).reset_index(drop=True)
