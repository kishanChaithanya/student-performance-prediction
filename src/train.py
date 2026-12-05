"""Model training script for Student Performance Prediction (Mathematics & Portuguese; Full & Early experiments)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

# Ensure project root is on sys.path when invoked as `python src/train.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (
    EXPERIMENT_LABELS,
    SUBJECT_LABELS,
    ExperimentType,
    SubjectType,
    build_preprocessing_pipeline,
    build_single_feature_preprocessor,
    get_split_data,
    select_best_single_numeric_feature,
)

MODELS_DIR = PROJECT_ROOT / "models"
RANDOM_STATE = 42
TEST_SIZE = 0.2

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "simple_linear": "Simple Linear Regression",
    "multiple_linear": "Multiple Linear Regression",
    "ridge": "Ridge Regression",
    "lasso": "Lasso Regression",
    "random_forest": "Random Forest Regressor",
}


def build_model_candidates(
    single_feature: str,
    experiment: ExperimentType,
) -> dict[str, tuple[Pipeline, dict[str, list[Any]] | None]]:
    """Construct Scikit-learn Pipelines and optional CV hyperparameter grids for all 5 regression models."""
    candidates: dict[str, tuple[Pipeline, dict[str, list[Any]] | None]] = {}

    # 1. Simple Linear Regression (single strongest numeric predictor selected on X_train)
    simple_pipe = Pipeline(
        steps=[
            ("preprocessor", build_single_feature_preprocessor(single_feature)),
            ("regressor", LinearRegression()),
        ]
    )
    candidates["simple_linear"] = (simple_pipe, None)

    # 2. Multiple Linear Regression (all features in experiment)
    multiple_pipe = Pipeline(
        steps=[
            ("preprocessing", build_preprocessing_pipeline(experiment=experiment, scale_numeric=True)),
            ("regressor", LinearRegression()),
        ]
    )
    candidates["multiple_linear"] = (multiple_pipe, None)

    # 3. Ridge Regression (L2 regularization)
    ridge_pipe = Pipeline(
        steps=[
            ("preprocessing", build_preprocessing_pipeline(experiment=experiment, scale_numeric=True)),
            ("regressor", Ridge(random_state=RANDOM_STATE)),
        ]
    )
    ridge_grid = {"regressor__alpha": np.logspace(-2, 4, 30).tolist()}
    candidates["ridge"] = (ridge_pipe, ridge_grid)

    # 4. Lasso Regression (L1 regularization + implicit feature selection)
    lasso_pipe = Pipeline(
        steps=[
            ("preprocessing", build_preprocessing_pipeline(experiment=experiment, scale_numeric=True)),
            ("regressor", Lasso(max_iter=20000, random_state=RANDOM_STATE)),
        ]
    )
    lasso_grid = {"regressor__alpha": np.logspace(-3, 1, 30).tolist()}
    candidates["lasso"] = (lasso_pipe, lasso_grid)

    # 5. Random Forest Regressor (non-linear ensemble)
    rf_pipe = Pipeline(
        steps=[
            ("preprocessing", build_preprocessing_pipeline(experiment=experiment, scale_numeric=False)),
            ("regressor", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)),
        ]
    )
    rf_grid = {
        "regressor__n_estimators": [150, 300],
        "regressor__max_depth": [None, 6, 10],
        "regressor__min_samples_leaf": [2, 4],
        "regressor__max_features": ["sqrt", 0.7],
    }
    candidates["random_forest"] = (rf_pipe, rf_grid)

    return candidates


def train_experiment(
    subject: SubjectType,
    experiment: ExperimentType,
    save_dir: Path | None = None,
) -> dict[str, Any]:
    """Train all 5 models for a given (subject, experiment) pair and save pipelines via Joblib."""
    out_dir = (save_dir or MODELS_DIR) / subject / experiment
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = get_split_data(
        subject=subject,
        experiment=experiment,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    # Select best single predictor strictly on training split
    single_feature, single_corr = select_best_single_numeric_feature(
        X_train=X_train,
        y_train=y_train,
        experiment=experiment,
    )

    # Fit and save standalone preprocessing pipeline (fit on X_train only)
    standalone_preprocessor = build_preprocessing_pipeline(experiment=experiment, scale_numeric=True)
    standalone_preprocessor.fit(X_train, y_train)
    preprocessor_path = out_dir / "preprocessor.joblib"
    joblib.dump(standalone_preprocessor, preprocessor_path)

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_model_candidates(single_feature=single_feature, experiment=experiment)

    trained_models: dict[str, dict[str, Any]] = {}
    for model_key, (pipeline, param_grid) in candidates.items():
        if param_grid is not None:
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                cv=cv,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train, y_train)
            best_estimator = search.best_estimator_
            best_params = {k.replace("regressor__", ""): v for k, v in search.best_params_.items()}
            best_cv_rmse = float(-search.best_score_)
        else:
            pipeline.fit(X_train, y_train)
            best_estimator = pipeline
            best_params = {}
            best_cv_rmse = None

        model_path = out_dir / f"{model_key}.joblib"
        joblib.dump(best_estimator, model_path)

        trained_models[model_key] = {
            "display_name": MODEL_DISPLAY_NAMES[model_key],
            "model_path": str(model_path.relative_to(PROJECT_ROOT)),
            "best_params": best_params,
            "grid_cv_rmse": best_cv_rmse,
        }

    return {
        "subject": subject,
        "subject_label": SUBJECT_LABELS[subject],
        "experiment": experiment,
        "experiment_label": EXPERIMENT_LABELS[experiment],
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "single_linear_feature": single_feature,
        "single_linear_abs_corr": round(single_corr, 4),
        "preprocessor_path": str(preprocessor_path.relative_to(PROJECT_ROOT)),
        "models": trained_models,
    }


def train_all() -> dict[str, Any]:
    """Train models for both subjects (math, por) and both experiments (full, early)."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "experiments": {},
    }

    subjects: list[SubjectType] = ["math", "por"]
    experiments: list[ExperimentType] = ["full", "early"]

    for subject in subjects:
        manifest["experiments"][subject] = {}
        for experiment in experiments:
            print(f"[Train] Subject={SUBJECT_LABELS[subject]} | Experiment={EXPERIMENT_LABELS[experiment]}")
            result = train_experiment(subject=subject, experiment=experiment)
            manifest["experiments"][subject][experiment] = result
            print(
                f"  -> Trained 5 pipelines (Simple Linear feature: '{result['single_linear_feature']}', "
                f"|r|={result['single_linear_abs_corr']:.3f})"
            )

    manifest_path = MODELS_DIR / "training_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved training manifest to {manifest_path}")
    return manifest


if __name__ == "__main__":
    train_all()
