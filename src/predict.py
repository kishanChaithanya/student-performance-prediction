"""Inference utilities for loading saved pipelines and generating student grade predictions."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (
    DEFAULT_STUDENT_PROFILE,
    ExperimentType,
    SubjectType,
    get_raw_feature_columns,
)

MODELS_DIR = PROJECT_ROOT / "models"


def categorize_performance(grade: float) -> tuple[str, str]:
    """Map a 0–20 grade prediction to an academic performance category and color token."""
    if grade >= 16.0:
        return "Excellent", "green"
    if grade >= 14.0:
        return "Good", "blue"
    if grade >= 12.0:
        return "Satisfactory", "teal"
    if grade >= 10.0:
        return "Sufficient (Pass)", "orange"
    return "Needs Support (At Risk)", "red"


def load_evaluation_summary() -> dict[str, Any]:
    """Load the saved evaluation summary JSON."""
    summary_path = MODELS_DIR / "evaluation_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Evaluation summary not found at {summary_path}. Run `python -m src.train` and `python -m src.evaluate` first."
        )
    with summary_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_model_pipeline(
    subject: SubjectType,
    experiment: ExperimentType,
    model_key: str = "best_model",
) -> Any:
    """Load a trained Scikit-learn Pipeline saved via Joblib."""
    model_path = MODELS_DIR / subject / experiment / f"{model_key}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found at {model_path}.")
    return joblib.load(model_path)


def build_input_dataframe(
    student_inputs: dict[str, Any],
    experiment: ExperimentType,
) -> pd.DataFrame:
    """Merge user-provided inputs onto baseline defaults and order columns for the target experiment."""
    expected_cols = get_raw_feature_columns(experiment)
    record: dict[str, Any] = {}
    for col in expected_cols:
        record[col] = student_inputs.get(col, DEFAULT_STUDENT_PROFILE[col])
    return pd.DataFrame([record], columns=expected_cols)


def format_factor_highlights(
    student_inputs: dict[str, Any],
    experiment: ExperimentType,
    top_importances: list[dict[str, Any]],
) -> list[str]:
    """Generate human-readable observations linking student inputs to key predictive factors."""
    highlights: list[str] = []

    if experiment == "full":
        g1 = float(student_inputs.get("G1", DEFAULT_STUDENT_PROFILE["G1"]))
        g2 = float(student_inputs.get("G2", DEFAULT_STUDENT_PROFILE["G2"]))
        highlights.append(
            f"Prior period grades (G1 = {g1:.0f}, G2 = {g2:.0f}; trend = {g2 - g1:+.0f}) "
            "strongly anchor the full-feature forecast."
        )

    failures = int(student_inputs.get("failures", DEFAULT_STUDENT_PROFILE["failures"]))
    if failures > 0:
        highlights.append(f"Past class failures ({failures}) exert downward pressure on predicted performance.")
    else:
        highlights.append("Zero past class failures is a positive indicator for grade stability.")

    studytime = int(student_inputs.get("studytime", DEFAULT_STUDENT_PROFILE["studytime"]))
    study_map = {1: "<2 hrs/week", 2: "2–5 hrs/week", 3: "5–10 hrs/week", 4: ">10 hrs/week"}
    highlights.append(f"Weekly study time ({study_map.get(studytime, studytime)}) directly shapes academic readiness.")

    absences = int(student_inputs.get("absences", DEFAULT_STUDENT_PROFILE["absences"]))
    if absences >= 10:
        highlights.append(f"High school absences ({absences}) may signal attendance-related risk.")
    else:
        highlights.append(f"Low-to-moderate absences ({absences}) support consistent classroom engagement.")

    medu = int(student_inputs.get("Medu", DEFAULT_STUDENT_PROFILE["Medu"]))
    fedu = int(student_inputs.get("Fedu", DEFAULT_STUDENT_PROFILE["Fedu"]))
    highlights.append(f"Family education average ({(medu + fedu) / 2.0:.1f} / 4.0) contributes socio-academic context.")

    if top_importances:
        top_names = ", ".join(item["feature"] for item in top_importances[:5])
        highlights.append(f"Top model features overall: {top_names}.")

    return highlights


def predict_student_grade(
    student_inputs: dict[str, Any],
    subject: SubjectType = "math",
    experiment: ExperimentType = "full",
    model_key: str = "best_model",
) -> dict[str, Any]:
    """Predict final grade G3 (0–20) with category, metrics, and factor explanations."""
    summary = load_evaluation_summary()
    exp_summary = summary["experiments"][subject][experiment]

    pipeline = load_model_pipeline(subject=subject, experiment=experiment, model_key=model_key)
    input_df = build_input_dataframe(student_inputs=student_inputs, experiment=experiment)

    raw_pred = float(pipeline.predict(input_df)[0])
    clipped_pred = float(np.clip(raw_pred, 0.0, 20.0))
    category, color = categorize_performance(clipped_pred)

    active_key = exp_summary["best_model_key"] if model_key == "best_model" else model_key
    active_metrics = next(
        (m for m in exp_summary["models"] if m["model_key"] == active_key),
        exp_summary["models"][0],
    )

    return {
        "subject": subject,
        "experiment": experiment,
        "model_key": active_key,
        "model_name": active_metrics["model_name"],
        "raw_prediction": round(raw_pred, 2),
        "predicted_grade": round(clipped_pred, 2),
        "performance_category": category,
        "category_color": color,
        "metrics": active_metrics,
        "all_model_metrics": exp_summary["models"],
        "top_feature_importances": exp_summary["top_feature_importances"],
        "factor_highlights": format_factor_highlights(
            student_inputs=student_inputs,
            experiment=experiment,
            top_importances=exp_summary["top_feature_importances"],
        ),
    }


if __name__ == "__main__":
    sample_full = {
        "age": 17,
        "sex": "F",
        "studytime": 3,
        "failures": 0,
        "absences": 2,
        "G1": 14,
        "G2": 15,
        "Medu": 4,
        "Fedu": 3,
        "internet": "yes",
        "schoolsup": "no",
    }
    print("Full Math Prediction:", json.dumps(predict_student_grade(sample_full, "math", "full"), indent=2))
    print("Early Math Prediction:", json.dumps(predict_student_grade(sample_full, "math", "early"), indent=2))
