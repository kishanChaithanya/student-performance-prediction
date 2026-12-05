"""Model evaluation, EDA visualization, diagnostics, and report generation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (
    EXPERIMENT_LABELS,
    SUBJECT_LABELS,
    ExperimentType,
    SubjectType,
    analyze_subject_overlap,
    get_split_data,
    load_dataset,
    rank_features_f_regression,
)
from src.train import MODEL_DISPLAY_NAMES, MODELS_DIR, RANDOM_STATE, TEST_SIZE

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

sns.set_theme(style="whitegrid", context="notebook", palette="deep")


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R² score."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }


def extract_feature_importance(pipeline: Any, model_key: str, top_n: int = 12) -> list[dict[str, Any]]:
    """Extract feature importance (Random Forest) or absolute standardized coefficients (linear models)."""
    regressor = pipeline.named_steps["regressor"]
    if model_key == "simple_linear":
        feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
        coefs = np.asarray(regressor.coef_, dtype=float)
        return [
            {
                "feature": str(feature_names[0]),
                "importance": round(float(abs(coefs[0])), 4),
                "direction": "positive" if coefs[0] >= 0 else "negative",
                "raw_value": round(float(coefs[0]), 4),
            }
        ]

    preprocessor = pipeline.named_steps["preprocessing"].named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(regressor, "feature_importances_"):
        importances = np.asarray(regressor.feature_importances_, dtype=float)
        rows = [
            {
                "feature": str(name),
                "importance": round(float(val), 4),
                "direction": "non-linear",
                "raw_value": round(float(val), 4),
            }
            for name, val in zip(feature_names, importances)
        ]
        rows.sort(key=lambda r: r["importance"], reverse=True)
        return rows[:top_n]

    if hasattr(regressor, "coef_"):
        coefs = np.asarray(regressor.coef_, dtype=float)
        rows = [
            {
                "feature": str(name),
                "importance": round(float(abs(val)), 4),
                "direction": "positive" if val >= 0 else "negative",
                "raw_value": round(float(val), 4),
            }
            for name, val in zip(feature_names, coefs)
        ]
        rows.sort(key=lambda r: r["importance"], reverse=True)
        return rows[:top_n]

    return []


def generate_eda_figures() -> dict[str, Any]:
    """Perform EDA across Mathematics and Portuguese datasets and save required visualizations."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df_mat = load_dataset("math")
    df_por = load_dataset("por")
    overlap_stats = analyze_subject_overlap()

    # 1. Grade Distributions (G1, G2, G3) for Math & Portuguese
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    for ax, (df, title) in zip(axes, [(df_mat, "Mathematics (n=395)"), (df_por, "Portuguese (n=649)")]):
        for col, color in [("G1", "#4C72B0"), ("G2", "#55A868"), ("G3", "#C44E52")]:
            sns.kdeplot(df[col], ax=ax, label=f"{col} (mean={df[col].mean():.1f})", linewidth=2, color=color)
        ax.hist(df["G3"], bins=21, range=(-0.5, 20.5), density=True, alpha=0.22, color="#C44E52", label="G3 histogram")
        ax.set_title(f"Grade Distribution — {title}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Grade (0–20)")
        ax.set_ylabel("Density")
        ax.set_xlim(-0.5, 20.5)
        ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "grade_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Correlation Heatmaps (numerical variables)
    key_num_cols = [
        "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
        "famrel", "freetime", "goout", "Dalc", "Walc", "health",
        "absences", "G1", "G2", "G3",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for ax, (df, title) in zip(axes, [(df_mat, "Mathematics"), (df_por, "Portuguese")]):
        corr = df[key_num_cols].corr()
        sns.heatmap(
            corr,
            ax=ax,
            cmap="RdBu_r",
            center=0,
            vmin=-1,
            vmax=1,
            annot=True,
            fmt=".2f",
            annot_kws={"size": 7},
            square=True,
        )
        ax.set_title(f"Correlation Heatmap — {title}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_heatmaps.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Study Time vs Final Grade (G3)
    study_labels = {1: "<2 hrs", 2: "2–5 hrs", 3: "5–10 hrs", 4: ">10 hrs"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (df, title) in zip(axes, [(df_mat, "Mathematics"), (df_por, "Portuguese")]):
        plot_df = df.copy()
        plot_df["study_label"] = plot_df["studytime"].map(study_labels)
        order = ["<2 hrs", "2–5 hrs", "5–10 hrs", ">10 hrs"]
        sns.boxplot(data=plot_df, x="study_label", y="G3", order=order, ax=ax, palette="Blues", hue="study_label", legend=False)
        sns.stripplot(data=plot_df, x="study_label", y="G3", order=order, ax=ax, color="#333333", alpha=0.28, size=3.5)
        ax.set_title(f"Weekly Study Time vs Final Grade — {title}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Weekly Study Time")
        ax.set_ylabel("Final Grade (G3)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "studytime_vs_g3.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Absences vs Final Grade (G3)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (df, title) in zip(axes, [(df_mat, "Mathematics"), (df_por, "Portuguese")]):
        sns.regplot(
            data=df,
            x="absences",
            y="G3",
            ax=ax,
            scatter_kws={"alpha": 0.45, "s": 28, "color": "#4C72B0"},
            line_kws={"color": "#C44E52", "linewidth": 2},
        )
        ax.set_title(f"Absences vs Final Grade — {title}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Number of School Absences")
        ax.set_ylabel("Final Grade (G3)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "absences_vs_g3.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Previous Grades (G1 & G2) vs Final Grade (G3)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True, sharey=True)
    datasets = [("Mathematics", df_mat), ("Portuguese", df_por)]
    for col_idx, (title, df) in enumerate(datasets):
        for row_idx, prev_col in enumerate(["G1", "G2"]):
            ax = axes[row_idx, col_idx]
            sns.regplot(
                data=df,
                x=prev_col,
                y="G3",
                ax=ax,
                scatter_kws={"alpha": 0.45, "s": 26, "color": "#55A868" if prev_col == "G2" else "#4C72B0"},
                line_kws={"color": "#C44E52", "linewidth": 2},
            )
            r_val = df[prev_col].corr(df["G3"])
            ax.set_title(f"{title}: {prev_col} vs G3 (r = {r_val:.3f})", fontsize=11, fontweight="bold")
            ax.set_xlabel(f"{prev_col} Grade (0–20)")
            ax.set_ylabel("Final Grade G3 (0–20)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "previous_grades_vs_g3.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    eda_summary = {
        "overlap": overlap_stats,
        "datasets": {},
    }
    for subject_key, df in [("math", df_mat), ("por", df_por)]:
        eda_summary["datasets"][subject_key] = {
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "missing_values": int(df.isna().sum().sum()),
            "zero_g3_count": int((df["G3"] == 0).sum()),
            "g3_mean": round(float(df["G3"].mean()), 3),
            "g3_std": round(float(df["G3"].std()), 3),
            "g3_median": round(float(df["G3"].median()), 3),
            "corr_with_g3": {
                col: round(float(df[col].corr(df["G3"])), 4)
                for col in ["G2", "G1", "failures", "Medu", "Fedu", "studytime", "age", "absences", "Dalc", "Walc"]
            },
        }
    return eda_summary


def plot_diagnostic_figures(
    subject: SubjectType,
    experiment: ExperimentType,
    results_df: pd.DataFrame,
    best_model_name: str,
    y_test: np.ndarray,
    y_pred_best: np.ndarray,
) -> None:
    """Generate model comparison, actual vs predicted, and residual plots for a given (subject, experiment)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    prefix = f"{subject}_{experiment}"
    title_ctx = f"{SUBJECT_LABELS[subject]} — {EXPERIMENT_LABELS[experiment]}"

    # 6. Model Performance Comparison (RMSE & R2)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    order = results_df.sort_values("RMSE")["model_name"].tolist()
    sns.barplot(data=results_df, x="RMSE", y="model_name", order=order, ax=axes[0], palette="viridis", hue="model_name", legend=False)
    axes[0].set_title(f"Test RMSE Comparison (Lower is Better)\n{title_ctx}", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("RMSE (Grade Points)")
    axes[0].set_ylabel("")

    sns.barplot(data=results_df, x="R2", y="model_name", order=order, ax=axes[1], palette="magma", hue="model_name", legend=False)
    axes[1].set_title(f"Test R² Comparison (Higher is Better)\n{title_ctx}", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("R² Score")
    axes[1].set_ylabel("")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{prefix}_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 7. Actual vs Predicted Grades
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, y_pred_best, alpha=0.65, color="#4C72B0", edgecolor="white", s=48, label="Test Predictions")
    lims = [min(0, float(np.min(y_test)), float(np.min(y_pred_best))), max(20, float(np.max(y_test)), float(np.max(y_pred_best)))]
    ax.plot(lims, lims, "--", color="#C44E52", linewidth=2, label="Ideal Prediction (y = x)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title(f"Actual vs Predicted G3 — {best_model_name}\n({title_ctx})", fontsize=11, fontweight="bold")
    ax.set_xlabel("Actual Final Grade (G3)")
    ax.set_ylabel("Predicted Final Grade (G3)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{prefix}_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 8. Residual Plots (Residuals vs Predicted + Residual Distribution)
    residuals = y_test - y_pred_best
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_pred_best, residuals, alpha=0.65, color="#55A868", edgecolor="white", s=45)
    axes[0].axhline(0, color="#C44E52", linestyle="--", linewidth=2)
    axes[0].set_title(f"Residuals vs Predicted — {best_model_name}\n({title_ctx})", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Predicted G3")
    axes[0].set_ylabel("Residual (Actual − Predicted)")

    sns.histplot(residuals, kde=True, ax=axes[1], color="#4C72B0", bins=16)
    axes[1].axvline(0, color="#C44E52", linestyle="--", linewidth=2)
    axes[1].set_title(f"Residual Distribution — {best_model_name}\n({title_ctx})", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Residual (Actual − Predicted)")
    axes[1].set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{prefix}_residuals.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_all() -> dict[str, Any]:
    """Evaluate all trained pipelines, generate visualizations, select best models, and save report."""
    manifest_path = MODELS_DIR / "training_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("training_manifest.json not found. Run `python -m src.train` first.")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    print("[Evaluate] Generating EDA visualizations...")
    eda_summary = generate_eda_figures()

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    evaluation_summary: dict[str, Any] = {
        "eda": eda_summary,
        "experiments": {},
    }

    report_lines: list[str] = [
        "# Student Performance Prediction — Model Evaluation Report",
        "",
        "## 1. Dataset Overview & Subject Separation",
        f"- **Mathematics (`student-mat.csv`)**: {eda_summary['datasets']['math']['rows']} students, "
        f"{eda_summary['datasets']['math']['columns']} columns, "
        f"{eda_summary['datasets']['math']['missing_values']} missing values, "
        f"Mean G3 = {eda_summary['datasets']['math']['g3_mean']} (SD = {eda_summary['datasets']['math']['g3_std']}).",
        f"- **Portuguese (`student-por.csv`)**: {eda_summary['datasets']['por']['rows']} students, "
        f"{eda_summary['datasets']['por']['columns']} columns, "
        f"{eda_summary['datasets']['por']['missing_values']} missing values, "
        f"Mean G3 = {eda_summary['datasets']['por']['g3_mean']} (SD = {eda_summary['datasets']['por']['g3_std']}).",
        f"- **Cross-Subject Overlap**: {eda_summary['overlap']['overlap_rows']} students appear in both datasets "
        "(verified using UCI `student-merge.R` keys). Keeping Mathematics and Portuguese separate prevents duplicate-student data leakage.",
        "",
        "## 2. Two-Experiment Design",
        "1. **Full-Feature Model (`full`)**: Includes `G1` and `G2` plus engineered momentum/average features. Best suited for mid-to-late semester grade forecasting.",
        "2. **Early Prediction Model (`early`)**: Excludes `G1` and `G2`. Best suited for early-warning academic advising before graded exams take place.",
        "",
    ]

    for subject in ["math", "por"]:
        evaluation_summary["experiments"][subject] = {}
        report_lines.append(f"## 3. Results — {SUBJECT_LABELS[subject]}")

        for experiment in ["full", "early"]:
            exp_manifest = manifest["experiments"][subject][experiment]
            X_train, X_test, y_train, y_test = get_split_data(
                subject=subject,
                experiment=experiment,
                test_size=TEST_SIZE,
                random_state=RANDOM_STATE,
            )

            model_rows: list[dict[str, Any]] = []
            best_key = None
            best_rmse = float("inf")
            best_r2 = -float("inf")
            best_pipeline = None
            best_preds = None

            for model_key, model_meta in exp_manifest["models"].items():
                model_path = PROJECT_ROOT / model_meta["model_path"]
                pipeline = joblib.load(model_path)

                y_pred = pipeline.predict(X_test)
                test_metrics = compute_regression_metrics(y_test.to_numpy(), y_pred)

                # 5-fold CV on training split only
                cv_out = cross_validate(
                    pipeline,
                    X_train,
                    y_train,
                    cv=cv,
                    scoring=("neg_root_mean_squared_error", "r2"),
                    n_jobs=-1,
                )
                cv_rmse_mean = float(-np.mean(cv_out["test_neg_root_mean_squared_error"]))
                cv_rmse_std = float(np.std(cv_out["test_neg_root_mean_squared_error"]))
                cv_r2_mean = float(np.mean(cv_out["test_r2"]))

                row = {
                    "model_key": model_key,
                    "model_name": MODEL_DISPLAY_NAMES[model_key],
                    "MAE": test_metrics["MAE"],
                    "MSE": test_metrics["MSE"],
                    "RMSE": test_metrics["RMSE"],
                    "R2": test_metrics["R2"],
                    "CV_RMSE_mean": round(cv_rmse_mean, 4),
                    "CV_RMSE_std": round(cv_rmse_std, 4),
                    "CV_R2_mean": round(cv_r2_mean, 4),
                    "best_params": model_meta["best_params"],
                    "model_path": model_meta["model_path"],
                }
                model_rows.append(row)

                if (test_metrics["RMSE"] < best_rmse) or (
                    np.isclose(test_metrics["RMSE"], best_rmse) and test_metrics["R2"] > best_r2
                ):
                    best_rmse = test_metrics["RMSE"]
                    best_r2 = test_metrics["R2"]
                    best_key = model_key
                    best_pipeline = pipeline
                    best_preds = y_pred

            assert best_key is not None and best_pipeline is not None and best_preds is not None
            best_model_path = MODELS_DIR / subject / experiment / "best_model.joblib"
            joblib.dump(best_pipeline, best_model_path)

            results_df = pd.DataFrame(model_rows).sort_values("RMSE").reset_index(drop=True)
            plot_diagnostic_figures(
                subject=subject,
                experiment=experiment,
                results_df=results_df,
                best_model_name=MODEL_DISPLAY_NAMES[best_key],
                y_test=y_test.to_numpy(),
                y_pred_best=best_preds,
            )

            top_importances = extract_feature_importance(best_pipeline, best_key, top_n=12)
            f_ranking = rank_features_f_regression(X_train, y_train, experiment=experiment, top_k=10)

            evaluation_summary["experiments"][subject][experiment] = {
                "subject_label": SUBJECT_LABELS[subject],
                "experiment_label": EXPERIMENT_LABELS[experiment],
                "single_linear_feature": exp_manifest["single_linear_feature"],
                "best_model_key": best_key,
                "best_model_name": MODEL_DISPLAY_NAMES[best_key],
                "best_model_path": str(best_model_path.relative_to(PROJECT_ROOT)),
                "preprocessor_path": exp_manifest["preprocessor_path"],
                "models": model_rows,
                "top_feature_importances": top_importances,
                "top_f_regression_features": f_ranking.round(4).to_dict(orient="records"),
            }

            report_lines.append(f"### {EXPERIMENT_LABELS[experiment]}")
            report_lines.append(
                f"- **Best Model**: **{MODEL_DISPLAY_NAMES[best_key]}** "
                f"(Test RMSE = {best_rmse:.4f}, Test R² = {best_r2:.4f})"
            )
            report_lines.append(
                f"- **Simple Linear Predictor**: `{exp_manifest['single_linear_feature']}` "
                f"(|r| = {exp_manifest['single_linear_abs_corr']})"
            )
            report_lines.append("")
            report_lines.append("| Model | MAE | MSE | RMSE | R² | 5-Fold CV RMSE | 5-Fold CV R² |")
            report_lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for r in results_df.itertuples(index=False):
                report_lines.append(
                    f"| {r.model_name} | {r.MAE:.4f} | {r.MSE:.4f} | {r.RMSE:.4f} | "
                    f"{r.R2:.4f} | {r.CV_RMSE_mean:.4f} ± {r.CV_RMSE_std:.4f} | {r.CV_R2_mean:.4f} |"
                )
            report_lines.append("")

            print(
                f"[Evaluate] {SUBJECT_LABELS[subject]} ({experiment}) -> Best: {MODEL_DISPLAY_NAMES[best_key]} "
                f"| RMSE={best_rmse:.4f}, R²={best_r2:.4f}"
            )

    summary_path = MODELS_DIR / "evaluation_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(evaluation_summary, f, indent=2)

    report_path = REPORTS_DIR / "evaluation_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"\nSaved evaluation summary to {summary_path}")
    print(f"Saved evaluation report to {report_path}")
    print(f"Saved figures to {FIGURES_DIR}")
    return evaluation_summary


if __name__ == "__main__":
    evaluate_all()
