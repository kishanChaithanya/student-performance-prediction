"""Streamlit web application for Student Performance Prediction."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (
    DEFAULT_STUDENT_PROFILE,
    EXPERIMENT_LABELS,
    SUBJECT_LABELS,
    ExperimentType,
    SubjectType,
)
from src.predict import load_evaluation_summary, predict_student_grade

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

st.set_page_config(
    page_title="Student Performance Prediction (UCI)",
    page_icon="🎓",
    layout="wide",
)


@st.cache_data
def get_eval_summary() -> dict[str, Any]:
    return load_evaluation_summary()


def main() -> None:
    st.title("🎓 Student Performance Prediction Using Machine Learning")
    st.caption(
        "End-to-end Regression Application on the UCI Student Performance Dataset "
        "(Mathematics & Portuguese, Target: Final Grade G3 on a 0–20 scale)"
    )

    st.info(
        "**Educational Disclaimer:** This application is an **educational prediction tool** designed to illustrate "
        "academic trends and support early intervention. Predictions are statistical estimates derived from historical "
        "student records and are **not** a definitive assessment of a student's ability, intelligence, or future potential."
    )

    try:
        summary = get_eval_summary()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    # Sidebar: Experiment & Model Configuration
    with st.sidebar:
        st.header("⚙️ Model Configuration")
        subject: SubjectType = st.selectbox(
            "Course Subject",
            options=["math", "por"],
            format_func=lambda k: f"{SUBJECT_LABELS[k]} (student-{k}.csv)",
        )
        experiment: ExperimentType = st.radio(
            "Prediction Scenario",
            options=["full", "early"],
            format_func=lambda k: EXPERIMENT_LABELS[k],
        )

        if experiment == "full":
            st.caption(
                "**Full-Feature Mode** uses prior period grades (G1 & G2) plus student/family factors for "
                "high-accuracy late-term grade forecasting."
            )
        else:
            st.caption(
                "**Early Prediction Mode** excludes G1 & G2, enabling early-warning academic advising before "
                "graded examinations occur."
            )

        exp_data = summary["experiments"][subject][experiment]
        model_options = ["best_model"] + [m["model_key"] for m in exp_data["models"]]
        model_labels = {"best_model": f"Best Model ({exp_data['best_model_name']})"}
        for m in exp_data["models"]:
            model_labels[m["model_key"]] = m["model_name"]

        selected_model_key = st.selectbox(
            "Regression Algorithm",
            options=model_options,
            format_func=lambda k: model_labels[k],
        )

        st.divider()
        st.markdown("### 📊 Dataset Snapshot")
        ds_stats = summary["eda"]["datasets"][subject]
        st.write(f"- **Students:** {ds_stats['rows']}")
        st.write(f"- **Mean G3:** {ds_stats['g3_mean']} ± {ds_stats['g3_std']}")
        st.write(f"- **Overlap across subjects:** {summary['eda']['overlap']['overlap_rows']} students")

    tab_predict, tab_eval, tab_eda = st.tabs(
        ["🔮 Grade Prediction", "📈 Model Evaluation & Diagnostics", "📊 Dataset Analysis (EDA)"]
    )

    # ------------------------------------------------------------------
    # TAB 1: Interactive Prediction
    # ------------------------------------------------------------------
    with tab_predict:
        st.subheader("Enter Student Profile & Academic Habits")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Demographics & Attendance**")
            age = st.slider("Age", min_value=15, max_value=22, value=int(DEFAULT_STUDENT_PROFILE["age"]))
            sex = st.selectbox("Gender", options=["F", "M"], format_func=lambda x: "Female" if x == "F" else "Male")
            failures = st.number_input("Number of Past Class Failures", min_value=0, max_value=4, value=0, step=1)
            absences = st.number_input("Number of School Absences", min_value=0, max_value=93, value=4, step=1)

        with col2:
            st.markdown("**Weekly Study Habits & Support**")
            study_options = {
                1: "1 — Less than 2 hours/week",
                2: "2 — 2 to 5 hours/week",
                3: "3 — 5 to 10 hours/week",
                4: "4 — More than 10 hours/week",
            }
            studytime = st.selectbox(
                "Weekly Study Time",
                options=[1, 2, 3, 4],
                index=1,
                format_func=lambda x: study_options[x],
            )
            higher = st.selectbox(
                "Plans to Pursue Higher Education",
                options=["yes", "no"],
                index=0,
                format_func=lambda x: "Yes" if x == "yes" else "No",
            )
            schoolsup = st.selectbox(
                "Extra School Educational Support",
                options=["no", "yes"],
                index=0,
                format_func=lambda x: "Yes" if x == "yes" else "No",
            )
            famsup = st.selectbox(
                "Family Educational Support",
                options=["yes", "no"],
                index=0,
                format_func=lambda x: "Yes" if x == "yes" else "No",
            )
            paid = st.selectbox(
                "Extra Paid Classes in Subject",
                options=["no", "yes"],
                index=0,
                format_func=lambda x: "Yes" if x == "yes" else "No",
            )

        with col3:
            st.markdown("**Family Education, Access & Lifestyle**")
            edu_labels = {
                0: "0 — None",
                1: "1 — Primary (4th grade)",
                2: "2 — 5th to 9th grade",
                3: "3 — Secondary education",
                4: "4 — Higher education",
            }
            medu = st.selectbox(
                "Mother's Education",
                options=[0, 1, 2, 3, 4],
                index=2,
                format_func=lambda x: edu_labels[x],
            )
            fedu = st.selectbox(
                "Father's Education",
                options=[0, 1, 2, 3, 4],
                index=2,
                format_func=lambda x: edu_labels[x],
            )
            internet = st.selectbox(
                "Home Internet Access",
                options=["yes", "no"],
                index=0,
                format_func=lambda x: "Yes" if x == "yes" else "No",
            )
            activities = st.selectbox(
                "Extracurricular Activities",
                options=["yes", "no"],
                index=0,
                format_func=lambda x: "Yes" if x == "yes" else "No",
            )
            goout = st.slider("Going Out with Friends (1=Very Low, 5=Very High)", 1, 5, 3)

        if experiment == "full":
            st.markdown("---")
            st.markdown("**Previous Period Grades (Required for Full-Feature Model)**")
            gcol1, gcol2 = st.columns(2)
            with gcol1:
                g1 = st.slider("First Period Grade (G1)", min_value=0, max_value=20, value=12)
            with gcol2:
                g2 = st.slider("Second Period Grade (G2)", min_value=0, max_value=20, value=12)
        else:
            g1 = int(DEFAULT_STUDENT_PROFILE["G1"])
            g2 = int(DEFAULT_STUDENT_PROFILE["G2"])
            st.info(
                "Early Prediction Mode is active: **G1 and G2 are excluded** from the model so predictions rely solely "
                "on background, attendance, and study habit indicators."
            )

        with st.expander("Optional: Additional Demographic & Lifestyle Factors (Pre-filled with dataset baselines)"):
            opt1, opt2, opt3 = st.columns(3)
            with opt1:
                school = st.selectbox("School", ["GP", "MS"], index=0)
                address = st.selectbox("Home Address", ["U", "R"], format_func=lambda x: "Urban" if x == "U" else "Rural")
                famsize = st.selectbox("Family Size", ["GT3", "LE3"], format_func=lambda x: "> 3" if x == "GT3" else "<= 3")
                pstatus = st.selectbox("Parent Cohabitation", ["T", "A"], format_func=lambda x: "Together" if x == "T" else "Apart")
                guardian = st.selectbox("Guardian", ["mother", "father", "other"])
            with opt2:
                mjob = st.selectbox("Mother's Job", ["other", "services", "at_home", "teacher", "health"])
                fjob = st.selectbox("Father's Job", ["other", "services", "teacher", "at_home", "health"])
                reason = st.selectbox("School Choice Reason", ["course", "home", "reputation", "other"])
                traveltime = st.slider("Travel Time (1=<15m, 4=>1h)", 1, 4, 1)
                nursery = st.selectbox("Attended Nursery", ["yes", "no"], index=0)
            with opt3:
                romantic = st.selectbox("In a Romantic Relationship", ["no", "yes"], index=0)
                famrel = st.slider("Family Relationship Quality (1–5)", 1, 5, 4)
                freetime = st.slider("Free Time After School (1–5)", 1, 5, 3)
                dalc = st.slider("Workday Alcohol Consumption (1–5)", 1, 5, 1)
                walc = st.slider("Weekend Alcohol Consumption (1–5)", 1, 5, 2)
                health = st.slider("Current Health Status (1–5)", 1, 5, 4)

        student_payload: dict[str, Any] = {
            "school": school,
            "sex": sex,
            "age": age,
            "address": address,
            "famsize": famsize,
            "Pstatus": pstatus,
            "Medu": medu,
            "Fedu": fedu,
            "Mjob": mjob,
            "Fjob": fjob,
            "reason": reason,
            "guardian": guardian,
            "traveltime": traveltime,
            "studytime": studytime,
            "failures": failures,
            "schoolsup": schoolsup,
            "famsup": famsup,
            "paid": paid,
            "activities": activities,
            "nursery": nursery,
            "higher": higher,
            "internet": internet,
            "romantic": romantic,
            "famrel": famrel,
            "freetime": freetime,
            "goout": goout,
            "Dalc": dalc,
            "Walc": walc,
            "health": health,
            "absences": absences,
            "G1": g1,
            "G2": g2,
        }

        if st.button("Predict Final Grade (G3)", type="primary", width="stretch"):
            result = predict_student_grade(
                student_inputs=student_payload,
                subject=subject,
                experiment=experiment,
                model_key=selected_model_key,
            )

            st.markdown("---")
            st.subheader("Prediction Result")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted Final Grade (0–20)", f"{result['predicted_grade']:.2f} / 20")
            m2.metric("Performance Category", result["performance_category"])
            m3.metric("Model Used", result["model_name"])
            m4.metric("Test R² / RMSE", f"{result['metrics']['R2']:.3f} / {result['metrics']['RMSE']:.2f}")

            st.progress(min(max(result["predicted_grade"] / 20.0, 0.0), 1.0))

            res_col1, res_col2 = st.columns(2)
            with res_col1:
                st.markdown("#### 🔍 Factors Influencing This Prediction")
                for bullet in result["factor_highlights"]:
                    st.write(f"- {bullet}")

                st.markdown("#### 📏 Active Model Evaluation Metrics")
                metrics_df = pd.DataFrame(
                    [
                        {
                            "MAE": result["metrics"]["MAE"],
                            "MSE": result["metrics"]["MSE"],
                            "RMSE": result["metrics"]["RMSE"],
                            "Test R²": result["metrics"]["R2"],
                            "5-Fold CV RMSE": result["metrics"]["CV_RMSE_mean"],
                            "5-Fold CV R²": result["metrics"]["CV_R2_mean"],
                        }
                    ]
                )
                st.dataframe(metrics_df, hide_index=True, width="stretch")

            with res_col2:
                st.markdown("#### 🏆 Top Feature Importances / Standardized Weights")
                imp_df = pd.DataFrame(result["top_feature_importances"])
                if not imp_df.empty:
                    chart_df = imp_df.set_index("feature")[["importance"]]
                    st.bar_chart(chart_df, horizontal=True)
                else:
                    st.write("Feature importance details unavailable for this model.")

    # ------------------------------------------------------------------
    # TAB 2: Model Evaluation & Diagnostics
    # ------------------------------------------------------------------
    with tab_eval:
        st.subheader(f"Evaluation Metrics — {SUBJECT_LABELS[subject]} ({EXPERIMENT_LABELS[experiment]})")
        exp_data = summary["experiments"][subject][experiment]
        st.success(
            f"**Best Performing Model:** {exp_data['best_model_name']} | "
            f"Single feature used in Simple Linear Regression: `{exp_data['single_linear_feature']}`"
        )

        comp_df = pd.DataFrame(exp_data["models"]).sort_values("RMSE")
        display_cols = ["model_name", "MAE", "MSE", "RMSE", "R2", "CV_RMSE_mean", "CV_RMSE_std", "CV_R2_mean"]
        st.dataframe(comp_df[display_cols], hide_index=True, width="stretch")

        prefix = f"{subject}_{experiment}"
        fig_comp = FIGURES_DIR / f"{prefix}_model_comparison.png"
        fig_avp = FIGURES_DIR / f"{prefix}_actual_vs_predicted.png"
        fig_res = FIGURES_DIR / f"{prefix}_residuals.png"

        if fig_comp.exists():
            st.image(str(fig_comp), caption="Model Performance Comparison (Test RMSE & R²)", width="stretch")

        dcol1, dcol2 = st.columns(2)
        with dcol1:
            if fig_avp.exists():
                st.image(str(fig_avp), caption="Actual vs Predicted Final Grades", width="stretch")
        with dcol2:
            if fig_res.exists():
                st.image(str(fig_res), caption="Residual Analysis", width="stretch")

    # ------------------------------------------------------------------
    # TAB 3: EDA Visualizations
    # ------------------------------------------------------------------
    with tab_eda:
        st.subheader("Exploratory Data Analysis (UCI Student Performance)")
        st.write(
            f"The UCI repository includes **{summary['eda']['datasets']['math']['rows']} Mathematics** records "
            f"and **{summary['eda']['datasets']['por']['rows']} Portuguese** records, with "
            f"**{summary['eda']['overlap']['overlap_rows']} overlapping students** across both courses. "
            "Datasets are modeled separately to prevent duplicate-student leakage."
        )

        eda_figs = [
            ("grade_distributions.png", "Grade Distributions (G1, G2, G3)"),
            ("correlation_heatmaps.png", "Numerical Feature Correlation Heatmaps"),
            ("previous_grades_vs_g3.png", "Previous Grades (G1 & G2) vs Final Grade (G3)"),
            ("studytime_vs_g3.png", "Weekly Study Time vs Final Grade (G3)"),
            ("absences_vs_g3.png", "School Absences vs Final Grade (G3)"),
        ]
        for fname, caption in eda_figs:
            fpath = FIGURES_DIR / fname
            if fpath.exists():
                st.image(str(fpath), caption=caption, width="stretch")


if __name__ == "__main__":
    main()
