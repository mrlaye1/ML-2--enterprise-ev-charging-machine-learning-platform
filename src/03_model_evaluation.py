"""
Project: Enterprise EV Charging Analytics Platform
File: 03_model_evaluation.py
Purpose: Evaluate regression, classification, and anomaly detection models on the independent test dataset.
Author: Abdoulaye Diop
"""

# ==============================================================================
# Part 1: Imports
# ==============================================================================

from pathlib import Path
import json
import warnings
import time
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)

warnings.filterwarnings("ignore")


# ==============================================================================
# Part 2: Constants
# ==============================================================================

PROJECT_NAME = "Enterprise EV Charging Analytics Platform"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

REGRESSION_TARGET = "Charging_Time_Minutes"
CLASSIFICATION_TARGET = "Charger_Failure"

TEST_DATA_PATH = (
    RESULTS_DIR
    / "src02_10_model_artifacts"
    / "test_dataset_for_evaluation.csv"
)

REGRESSION_MODEL_PATH = MODELS_DIR / "best_charging_time_regression_model.joblib"
CLASSIFICATION_MODEL_PATH = MODELS_DIR / "best_charger_failure_classification_model.joblib"
ANOMALY_MODEL_PATH = MODELS_DIR / "best_charging_anomaly_detector.joblib"

PRODUCTION_SUMMARY_PATH = (
    RESULTS_DIR
    / "src02_10_model_artifacts"
    / "production_artifact_summary.json"
)

ANOMALY_COMPARISON_PATH = (
    RESULTS_DIR
    / "src02_07_anomaly_detection"
    / "anomaly_model_comparison.csv"
)

REGRESSION_OPTIMIZATION_PATH = (
    RESULTS_DIR
    / "src02_08_hyperparameter_optimization"
    / "final_regression_model_comparison.csv"
)

CLASSIFICATION_OPTIMIZATION_PATH = (
    RESULTS_DIR
    / "src02_08_hyperparameter_optimization"
    / "final_classification_model_comparison.csv"
)


# ==============================================================================
# Part 3: Output Folders
# ==============================================================================

RESULT_FOLDERS = {
    "model_loading": RESULTS_DIR / "src03_01_model_loading",
    "regression_evaluation": RESULTS_DIR / "src03_02_regression_evaluation",
    "classification_evaluation": RESULTS_DIR / "src03_03_classification_evaluation",
    "threshold_analysis": RESULTS_DIR / "src03_04_threshold_analysis",
    "anomaly_evaluation": RESULTS_DIR / "src03_05_anomaly_evaluation",
    "business_impact": RESULTS_DIR / "src03_06_business_impact",
    "prediction_outputs": RESULTS_DIR / "src03_07_prediction_outputs",
    "final_summary": RESULTS_DIR / "src03_08_final_summary",
    "runtime": RESULTS_DIR / "src03_0_runtime",
}

FIGURE_FOLDERS = {
    "regression_evaluation": FIGURES_DIR / "src03_01_regression_evaluation",
    "classification_evaluation": FIGURES_DIR / "src03_02_classification_evaluation",
    "threshold_analysis": FIGURES_DIR / "src03_03_threshold_analysis",
    "anomaly_evaluation": FIGURES_DIR / "src03_04_anomaly_evaluation",
    "business_impact": FIGURES_DIR / "src03_05_business_impact",
}


# ==============================================================================
# Part 4: Helper Functions
# ==============================================================================

def print_section(title: str) -> None:
    """Print a major console section header."""
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def print_subsection(title: str) -> None:
    """Print a smaller console subsection header."""
    print("\n" + title)
    print("-" * len(title))


def create_project_folders() -> None:
    """Create all required output folders."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    for folder in RESULT_FOLDERS.values():
        folder.mkdir(parents=True, exist_ok=True)

    for folder in FIGURE_FOLDERS.values():
        folder.mkdir(parents=True, exist_ok=True)


def run_timed_step(step_name: str, runtime_summary: dict, func, *args, **kwargs):
    """Run a pipeline step and record runtime."""
    start = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed = time.perf_counter() - start

    runtime_summary[step_name] = elapsed

    print(f"\nSection Runtime: {timedelta(seconds=round(elapsed))}")

    return result


def save_json(data: dict, path: Path) -> None:
    """Save dictionary as formatted JSON."""
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def rmse(y_true, y_pred) -> float:
    """Compute root mean squared error."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def safe_mape(y_true, y_pred) -> float:
    """Compute MAPE while avoiding divide-by-zero issues."""
    y_true = pd.Series(y_true).replace(0, np.nan)
    return float(np.nanmean(np.abs((y_true - y_pred) / y_true)) * 100)


def save_metric_bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    output_path: Path,
) -> None:
    """Save a simple Plotly bar chart."""
    fig = px.bar(
        df,
        x=x,
        y=y,
        text=y,
        title=title,
        template="plotly_white",
    )

    fig.update_traces(textposition="outside")
    fig.update_layout(
        title_x=0.5,
        height=600,
        showlegend=False,
        xaxis_title=x,
        yaxis_title=y,
    )

    fig.write_html(str(output_path.with_suffix(".html")))


# ==============================================================================
# Part 5: Load Production Artifacts
# ==============================================================================

def load_production_artifacts() -> tuple:
    print_section("STEP 1: LOAD PRODUCTION ARTIFACTS")

    print(
        "Purpose:\n"
        "Load the selected production pipelines created by "
        "02_analysis_or_modeling.py, together with model-selection metadata, "
        "hyperparameter optimization comparisons, and the anomaly benchmark. "
        "The production models are evaluated only on the independent test set.\n"
    )

    required_files = [
        REGRESSION_MODEL_PATH,
        CLASSIFICATION_MODEL_PATH,
        ANOMALY_MODEL_PATH,
        TEST_DATA_PATH,
        PRODUCTION_SUMMARY_PATH,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}\n"
                "Run this first:\n"
                "python src/02_analysis_or_modeling.py"
            )

    regression_model = joblib.load(REGRESSION_MODEL_PATH)
    classification_model = joblib.load(CLASSIFICATION_MODEL_PATH)
    anomaly_model = joblib.load(ANOMALY_MODEL_PATH)

    with open(PRODUCTION_SUMMARY_PATH, "r", encoding="utf-8") as file:
        production_summary = json.load(file)

    anomaly_comparison = (
        pd.read_csv(ANOMALY_COMPARISON_PATH)
        if ANOMALY_COMPARISON_PATH.exists()
        else pd.DataFrame()
    )

    regression_optimization = (
        pd.read_csv(REGRESSION_OPTIMIZATION_PATH)
        if REGRESSION_OPTIMIZATION_PATH.exists()
        else pd.DataFrame()
    )

    classification_optimization = (
        pd.read_csv(CLASSIFICATION_OPTIMIZATION_PATH)
        if CLASSIFICATION_OPTIMIZATION_PATH.exists()
        else pd.DataFrame()
    )

    selected_regression_model = production_summary.get(
        "selected_regression_model",
        "Unknown",
    )

    regression_optimization_method = production_summary.get(
        "regression_optimization_method",
        "Manual Baseline",
    )

    selected_classification_model = production_summary.get(
        "selected_classification_model",
        "Unknown",
    )

    classification_optimization_method = production_summary.get(
        "classification_optimization_method",
        "Manual Baseline",
    )

    selected_anomaly_model = production_summary.get(
        "selected_anomaly_model",
        "Unknown",
    )

    print(f"Regression model       : {selected_regression_model}")
    print(f"Regression search      : {regression_optimization_method}")

    print(f"Classification model   : {selected_classification_model}")
    print(f"Classification search  : {classification_optimization_method}")

    print(f"Anomaly model          : {selected_anomaly_model}")

    print(
        "Historical features    : "
        f"{production_summary.get('uses_historical_behavioral_features')}"
    )

    print(
        "Algorithmic features   : "
        f"{production_summary.get('uses_algorithmic_feature_engineering')}"
    )

    print(
        "Neural benchmark       : "
        f"{production_summary.get('includes_neural_network_benchmark')}"
    )

    print(
        "Grid Search enabled    : "
        f"{production_summary.get('includes_grid_search', False)}"
    )

    print(
        "Random Search enabled  : "
        f"{production_summary.get('includes_randomized_search', False)}"
    )

    print(
        "Bayesian enabled       : "
        f"{production_summary.get('includes_bayesian_optimization', False)}"
    )

    print(
        "Genetic enabled        : "
        f"{production_summary.get('includes_genetic_optimization', False)}"
    )

    save_json(
        production_summary,
        RESULT_FOLDERS["model_loading"]
        / "loaded_production_artifact_summary.json",
    )

    if not anomaly_comparison.empty:
        anomaly_comparison.to_csv(
            RESULT_FOLDERS["model_loading"]
            / "loaded_anomaly_model_comparison.csv",
            index=False,
        )

    if not regression_optimization.empty:
        regression_optimization.to_csv(
            RESULT_FOLDERS["model_loading"]
            / "loaded_regression_optimization_comparison.csv",
            index=False,
        )

    if not classification_optimization.empty:
        classification_optimization.to_csv(
            RESULT_FOLDERS["model_loading"]
            / "loaded_classification_optimization_comparison.csv",
            index=False,
        )

    return (
        regression_model,
        classification_model,
        anomaly_model,
        production_summary,
        anomaly_comparison,
        regression_optimization,
        classification_optimization,
    )

# ==============================================================================
# Part 6: Load Independent Test Dataset
# ==============================================================================

def load_test_dataset() -> pd.DataFrame:
    print_section("STEP 2: LOAD INDEPENDENT TEST DATASET")

    print(
        "Purpose:\n"
        "Load the untouched test dataset saved by the modeling script. This dataset "
        "already contains the same historical and algorithmic features used during "
        "model development.\n"
    )

    test_df = pd.read_csv(TEST_DATA_PATH)

    print(f"Test dataset loaded from : {TEST_DATA_PATH}")
    print(f"Rows                     : {test_df.shape[0]:,}")
    print(f"Columns                  : {test_df.shape[1]:,}")

    if REGRESSION_TARGET not in test_df.columns:
        raise ValueError(f"Missing regression target: {REGRESSION_TARGET}")

    if CLASSIFICATION_TARGET not in test_df.columns:
        raise ValueError(f"Missing classification target: {CLASSIFICATION_TARGET}")

    return test_df


# ==============================================================================
# Part 7: Separate Test Features, Targets, and Traceability
# ==============================================================================

def separate_test_features_targets(
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    print_section("STEP 3: SEPARATE TEST FEATURES AND TARGETS")

    print(
        "Purpose:\n"
        "Separate model features from regression and classification targets while "
        "preserving session, charger, station, and vehicle identifiers for "
        "traceability in final prediction outputs.\n"
    )

    traceability_columns = [
        col for col in [
            "Session_ID",
            "Charger_ID",
            "Station_ID",
            "Vehicle_ID",
            "Session_Date",
            "Session_Start",
            "Session_End",
        ]
        if col in test_df.columns
    ]

    traceability_df = test_df[traceability_columns].copy()

    y_test_reg = test_df[REGRESSION_TARGET].copy()
    y_test_cls = test_df[CLASSIFICATION_TARGET].copy()

    columns_to_drop = traceability_columns + [
        REGRESSION_TARGET,
        CLASSIFICATION_TARGET,
    ]

    X_test = test_df.drop(
        columns=columns_to_drop,
        errors="ignore",
    )

    separation_summary = {
        "test_rows": int(X_test.shape[0]),
        "test_feature_count": int(X_test.shape[1]),
        "traceability_columns": traceability_columns,
        "regression_target": REGRESSION_TARGET,
        "classification_target": CLASSIFICATION_TARGET,
        "classification_positive_count": int(y_test_cls.sum()),
        "classification_positive_rate": round(float(y_test_cls.mean()), 4),
        "average_charging_time_minutes": round(float(y_test_reg.mean()), 4),
    }

    save_json(
        separation_summary,
        RESULT_FOLDERS["model_loading"] / "test_feature_target_summary.json",
    )

    print(f"Test features              : {X_test.shape[1]:,}")
    print(f"Traceability columns       : {len(traceability_columns):,}")
    print(f"Failure cases              : {int(y_test_cls.sum()):,}")
    print(f"Failure rate               : {y_test_cls.mean():.2%}")
    print(f"Average charging time      : {y_test_reg.mean():,.2f} minutes")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src03_01_model_loading/test_feature_target_summary.json")

    return X_test, y_test_reg, y_test_cls, traceability_df


# ==============================================================================
# Part 8: Generate Model Predictions
# ==============================================================================

def generate_predictions(
    regression_model,
    classification_model,
    anomaly_model,
    X_test: pd.DataFrame,
) -> dict:
    print_section("STEP 4: GENERATE TEST SET PREDICTIONS")

    print(
        "Purpose:\n"
        "Generate charging time predictions, charger failure predictions, failure "
        "probabilities, and anomaly scores on the independent test dataset.\n"
    )

    regression_predictions = regression_model.predict(X_test)

    classification_predictions = classification_model.predict(X_test)

    if hasattr(classification_model, "predict_proba"):
        classification_probabilities = classification_model.predict_proba(X_test)[:, 1]
    else:
        classification_probabilities = classification_predictions

    anomaly_labels = anomaly_model.predict(X_test)

    if hasattr(anomaly_model, "decision_function"):
        raw_anomaly_scores = anomaly_model.decision_function(X_test)
        anomaly_scores = -raw_anomaly_scores
    else:
        anomaly_scores = -anomaly_labels.astype(float)

    predictions = {
        "regression_predictions": regression_predictions,
        "classification_predictions": classification_predictions,
        "classification_probabilities": classification_probabilities,
        "anomaly_labels": anomaly_labels,
        "anomaly_scores": anomaly_scores,
        "is_anomaly": (anomaly_labels == -1).astype(int),
    }

    prediction_summary = {
        "prediction_rows": int(len(X_test)),
        "average_predicted_charging_time": round(float(np.mean(regression_predictions)), 4),
        "predicted_failure_count": int(np.sum(classification_predictions)),
        "predicted_failure_rate": round(float(np.mean(classification_predictions)), 4),
        "average_failure_probability": round(float(np.mean(classification_probabilities)), 4),
        "anomaly_count": int(np.sum(predictions["is_anomaly"])),
        "anomaly_rate": round(float(np.mean(predictions["is_anomaly"])), 4),
    }

    save_json(
        prediction_summary,
        RESULT_FOLDERS["prediction_outputs"] / "prediction_summary.json",
    )

    print(f"Predictions generated              : {len(X_test):,}")
    print(f"Average predicted charging time    : {prediction_summary['average_predicted_charging_time']:,.2f}")
    print(f"Predicted failure count            : {prediction_summary['predicted_failure_count']:,}")
    print(f"Predicted failure rate             : {prediction_summary['predicted_failure_rate']:.2%}")
    print(f"Detected anomalies                 : {prediction_summary['anomaly_count']:,}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src03_07_prediction_outputs/prediction_summary.json")

    return predictions


# ==============================================================================
# Part 9: Evaluate Regression Model
# ==============================================================================

def evaluate_regression_model(
    y_test_reg: pd.Series,
    regression_predictions: np.ndarray,
    production_summary: dict,
) -> dict:
    print_section("STEP 5: REGRESSION MODEL EVALUATION")

    print(
        "Purpose:\n"
        "Evaluate the charging time prediction model on the independent test set. "
        "This measures how accurately the model predicts session duration in minutes.\n"
    )

    mae = float(mean_absolute_error(y_test_reg, regression_predictions))
    model_rmse = rmse(y_test_reg, regression_predictions)
    r2 = float(r2_score(y_test_reg, regression_predictions))
    mape = safe_mape(y_test_reg, regression_predictions)

    residuals = y_test_reg - regression_predictions

    regression_metrics = {
        "target": REGRESSION_TARGET,

        "selected_model": production_summary.get(
            "selected_regression_model",
            "Unknown",
        ),

        "optimization_method": production_summary.get(
            "regression_optimization_method",
            "Manual Baseline",
        ),

        "best_parameters": production_summary.get(
            "regression_best_parameters",
            "Manual configuration",
        ),

        "mae": round(mae, 4),
        "rmse": round(model_rmse, 4),
        "mape": round(mape, 4),
        "r2": round(r2, 4),
        "average_actual_charging_time": round(float(y_test_reg.mean()), 4),
        "average_predicted_charging_time": round(float(np.mean(regression_predictions)), 4),
        "average_residual": round(float(np.mean(residuals)), 4),
        "median_absolute_error": round(float(np.median(np.abs(residuals))), 4),
    }

    save_json(
        regression_metrics,
        RESULT_FOLDERS["regression_evaluation"] / "regression_metrics.json",
    )

    regression_output = pd.DataFrame({
        "Actual_Charging_Time_Minutes": y_test_reg,
        "Predicted_Charging_Time_Minutes": regression_predictions,
        "Residual": residuals,
        "Absolute_Error": np.abs(residuals),
    })

    regression_output.to_csv(
        RESULT_FOLDERS["regression_evaluation"] / "regression_prediction_errors.csv",
        index=False,
    )

    fig_actual_pred = px.scatter(
        regression_output,
        x="Actual_Charging_Time_Minutes",
        y="Predicted_Charging_Time_Minutes",
        title="Actual vs Predicted Charging Time",
        template="plotly_white",
        opacity=0.65,
    )

    min_value = min(
        regression_output["Actual_Charging_Time_Minutes"].min(),
        regression_output["Predicted_Charging_Time_Minutes"].min(),
    )

    max_value = max(
        regression_output["Actual_Charging_Time_Minutes"].max(),
        regression_output["Predicted_Charging_Time_Minutes"].max(),
    )

    fig_actual_pred.add_trace(
        go.Scatter(
            x=[min_value, max_value],
            y=[min_value, max_value],
            mode="lines",
            name="Perfect Prediction Line",
        )
    )

    fig_actual_pred.update_layout(
        title_x=0.5,
        height=700,
        xaxis_title="Actual Charging Time",
        yaxis_title="Predicted Charging Time",
        legend_title_text="Reference",
    )

    fig_actual_pred.write_html(
        str(FIGURE_FOLDERS["regression_evaluation"] / "actual_vs_predicted_charging_time.html")
    )

    fig_residual = px.histogram(
        regression_output,
        x="Residual",
        nbins=50,
        title="Regression Residual Distribution",
        template="plotly_white",
    )

    fig_residual.update_layout(
        title_x=0.5,
        height=650,
        xaxis_title="Residual",
        yaxis_title="Session Count",
    )

    fig_residual.write_html(
        str(FIGURE_FOLDERS["regression_evaluation"] / "regression_residual_distribution.html")
    )

    metric_df = pd.DataFrame({
        "Metric": ["MAE", "RMSE", "MAPE", "R2"],
        "Value": [mae, model_rmse, mape, r2],
    })

    metric_df.to_csv(
        RESULT_FOLDERS["regression_evaluation"] / "regression_metric_summary.csv",
        index=False,
    )

    save_metric_bar_chart(
        metric_df,
        x="Metric",
        y="Value",
        title="Charging Time Regression Metrics",
        output_path=FIGURE_FOLDERS["regression_evaluation"] / "regression_metric_summary",
    )

    print(
        "Selected model        : "
        f"{production_summary.get('selected_regression_model', 'Unknown')}"
    )

    print(
        "Optimization method   : "
        f"{production_summary.get('regression_optimization_method', 'Manual Baseline')}"
    )

    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {model_rmse:.4f}")
    print(f"MAPE : {mape:.4f}%")
    print(f"R²   : {r2:.4f}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src03_02_regression_evaluation/regression_metrics.json")
    print("results/src03_02_regression_evaluation/regression_prediction_errors.csv")
    print("figures/src03_01_regression_evaluation/actual_vs_predicted_charging_time.html")

    return regression_metrics


# ==============================================================================
# Part 10: Evaluate Classification Model
# ==============================================================================

def evaluate_classification_model(
    y_test_cls: pd.Series,
    classification_predictions: np.ndarray,
    classification_probabilities: np.ndarray,
    production_summary: dict,
) -> dict:
    print_section("STEP 6: CLASSIFICATION MODEL EVALUATION")

    print(
        "Purpose:\n"
        "Evaluate the charger failure classification model on the independent test set. "
        "This measures how effectively the model identifies failure risk before or "
        "during charging operations.\n"
    )

    accuracy = float(accuracy_score(y_test_cls, classification_predictions))
    precision = float(precision_score(y_test_cls, classification_predictions, zero_division=0))
    recall = float(recall_score(y_test_cls, classification_predictions, zero_division=0))
    f1 = float(f1_score(y_test_cls, classification_predictions, zero_division=0))

    roc_auc = float(roc_auc_score(y_test_cls, classification_probabilities))
    pr_auc = float(average_precision_score(y_test_cls, classification_probabilities))

    tn, fp, fn, tp = confusion_matrix(
        y_test_cls,
        classification_predictions,
    ).ravel()

    classification_metrics = {
        "target": CLASSIFICATION_TARGET,

        "selected_model": production_summary.get(
            "selected_classification_model", 
            "Unknown"
        ),

        "optimization_method": production_summary.get(
            "classification_optimization_method",
            "Manual Baseline",
        ),

        "best_parameters": production_summary.get(
            "classification_best_parameters",
            "Manual configuration",
        ),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "uses_historical_behavioral_features": production_summary.get("uses_historical_behavioral_features", "Unknown"),
        "uses_algorithmic_feature_engineering": production_summary.get("uses_algorithmic_feature_engineering", "Unknown"),
        "includes_neural_network_benchmark": production_summary.get("includes_neural_network_benchmark", "Unknown"),
    }

    save_json(
        classification_metrics,
        RESULT_FOLDERS["classification_evaluation"] / "classification_metrics.json",
    )

    report_df = pd.DataFrame(
        classification_report(
            y_test_cls,
            classification_predictions,
            output_dict=True,
            zero_division=0,
        )
    ).transpose()

    report_df.to_csv(
        RESULT_FOLDERS["classification_evaluation"] / "classification_report.csv"
    )

    confusion_df = pd.DataFrame(
        confusion_matrix(y_test_cls, classification_predictions),
        index=["Actual Normal", "Actual Failure"],
        columns=["Predicted Normal", "Predicted Failure"],
    )

    confusion_df.to_csv(
        RESULT_FOLDERS["classification_evaluation"] / "confusion_matrix.csv"
    )

    fig_cm = px.imshow(
        confusion_df,
        text_auto=True,
        title="Charger Failure Confusion Matrix",
        template="plotly_white",
        aspect="auto",
    )

    fig_cm.update_layout(
        title_x=0.5,
        height=650,
        xaxis_title="Predicted Class",
        yaxis_title="Actual Class",
    )

    fig_cm.write_html(
        str(FIGURE_FOLDERS["classification_evaluation"] / "confusion_matrix.html")
    )

    fpr, tpr, _ = roc_curve(y_test_cls, classification_probabilities)

    roc_df = pd.DataFrame({
        "False_Positive_Rate": fpr,
        "True_Positive_Rate": tpr,
    })

    fig_roc = px.line(
        roc_df,
        x="False_Positive_Rate",
        y="True_Positive_Rate",
        title=f"ROC Curve - AUC {roc_auc:.4f}",
        template="plotly_white",
    )

    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="No Skill Baseline",
        )
    )

    fig_roc.update_layout(
        title_x=0.5,
        height=650,
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        legend_title_text="Curve",
    )

    fig_roc.write_html(
        str(FIGURE_FOLDERS["classification_evaluation"] / "roc_curve.html")
    )

    precision_curve, recall_curve, _ = precision_recall_curve(
        y_test_cls,
        classification_probabilities,
    )

    pr_df = pd.DataFrame({
        "Recall": recall_curve,
        "Precision": precision_curve,
    })

    fig_pr = px.line(
        pr_df,
        x="Recall",
        y="Precision",
        title=f"Precision-Recall Curve - PR-AUC {pr_auc:.4f}",
        template="plotly_white",
    )

    fig_pr.update_layout(
        title_x=0.5,
        height=650,
        xaxis_title="Recall",
        yaxis_title="Precision",
    )

    fig_pr.write_html(
        str(FIGURE_FOLDERS["classification_evaluation"] / "precision_recall_curve.html")
    )

    metric_df = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC", "PR-AUC"],
        "Value": [accuracy, precision, recall, f1, roc_auc, pr_auc],
    })

    metric_df.to_csv(
        RESULT_FOLDERS["classification_evaluation"] / "classification_metric_summary.csv",
        index=False,
    )

    save_metric_bar_chart(
        metric_df,
        x="Metric",
        y="Value",
        title="Charger Failure Classification Metrics",
        output_path=FIGURE_FOLDERS["classification_evaluation"] / "classification_metric_summary",
    )

    print(
        "Selected model        : "
        f"{production_summary.get('selected_classification_model', 'Unknown')}"
    )

    print(
        "Optimization method   : "
        f"{production_summary.get('classification_optimization_method', 'Manual Baseline')}"
    )

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")
    print(f"PR-AUC    : {pr_auc:.4f}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src03_03_classification_evaluation/classification_metrics.json")
    print("results/src03_03_classification_evaluation/classification_report.csv")
    print("figures/src03_02_classification_evaluation/confusion_matrix.html")
    print("figures/src03_02_classification_evaluation/roc_curve.html")
    print("figures/src03_02_classification_evaluation/precision_recall_curve.html")

    return classification_metrics



# ==============================================================================
# Part 11: Threshold Analysis
# ==============================================================================

def perform_threshold_analysis(
    y_test_cls: pd.Series,
    classification_probabilities: np.ndarray,
) -> pd.DataFrame:
    print_section("STEP 7: THRESHOLD ANALYSIS")

    print(
        "Purpose:\n"
        "Evaluate how different probability thresholds change Precision, Recall, "
        "F1-score, predicted failure volume, and operational review burden. This "
        "helps select a threshold aligned with maintenance capacity and risk appetite.\n"
    )

    threshold_rows = []

    for threshold in np.arange(0.05, 0.96, 0.05):
        y_pred_threshold = (classification_probabilities >= threshold).astype(int)

        precision = precision_score(y_test_cls, y_pred_threshold, zero_division=0)
        recall = recall_score(y_test_cls, y_pred_threshold, zero_division=0)
        f1 = f1_score(y_test_cls, y_pred_threshold, zero_division=0)

        tn, fp, fn, tp = confusion_matrix(y_test_cls, y_pred_threshold).ravel()

        business_score = (
            recall * 0.40
            + precision * 0.20
            + f1 * 0.25
            - (fp / len(y_test_cls)) * 0.10
            - (fn / len(y_test_cls)) * 0.05
        )

        threshold_rows.append({
            "Threshold": round(float(threshold), 2),
            "Precision": round(float(precision), 4),
            "Recall": round(float(recall), 4),
            "F1_Score": round(float(f1), 4),
            "True_Positive": int(tp),
            "False_Positive": int(fp),
            "False_Negative": int(fn),
            "True_Negative": int(tn),
            "Predicted_Failure_Count": int(tp + fp),
            "Business_Score": round(float(business_score), 6),
        })

    threshold_df = pd.DataFrame(threshold_rows)

    threshold_df.to_csv(
        RESULT_FOLDERS["threshold_analysis"] / "threshold_analysis.csv",
        index=False,
    )

    best_threshold_row = (
        threshold_df
        .sort_values("Business_Score", ascending=False)
        .iloc[0]
        .to_dict()
    )

    save_json(
        best_threshold_row,
        RESULT_FOLDERS["threshold_analysis"] / "best_threshold_summary.json",
    )

    metric_long = threshold_df.melt(
        id_vars=["Threshold"],
        value_vars=["Precision", "Recall", "F1_Score", "Business_Score"],
        var_name="Metric",
        value_name="Value",
    )

    fig = px.line(
        metric_long,
        x="Threshold",
        y="Value",
        color="Metric",
        markers=True,
        title="Threshold Analysis for Charger Failure Classification",
        template="plotly_white",
    )

    fig.update_layout(
        title_x=0.5,
        height=700,
        xaxis_title="Failure Probability Threshold",
        yaxis_title="Metric Value",
        legend_title_text="Metric",
        hovermode="x unified",
    )

    fig.write_html(
        str(FIGURE_FOLDERS["threshold_analysis"] / "threshold_analysis.html")
    )

    fig_volume = px.line(
        threshold_df,
        x="Threshold",
        y="Predicted_Failure_Count",
        markers=True,
        title="Predicted Charger Failure Volume by Threshold",
        template="plotly_white",
    )

    fig_volume.update_layout(
        title_x=0.5,
        height=650,
        xaxis_title="Failure Probability Threshold",
        yaxis_title="Predicted Failure Count",
        hovermode="x unified",
    )

    fig_volume.write_html(
        str(FIGURE_FOLDERS["threshold_analysis"] / "predicted_failure_volume_by_threshold.html")
    )

    print(f"Best threshold        : {best_threshold_row['Threshold']}")
    print(f"Best business score   : {best_threshold_row['Business_Score']}")
    print(f"Recall at threshold   : {best_threshold_row['Recall']}")
    print(f"Precision at threshold: {best_threshold_row['Precision']}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src03_04_threshold_analysis/threshold_analysis.csv")
    print("results/src03_04_threshold_analysis/best_threshold_summary.json")
    print("figures/src03_03_threshold_analysis/threshold_analysis.html")

    return threshold_df


# ==============================================================================
# Part 12: Evaluate Anomaly Detection
# ==============================================================================

def evaluate_anomaly_detection(
    X_test: pd.DataFrame,
    traceability_df: pd.DataFrame,
    predictions: dict,
    production_summary: dict,
    anomaly_comparison: pd.DataFrame,
) -> dict:
    print_section("STEP 8: ANOMALY DETECTION EVALUATION")

    selected_anomaly_model = production_summary.get(
        "selected_anomaly_model",
        "Unknown",
    )

    print(
        "Purpose:\n"
        "Evaluate the selected unsupervised anomaly detection model on the independent "
        "test set and preserve the model benchmark comparison created in src02.\n"
    )

    anomaly_df = X_test.copy()

    for col in traceability_df.columns:
        anomaly_df[col] = traceability_df[col].values

    anomaly_df["Selected_Anomaly_Model"] = selected_anomaly_model
    anomaly_df["Anomaly_Label"] = predictions["anomaly_labels"]
    anomaly_df["Anomaly_Score"] = predictions["anomaly_scores"]
    anomaly_df["Is_Anomaly"] = predictions["is_anomaly"]

    anomaly_count = int(anomaly_df["Is_Anomaly"].sum())
    anomaly_rate = float(anomaly_df["Is_Anomaly"].mean())

    anomaly_summary = {
        "selected_anomaly_model": selected_anomaly_model,
        "test_records": int(len(anomaly_df)),
        "anomaly_count": anomaly_count,
        "anomaly_rate": round(anomaly_rate, 4),
        "average_anomaly_score": round(float(anomaly_df["Anomaly_Score"].mean()), 5),
        "lowest_anomaly_score": round(float(anomaly_df["Anomaly_Score"].min()), 5),
        "highest_anomaly_score": round(float(anomaly_df["Anomaly_Score"].max()), 5),
        "benchmark_table_available": bool(
            anomaly_comparison is not None and not anomaly_comparison.empty
        ),
    }

    save_json(
        anomaly_summary,
        RESULT_FOLDERS["anomaly_evaluation"] / "anomaly_evaluation_summary.json",
    )

    if anomaly_comparison is not None and not anomaly_comparison.empty:
        anomaly_comparison.to_csv(
            RESULT_FOLDERS["anomaly_evaluation"] / "anomaly_model_comparison.csv",
            index=False,
        )

    top_anomalies = (
        anomaly_df
        .sort_values("Anomaly_Score", ascending=False)
        .head(100)
    )

    top_anomalies.to_csv(
        RESULT_FOLDERS["anomaly_evaluation"] / "top_anomalous_test_sessions.csv",
        index=False,
    )

    fig_score = px.histogram(
        anomaly_df,
        x="Anomaly_Score",
        color="Is_Anomaly",
        nbins=50,
        title=f"Test Set Anomaly Score Distribution - {selected_anomaly_model}",
        template="plotly_white",
    )

    fig_score.update_layout(
        title_x=0.5,
        height=650,
        xaxis_title="Anomaly Score",
        yaxis_title="Charging Session Count",
        legend_title_text="Is Anomaly",
    )

    fig_score.write_html(
        str(FIGURE_FOLDERS["anomaly_evaluation"] / "test_anomaly_score_distribution.html")
    )

    if anomaly_comparison is not None and not anomaly_comparison.empty:
        fig_comparison = px.bar(
            anomaly_comparison,
            x="Model",
            y="Anomaly_Business_Score",
            text="Anomaly_Business_Score",
            title="Anomaly Detection Benchmark Comparison",
            template="plotly_white",
        )

        fig_comparison.update_traces(
            texttemplate="%{text:.4f}",
            textposition="outside",
        )

        fig_comparison.update_layout(
            title_x=0.5,
            height=700,
            xaxis_title="Anomaly Detection Model",
            yaxis_title="Anomaly Business Score",
            showlegend=False,
        )

        fig_comparison.write_html(
            str(FIGURE_FOLDERS["anomaly_evaluation"] / "anomaly_model_comparison.html")
        )

    if "Charger_ID" in anomaly_df.columns:
        top_anomaly_chargers = (
            anomaly_df
            .groupby("Charger_ID")["Is_Anomaly"]
            .agg(["count", "sum", "mean"])
            .reset_index()
        )

        top_anomaly_chargers.columns = [
            "Charger_ID",
            "Test_Sessions",
            "Anomaly_Count",
            "Anomaly_Rate",
        ]

        top_anomaly_chargers = (
            top_anomaly_chargers
            .sort_values("Anomaly_Count", ascending=False)
            .head(20)
        )

        top_anomaly_chargers.to_csv(
            RESULT_FOLDERS["anomaly_evaluation"] / "top_anomaly_chargers.csv",
            index=False,
        )

    print(f"Selected anomaly model : {selected_anomaly_model}")
    print(f"Test records           : {len(anomaly_df):,}")
    print(f"Anomaly count          : {anomaly_count:,}")
    print(f"Anomaly rate           : {anomaly_rate:.2%}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src03_05_anomaly_evaluation/anomaly_evaluation_summary.json")
    print("results/src03_05_anomaly_evaluation/anomaly_model_comparison.csv")
    print("results/src03_05_anomaly_evaluation/top_anomalous_test_sessions.csv")
    print("figures/src03_04_anomaly_evaluation/test_anomaly_score_distribution.html")
    print("figures/src03_04_anomaly_evaluation/anomaly_model_comparison.html")

    return anomaly_summary


# ==============================================================================
# Part 13: Business Impact Analysis
# ==============================================================================

def analyze_business_impact(
    y_test_reg: pd.Series,
    regression_predictions: np.ndarray,
    y_test_cls: pd.Series,
    classification_predictions: np.ndarray,
    predictions: dict,
) -> dict:
    print_section("STEP 9: BUSINESS IMPACT ANALYSIS")

    print(
        "Purpose:\n"
        "Translate model performance into operational business impact. This includes "
        "charging-time planning error, failure detection value, missed failure cost, "
        "maintenance review workload, and anomaly review volume.\n"
    )

    regression_abs_error = np.abs(y_test_reg - regression_predictions)

    tn, fp, fn, tp = confusion_matrix(
        y_test_cls,
        classification_predictions,
    ).ravel()

    missed_failure_cost = fn * 850
    false_alarm_review_cost = fp * 45
    detected_failure_savings = tp * 1200
    anomaly_review_cost = int(np.sum(predictions["is_anomaly"])) * 35

    net_estimated_value = (
        detected_failure_savings
        - missed_failure_cost
        - false_alarm_review_cost
        - anomaly_review_cost
    )

    business_impact = {
        "average_charging_time_error_minutes": round(float(regression_abs_error.mean()), 4),
        "median_charging_time_error_minutes": round(float(np.median(regression_abs_error)), 4),
        "detected_failures": int(tp),
        "missed_failures": int(fn),
        "false_failure_alerts": int(fp),
        "detected_failure_savings_usd": round(float(detected_failure_savings), 2),
        "missed_failure_cost_usd": round(float(missed_failure_cost), 2),
        "false_alarm_review_cost_usd": round(float(false_alarm_review_cost), 2),
        "anomaly_review_cost_usd": round(float(anomaly_review_cost), 2),
        "net_estimated_value_usd": round(float(net_estimated_value), 2),
    }

    save_json(
        business_impact,
        RESULT_FOLDERS["business_impact"] / "business_impact_summary.json",
    )

    cost_df = pd.DataFrame({
        "Business_Category": [
            "Detected Failure Savings",
            "Missed Failure Cost",
            "False Alarm Review Cost",
            "Anomaly Review Cost",
            "Net Estimated Value",
        ],
        "Amount_USD": [
            detected_failure_savings,
            -missed_failure_cost,
            -false_alarm_review_cost,
            -anomaly_review_cost,
            net_estimated_value,
        ],
    })

    cost_df.to_csv(
        RESULT_FOLDERS["business_impact"] / "business_cost_summary.csv",
        index=False,
    )

    fig_cost = go.Figure(
        go.Waterfall(
            name="Business Impact",
            orientation="v",
            measure=[
                "relative",
                "relative",
                "relative",
                "relative",
                "total",
            ],
            x=[
                "Detected Failure Savings",
                "Missed Failure Cost",
                "False Alarm Review Cost",
                "Anomaly Review Cost",
                "Net Estimated Value",
            ],
            y=[
                detected_failure_savings,
                -missed_failure_cost,
                -false_alarm_review_cost,
                -anomaly_review_cost,
                0,
            ],
            text=[
                f"${detected_failure_savings:,.0f}",
                f"-${missed_failure_cost:,.0f}",
                f"-${false_alarm_review_cost:,.0f}",
                f"-${anomaly_review_cost:,.0f}",
                f"${net_estimated_value:,.0f}",
            ],
            textposition="outside",
            connector={
                "line": {
                    "width": 1,
                }
            },
        )
    )

    fig_cost.update_layout(
        title="Estimated Business Impact of EV Charging ML Models",
        title_x=0.5,
        height=700,
        showlegend=False,
        xaxis_title="Business Category",
        yaxis_title="Estimated USD Impact",
        template="plotly_white",
    )

    fig_cost.write_html(
        str(
            FIGURE_FOLDERS["business_impact"]
            / "business_impact_summary.html"
        )
    )

    print(f"Detected failures savings : ${detected_failure_savings:,.2f}")
    print(f"Missed failure cost       : ${missed_failure_cost:,.2f}")
    print(f"False alarm review cost   : ${false_alarm_review_cost:,.2f}")
    print(f"Anomaly review cost       : ${anomaly_review_cost:,.2f}")
    print(f"Net estimated value       : ${net_estimated_value:,.2f}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src03_06_business_impact/business_impact_summary.json")
    print("results/src03_06_business_impact/business_cost_summary.csv")
    print("figures/src03_05_business_impact/business_impact_summary.html")

    return business_impact



# ==============================================================================
# Part 14: Save Detailed Prediction Outputs
# ==============================================================================

def save_prediction_outputs(
    traceability_df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test_reg: pd.Series,
    y_test_cls: pd.Series,
    predictions: dict,
) -> pd.DataFrame:
    print_section("STEP 10: SAVE DETAILED PREDICTION OUTPUTS")

    print(
        "Purpose:\n"
        "Create a test-set prediction file that preserves traceability and contains "
        "actual charging time, predicted charging time, actual charger failure, "
        "predicted charger failure, predicted failure probability, anomaly score, "
        "and anomaly label.\n"
    )

    output_df = traceability_df.copy()

    output_df["Actual_Charging_Time_Minutes"] = y_test_reg.values
    output_df["Predicted_Charging_Time_Minutes"] = predictions["regression_predictions"]
    output_df["Charging_Time_Error_Minutes"] = (
        output_df["Actual_Charging_Time_Minutes"]
        - output_df["Predicted_Charging_Time_Minutes"]
    ).round(4)

    output_df["Actual_Charger_Failure"] = y_test_cls.values
    output_df["Predicted_Charger_Failure"] = predictions["classification_predictions"]
    output_df["Predicted_Failure_Probability"] = predictions[
        "classification_probabilities"
    ]

    output_df["Anomaly_Label"] = predictions["anomaly_labels"]
    output_df["Anomaly_Score"] = predictions["anomaly_scores"]
    output_df["Is_Anomaly"] = predictions["is_anomaly"]

    if "Revenue_USD" in X_test.columns:
        output_df["Revenue_USD"] = X_test["Revenue_USD"].values

    if "Profit_USD" in X_test.columns:
        output_df["Profit_USD"] = X_test["Profit_USD"].values

    if "Energy_Delivered_kWh" in X_test.columns:
        output_df["Energy_Delivered_kWh"] = X_test["Energy_Delivered_kWh"].values

    if "Charging_Power_kW" in X_test.columns:
        output_df["Charging_Power_kW"] = X_test["Charging_Power_kW"].values

    if "Ambient_Temperature_C" in X_test.columns:
        output_df["Ambient_Temperature_C"] = X_test["Ambient_Temperature_C"].values

    output_df["Failure_Risk_Band"] = pd.cut(
        output_df["Predicted_Failure_Probability"],
        bins=[-0.01, 0.25, 0.50, 0.75, 1.01],
        labels=["Low Risk", "Medium Risk", "High Risk", "Critical Risk"],
    ).astype(str)

    output_df["Regression_Error_Band"] = pd.cut(
        output_df["Charging_Time_Error_Minutes"].abs(),
        bins=[-0.01, 5, 15, 30, np.inf],
        labels=[
            "Very Accurate",
            "Moderate Error",
            "High Error",
            "Critical Error",
        ],
    ).astype(str)

    output_df["Classification_Outcome"] = np.select(
        [
            (output_df["Actual_Charger_Failure"] == 1)
            & (output_df["Predicted_Charger_Failure"] == 1),
            (output_df["Actual_Charger_Failure"] == 0)
            & (output_df["Predicted_Charger_Failure"] == 0),
            (output_df["Actual_Charger_Failure"] == 0)
            & (output_df["Predicted_Charger_Failure"] == 1),
            (output_df["Actual_Charger_Failure"] == 1)
            & (output_df["Predicted_Charger_Failure"] == 0),
        ],
        [
            "True Positive",
            "True Negative",
            "False Positive",
            "False Negative",
        ],
        default="Unknown",
    )

    output_path = (
        RESULT_FOLDERS["prediction_outputs"]
        / "ev_charging_test_predictions.csv"
    )

    output_df.to_csv(output_path, index=False)

    high_risk_output = (
        output_df
        .sort_values("Predicted_Failure_Probability", ascending=False)
        .head(100)
    )

    high_risk_output.to_csv(
        RESULT_FOLDERS["prediction_outputs"]
        / "top_100_highest_failure_risk_sessions.csv",
        index=False,
    )

    anomaly_output = (
        output_df
        .sort_values("Anomaly_Score", ascending=False)
        .head(100)
    )

    anomaly_output.to_csv(
        RESULT_FOLDERS["prediction_outputs"]
        / "top_100_most_anomalous_sessions.csv",
        index=False,
    )

    print(f"Prediction output rows : {output_df.shape[0]:,}")
    print(f"Prediction output cols : {output_df.shape[1]:,}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src03_07_prediction_outputs/ev_charging_test_predictions.csv")
    print("results/src03_07_prediction_outputs/top_100_highest_failure_risk_sessions.csv")
    print("results/src03_07_prediction_outputs/top_100_most_anomalous_sessions.csv")

    return output_df


# ==============================================================================
# Part 15: Create Final Evaluation Summary
# ==============================================================================

def create_final_evaluation_summary(
    regression_metrics: dict,
    classification_metrics: dict,
    anomaly_summary: dict,
    business_impact: dict,
    production_summary: dict,
    prediction_output: pd.DataFrame,
) -> dict:
    print_section("STEP 11: CREATE FINAL EVALUATION SUMMARY")

    print(
        "Purpose:\n"
        "Create one consolidated summary of regression, classification, anomaly "
        "detection, business impact, model governance, and output locations for "
        "the executive dashboard.\n"
    )

    risk_band_summary = (
        prediction_output
        .groupby("Failure_Risk_Band")
        .agg(
            Sessions=("Failure_Risk_Band", "count"),
            Actual_Failures=("Actual_Charger_Failure", "sum"),
            Predicted_Failures=("Predicted_Charger_Failure", "sum"),
            Average_Failure_Probability=(
                "Predicted_Failure_Probability",
                "mean",
            ),
        )
        .reset_index()
    )

    risk_band_summary["Average_Failure_Probability"] = (
        risk_band_summary["Average_Failure_Probability"] * 100
    ).round(2)

    risk_band_summary.to_csv(
        RESULT_FOLDERS["final_summary"] / "risk_band_summary.csv",
        index=False,
    )

    error_band_summary = (
        prediction_output
        .groupby("Regression_Error_Band")
        .agg(
            Sessions=("Regression_Error_Band", "count"),
            Average_Absolute_Error=(
                "Charging_Time_Error_Minutes",
                lambda x: np.mean(np.abs(x)),
            ),
        )
        .reset_index()
    )

    error_band_summary["Average_Absolute_Error"] = (
        error_band_summary["Average_Absolute_Error"].round(4)
    )

    error_band_summary.to_csv(
        RESULT_FOLDERS["final_summary"] / "regression_error_band_summary.csv",
        index=False,
    )

    final_summary = {
        "project": PROJECT_NAME,
        "script": "03_model_evaluation.py",
        "status": "Completed Successfully",
        "regression": regression_metrics,
        "classification": classification_metrics,
        "anomaly_detection": anomaly_summary,
        "business_impact": business_impact,
        "production_summary": production_summary,

        "regression_model": production_summary.get(
            "selected_regression_model",
            "Unknown",
        ),

        "regression_optimization_method": production_summary.get(
            "regression_optimization_method",
            "Manual Baseline",
        ),

        "regression_best_parameters": production_summary.get(
            "regression_best_parameters",
            "Manual configuration",
        ),

        "classification_model": production_summary.get(
            "selected_classification_model",
            "Unknown",
        ),

        "classification_optimization_method": production_summary.get(
            "classification_optimization_method",
            "Manual Baseline",
        ),

        "classification_best_parameters": production_summary.get(
            "classification_best_parameters",
            "Manual configuration",
        ),

        "hyperparameter_search_methods": production_summary.get(
            "hyperparameter_search_methods",
            {},
        ),

        "includes_grid_search": production_summary.get(
            "includes_grid_search",
            False,
        ),

        "includes_randomized_search": production_summary.get(
            "includes_randomized_search",
            False,
        ),

        "includes_bayesian_optimization": production_summary.get(
            "includes_bayesian_optimization",
            False,
        ),

        "includes_genetic_optimization": production_summary.get(
            "includes_genetic_optimization",
            False,
        ),

        "cross_validation_folds": production_summary.get(
            "cross_validation_folds",
            "Unknown",
        ),

        "test_prediction_rows": int(prediction_output.shape[0]),
        "high_failure_risk_sessions": int(
            prediction_output["Failure_Risk_Band"]
            .isin(["High Risk", "Critical Risk"])
            .sum()
        ),
        "critical_failure_risk_sessions": int(
            (prediction_output["Failure_Risk_Band"] == "Critical Risk").sum()
        ),
        "anomaly_sessions": int(prediction_output["Is_Anomaly"].sum()),
        "uses_historical_behavioral_features": production_summary.get(
            "uses_historical_behavioral_features",
            "Unknown",
        ),
        "uses_algorithmic_feature_engineering": production_summary.get(
            "uses_algorithmic_feature_engineering",
            "Unknown",
        ),
        "includes_neural_network_benchmark": production_summary.get(
            "includes_neural_network_benchmark",
            "Unknown",
        ),
        "includes_gradient_boosting_models": production_summary.get(
            "includes_gradient_boosting_models",
            "Unknown",
        ),
        "ready_for_dashboard_script": "python src/04_executive_dashboard.py",
    }

    save_json(
        final_summary,
        RESULT_FOLDERS["final_summary"] / "final_evaluation_summary.json",
    )

    print("Final evaluation summary saved.")
    print("results/src03_08_final_summary/final_evaluation_summary.json")
    print("results/src03_08_final_summary/risk_band_summary.csv")
    print("results/src03_08_final_summary/regression_error_band_summary.csv")

    return final_summary


# ==============================================================================
# Part 16: Save Runtime Summary
# ==============================================================================

def save_runtime_summary(
    runtime_summary: dict,
    production_summary: dict,
) -> None:
    print_section("STEP 12: SAVE RUNTIME SUMMARY")

    print(
        "Purpose:\n"
        "Save runtime metadata for the independent evaluation workflow."
    )

    runtime_df = pd.DataFrame({
        "Step": list(runtime_summary.keys()),
        "Runtime_Seconds": list(runtime_summary.values()),
    })

    runtime_df["Runtime_Minutes"] = (
        runtime_df["Runtime_Seconds"] / 60
    ).round(2)

    runtime_df.to_csv(
        RESULT_FOLDERS["runtime"] / "runtime_summary.csv",
        index=False,
    )

    pipeline_statistics = {
        "project": PROJECT_NAME,
        "script": "03_model_evaluation.py",
        "status": "Completed Successfully",

        "selected_regression_model": production_summary.get(
            "selected_regression_model",
            "Unknown",
        ),

        "regression_optimization_method": production_summary.get(
            "regression_optimization_method",
            "Manual Baseline",
        ),

        "selected_classification_model": production_summary.get(
            "selected_classification_model",
            "Unknown",
        ),

        "classification_optimization_method": production_summary.get(
            "classification_optimization_method",
            "Manual Baseline",
        ),

        "selected_anomaly_model": production_summary.get(
            "selected_anomaly_model",
            "Unknown",
        ),

        "grid_search_enabled": production_summary.get(
            "includes_grid_search",
            False,
        ),

        "randomized_search_enabled": production_summary.get(
            "includes_randomized_search",
            False,
        ),

        "bayesian_optimization_enabled": production_summary.get(
            "includes_bayesian_optimization",
            False,
        ),

        "genetic_optimization_enabled": production_summary.get(
            "includes_genetic_optimization",
            False,
        ),

        "cross_validation_folds": production_summary.get(
            "cross_validation_folds",
            "Unknown",
        ),

        "total_runtime_seconds": round(
            float(runtime_summary["Total Runtime"]),
            2,
        ),

        "total_runtime_formatted": str(
            timedelta(
                seconds=round(
                    runtime_summary["Total Runtime"]
                )
            )
        ),
    }

    save_json(
        pipeline_statistics,
        RESULT_FOLDERS["runtime"] / "pipeline_statistics.json",
    )

    print("Runtime outputs saved:")
    print("results/src03_0_runtime/runtime_summary.csv")
    print("results/src03_0_runtime/pipeline_statistics.json")


# ==============================================================================
# Part 17: Main Pipeline
# ==============================================================================

def main() -> None:
    overall_start = time.perf_counter()
    runtime_summary = {}

    create_project_folders()

    print_section("ENTERPRISE EV CHARGING MODEL EVALUATION PIPELINE")

    (
        regression_model,
        classification_model,
        anomaly_model,
        production_summary,
        anomaly_comparison,
        regression_optimization,
        classification_optimization,
    ) = run_timed_step(
        "Load Production Artifacts",
        runtime_summary,
        load_production_artifacts,
    )

    test_df = run_timed_step(
        "Load Independent Test Dataset",
        runtime_summary,
        load_test_dataset,
    )

    X_test, y_test_reg, y_test_cls, traceability_df = run_timed_step(
        "Separate Test Features and Targets",
        runtime_summary,
        separate_test_features_targets,
        test_df,
    )

    predictions = run_timed_step(
        "Generate Predictions",
        runtime_summary,
        generate_predictions,
        regression_model,
        classification_model,
        anomaly_model,
        X_test,
    )

    regression_metrics = run_timed_step(
        "Evaluate Regression Model",
        runtime_summary,
        evaluate_regression_model,
        y_test_reg,
        predictions["regression_predictions"],
        production_summary,
    )

    classification_metrics = run_timed_step(
        "Evaluate Classification Model",
        runtime_summary,
        evaluate_classification_model,
        y_test_cls,
        predictions["classification_predictions"],
        predictions["classification_probabilities"],
        production_summary,
    )

    run_timed_step(
        "Threshold Analysis",
        runtime_summary,
        perform_threshold_analysis,
        y_test_cls,
        predictions["classification_probabilities"],
    )

    anomaly_summary = run_timed_step(
        "Evaluate Anomaly Detection",
        runtime_summary,
        evaluate_anomaly_detection,
        X_test,
        traceability_df,
        predictions,
        production_summary,
        anomaly_comparison,
    )

    business_impact = run_timed_step(
        "Business Impact Analysis",
        runtime_summary,
        analyze_business_impact,
        y_test_reg,
        predictions["regression_predictions"],
        y_test_cls,
        predictions["classification_predictions"],
        predictions,
    )

    prediction_output = run_timed_step(
        "Save Prediction Outputs",
        runtime_summary,
        save_prediction_outputs,
        traceability_df,
        X_test,
        y_test_reg,
        y_test_cls,
        predictions,
    )

    run_timed_step(
        "Create Final Evaluation Summary",
        runtime_summary,
        create_final_evaluation_summary,
        regression_metrics,
        classification_metrics,
        anomaly_summary,
        business_impact,
        production_summary,
        prediction_output,
    )

    total_runtime = time.perf_counter() - overall_start
    runtime_summary["Total Runtime"] = total_runtime

    save_runtime_summary(
        runtime_summary,
        production_summary,
    )

    print_section("03_MODEL_EVALUATION.PY COMPLETED SUCCESSFULLY")

    print(f"Total Runtime: {timedelta(seconds=round(total_runtime))}")

    print("\nProduction model evaluation")
    print("-" * 60)

    print(
        "Regression model       : "
        f"{production_summary.get('selected_regression_model', 'Unknown')}"
    )

    print(
        "Regression search      : "
        f"{production_summary.get('regression_optimization_method', 'Manual Baseline')}"
    )

    print(
        "Classification model   : "
        f"{production_summary.get('selected_classification_model', 'Unknown')}"
    )

    print(
        "Classification search  : "
        f"{production_summary.get('classification_optimization_method', 'Manual Baseline')}"
    )

    print(
        "Anomaly model          : "
        f"{production_summary.get('selected_anomaly_model', 'Unknown')}"
    )

    print("\nNext script:")
    print("python src/04_executive_dashboard.py")


if __name__ == "__main__":
    main()
