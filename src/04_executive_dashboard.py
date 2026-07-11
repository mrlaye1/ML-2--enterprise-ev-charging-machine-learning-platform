"""
Project: Enterprise EV Charging Analytics Platform
File: 04_executive_dashboard.py
Purpose: Generate an interactive executive dashboard for EV charging regression, classification, anomaly detection, business impact, and model governance.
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
import os
import html

warnings.filterwarnings("ignore")


# ==============================================================================
# Part 2: Constants
# ==============================================================================

PROJECT_NAME = "Enterprise EV Charging Analytics Platform"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"

DASHBOARD_PATH = DASHBOARD_DIR / "ev_charging_executive_dashboard.html"

REGRESSION_TARGET = "Charging_Time_Minutes"
CLASSIFICATION_TARGET = "Charger_Failure"


# ==============================================================================
# Part 3: Input Paths
# ==============================================================================

INPUT_PATHS = {
    "production_artifact_summary": (
        RESULTS_DIR
        / "src02_10_model_artifacts"
        / "production_artifact_summary.json"
    ),

    "champion_model_summary": (
        RESULTS_DIR
        / "src02_09_model_selection"
        / "champion_model_summary.json"
    ),

    "final_evaluation_summary": (
        RESULTS_DIR / "src03_08_final_summary" / "final_evaluation_summary.json"
    ),

    "regression_metrics": (
        RESULTS_DIR / "src03_02_regression_evaluation" / "regression_metrics.json"
    ),

    "classification_metrics": (
        RESULTS_DIR / "src03_03_classification_evaluation" / "classification_metrics.json"
    ),

    "anomaly_summary": (
        RESULTS_DIR / "src03_05_anomaly_evaluation" / "anomaly_evaluation_summary.json"
    ),

    "business_impact": (
        RESULTS_DIR / "src03_06_business_impact" / "business_impact_summary.json"
    ),

    "prediction_outputs": (
        RESULTS_DIR / "src03_07_prediction_outputs" / "ev_charging_test_predictions.csv"
    ),

    "top_failure_risk_sessions": (
        RESULTS_DIR
        / "src03_07_prediction_outputs"
        / "top_100_highest_failure_risk_sessions.csv"
    ),

    "top_anomalous_sessions": (
        RESULTS_DIR
        / "src03_07_prediction_outputs"
        / "top_100_most_anomalous_sessions.csv"
    ),

    "risk_band_summary": (
        RESULTS_DIR / "src03_08_final_summary" / "risk_band_summary.csv"
    ),

    "regression_error_band_summary": (
        RESULTS_DIR / "src03_08_final_summary" / "regression_error_band_summary.csv"
    ),

    "regression_model_comparison": (
        RESULTS_DIR / "src02_05_regression_models" / "regression_model_comparison.csv"
    ),

    "classification_model_comparison": (
        RESULTS_DIR / "src02_06_classification_models" / "classification_model_comparison.csv"
    ),

    "final_regression_model_comparison": (
        RESULTS_DIR
        / "src02_08_hyperparameter_optimization"
        / "final_regression_model_comparison.csv"
    ),

    "final_classification_model_comparison": (
        RESULTS_DIR
        / "src02_08_hyperparameter_optimization"
        / "final_classification_model_comparison.csv"
    ),

    "regression_hyperparameter_optimization": (
        RESULTS_DIR
        / "src02_08_hyperparameter_optimization"
        / "regression_hyperparameter_optimization.csv"
    ),

    "classification_hyperparameter_optimization": (
        RESULTS_DIR
        / "src02_08_hyperparameter_optimization"
        / "classification_hyperparameter_optimization.csv"
    ),

    "champion_model_table": (
        RESULTS_DIR
        / "src02_09_model_selection"
        / "champion_model_table.csv"
    ),

    "business_cost_summary": (
        RESULTS_DIR / "src03_06_business_impact" / "business_cost_summary.csv"
    ),

    "threshold_analysis": (
        RESULTS_DIR / "src03_04_threshold_analysis" / "threshold_analysis.csv"
    ),

    "best_threshold_summary": (
        RESULTS_DIR / "src03_04_threshold_analysis" / "best_threshold_summary.json"
    ),

    "historical_features": (
        RESULTS_DIR / "src02_02_historical_features" / "historical_feature_names.csv"
    ),

    "algorithmic_features": (
        RESULTS_DIR / "src02_03_algorithmic_features" / "algorithmic_feature_names.csv"
    ),

    "runtime_src01": (
        RESULTS_DIR / "src01_0_runtime" / "pipeline_statistics.json"
    ),

    "runtime_src02": (
        RESULTS_DIR / "src02_0_runtime" / "pipeline_statistics.json"
    ),

    "runtime_src03": (
        RESULTS_DIR / "src03_0_runtime" / "pipeline_statistics.json"
    ),
    "anomaly_model_comparison": (
        RESULTS_DIR / "src03_05_anomaly_evaluation" / "anomaly_model_comparison.csv"
    ),
}


# ==============================================================================
# Part 4: Figure Groups
# ==============================================================================

FIGURE_GROUPS = {
    "Data Preparation": [
        FIGURES_DIR / "src01_01_data_quality",
        FIGURES_DIR / "src01_02_missing_values",
        FIGURES_DIR / "src01_03_target_analysis",
        FIGURES_DIR / "src01_04_outliers",
        FIGURES_DIR / "src01_05_feature_relationships",
    ],

    "Model Development": [
        FIGURES_DIR / "src02_01_dataset_split",
        FIGURES_DIR / "src02_02_historical_features",
        FIGURES_DIR / "src02_03_algorithmic_features",
        FIGURES_DIR / "src02_04_regression_models",
        FIGURES_DIR / "src02_05_classification_models",
        FIGURES_DIR / "src02_06_anomaly_detection",
        FIGURES_DIR / "src02_07_model_selection",
        FIGURES_DIR / "src02_08_hyperparameter_optimization",
    ],

    "Model Evaluation": [
        FIGURES_DIR / "src03_01_regression_evaluation",
        FIGURES_DIR / "src03_02_classification_evaluation",
        FIGURES_DIR / "src03_03_threshold_analysis",
        FIGURES_DIR / "src03_04_anomaly_evaluation",
        FIGURES_DIR / "src03_05_business_impact",
    ],
}


# ==============================================================================
# Part 5: Helper Functions
# ==============================================================================

def print_section(title: str) -> None:
    """Print a major console section header."""
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def create_project_folders() -> None:
    """Create output folders."""
    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)


def run_timed_step(step_name: str, runtime_summary: dict, func, *args, **kwargs):
    """Run a dashboard step and record runtime."""
    start = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed = time.perf_counter() - start

    runtime_summary[step_name] = elapsed

    print(f"\nSection Runtime: {timedelta(seconds=round(elapsed))}")

    return result


def load_json(path: Path) -> dict:
    """Load JSON safely."""
    if not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_csv(path: Path) -> pd.DataFrame:
    """Load CSV safely."""
    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


def safe_get(data: dict, key: str, default="N/A"):
    """Safely retrieve dictionary values."""
    if not isinstance(data, dict):
        return default

    return data.get(key, default)


def clean_model_name(
    model_name,
    search_method=None,
) -> str:
    """Remove an appended optimization method from a displayed model name."""

    model_text = str(model_name or "Unknown")

    if search_method:
        suffix = f" | {search_method}"

        if model_text.endswith(suffix):
            model_text = model_text[:-len(suffix)]

    return model_text


def format_number(value, decimals: int = 2) -> str:
    """Format numeric values cleanly."""
    try:
        if pd.isna(value):
            return "N/A"

        return f"{float(value):,.{decimals}f}"
    except Exception:
        return str(value)


def format_percent(value, decimals: int = 2) -> str:
    """Format percentage values."""
    try:
        if pd.isna(value):
            return "N/A"

        return f"{float(value) * 100:,.{decimals}f}%"
    except Exception:
        return str(value)


def format_currency(value, decimals: int = 0) -> str:
    """Format currency values."""
    try:
        if pd.isna(value):
            return "N/A"

        return f"${float(value):,.{decimals}f}"
    except Exception:
        return str(value)


def dataframe_to_html_table(
    df: pd.DataFrame,
    max_rows: int = 15,
) -> str:
    """Convert a DataFrame to HTML table."""
    if df is None or df.empty:
        return "<p class='muted'>No data available.</p>"

    display_df = df.head(max_rows).copy()

    return display_df.to_html(
        index=False,
        classes="data-table",
        border=0,
        escape=False,
    )


def save_json(data: dict, path: Path) -> None:
    """Save JSON output."""
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


# ==============================================================================
# Part 6: CSS Styling
# ==============================================================================

DASHBOARD_CSS = """
<style>
    body {
        margin: 0;
        font-family: Arial, Helvetica, sans-serif;
        background: #f4f6f8;
        color: #1f2937;
    }

    .hero {
        background: linear-gradient(135deg, #064e3b, #0f172a);
        color: white;
        padding: 48px 64px;
    }

    .hero h1 {
        margin: 0;
        font-size: 40px;
        font-weight: 800;
    }

    .hero p {
        max-width: 1180px;
        font-size: 17px;
        line-height: 1.7;
        color: #d1fae5;
    }

    .container {
        max-width: 1500px;
        margin: 0 auto;
        padding: 32px;
    }

    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 18px;
        margin-top: -32px;
        margin-bottom: 32px;
    }

    .kpi-card {
        background: white;
        border-radius: 16px;
        padding: 22px;
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.08);
        border-top: 5px solid #059669;
        min-width: 0;
    }

    .kpi-label {
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #64748b;
        font-weight: 800;
    }

    .kpi-value {
        margin-top: 10px;
        font-size: 27px;
        font-weight: 800;
        color: #0f172a;
        overflow-wrap: anywhere;
    }

    .kpi-sub {
        margin-top: 6px;
        font-size: 13px;
        color: #64748b;
        line-height: 1.45;
    }

    .report-section {
        background: white;
        border-radius: 18px;
        padding: 30px;
        margin-bottom: 28px;
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
    }

    .report-section h2 {
        margin-top: 0;
        color: #0f172a;
        font-size: 26px;
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 12px;
    }

    .report-section h3 {
        color: #1e293b;
        margin-top: 26px;
        margin-bottom: 16px;
    }

    .report-section p {
        font-size: 16px;
        line-height: 1.7;
        color: #334155;
    }

    .two-column {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 24px;
    }

    .three-column {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 18px;
    }

    .callout {
        background: #ecfdf5;
        border-left: 5px solid #10b981;
        padding: 18px;
        border-radius: 12px;
        line-height: 1.6;
        margin-bottom: 14px;
        min-width: 0;
    }

    .warning {
        background: #fff7ed;
        border-left: 5px solid #f97316;
        padding: 18px;
        border-radius: 12px;
        line-height: 1.6;
        margin-bottom: 14px;
        min-width: 0;
    }

    .info {
        background: #eff6ff;
        border-left: 5px solid #2563eb;
        padding: 18px;
        border-radius: 12px;
        line-height: 1.6;
        margin-bottom: 14px;
        min-width: 0;
    }

    .table-wrap {
        width: 100%;
        overflow-x: auto;
        margin-top: 16px;
        margin-bottom: 32px;
        display: block;
    }

    .data-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 14px;
    }

    .data-table th {
        background: #0f172a;
        color: white;
        text-align: left;
        padding: 12px;
        white-space: nowrap;
    }

    .data-table td {
        padding: 10px 12px;
        border-bottom: 1px solid #e2e8f0;
        white-space: nowrap;
    }

    .governance-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 18px;
        margin-top: 20px;
        margin-bottom: 24px;
    }

    .governance-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 18px;
        min-width: 0;
    }

    .governance-label {
        color: #64748b;
        font-size: 12px;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    .governance-value {
        margin-top: 10px;
        color: #0f172a;
        font-size: 23px;
        font-weight: 800;
        overflow-wrap: anywhere;
    }

    .governance-card p {
        margin-bottom: 0;
        font-size: 14px;
    }

    .timeline {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 18px;
        margin-top: 22px;
        margin-bottom: 28px;
    }

    .timeline-step {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 18px;
        min-width: 0;
    }

    .timeline-step span {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 34px;
        height: 34px;
        border-radius: 50%;
        background: #059669;
        color: white;
        font-weight: 800;
        margin-bottom: 12px;
    }

    .visual-grid {
        display: grid;
        grid-template-columns: 1fr;
        gap: 30px;
    }

    .visual-card {
        background: white;
        padding: 20px;
        border-radius: 14px;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
        margin-bottom: 30px;
    }

    .visual-card-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 16px;
        margin-bottom: 10px;
    }

    .visual-card-header h4 {
        margin: 0;
        font-size: 20px;
        color: #0f172a;
    }

    .visual-guidance {
        color: #334155;
        margin-bottom: 14px;
    }

    .visual-card iframe {
        width: 100%;
        height: 720px;
        border: 1px solid #cbd5e1;
        border-radius: 12px;
        background: white;
    }

    .footer {
        text-align: center;
        color: #64748b;
        padding: 30px;
        font-size: 13px;
    }

    .muted {
        color: #64748b;
    }

    @media (max-width: 1100px) {
        .kpi-grid,
        .governance-grid,
        .timeline {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }

        .three-column {
            grid-template-columns: 1fr;
        }
    }

    @media (max-width: 700px) {
        .kpi-grid,
        .governance-grid,
        .timeline,
        .two-column {
            grid-template-columns: 1fr;
        }

        .hero {
            padding: 32px 24px;
        }

        .container {
            padding: 18px;
        }

        .kpi-value {
            font-size: 22px;
        }

        .visual-card iframe {
            height: 520px;
        }
    }
</style>
"""


# ==============================================================================
# Part 7: Load Executive Inputs
# ==============================================================================

def load_executive_inputs() -> dict:
    print_section("STEP 1: LOAD EXECUTIVE DASHBOARD INPUTS")

    print(
        "Purpose:\n"
        "Load all modeling, evaluation, business impact, prediction, feature "
        "engineering, and runtime outputs required to build the executive dashboard.\n"
    )

    inputs = {
        "production_artifact_summary": load_json(
            INPUT_PATHS["production_artifact_summary"]
        ),

        "champion_model_summary": load_json(
            INPUT_PATHS["champion_model_summary"]
        ),

        "final_evaluation_summary": load_json(
            INPUT_PATHS["final_evaluation_summary"]
        ),

        "regression_metrics": load_json(
            INPUT_PATHS["regression_metrics"]
        ),

        "classification_metrics": load_json(
            INPUT_PATHS["classification_metrics"]
        ),

        "anomaly_summary": load_json(
            INPUT_PATHS["anomaly_summary"]
        ),

        "anomaly_model_comparison": load_csv(
            INPUT_PATHS["anomaly_model_comparison"]
        ),

        "business_impact": load_json(
            INPUT_PATHS["business_impact"]
        ),

        "prediction_outputs": load_csv(
            INPUT_PATHS["prediction_outputs"]
        ),

        "top_failure_risk_sessions": load_csv(
            INPUT_PATHS["top_failure_risk_sessions"]
        ),

        "top_anomalous_sessions": load_csv(
            INPUT_PATHS["top_anomalous_sessions"]
        ),

        "risk_band_summary": load_csv(
            INPUT_PATHS["risk_band_summary"]
        ),

        "regression_error_band_summary": load_csv(
            INPUT_PATHS["regression_error_band_summary"]
        ),

        "regression_model_comparison": load_csv(
            INPUT_PATHS["regression_model_comparison"]
        ),



        "classification_model_comparison": load_csv(
            INPUT_PATHS["classification_model_comparison"]
        ),


        "final_regression_model_comparison": load_csv(
            INPUT_PATHS["final_regression_model_comparison"]
        ),

        "final_classification_model_comparison": load_csv(
            INPUT_PATHS["final_classification_model_comparison"]
        ),

        "regression_hyperparameter_optimization": load_csv(
            INPUT_PATHS["regression_hyperparameter_optimization"]
        ),

        "classification_hyperparameter_optimization": load_csv(
            INPUT_PATHS["classification_hyperparameter_optimization"]
        ),


        "champion_model_table": load_csv(
            INPUT_PATHS["champion_model_table"]
        ),

        "business_cost_summary": load_csv(
            INPUT_PATHS["business_cost_summary"]
        ),

        "threshold_analysis": load_csv(
            INPUT_PATHS["threshold_analysis"]
        ),

        "best_threshold_summary": load_json(
            INPUT_PATHS["best_threshold_summary"]
        ),

        "historical_features": load_csv(
            INPUT_PATHS["historical_features"]
        ),

        "algorithmic_features": load_csv(
            INPUT_PATHS["algorithmic_features"]
        ),

        "runtime_src01": load_json(
            INPUT_PATHS["runtime_src01"]
        ),

        "runtime_src02": load_json(
            INPUT_PATHS["runtime_src02"]
        ),

        "runtime_src03": load_json(
            INPUT_PATHS["runtime_src03"]
        ),
    }

    loading_report = []

    for name, value in inputs.items():
        if isinstance(value, pd.DataFrame):
            loading_report.append({
                "Input": name,
                "Type": "CSV",
                "Rows": int(value.shape[0]),
                "Columns": int(value.shape[1]),
                "Loaded": not value.empty,
            })
        elif isinstance(value, dict):
            loading_report.append({
                "Input": name,
                "Type": "JSON",
                "Rows": None,
                "Columns": None,
                "Loaded": bool(value),
            })

    loading_report_df = pd.DataFrame(loading_report)

    loading_report_df.to_csv(
        DASHBOARD_DIR / "dashboard_input_loading_report.csv",
        index=False,
    )

    print("Dashboard inputs loaded:")
    print(loading_report_df.to_string(index=False))

    return inputs


# ==============================================================================
# Part 8: Build KPI Layer
# ==============================================================================

def build_kpi_layer(inputs: dict) -> dict:
    print_section("STEP 2: BUILD EXECUTIVE KPI LAYER")

    print(
        "Purpose:\n"
        "Create a clean executive KPI layer summarizing regression performance, "
        "classification performance, anomaly detection, business impact, and "
        "model governance.\n"
    )

    production_summary = inputs["production_artifact_summary"]
    final_evaluation_summary = inputs["final_evaluation_summary"]
    regression_metrics = inputs["regression_metrics"]
    classification_metrics = inputs["classification_metrics"]
    anomaly_summary = inputs["anomaly_summary"]
    business_impact = inputs["business_impact"]
    prediction_outputs = inputs["prediction_outputs"]

    total_sessions = (
        prediction_outputs.shape[0]
        if isinstance(prediction_outputs, pd.DataFrame)
        and not prediction_outputs.empty
        else 0
    )

    total_energy = (
        prediction_outputs["Energy_Delivered_kWh"].sum()
        if "Energy_Delivered_kWh" in prediction_outputs.columns
        else 0
    )

    total_revenue = (
        prediction_outputs["Revenue_USD"].sum()
        if "Revenue_USD" in prediction_outputs.columns
        else 0
    )

    total_profit = (
        prediction_outputs["Profit_USD"].sum()
        if "Profit_USD" in prediction_outputs.columns
        else 0
    )

    regression_search_method = safe_get(
        production_summary,
        "regression_optimization_method",
        safe_get(
            final_evaluation_summary,
            "regression_optimization_method",
            "Manual Baseline",
        ),
    )

    classification_search_method = safe_get(
        production_summary,
        "classification_optimization_method",
        safe_get(
            final_evaluation_summary,
            "classification_optimization_method",
            "Manual Baseline",
        ),
    )

    selected_regression_model_raw = safe_get(
        production_summary,
        "selected_regression_model",
        safe_get(
            final_evaluation_summary,
            "regression_model",
            "Unknown",
        ),
    )

    selected_classification_model_raw = safe_get(
        production_summary,
        "selected_classification_model",
        safe_get(
            final_evaluation_summary,
            "classification_model",
            "Unknown",
        ),
    )

    kpis = {
        "selected_regression_model": clean_model_name(
            selected_regression_model_raw,
            regression_search_method,
        ),

        "regression_optimization_method": regression_search_method,

        "regression_best_parameters": safe_get(
            production_summary,
            "regression_best_parameters",
            safe_get(
                final_evaluation_summary,
                "regression_best_parameters",
                "Manual configuration",
            ),
        ),

        "selected_classification_model": clean_model_name(
            selected_classification_model_raw,
            classification_search_method,
        ),

        "classification_optimization_method": classification_search_method,

        "classification_best_parameters": safe_get(
            production_summary,
            "classification_best_parameters",
            safe_get(
                final_evaluation_summary,
                "classification_best_parameters",
                "Manual configuration",
            ),
        ),

        "selected_anomaly_model": safe_get(
            production_summary,
            "selected_anomaly_model",
            "IsolationForest",
        ),

        "regression_mae": safe_get(
            regression_metrics,
            "mae",
            0,
        ),

        "regression_rmse": safe_get(
            regression_metrics,
            "rmse",
            0,
        ),

        "regression_r2": safe_get(
            regression_metrics,
            "r2",
            0,
        ),

        "classification_recall": safe_get(
            classification_metrics,
            "recall",
            0,
        ),

        "classification_precision": safe_get(
            classification_metrics,
            "precision",
            0,
        ),

        "classification_pr_auc": safe_get(
            classification_metrics,
            "pr_auc",
            0,
        ),

        "classification_roc_auc": safe_get(
            classification_metrics,
            "roc_auc",
            0,
        ),

        "false_negatives": safe_get(
            classification_metrics,
            "false_negative",
            0,
        ),

        "false_positives": safe_get(
            classification_metrics,
            "false_positive",
            0,
        ),

        "anomaly_count": safe_get(
            anomaly_summary,
            "anomaly_count",
            0,
        ),

        "anomaly_rate": safe_get(
            anomaly_summary,
            "anomaly_rate",
            0,
        ),

        "net_estimated_value_usd": safe_get(
            business_impact,
            "net_estimated_value_usd",
            0,
        ),

        "average_charging_time_error_minutes": safe_get(
            business_impact,
            "average_charging_time_error_minutes",
            0,
        ),

        "missed_failure_cost_usd": safe_get(
            business_impact,
            "missed_failure_cost_usd",
            0,
        ),

        "detected_failure_savings_usd": safe_get(
            business_impact,
            "detected_failure_savings_usd",
            0,
        ),

        "false_alarm_review_cost_usd": safe_get(
            business_impact,
            "false_alarm_review_cost_usd",
            0,
        ),

        "anomaly_review_cost_usd": safe_get(
            business_impact,
            "anomaly_review_cost_usd",
            0,
        ),

        "net_estimated_value_usd": safe_get(
            business_impact,
            "net_estimated_value_usd",
            0,
        ),

        "total_sessions": total_sessions,
        "total_energy_kwh": total_energy,
        "total_revenue_usd": total_revenue,
        "total_profit_usd": total_profit,

        "uses_historical_behavioral_features": safe_get(
            production_summary,
            "uses_historical_behavioral_features",
            True,
        ),

        "uses_algorithmic_feature_engineering": safe_get(
            production_summary,
            "uses_algorithmic_feature_engineering",
            True,
        ),

        "includes_neural_network_benchmark": safe_get(
            production_summary,
            "includes_neural_network_benchmark",
            True,
        ),

        "includes_gradient_boosting_models": safe_get(
            production_summary,
            "includes_gradient_boosting_models",
            True,
        ),

        "includes_grid_search": safe_get(
            production_summary,
            "includes_grid_search",
            safe_get(
                final_evaluation_summary,
                "includes_grid_search",
                False,
            ),
        ),

        "includes_randomized_search": safe_get(
            production_summary,
            "includes_randomized_search",
            safe_get(
                final_evaluation_summary,
                "includes_randomized_search",
                False,
            ),
        ),

        "includes_bayesian_optimization": safe_get(
            production_summary,
            "includes_bayesian_optimization",
            safe_get(
                final_evaluation_summary,
                "includes_bayesian_optimization",
                False,
            ),
        ),

        "includes_genetic_optimization": safe_get(
            production_summary,
            "includes_genetic_optimization",
            safe_get(
                final_evaluation_summary,
                "includes_genetic_optimization",
                False,
            ),
        ),

        "cross_validation_folds": safe_get(
            production_summary,
            "cross_validation_folds",
            safe_get(
                final_evaluation_summary,
                "cross_validation_folds",
                "N/A",
            ),
        ),

        "hyperparameter_search_methods": safe_get(
            production_summary,
            "hyperparameter_search_methods",
            safe_get(
                final_evaluation_summary,
                "hyperparameter_search_methods",
                {},
            ),
        ),
    }

    save_json(
        kpis,
        DASHBOARD_DIR / "executive_kpi_layer.json",
    )

    print("Executive KPI layer created.")

    return kpis


# ==============================================================================
# Part 9: Generate Executive Conclusion
# ==============================================================================

def generate_executive_conclusion(kpis: dict) -> str:
    """Generate an executive conclusion automatically from model performance."""

    # ------------------------------------------------------------------
    # Regression interpretation
    # ------------------------------------------------------------------

    r2 = kpis.get("regression_r2", 0)

    if r2 >= 0.90:
        regression_summary = (
            "The regression model demonstrated excellent charging-time prediction "
            "performance with very high explanatory power."
        )

    elif r2 >= 0.80:
        regression_summary = (
            "The regression model demonstrated strong charging-time prediction "
            "performance suitable for operational forecasting."
        )

    elif r2 >= 0.70:
        regression_summary = (
            "The regression model produced acceptable charging-time predictions, "
            "although additional feature engineering may further improve accuracy."
        )

    else:
        regression_summary = (
            "Charging-time prediction performance remains below the desired "
            "enterprise target and would benefit from additional refinement."
        )

    # ------------------------------------------------------------------
    # Classification interpretation
    # ------------------------------------------------------------------

    recall = kpis.get("classification_recall", 0)
    precision = kpis.get("classification_precision", 0)

    if recall >= 0.90 and precision >= 0.90:

        classification_summary = (
            "The failure prediction model achieved an excellent balance between "
            "failure detection and false alarm control."
        )

    elif recall >= 0.80:

        classification_summary = (
            "The classification model demonstrated strong failure detection "
            "performance while maintaining acceptable precision."
        )

    elif precision >= 0.90 and recall < 0.70:

        classification_summary = (
            "The classifier generated highly reliable failure alerts but missed "
            "a meaningful proportion of actual failures, indicating a conservative "
            "operating threshold."
        )

    else:

        classification_summary = (
            "The classification model would benefit from additional calibration "
            "to improve operational performance."
        )

    # ------------------------------------------------------------------
    # Anomaly interpretation
    # ------------------------------------------------------------------

    anomaly_rate = kpis.get("anomaly_rate", 0)

    if anomaly_rate < 0.02:

        anomaly_summary = (
            "Very few charging sessions were classified as anomalous, indicating "
            "stable operating behaviour across the charging network."
        )

    elif anomaly_rate < 0.08:

        anomaly_summary = (
            "The anomaly detection model identified a moderate number of unusual "
            "charging sessions for operational review."
        )

    else:

        anomaly_summary = (
            "A relatively high anomaly rate suggests elevated operational "
            "variability requiring further investigation."
        )

    # ------------------------------------------------------------------
    # Business outcome
    # ------------------------------------------------------------------

    net_value = kpis.get("net_estimated_value_usd", 0)

    if net_value > 0:

        business_summary = (
            "Overall, the machine learning platform generated a positive estimated "
            "business value, indicating that predictive maintenance savings "
            "outweighed operational costs."
        )

    elif net_value > -1000:

        business_summary = (
            "Overall, the platform achieved a near break-even financial outcome, "
            "suggesting that modest improvements could generate positive value."
        )

    else:

        business_summary = (
            "Overall, the current deployment configuration generated a negative "
            "estimated business value because operational costs exceeded the "
            "savings produced by predictive maintenance."
        )

    # ------------------------------------------------------------------
    # Identify largest business cost
    # ------------------------------------------------------------------

    missed = abs(kpis.get("missed_failure_cost", 0))
    false_alarm = abs(kpis.get("false_alarm_review_cost", 0))
    anomaly = abs(kpis.get("anomaly_review_cost", 0))

    largest_cost = max(
        {
            "Missed Failure Cost": missed,
            "False Alarm Review Cost": false_alarm,
            "Anomaly Review Cost": anomaly,
        },
        key=lambda x: {
            "Missed Failure Cost": missed,
            "False Alarm Review Cost": false_alarm,
            "Anomaly Review Cost": anomaly,
        }[x],
    )

    if largest_cost == "Missed Failure Cost":

        recommendation = (
            "The greatest opportunity for improving financial performance is to "
            "increase failure detection recall, thereby reducing the cost of "
            "missed charger failures."
        )

    elif largest_cost == "Anomaly Review Cost":

        recommendation = (
            "The greatest opportunity for improving financial performance is to "
            "reduce unnecessary anomaly investigations through refinement of "
            "anomaly detection thresholds and review policies."
        )

    else:

        recommendation = (
            "The greatest opportunity for improving financial performance is to "
            "reduce unnecessary maintenance reviews generated by false alarms."
        )

    # ------------------------------------------------------------------
    # Assemble executive conclusion
    # ------------------------------------------------------------------

    return f"""
    <p>{regression_summary}</p>

    <p>{classification_summary}</p>

    <p>{anomaly_summary}</p>

    <p>{business_summary}</p>

    <p><strong>Executive Recommendation:</strong> {recommendation}</p>
    """


# ==============================================================================
# Part 10: Render KPI Cards
# ==============================================================================

def render_kpi_cards(kpis: dict) -> str:
    """Render top executive KPI cards."""

    return f"""
    <div class="kpi-grid">

        <div class="kpi-card">
            <div class="kpi-label">Regression Champion</div>
            <div class="kpi-value">{kpis["selected_regression_model"]}</div>
            <div class="kpi-sub">
                Optimization:
                <strong>{kpis["regression_optimization_method"]}</strong>
            </div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Classification Champion</div>
            <div class="kpi-value">{kpis["selected_classification_model"]}</div>
            <div class="kpi-sub">
                Optimization:
                <strong>{kpis["classification_optimization_method"]}</strong>
            </div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Charging Time MAE</div>
            <div class="kpi-value">{format_number(kpis["regression_mae"], 2)}</div>
            <div class="kpi-sub">Average prediction error in minutes</div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Regression R²</div>
            <div class="kpi-value">{format_percent(kpis["regression_r2"], 2)}</div>
            <div class="kpi-sub">Explained variance in charging duration</div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Failure Recall</div>
            <div class="kpi-value">{format_percent(kpis["classification_recall"], 2)}</div>
            <div class="kpi-sub">Failure cases successfully detected</div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Failure Precision</div>
            <div class="kpi-value">{format_percent(kpis["classification_precision"], 2)}</div>
            <div class="kpi-sub">Share of alerts that were actual failures</div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">PR-AUC</div>
            <div class="kpi-value">{format_percent(kpis["classification_pr_auc"], 2)}</div>
            <div class="kpi-sub">Failure-class ranking performance</div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">ROC-AUC</div>
            <div class="kpi-value">{format_percent(kpis["classification_roc_auc"], 2)}</div>
            <div class="kpi-sub">Failure/non-failure separation strength</div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Anomalous Sessions</div>
            <div class="kpi-value">{format_number(kpis["anomaly_count"], 0)}</div>
            <div class="kpi-sub">{format_percent(kpis["anomaly_rate"], 2)} of test sessions flagged</div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Net Estimated Value</div>
            <div class="kpi-value">{format_currency(kpis["net_estimated_value_usd"], 0)}</div>
            <div class="kpi-sub">Estimated operational value from model use</div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Total Test Energy</div>
            <div class="kpi-value">{format_number(kpis["total_energy_kwh"], 0)} kWh</div>
            <div class="kpi-sub">Energy represented in test prediction outputs</div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Prediction Traceability</div>
            <div class="kpi-value">100%</div>
            <div class="kpi-sub">Sessions linked to IDs for operational review</div>
        </div>

    </div>
    """


# ==============================================================================
# Part 11: Build Executive Tables
# ==============================================================================

def build_dashboard_tables(inputs: dict) -> dict:
    print_section("STEP 3: BUILD DASHBOARD TABLES")

    print(
        "Purpose:\n"
        "Convert model development, hyperparameter optimization, independent "
        "evaluation, risk, feature engineering, and business-impact outputs into "
        "HTML tables for the executive dashboard.\n"
    )

    final_regression_df = inputs[
        "final_regression_model_comparison"
    ].copy()

    if final_regression_df.empty:
        final_regression_df = inputs[
            "regression_model_comparison"
        ].copy()

    final_classification_df = inputs[
        "final_classification_model_comparison"
    ].copy()

    if final_classification_df.empty:
        final_classification_df = inputs[
            "classification_model_comparison"
        ].copy()

    tables = {
        "champion_model_table": dataframe_to_html_table(
            inputs["champion_model_table"],
            max_rows=10,
        ),

        "regression_model_comparison": dataframe_to_html_table(
            inputs["regression_model_comparison"],
            max_rows=12,
        ),

        "classification_model_comparison": dataframe_to_html_table(
            inputs["classification_model_comparison"],
            max_rows=12,
        ),

        "final_regression_model_comparison": dataframe_to_html_table(
            final_regression_df,
            max_rows=25,
        ),

        "final_classification_model_comparison": dataframe_to_html_table(
            final_classification_df,
            max_rows=25,
        ),

        "regression_hyperparameter_optimization": dataframe_to_html_table(
            inputs["regression_hyperparameter_optimization"],
            max_rows=25,
        ),

        "classification_hyperparameter_optimization": dataframe_to_html_table(
            inputs["classification_hyperparameter_optimization"],
            max_rows=25,
        ),

        "risk_band_summary": dataframe_to_html_table(
            inputs["risk_band_summary"],
            max_rows=10,
        ),

        "regression_error_band_summary": dataframe_to_html_table(
            inputs["regression_error_band_summary"],
            max_rows=10,
        ),

        "threshold_analysis": dataframe_to_html_table(
            inputs["threshold_analysis"],
            max_rows=20,
        ),

        "business_cost_summary": dataframe_to_html_table(
            inputs["business_cost_summary"],
            max_rows=10,
        ),

        "top_failure_risk_sessions": dataframe_to_html_table(
            inputs["top_failure_risk_sessions"],
            max_rows=12,
        ),

        "top_anomalous_sessions": dataframe_to_html_table(
            inputs["top_anomalous_sessions"],
            max_rows=12,
        ),

        "historical_features": dataframe_to_html_table(
            inputs["historical_features"],
            max_rows=18,
        ),

        "algorithmic_features": dataframe_to_html_table(
            inputs["algorithmic_features"],
            max_rows=18,
        ),

        "anomaly_model_comparison": dataframe_to_html_table(
            inputs["anomaly_model_comparison"],
            max_rows=10,
        ),
    }

    print("Dashboard tables created.")

    return tables


# ==============================================================================
# Part 12: Render Executive Overview
# ==============================================================================

def render_executive_overview(kpis: dict) -> str:
    """Render executive overview section."""

    return f"""
    <section class="report-section" id="executive-overview">
        <h2>Executive Overview</h2>

        <div class="callout">
            <strong>Executive Message:</strong>
            This dashboard summarizes a multi-task enterprise machine learning
            platform for EV charging operations. The solution combines charging time
            regression, charger failure classification, anomaly detection, business
            impact analytics, and model governance into one executive reporting layer.
        </div>

        <div class="two-column">
            <div>
                <h3>Business Objective</h3>
                <p>
                    EV charging operators must reduce charger downtime, improve
                    customer waiting experience, increase infrastructure utilization,
                    and protect revenue. This platform supports those objectives by
                    predicting charging duration, detecting charger failure risk, and
                    identifying abnormal charging sessions that may require operational
                    review.
                </p>
            </div>

            <div>
                <h3>Analytical Scope</h3>
                <p>
                    The project evaluates three complementary machine learning tasks:
                    regression for charging duration, classification for charger failure,
                    and anomaly detection for unusual charging behavior. The combined
                    workflow provides a broader operational view than a single-model
                    project.
                </p>
            </div>
        </div>

        <div class="timeline">
            <div class="timeline-step">
                <span>1</span>
                <strong>Data Preparation</strong>
                <p>
                    Relational charging, charger, station, vehicle, and maintenance
                    data are merged and validated.
                </p>
            </div>

            <div class="timeline-step">
                <span>2</span>
                <strong>Feature Engineering</strong>
                <p>
                    Domain, historical behavioral, and algorithmic features are created
                    for robust predictive modeling.
                </p>
            </div>

            <div class="timeline-step">
                <span>3</span>
                <strong>Modeling and Optimization</strong>
                <p>
                    Manually configured regression and classification models are benchmarked
                    against activated Grid Search, Random Search, Bayesian, and genetic
                    optimization methods. Anomaly models are evaluated through a separate
                    unsupervised comparison.
                </p>
            </div>

            <div class="timeline-step">
                <span>4</span>
                <strong>Executive Analytics</strong>
                <p>
                    Final outputs are translated into business KPIs, risk bands,
                    operational insights, and governance evidence.
                </p>
            </div>
        </div>

        <h3>Headline Results</h3>

        <div class="three-column">
            <div class="info">
                <strong>Charging Time Forecasting</strong>
                <p>
                    The selected regression model predicts charging time with an
                    average error of <strong>{format_number(kpis["regression_mae"], 2)}
                    minutes</strong>, supporting queue planning and customer expectation
                    management.
                </p>
            </div>

            <div class="warning">
                <strong>Failure Risk Detection</strong>
                <p>
                    The selected classification model achieves
                    <strong>{format_percent(kpis["classification_recall"], 2)} recall</strong>,
                    helping maintenance teams identify charger failure risk before
                    service disruption escalates.
                </p>
            </div>

            <div class="callout">
                <strong>Business Impact</strong>
                <p>
                    The estimated net operational value is
                    <strong>{format_currency(kpis["net_estimated_value_usd"], 0)}</strong>,
                    based on detected failures, missed failures, false alerts, and
                    anomaly review workload.
                </p>
            </div>
        </div>
    </section>
    """


# ==============================================================================
# Part 13: Render Model Champion Section
# ==============================================================================

def render_champion_model_section(
    kpis: dict,
    tables: dict,
) -> str:
    """Render champion model and optimization summary."""

    return f"""
    <section class="report-section" id="champion-models">
        <h2>Champion Model Selection</h2>

        <p>
            The platform preserves manually configured models as baseline
            configurations and compares them against all activated hyperparameter
            optimization methods. Regression and classification champions are
            selected using validation-set business scores. The independent test set
            is used only after champion selection.
        </p>

        <div class="three-column">
            <div class="callout">
                <strong>Regression Champion</strong>
                <p>
                    Model:
                    <strong>{kpis["selected_regression_model"]}</strong><br>
                    Optimization:
                    <strong>{kpis["regression_optimization_method"]}</strong><br>
                    Selected using MAE, RMSE, R², and the regression business score.
                </p>
            </div>

            <div class="warning">
                <strong>Classification Champion</strong>
                <p>
                    Model:
                    <strong>{kpis["selected_classification_model"]}</strong><br>
                    Optimization:
                    <strong>{kpis["classification_optimization_method"]}</strong><br>
                    Selected using Recall, Precision, F1, PR-AUC, ROC-AUC, and the
                    classification business score.
                </p>
            </div>

            <div class="info">
                <strong>Anomaly Detector</strong>
                <p>
                    Model:
                    <strong>{kpis["selected_anomaly_model"]}</strong><br>
                    Optimization:
                    <strong>Manual Multi-Model Benchmark</strong><br>
                    Selected using unsupervised operational evaluation criteria.
                </p>
            </div>
        </div>

        <h3>Champion Model Table</h3>

        <div class="table-wrap">
            {tables["champion_model_table"]}
        </div>
    </section>
    """

# ==============================================================================
# Part 14: Render Regression Analytics
# ==============================================================================

def render_regression_section(kpis: dict, tables: dict) -> str:
    """Render charging time regression analytics section safely."""

    regression_model_table = tables.get(
        "final_regression_model_comparison",
        "<p class='muted'>Regression model comparison table not available.</p>",
    )

    regression_error_table = tables.get(
        "regression_error_band_summary",
        "<p class='muted'>Regression error band summary not available.</p>",
    )

    regression_mae = format_number(kpis.get("regression_mae", 0), 2)
    regression_rmse = format_number(kpis.get("regression_rmse", 0), 2)
    regression_r2 = format_number(kpis.get("regression_r2", 0), 3)

    return f"""
    <section class="report-section" id="regression-analytics">
        <h2>Charging Time Regression Analytics</h2>

        <p>
            The regression model predicts <strong>Charging_Time_Minutes</strong>.
            This supports queue planning, customer wait-time estimation, station
            utilization management, and operational capacity decisions.
        </p>

        <div class="three-column">
            <div class="info">
                <strong>Mean Absolute Error</strong>
                <p>
                    Average prediction error:
                    <strong>{regression_mae} minutes</strong>.
                </p>
            </div>

            <div class="info">
                <strong>Root Mean Squared Error</strong>
                <p>
                    RMSE:
                    <strong>{regression_rmse}</strong>.
                </p>
            </div>

            <div class="info">
                <strong>R² Score</strong>
                <p>
                    Explained variance:
                    <strong>{regression_r2}</strong>.
                </p>
            </div>
        </div>

        <h3>Final Regression Model Comparison</h3>

        <p>
            This table compares manually configured baseline models with activated
            GridSearchCV, RandomizedSearchCV, Bayesian optimization, and genetic
            optimization results. The final ranking is based on validation business score.
        </p>

        <div class="table-wrap">
            {regression_model_table}
        </div>

        <h3>Regression Error Band Summary</h3>
        <div class="table-wrap">
            {regression_error_table}
        </div>
    </section>
    """


# ==============================================================================
# Part 15: Render Classification Analytics
# ==============================================================================

def render_classification_section(kpis: dict, tables: dict) -> str:
    """Render charger failure classification analytics section safely."""

    classification_model_table = tables.get(
        "final_classification_model_comparison",
        "<p class='muted'>Classification model comparison table not available.</p>",
    )

    risk_band_table = tables.get(
        "risk_band_summary",
        "<p class='muted'>Risk band summary table not available.</p>",
    )

    recall = format_percent(kpis.get("classification_recall", 0), 2)
    precision = format_percent(kpis.get("classification_precision", 0), 2)
    pr_auc = format_number(kpis.get("classification_pr_auc", 0), 3)
    roc_auc = format_number(kpis.get("classification_roc_auc", 0), 3)

    return f"""
    <section class="report-section" id="classification-analytics">
        <h2>Charger Failure Classification Analytics</h2>

        <p>
            The classification model predicts <strong>Charger_Failure</strong>.
            This supports predictive maintenance by identifying chargers at higher
            risk of failure before service disruption escalates.
        </p>

        <div class="three-column">
            <div class="warning">
                <strong>Failure Recall</strong>
                <p>
                    Failure cases detected:
                    <strong>{recall}</strong>.
                </p>
            </div>

            <div class="warning">
                <strong>Failure Precision</strong>
                <p>
                    Correctness of failure alerts:
                    <strong>{precision}</strong>.
                </p>
            </div>

            <div class="warning">
                <strong>Classification Performance</strong>
                <p>
                    Precision–Recall AUC:
                    <strong>{pr_auc}</strong><br>
                    Receiver Operating Characteristic AUC:
                    <strong>{roc_auc}</strong>
                </p>
            </div>
        </div>

        <h3>Final Classification Model Comparison</h3>

        <p>
            This table compares the manually configured classification baselines with all
            activated hyperparameter optimization methods. The final ranking is based on
            validation business score.
        </p>

        <div class="table-wrap">
            {classification_model_table}
        </div>

        <h3>Risk Band Summary</h3>
        <div class="table-wrap">
            {risk_band_table}
        </div>
    </section>
    """


# ==============================================================================
# Part 16: Render Hyperparameter Optimization
# ==============================================================================

def render_hyperparameter_optimization_section(
    kpis: dict,
    tables: dict,
) -> str:
    """Render optimization methods, activation status, and results."""

    grid_status = (
        "Enabled"
        if kpis.get("includes_grid_search", False)
        else "Disabled"
    )

    random_status = (
        "Enabled"
        if kpis.get("includes_randomized_search", False)
        else "Disabled"
    )

    bayesian_status = (
        "Enabled"
        if kpis.get("includes_bayesian_optimization", False)
        else "Disabled"
    )

    genetic_status = (
        "Enabled"
        if kpis.get("includes_genetic_optimization", False)
        else "Disabled"
    )

    regression_table = tables.get(
        "regression_hyperparameter_optimization",
        "<p class='muted'>Regression optimization results not available.</p>",
    )

    classification_table = tables.get(
        "classification_hyperparameter_optimization",
        "<p class='muted'>Classification optimization results not available.</p>",
    )

    return f"""
    <section class="report-section" id="hyperparameter-optimization">
        <h2>Hyperparameter Optimization</h2>

        <p>
            The project preserves manually selected model parameters as baseline
            configurations. Activated optimization methods then tune the strongest
            regression and classification candidates using cross-validation on the
            training data. Tuned candidates are subsequently evaluated on the
            validation set before final champion selection.
        </p>

        <div class="two-column">
            <div class="info">
                <strong>Regression Winning Method</strong>
                <p>
                    <strong>{kpis["regression_optimization_method"]}</strong>
                </p>
            </div>

            <div class="warning">
                <strong>Classification Winning Method</strong>
                <p>
                    <strong>{kpis["classification_optimization_method"]}</strong>
                </p>
            </div>
        </div>

        <h3>Optimization Method Activation</h3>

        <div class="governance-grid">
            <div class="governance-card">
                <div class="governance-label">Manual Baseline</div>
                <div class="governance-value">Enabled</div>
                <p>
                    Manually selected parameters are preserved as the original
                    comparison benchmark.
                </p>
            </div>

            <div class="governance-card">
                <div class="governance-label">GridSearchCV</div>
                <div class="governance-value">{grid_status}</div>
                <p>
                    Exhaustively evaluates every combination in a compact parameter
                    grid.
                </p>
            </div>

            <div class="governance-card">
                <div class="governance-label">RandomizedSearchCV</div>
                <div class="governance-value">{random_status}</div>
                <p>
                    Randomly samples a wider hyperparameter search space.
                </p>
            </div>

            <div class="governance-card">
                <div class="governance-label">Bayesian Optimization</div>
                <div class="governance-value">{bayesian_status}</div>
                <p>
                    Optuna TPE uses previous trials to prioritize promising
                    parameter regions.
                </p>
            </div>

            <div class="governance-card">
                <div class="governance-label">Genetic Optimization</div>
                <div class="governance-value">{genetic_status}</div>
                <p>
                    Evolutionary search uses selection, crossover, mutation, and
                    elite retention.
                </p>
            </div>

            <div class="governance-card">
                <div class="governance-label">Cross-Validation</div>
                <div class="governance-value">
                    {kpis["cross_validation_folds"]} Folds
                </div>
                <p>
                    Every activated search method evaluates candidate configurations
                    using deterministic training-set cross-validation.
                </p>
            </div>
        </div>

        <h3>Regression Hyperparameter Optimization Results</h3>

        <div class="table-wrap">
            {regression_table}
        </div>

        <h3>Classification Hyperparameter Optimization Results</h3>

        <div class="table-wrap">
            {classification_table}
        </div>
    </section>
    """


# ==============================================================================
# Part 17: Render Threshold Analysis
# ==============================================================================

def render_threshold_section(
    tables: dict,
    inputs: dict,
) -> str:
    """Render threshold optimization section."""

    best_threshold = inputs["best_threshold_summary"]

    return f"""
    <section class="report-section" id="threshold-analysis">
        <h2>Failure Probability Threshold Analysis</h2>

        <p>
            The classification model produces a failure probability for each charging
            session. Threshold analysis shows how different probability cutoffs affect
            Recall, Precision, F1-score, predicted failure volume, and business score.
        </p>

        <div class="callout">
            <strong>Recommended Threshold:</strong>
            The best threshold based on business score is
            <strong>{safe_get(best_threshold, "Threshold", "N/A")}</strong>.
            At this threshold, Recall is
            <strong>{format_percent(safe_get(best_threshold, "Recall", 0), 2)}</strong>
            and Precision is
            <strong>{format_percent(safe_get(best_threshold, "Precision", 0), 2)}</strong>.
        </div>

        <h3>Threshold Comparison Table</h3>
        <p>
            Lower thresholds increase failure detection but may create more false
            alerts. Higher thresholds reduce review volume but can miss more failures.
            The preferred threshold depends on maintenance team capacity and risk
            tolerance.
        </p>

        <div class="table-wrap">
            {tables["threshold_analysis"]}
        </div>
    </section>
    """


# ==============================================================================
# Part 18: Render Anomaly Detection Analytics
# ==============================================================================

def render_anomaly_section(
    kpis: dict,
    tables: dict,
) -> str:
    """Render anomaly detection section."""

    anomaly_comparison_table = tables.get(
        "anomaly_model_comparison",
        "<p class='muted'>Anomaly model comparison table not available.</p>",
    )

    return f"""
    <section class="report-section" id="anomaly-analytics">
        <h2>Anomaly Detection Analytics</h2>

        <p>
            The anomaly detection layer benchmarks multiple unsupervised models and
            selects the strongest model for identifying unusual EV charging sessions.
            These sessions may represent abnormal electrical behavior, unusual
            charging curves, temperature risk, queue pressure, or maintenance concerns.
        </p>

        <div class="three-column">
            <div class="info">
                <strong>Selected Anomaly Model</strong>
                <p>
                    <strong>{kpis["selected_anomaly_model"]}</strong>
                </p>
            </div>

            <div class="info">
                <strong>Anomaly Count</strong>
                <p>
                    <strong>{format_number(kpis["anomaly_count"], 0)}</strong>
                    sessions were flagged as anomalous.
                </p>
            </div>

            <div class="info">
                <strong>Anomaly Rate</strong>
                <p>
                    <strong>{format_percent(kpis["anomaly_rate"], 2)}</strong>
                    of evaluated sessions were flagged.
                </p>
            </div>
        </div>

        <h3>Anomaly Model Benchmark Comparison</h3>
        <p>
            Because anomaly detection is unsupervised, the selected model is compared
            using anomaly rate stability, score separation, runtime, and business score
            rather than classification accuracy.
        </p>

        <div class="table-wrap">
            {anomaly_comparison_table}
        </div>

        <h3>Top Anomalous Sessions</h3>
        <p>
            These sessions should be reviewed for abnormal operating conditions,
            charger reliability risk, electrical instability, or potential maintenance
            needs.
        </p>

        <div class="table-wrap">
            {tables["top_anomalous_sessions"]}
        </div>
    </section>
    """


# ==============================================================================
# Part 19: Render High-Risk Session Section
# ==============================================================================

def render_high_risk_sessions_section(
    tables: dict,
) -> str:
    """Render top high-risk charging sessions."""

    return f"""
    <section class="report-section" id="high-risk-sessions">
        <h2>High-Risk Charging Sessions</h2>

        <p>
            This section lists the charging sessions with the highest predicted
            charger failure probability. These sessions are useful for maintenance
            prioritization, remote diagnostics, and field inspection planning.
        </p>

        <div class="warning">
            <strong>Operational Interpretation:</strong>
            High-risk sessions do not automatically mean that a charger has already
            failed. They indicate sessions where the model observed patterns similar
            to historical charger failure behavior.
        </div>

        <div class="table-wrap">
            {tables["top_failure_risk_sessions"]}
        </div>
    </section>
    """



# ==============================================================================
# Part 20: Render Business Impact Section
# ==============================================================================

def render_business_impact_section(
    kpis: dict,
    tables: dict,
) -> str:
    """Render business impact analytics section."""

    return f"""
    <section class="report-section" id="business-impact">
        <h2>Business Impact Assessment</h2>

        <p>
            The machine learning platform translates model predictions into
            operational value by estimating detected failure savings, missed failure
            cost, false alert review cost, anomaly review cost, and net estimated
            business impact.
        </p>

        <div class="three-column">
            <div class="callout">
                <strong>Detected Failure Savings</strong>
                <p>
                    Estimated savings from correctly detected charger failures:
                    <strong>{format_currency(kpis["detected_failure_savings_usd"], 0)}</strong>.
                </p>
            </div>

            <div class="warning">
                <strong>Missed Failure Cost</strong>
                <p>
                    Estimated cost from missed charger failures:
                    <strong>{format_currency(kpis["missed_failure_cost_usd"], 0)}</strong>.
                </p>
            </div>

            <div class="info">
                <strong>Net Estimated Value</strong>
                <p>
                    Estimated net operational value:
                    <strong>{format_currency(kpis["net_estimated_value_usd"], 0)}</strong>.
                </p>
            </div>
        </div>

        <h3>Business Cost Summary</h3>
        <p>
            This table summarizes the estimated financial impact categories used to
            evaluate the operational value of the EV charging machine learning system.
        </p>

        <div class="table-wrap">
            {tables["business_cost_summary"]}
        </div>
    </section>
    """


# ==============================================================================
# Part 21: Render Feature Engineering Section
# ==============================================================================

def render_feature_engineering_section(
    tables: dict,
) -> str:
    """Render feature engineering documentation section."""

    return f"""
    <section class="report-section" id="feature-engineering">
        <h2>Feature Engineering Strategy</h2>

        <p>
            The modeling pipeline combines three complementary feature engineering
            layers: domain features from the data preparation script, leakage-safe
            historical behavioral features, and leakage-safe algorithmic features.
            This design improves predictive signal while protecting validation and
            test data from leakage.
        </p>

        <div class="timeline">
            <div class="timeline-step">
                <span>1</span>
                <strong>Domain Features</strong>
                <p>
                    EV charging features based on battery behavior, charging power,
                    temperature, grid load, station utilization, and maintenance risk.
                </p>
            </div>

            <div class="timeline-step">
                <span>2</span>
                <strong>Historical Behavioral Features</strong>
                <p>
                    Charger, station, vehicle, city, charger type, and connector
                    histories learned from training data only.
                </p>
            </div>

            <div class="timeline-step">
                <span>3</span>
                <strong>Algorithmic Features</strong>
                <p>
                    Automated log transforms, squared terms, percentile ranks,
                    frequency encodings, ratios, and interaction terms.
                </p>
            </div>

            <div class="timeline-step">
                <span>4</span>
                <strong>Production Pipeline</strong>
                <p>
                    Feature engineering outputs feed regression, classification,
                    and anomaly detection models through reusable preprocessing.
                </p>
            </div>
        </div>

        <h3>Historical Behavioral Features</h3>
        <p>
            These features summarize learned charger, station, vehicle, and operating
            behavior using only training data. They help the model compare current
            sessions against historical operating patterns.
        </p>

        <div class="table-wrap">
            {tables["historical_features"]}
        </div>

        <h3>Algorithmic Feature Engineering</h3>
        <p>
            These features add automated transformations and nonlinear relationships
            such as percentile ranks, ratios, frequency encodings, and interaction
            terms. They complement domain knowledge without replacing it.
        </p>

        <div class="table-wrap">
            {tables["algorithmic_features"]}
        </div>
    </section>
    """


# ==============================================================================
# Part 22: Render Governance Section
# ==============================================================================

def render_governance_section(kpis: dict) -> str:
    """Render model governance section."""

    historical_features = (
        "Yes"
        if kpis.get("uses_historical_behavioral_features", False)
        else "No"
    )

    algorithmic_features = (
        "Yes"
        if kpis.get("uses_algorithmic_feature_engineering", False)
        else "No"
    )

    neural_benchmark = (
        "Yes"
        if kpis.get("includes_neural_network_benchmark", False)
        else "No"
    )

    boosting_models = (
        "Yes"
        if kpis.get("includes_gradient_boosting_models", False)
        else "No"
    )

    grid_search = (
        "Yes"
        if kpis.get("includes_grid_search", False)
        else "No"
    )

    random_search = (
        "Yes"
        if kpis.get("includes_randomized_search", False)
        else "No"
    )

    bayesian_search = (
        "Yes"
        if kpis.get("includes_bayesian_optimization", False)
        else "No"
    )

    genetic_search = (
        "Yes"
        if kpis.get("includes_genetic_optimization", False)
        else "No"
    )

    return f"""
    <section class="report-section" id="model-governance">
        <h2>Model Governance</h2>

        <p>
            The pipeline includes controls supporting reproducibility, leakage
            prevention, fair optimizer comparison, model-selection transparency,
            independent test evaluation, and production traceability.
        </p>

        <div class="governance-grid">

            <div class="governance-card">
                <div class="governance-label">Independent Test Evaluation</div>
                <div class="governance-value">Yes</div>
                <p>
                    The test set is excluded from training, hyperparameter tuning,
                    and champion selection.
                </p>
            </div>

            <div class="governance-card">
                <div class="governance-label">Cross-Validation</div>
                <div class="governance-value">
                    {kpis["cross_validation_folds"]} Folds
                </div>
                <p>
                    Optimization methods use deterministic cross-validation on the
                    training set.
                </p>
            </div>

            <div class="governance-card">
                <div class="governance-label">Manual Baseline</div>
                <div class="governance-value">Yes</div>
                <p>
                    Manually configured model parameters remain part of the final
                    comparison.
                </p>
            </div>

            <div class="governance-card">
                <div class="governance-label">Grid Search</div>
                <div class="governance-value">{grid_search}</div>
                <p>
                    GridSearchCV is available as an exhaustive search option.
                </p>
            </div>

            <div class="governance-card">
                <div class="governance-label">Random Search</div>
                <div class="governance-value">{random_search}</div>
                <p>
                    RandomizedSearchCV is available for wider stochastic search.
                </p>
            </div>

            <div class="governance-card">
                <div class="governance-label">Bayesian Optimization</div>
                <div class="governance-value">{bayesian_search}</div>
                <p>
                    Optuna TPE learns from completed trials to prioritize promising
                    configurations.
                </p>
            </div>

            <div class="governance-card">
                <div class="governance-label">Genetic Optimization</div>
                <div class="governance-value">{genetic_search}</div>
                <p>
                    Evolutionary optimization uses selection, crossover, mutation,
                    and elite retention.
                </p>
            </div>

            <div class="governance-card">
                <div class="governance-label">Historical Features</div>
                <div class="governance-value">{historical_features}</div>
                <p>
                    Historical statistics are learned from training data only.
                </p>
            </div>

            <div class="governance-card">
                <div class="governance-label">Algorithmic Features</div>
                <div class="governance-value">{algorithmic_features}</div>
                <p>
                    Training-derived transformations are applied without test-set
                    leakage.
                </p>
            </div>

            <div class="governance-card">
                <div class="governance-label">Neural Benchmark</div>
                <div class="governance-value">{neural_benchmark}</div>
                <p>
                    Neural networks are compared against classical and ensemble
                    models.
                </p>
            </div>

            <div class="governance-card">
                <div class="governance-label">Gradient Boosting</div>
                <div class="governance-value">{boosting_models}</div>
                <p>
                    XGBoost, LightGBM, and CatBoost are included when installed.
                </p>
            </div>

            <div class="governance-card">
                <div class="governance-label">Production Artifacts</div>
                <div class="governance-value">Yes</div>
                <p>
                    Complete preprocessing and model pipelines are serialized for
                    independent evaluation and reuse.
                </p>
            </div>

        </div>
    </section>
    """

# ==============================================================================
# Part 23: Discover Interactive Figures
# ==============================================================================

def discover_figures() -> dict:
    print_section("STEP 4: DISCOVER INTERACTIVE FIGURES")

    print(
        "Purpose:\n"
        "Locate interactive HTML visualizations created by previous scripts so they "
        "can be embedded directly inside the executive dashboard.\n"
    )

    discovered = {}

    for group_name, folders in FIGURE_GROUPS.items():
        discovered[group_name] = []

        for folder in folders:
            if folder.exists():
                for figure_path in sorted(folder.glob("*.html")):
                    discovered[group_name].append(figure_path)

    figure_inventory = []

    for group_name, paths in discovered.items():
        for path in paths:
            figure_inventory.append({
                "Figure_Group": group_name,
                "Figure_Name": path.stem.replace("_", " ").title(),
                "Figure_Path": str(path),
            })

    figure_inventory_df = pd.DataFrame(figure_inventory)

    figure_inventory_df.to_csv(
        DASHBOARD_DIR / "embedded_figure_inventory.csv",
        index=False,
    )

    print(f"Figures discovered: {len(figure_inventory):,}")

    return discovered


# ==============================================================================
# Part 24: Render Figure Gallery
# ==============================================================================

def render_figure_gallery(discovered_figures: dict) -> str:
    """Render embedded interactive visualizations by embedding chart HTML directly."""

    sections = []

    for group_name, figure_paths in discovered_figures.items():
        if not figure_paths:
            continue

        figure_cards = []

        for figure_path in figure_paths:
            figure_title = figure_path.stem.replace("_", " ").title()

            dashboard_relative_path = Path(
                os.path.relpath(
                    figure_path.resolve(),
                    start=DASHBOARD_DIR.resolve(),
                )
            ).as_posix()

            try:
                chart_html = figure_path.read_text(encoding="utf-8")
                embedded_chart_html = html.escape(chart_html, quote=True)
            except Exception:
                embedded_chart_html = html.escape(
                    "<p>Chart could not be loaded.</p>",
                    quote=True,
                )

            guidance = (
                "This visualization provides supporting analytical evidence for "
                f"the {group_name.lower()} stage. Use the interactive chart to "
                "inspect patterns, compare metrics, and validate model behavior."
            )

            figure_cards.append(f"""
            <div class="visual-card">
                <div class="visual-card-header">
                    <h4>{figure_title}</h4>
                    <a href="{dashboard_relative_path}" target="_blank">Open full chart</a>
                </div>

                <div class="visual-guidance">
                    <p><strong>How to read this chart:</strong> {guidance}</p>
                </div>

                <iframe srcdoc="{embedded_chart_html}" loading="lazy"></iframe>
            </div>
            """)

        sections.append(f"""
        <section class="report-section" id="{group_name.lower().replace(" ", "-")}-figures">
            <h2>{group_name} Visual Evidence</h2>

            <p>
                The following interactive visualizations were generated during the
                {group_name.lower()} phase of the project.
            </p>

            <div class="visual-grid">
                {''.join(figure_cards)}
            </div>
        </section>
        """)

    return "\n".join(sections)


# ==============================================================================
# Part 25: Render Executive Conclusion
# ==============================================================================

def render_executive_conclusion(kpis: dict) -> str:
    """Generate and render an executive conclusion from current model results."""

    # --------------------------------------------------------------------------
    # Retrieve KPI values safely
    # --------------------------------------------------------------------------
    regression_r2 = float(kpis.get("regression_r2", 0) or 0)
    regression_mae = float(kpis.get("regression_mae", 0) or 0)

    classification_recall = float(
        kpis.get("classification_recall", 0) or 0
    )

    classification_precision = float(
        kpis.get("classification_precision", 0) or 0
    )

    classification_pr_auc = float(
        kpis.get("classification_pr_auc", 0) or 0
    )

    classification_roc_auc = float(
        kpis.get("classification_roc_auc", 0) or 0
    )

    anomaly_rate = float(kpis.get("anomaly_rate", 0) or 0)
    anomaly_count = int(kpis.get("anomaly_count", 0) or 0)

    net_value = float(
        kpis.get("net_estimated_value_usd", 0) or 0
    )

    detected_failure_savings = float(
        kpis.get("detected_failure_savings_usd", 0) or 0
    )

    missed_failure_cost = float(
        kpis.get("missed_failure_cost_usd", 0) or 0
    )

    false_alarm_review_cost = float(
        kpis.get("false_alarm_review_cost_usd", 0) or 0
    )

    anomaly_review_cost = float(
        kpis.get("anomaly_review_cost_usd", 0) or 0
    )

    regression_model = kpis.get(
        "selected_regression_model",
        "Unknown",
    )

    classification_model = kpis.get(
        "selected_classification_model",
        "Unknown",
    )

    anomaly_model = kpis.get(
        "selected_anomaly_model",
        "Unknown",
    )

    regression_search = kpis.get(
        "regression_optimization_method",
        "Manual Baseline",
    )

    classification_search = kpis.get(
        "classification_optimization_method",
        "Manual Baseline",
    )

    # --------------------------------------------------------------------------
    # Regression interpretation
    # --------------------------------------------------------------------------
    if regression_r2 >= 0.90:
        regression_summary = (
            f"The selected regression model, {regression_model}, demonstrated "
            f"excellent charging-time prediction performance with an R² of "
            f"{regression_r2:.3f} and a mean absolute error of "
            f"{regression_mae:.2f} minutes."
        )

    elif regression_r2 >= 0.80:
        regression_summary = (
            f"The selected regression model, {regression_model}, demonstrated "
            f"strong charging-time prediction performance with an R² of "
            f"{regression_r2:.3f} and a mean absolute error of "
            f"{regression_mae:.2f} minutes."
        )

    elif regression_r2 >= 0.70:
        regression_summary = (
            f"The selected regression model, {regression_model}, produced "
            f"acceptable charging-time predictions with an R² of "
            f"{regression_r2:.3f}. Additional feature engineering or tuning may "
            f"further reduce the current mean absolute error of "
            f"{regression_mae:.2f} minutes."
        )

    else:
        regression_summary = (
            f"The selected regression model, {regression_model}, currently has "
            f"limited explanatory performance with an R² of "
            f"{regression_r2:.3f}. Further model refinement is recommended before "
            f"operational deployment."
        )

    # --------------------------------------------------------------------------
    # Classification interpretation
    # --------------------------------------------------------------------------
    if (
        classification_recall >= 0.90
        and classification_precision >= 0.90
    ):
        classification_summary = (
            f"The selected classification model, {classification_model}, achieved "
            f"an excellent balance between failure detection and alert precision, "
            f"with recall of {classification_recall:.2%} and precision of "
            f"{classification_precision:.2%}."
        )

    elif classification_recall >= 0.80:
        classification_summary = (
            f"The selected classification model, {classification_model}, "
            f"demonstrated strong charger-failure detection with recall of "
            f"{classification_recall:.2%}. Precision of "
            f"{classification_precision:.2%} indicates the operational review "
            f"burden remains manageable."
        )

    elif (
        classification_precision >= 0.90
        and classification_recall < 0.70
    ):
        classification_summary = (
            f"The selected classification model, {classification_model}, generated "
            f"highly reliable alerts with precision of "
            f"{classification_precision:.2%}, but recall of "
            f"{classification_recall:.2%} indicates that a meaningful proportion "
            f"of actual charger failures were missed. The current operating point "
            f"is therefore conservative."
        )

    else:
        classification_summary = (
            f"The selected classification model, {classification_model}, achieved "
            f"recall of {classification_recall:.2%}, precision of "
            f"{classification_precision:.2%}, PR-AUC of "
            f"{classification_pr_auc:.3f}, and ROC-AUC of "
            f"{classification_roc_auc:.3f}. Further threshold calibration and "
            f"cost-sensitive learning may improve its operational performance."
        )

    # --------------------------------------------------------------------------
    # Anomaly interpretation
    # --------------------------------------------------------------------------
    if anomaly_rate < 0.02:
        anomaly_summary = (
            f"The selected anomaly detector, {anomaly_model}, flagged only "
            f"{anomaly_count:,} sessions, representing "
            f"{anomaly_rate:.2%} of evaluated activity. This indicates relatively "
            f"stable charging behavior."
        )

    elif anomaly_rate < 0.08:
        anomaly_summary = (
            f"The selected anomaly detector, {anomaly_model}, identified "
            f"{anomaly_count:,} anomalous sessions, representing "
            f"{anomaly_rate:.2%} of evaluated activity. This creates a moderate "
            f"operational review workload."
        )

    else:
        anomaly_summary = (
            f"The selected anomaly detector, {anomaly_model}, flagged "
            f"{anomaly_count:,} sessions, representing "
            f"{anomaly_rate:.2%} of evaluated activity. The relatively high anomaly "
            f"rate suggests elevated operational variability or a detection policy "
            f"that may require recalibration."
        )

    # --------------------------------------------------------------------------
    # Business outcome interpretation
    # --------------------------------------------------------------------------
    if net_value > 0:
        business_summary = (
            f"The evaluated model portfolio generated a positive estimated net "
            f"business value of {format_currency(net_value, 0)}. Detected failure "
            f"savings of {format_currency(detected_failure_savings, 0)} exceeded "
            f"the combined cost of missed failures, false alerts, and anomaly "
            f"investigations."
        )

        outcome_class = "callout"
        outcome_label = "Positive Business Outcome"

    elif net_value > -1000:
        business_summary = (
            f"The evaluated model portfolio produced a near break-even estimated "
            f"net value of {format_currency(net_value, 0)}. Modest improvements in "
            f"failure detection, alert calibration, or anomaly review policy could "
            f"move the system into positive financial territory."
        )

        outcome_class = "info"
        outcome_label = "Near Break-Even Outcome"

    else:
        business_summary = (
            f"The evaluated model portfolio produced a negative estimated net "
            f"business value of {format_currency(net_value, 0)}. Although detected "
            f"failure savings reached "
            f"{format_currency(detected_failure_savings, 0)}, these gains were "
            f"outweighed by missed failure costs and anomaly review expenses."
        )

        outcome_class = "warning"
        outcome_label = "Negative Business Outcome"

    # --------------------------------------------------------------------------
    # Identify the largest cost driver
    # --------------------------------------------------------------------------
    cost_drivers = {
        "Missed Failure Cost": abs(missed_failure_cost),
        "False Alarm Review Cost": abs(false_alarm_review_cost),
        "Anomaly Review Cost": abs(anomaly_review_cost),
    }

    largest_cost_name = max(
        cost_drivers,
        key=cost_drivers.get,
    )

    largest_cost_value = cost_drivers[largest_cost_name]

    if largest_cost_name == "Missed Failure Cost":
        recommendation = (
            f"The largest cost driver is missed charger failures at "
            f"{format_currency(largest_cost_value, 0)}. Management should prioritize "
            f"higher recall through threshold adjustment, cost-sensitive learning, "
            f"class weighting, and additional failure-risk features."
        )

    elif largest_cost_name == "Anomaly Review Cost":
        recommendation = (
            f"The largest cost driver is anomaly investigation at "
            f"{format_currency(largest_cost_value, 0)}. Management should refine "
            f"anomaly thresholds, prioritize anomalies by severity, and introduce "
            f"tiered review policies to reduce unnecessary investigation workload."
        )

    else:
        recommendation = (
            f"The largest cost driver is false alarm review at "
            f"{format_currency(largest_cost_value, 0)}. Management should improve "
            f"probability calibration and threshold selection to reduce unnecessary "
            f"maintenance alerts."
        )

    # --------------------------------------------------------------------------
    # Optimization interpretation
    # --------------------------------------------------------------------------
    optimization_summary = (
        f"The regression champion was selected using "
        f"{regression_search}, while the classification champion was selected using "
        f"{classification_search}. These methods were evaluated before the final "
        f"independent test-set assessment."
    )

    # --------------------------------------------------------------------------
    # Render final dynamic executive conclusion
    # --------------------------------------------------------------------------
    return f"""
    <section class="report-section" id="executive-conclusion">
        <h2>Executive Conclusion</h2>

        <div class="{outcome_class}">
            <strong>{outcome_label}</strong>
            <p>
                {business_summary}
            </p>
        </div>

        <h3>Model Performance Assessment</h3>

        <div class="three-column">
            <div class="info">
                <strong>Charging-Time Prediction</strong>
                <p>
                    {regression_summary}
                </p>
            </div>

            <div class="warning">
                <strong>Charger-Failure Prediction</strong>
                <p>
                    {classification_summary}
                </p>
            </div>

            <div class="callout">
                <strong>Anomaly Monitoring</strong>
                <p>
                    {anomaly_summary}
                </p>
            </div>
        </div>

        <h3>Model Selection and Optimization</h3>

        <div class="info">
            <p>
                {optimization_summary}
            </p>
        </div>

        <h3>Executive Recommendation</h3>

        <div class="warning">
            <p>
                {recommendation}
            </p>
        </div>

        <p>
            Overall, the project demonstrates an integrated and reproducible
            enterprise machine learning workflow covering data preparation, feature
            engineering, manual baseline benchmarking, optional hyperparameter
            optimization, validation-based champion selection, independent test
            evaluation, anomaly monitoring, business-impact analysis, and executive
            reporting.
        </p>
    </section>
    """


# ==============================================================================
# Part 26: Assemble Dashboard HTML
# ==============================================================================

def assemble_dashboard_html(
    kpis: dict,
    tables: dict,
    inputs: dict,
    discovered_figures: dict,
) -> str:
    print_section("STEP 5: ASSEMBLE EXECUTIVE DASHBOARD HTML")

    print(
        "Purpose:\n"
        "Combine executive KPIs, model summaries, analytics tables, governance, "
        "business impact, and interactive visualizations into one standalone HTML "
        "dashboard.\n"
    )

    html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>{PROJECT_NAME}</title>
        {DASHBOARD_CSS}
    </head>

    <body>

        <div class="hero">
            <h1>{PROJECT_NAME}</h1>
            <p>
                Enterprise machine learning dashboard for EV charging optimization,
                charging time regression, charger failure classification, anomaly
                detection, predictive maintenance, business impact analytics, and
                model governance.
            </p>
        </div>

        <div class="container">

            {render_kpi_cards(kpis)}

            {render_executive_overview(kpis)}

            {render_champion_model_section(kpis, tables)}

            {render_regression_section(kpis, tables)}

            {render_classification_section(kpis, tables)}

            {render_hyperparameter_optimization_section(kpis, tables)}

            {render_threshold_section(tables, inputs)}

            {render_anomaly_section(kpis, tables)}

            {render_high_risk_sessions_section(tables)}

            {render_business_impact_section(kpis, tables)}

            {render_feature_engineering_section(tables)}

            {render_governance_section(kpis)}

            {render_figure_gallery(discovered_figures)}

            {render_executive_conclusion(kpis)}

        </div>

        <div class="footer">
            Generated by 04_executive_dashboard.py | Author: Abdoulaye Diop
        </div>

    </body>
    </html>
    """

    return html


# ==============================================================================
# Part 27: Save Dashboard
# ==============================================================================

def save_dashboard(html: str, kpis: dict) -> None:
    print_section("STEP 6: SAVE EXECUTIVE DASHBOARD")

    print(
        "Purpose:\n"
        "Save the final standalone HTML dashboard for GitHub documentation, executive "
        "review, and portfolio presentation.\n"
    )

    if not isinstance(html, str):
        raise TypeError(f"Dashboard HTML must be a string, got {type(html)}")

    DASHBOARD_PATH.write_text(html, encoding="utf-8")

    metadata = {
        "project": PROJECT_NAME,
        "dashboard_path": str(DASHBOARD_PATH),
        "status": "Completed Successfully",
        "output_file": "ev_charging_executive_dashboard.html",

        "selected_regression_model": kpis[
            "selected_regression_model"
        ],

        "regression_optimization_method": kpis[
            "regression_optimization_method"
        ],

        "selected_classification_model": kpis[
            "selected_classification_model"
        ],

        "classification_optimization_method": kpis[
            "classification_optimization_method"
        ],

        "selected_anomaly_model": kpis[
            "selected_anomaly_model"
        ],

        "cross_validation_folds": kpis[
            "cross_validation_folds"
        ],

        "grid_search_enabled": kpis[
            "includes_grid_search"
        ],

        "randomized_search_enabled": kpis[
            "includes_randomized_search"
        ],

        "bayesian_optimization_enabled": kpis[
            "includes_bayesian_optimization"
        ],

        "genetic_optimization_enabled": kpis[
            "includes_genetic_optimization"
        ],
    }

    save_json(
        metadata,
        DASHBOARD_DIR / "dashboard_metadata.json",
    )

    print(f"Dashboard saved: {DASHBOARD_PATH}")


# ==============================================================================
# Part 28: Save Runtime Summary
# ==============================================================================

def save_runtime_summary(runtime_summary: dict, kpis: dict) -> None:
    print_section("STEP 7: SAVE RUNTIME SUMMARY")

    runtime_df = pd.DataFrame({
        "Step": list(runtime_summary.keys()),
        "Runtime_Seconds": list(runtime_summary.values()),
    })

    runtime_df["Runtime_Minutes"] = (
        runtime_df["Runtime_Seconds"] / 60
    ).round(2)

    runtime_df.to_csv(
        DASHBOARD_DIR / "runtime_summary.csv",
        index=False,
    )

    pipeline_statistics = {
        "project": PROJECT_NAME,
        "script": "04_executive_dashboard.py",
        "status": "Completed Successfully",
        "dashboard_path": str(DASHBOARD_PATH),

        "selected_regression_model": kpis[
            "selected_regression_model"
        ],

        "regression_optimization_method": kpis[
            "regression_optimization_method"
        ],

        "selected_classification_model": kpis[
            "selected_classification_model"
        ],

        "classification_optimization_method": kpis[
            "classification_optimization_method"
        ],

        "selected_anomaly_model": kpis[
            "selected_anomaly_model"
        ],

        "cross_validation_folds": kpis[
            "cross_validation_folds"
        ],

        "grid_search_enabled": kpis[
            "includes_grid_search"
        ],

        "randomized_search_enabled": kpis[
            "includes_randomized_search"
        ],

        "bayesian_optimization_enabled": kpis[
            "includes_bayesian_optimization"
        ],

        "genetic_optimization_enabled": kpis[
            "includes_genetic_optimization"
        ],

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
        DASHBOARD_DIR / "pipeline_statistics.json",
    )

    print("Runtime summary saved.")


# ==============================================================================
# Part 29: Main Pipeline
# ==============================================================================

def main() -> None:
    overall_start = time.perf_counter()
    runtime_summary = {}

    create_project_folders()

    print_section("ENTERPRISE EV CHARGING EXECUTIVE DASHBOARD PIPELINE")

    inputs = run_timed_step(
        "Load Executive Inputs",
        runtime_summary,
        load_executive_inputs,
    )

    kpis = run_timed_step(
        "Build KPI Layer",
        runtime_summary,
        build_kpi_layer,
        inputs,
    )

    tables = run_timed_step(
        "Build Dashboard Tables",
        runtime_summary,
        build_dashboard_tables,
        inputs,
    )

    discovered_figures = run_timed_step(
        "Discover Interactive Figures",
        runtime_summary,
        discover_figures,
    )

    html = run_timed_step(
        "Assemble Dashboard HTML",
        runtime_summary,
        assemble_dashboard_html,
        kpis,
        tables,
        inputs,
        discovered_figures,
    )

    run_timed_step(
        "Save Dashboard",
        runtime_summary,
        save_dashboard,
        html,
        kpis,
    )

    total_runtime = time.perf_counter() - overall_start
    runtime_summary["Total Runtime"] = total_runtime

    save_runtime_summary(runtime_summary, kpis)

    print_section("04_EXECUTIVE_DASHBOARD.PY COMPLETED SUCCESSFULLY")

    print(f"Dashboard saved to: {DASHBOARD_PATH}")
    print(f"Total Runtime: {timedelta(seconds=round(total_runtime))}")


if __name__ == "__main__":
    main()



