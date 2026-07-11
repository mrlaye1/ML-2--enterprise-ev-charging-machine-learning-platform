"""
Project: Enterprise EV Charging Analytics Platform
File: 01_data_preparation.py
Purpose: Prepare EV charging datasets for regression, classification, anomaly detection, and executive analytics.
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

warnings.filterwarnings("ignore")


# ==============================================================================
# Part 2: Project Constants
# ==============================================================================

PROJECT_NAME = "Enterprise EV Charging Analytics Platform"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

CHARGING_SESSIONS_PATH = DATA_DIR / "charging_sessions.csv"
CHARGER_MASTER_PATH = DATA_DIR / "charger_master.csv"
STATION_MASTER_PATH = DATA_DIR / "station_master.csv"
VEHICLE_MASTER_PATH = DATA_DIR / "vehicle_master.csv"
MAINTENANCE_HISTORY_PATH = DATA_DIR / "maintenance_history.csv"

REGRESSION_TARGET = "Charging_Time_Minutes"
CLASSIFICATION_TARGET = "Charger_Failure"

PREPARED_DATA_PATH = RESULTS_DIR / "src01_11_prepared_dataset" / "prepared_ev_charging_dataset.csv"


# ==============================================================================
# Part 3: Result and Figure Folders
# ==============================================================================

RESULT_FOLDERS = {
    "data_loading": RESULTS_DIR / "src01_01_data_loading",
    "data_exploration": RESULTS_DIR / "src01_02_data_exploration",
    "missing_values": RESULTS_DIR / "src01_03_missing_values",
    "duplicates": RESULTS_DIR / "src01_04_duplicate_analysis",
    "business_rules": RESULTS_DIR / "src01_05_business_rules",
    "data_cleaning": RESULTS_DIR / "src01_06_data_cleaning",
    "target_analysis": RESULTS_DIR / "src01_07_target_analysis",
    "outlier_analysis": RESULTS_DIR / "src01_08_outlier_analysis",
    "feature_engineering": RESULTS_DIR / "src01_09_feature_engineering",
    "feature_relationships": RESULTS_DIR / "src01_10_feature_relationships",
    "prepared_dataset": RESULTS_DIR / "src01_11_prepared_dataset",
    "runtime": RESULTS_DIR / "src01_0_runtime",
}

FIGURE_FOLDERS = {
    "data_quality": FIGURES_DIR / "src01_01_data_quality",
    "missing_values": FIGURES_DIR / "src01_02_missing_values",
    "target_analysis": FIGURES_DIR / "src01_03_target_analysis",
    "outliers": FIGURES_DIR / "src01_04_outliers",
    "feature_relationships": FIGURES_DIR / "src01_05_feature_relationships",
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


def safe_divide(numerator, denominator):
    """Safely divide while avoiding division by zero."""
    return numerator / denominator.replace(0, np.nan)


def save_bar_chart(
    data: pd.Series,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """Save an interactive Plotly bar chart."""
    chart_df = data.reset_index()
    chart_df.columns = [xlabel, ylabel]

    fig = px.bar(
        chart_df,
        x=xlabel,
        y=ylabel,
        text=ylabel,
        title=title,
        template="plotly_white",
    )

    fig.update_traces(textposition="outside")
    fig.update_layout(
        title_x=0.5,
        height=600,
        showlegend=False,
        hovermode="x unified",
    )

    fig.write_html(str(output_path.with_suffix(".html")))


def save_horizontal_bar_chart(
    data: pd.Series,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """Save an interactive horizontal Plotly bar chart."""
    chart_df = data.sort_values().reset_index()
    chart_df.columns = [ylabel, xlabel]

    fig = px.bar(
        chart_df,
        x=xlabel,
        y=ylabel,
        orientation="h",
        text=xlabel,
        title=title,
        template="plotly_white",
    )

    fig.update_traces(textposition="outside")
    fig.update_layout(
        title_x=0.5,
        height=max(600, len(chart_df) * 32),
        showlegend=False,
        hovermode="y unified",
        margin=dict(l=220, r=80, t=80, b=60),
    )

    fig.write_html(str(output_path.with_suffix(".html")))


def save_histogram(
    df: pd.DataFrame,
    column: str,
    title: str,
    output_path: Path,
) -> None:
    """Save an interactive histogram with marginal boxplot."""
    fig = px.histogram(
        df,
        x=column,
        nbins=40,
        marginal="box",
        title=title,
        template="plotly_white",
    )

    fig.update_layout(
        title_x=0.5,
        height=650,
        hovermode="x unified",
    )

    fig.write_html(str(output_path.with_suffix(".html")))



    # ==============================================================================
# Part 5: Load Source Datasets
# ==============================================================================

def load_source_datasets() -> dict:
    print_section("STEP 1: LOAD SOURCE DATASETS")

    print(
        "Purpose:\n"
        "Load all EV charging source datasets required for the analytics platform. "
        "The project uses a relational data structure with session, charger, station, "
        "vehicle, and maintenance history tables.\n"
    )

    required_files = {
        "charging_sessions": CHARGING_SESSIONS_PATH,
        "charger_master": CHARGER_MASTER_PATH,
        "station_master": STATION_MASTER_PATH,
        "vehicle_master": VEHICLE_MASTER_PATH,
        "maintenance_history": MAINTENANCE_HISTORY_PATH,
    }

    for name, path in required_files.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Required dataset missing: {path}. "
                f"Place {path.name} inside the data/ folder."
            )

    datasets = {
        "charging_sessions": pd.read_csv(CHARGING_SESSIONS_PATH),
        "charger_master": pd.read_csv(CHARGER_MASTER_PATH),
        "station_master": pd.read_csv(STATION_MASTER_PATH),
        "vehicle_master": pd.read_csv(VEHICLE_MASTER_PATH),
        "maintenance_history": pd.read_csv(MAINTENANCE_HISTORY_PATH),
    }

    loading_summary = []

    for name, df in datasets.items():
        loading_summary.append({
            "Dataset": name,
            "Rows": int(df.shape[0]),
            "Columns": int(df.shape[1]),
            "Memory_MB": round(float(df.memory_usage(deep=True).sum() / 1024**2), 2),
        })

        print(f"{name:<25} rows: {df.shape[0]:>8,} | columns: {df.shape[1]:>4,}")

    loading_summary_df = pd.DataFrame(loading_summary)

    loading_summary_df.to_csv(
        RESULT_FOLDERS["data_loading"] / "source_dataset_loading_summary.csv",
        index=False,
    )

    save_json(
        {
            "project": PROJECT_NAME,
            "datasets_loaded": list(datasets.keys()),
            "dataset_count": len(datasets),
            "loading_summary": loading_summary,
        },
        RESULT_FOLDERS["data_loading"] / "source_dataset_loading_summary.json",
    )

    fig = px.bar(
        loading_summary_df,
        x="Dataset",
        y="Rows",
        text="Rows",
        title="Source Dataset Row Counts",
        template="plotly_white",
    )

    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(
        title_x=0.5,
        height=600,
        showlegend=False,
        xaxis_title="Dataset",
        yaxis_title="Rows",
    )

    fig.write_html(
        str(FIGURE_FOLDERS["data_quality"] / "source_dataset_row_counts.html")
    )

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src01_01_data_loading/source_dataset_loading_summary.csv")
    print("results/src01_01_data_loading/source_dataset_loading_summary.json")
    print("figures/src01_01_data_quality/source_dataset_row_counts.html")

    return datasets


# ==============================================================================
# Part 6: Prepare Maintenance Aggregates
# ==============================================================================

def prepare_maintenance_aggregates(
    maintenance_history: pd.DataFrame,
) -> pd.DataFrame:
    print_section("STEP 2: PREPARE MAINTENANCE AGGREGATES")

    print(
        "Purpose:\n"
        "Convert detailed maintenance records into charger-level reliability features. "
        "These aggregates summarize historical repair activity, downtime, repair cost, "
        "severity, and preventive maintenance behavior.\n"
    )

    df = maintenance_history.copy()

    if "Failure_Date" in df.columns:
        df["Failure_Date"] = pd.to_datetime(df["Failure_Date"], errors="coerce")

    severity_map = {
        "Low": 1,
        "Medium": 2,
        "High": 3,
        "Critical": 4,
    }

    if "Severity" in df.columns:
        df["Severity_Score"] = df["Severity"].map(severity_map).fillna(0)

    if "Maintenance_Type" in df.columns:
        df["Emergency_Maintenance_Flag"] = (
            df["Maintenance_Type"] == "Emergency"
        ).astype(int)
    else:
        df["Emergency_Maintenance_Flag"] = 0

    if "Preventive_Maintenance" not in df.columns:
        df["Preventive_Maintenance"] = 0

    aggregate_specs = {
        "Maintenance_ID": "count",
        "Downtime_Hours": "sum",
        "Repair_Cost_USD": "sum",
        "Repair_Time_Hours": "mean",
        "Severity_Score": "mean",
        "Preventive_Maintenance": "sum",
        "Emergency_Maintenance_Flag": "sum",
        "Temperature_at_Failure_C": "mean",
        "Voltage_at_Failure_V": "mean",
        "Current_at_Failure_A": "mean",
        "Vibration_Index": "mean",
        "Connector_Wear_Percent": "mean",
        "Contact_Resistance_mOhm": "mean",
        "Thermal_Cycle_Count": "mean",
    }

    available_specs = {
        col: agg
        for col, agg in aggregate_specs.items()
        if col in df.columns
    }

    maintenance_agg = (
        df.groupby("Charger_ID")
        .agg(available_specs)
        .reset_index()
    )

    # Flatten grouped aggregation column names safely.
    # Pandas may return a mix of normal strings and MultiIndex tuples.
    flattened_columns = []

    for column in maintenance_agg.columns:
        if isinstance(column, tuple):
            source_col = column[0]
            agg_func = column[1]

            if source_col == "Charger_ID":
                flattened_columns.append("Charger_ID")
            else:
                flattened_columns.append(f"Maintenance_{source_col}_{agg_func}")
        else:
            flattened_columns.append(column)

    maintenance_agg.columns = flattened_columns

    rename_map = {
        "Maintenance_Maintenance_ID_count": "Maintenance_Record_Count",
        "Maintenance_Downtime_Hours_sum": "Maintenance_Total_Downtime_Hours",
        "Maintenance_Repair_Cost_USD_sum": "Maintenance_Total_Repair_Cost_USD",
        "Maintenance_Repair_Time_Hours_mean": "Maintenance_Average_Repair_Time_Hours",
        "Maintenance_Severity_Score_mean": "Maintenance_Average_Severity_Score",
        "Maintenance_Preventive_Maintenance_sum": "Maintenance_Preventive_Count",
        "Maintenance_Emergency_Maintenance_Flag_sum": "Maintenance_Emergency_Count",
    }

    maintenance_agg = maintenance_agg.rename(columns=rename_map)

    maintenance_agg.to_csv(
        RESULT_FOLDERS["data_loading"] / "charger_maintenance_aggregates.csv",
        index=False,
    )

    print(f"Maintenance aggregate rows : {maintenance_agg.shape[0]:,}")
    print(f"Maintenance aggregate cols : {maintenance_agg.shape[1]:,}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src01_01_data_loading/charger_maintenance_aggregates.csv")

    return maintenance_agg


# ==============================================================================
# Part 7: Merge Relational Datasets
# ==============================================================================

def merge_relational_datasets(datasets: dict) -> pd.DataFrame:
    print_section("STEP 3: MERGE RELATIONAL DATASETS")

    print(
        "Purpose:\n"
        "Build one modeling-ready analytical table by merging charging session records "
        "with charger, station, vehicle, and maintenance reliability attributes.\n"
    )

    sessions = datasets["charging_sessions"].copy()
    charger_master = datasets["charger_master"].copy()
    station_master = datasets["station_master"].copy()
    vehicle_master = datasets["vehicle_master"].copy()
    maintenance_history = datasets["maintenance_history"].copy()

    maintenance_agg = prepare_maintenance_aggregates(maintenance_history)

    before_rows = len(sessions)

    # --------------------------------------------------------------------------
    # Merge charger-level metadata
    # --------------------------------------------------------------------------
    charger_columns_to_drop = [
        col for col in ["Station_ID"]
        if col in charger_master.columns
    ]

    charger_master_merge = charger_master.drop(
        columns=charger_columns_to_drop,
        errors="ignore",
    )

    df = sessions.merge(
        charger_master_merge,
        on="Charger_ID",
        how="left",
        suffixes=("", "_ChargerMaster"),
    )

    # --------------------------------------------------------------------------
    # Merge station metadata
    # --------------------------------------------------------------------------
    df = df.merge(
        station_master,
        on="Station_ID",
        how="left",
        suffixes=("", "_StationMaster"),
    )

    # --------------------------------------------------------------------------
    # Merge vehicle metadata
    # --------------------------------------------------------------------------
    vehicle_columns_to_drop = [
        col for col in [
            "Vehicle_Brand",
            "Vehicle_Model",
            "Battery_Capacity_kWh",
            "Battery_Health_Percent",
        ]
        if col in vehicle_master.columns and col in df.columns
    ]

    vehicle_master_merge = vehicle_master.drop(
        columns=vehicle_columns_to_drop,
        errors="ignore",
    )

    df = df.merge(
        vehicle_master_merge,
        on="Vehicle_ID",
        how="left",
        suffixes=("", "_VehicleMaster"),
    )

    # --------------------------------------------------------------------------
    # Merge charger maintenance aggregates
    # --------------------------------------------------------------------------
    df = df.merge(
        maintenance_agg,
        on="Charger_ID",
        how="left",
    )

    after_rows = len(df)

    merge_summary = {
        "session_rows_before_merge": int(before_rows),
        "rows_after_merge": int(after_rows),
        "row_count_preserved": bool(before_rows == after_rows),
        "columns_after_merge": int(df.shape[1]),
        "charger_master_columns": int(charger_master.shape[1]),
        "station_master_columns": int(station_master.shape[1]),
        "vehicle_master_columns": int(vehicle_master.shape[1]),
        "maintenance_aggregate_columns": int(maintenance_agg.shape[1]),
    }

    save_json(
        merge_summary,
        RESULT_FOLDERS["data_loading"] / "relational_merge_summary.json",
    )

    merge_summary_df = pd.DataFrame({
        "Stage": [
            "Charging Sessions",
            "After All Relational Merges",
        ],
        "Rows": [
            before_rows,
            after_rows,
        ],
        "Columns": [
            sessions.shape[1],
            df.shape[1],
        ],
    })

    merge_summary_df.to_csv(
        RESULT_FOLDERS["data_loading"] / "relational_merge_summary.csv",
        index=False,
    )

    fig = px.bar(
        merge_summary_df,
        x="Stage",
        y="Columns",
        text="Columns",
        title="Feature Expansion After Relational Dataset Merge",
        template="plotly_white",
    )

    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(
        title_x=0.5,
        height=600,
        showlegend=False,
        xaxis_title="Merge Stage",
        yaxis_title="Column Count",
    )

    fig.write_html(
        str(FIGURE_FOLDERS["data_quality"] / "relational_merge_feature_expansion.html")
    )

    print(f"Rows before merge : {before_rows:,}")
    print(f"Rows after merge  : {after_rows:,}")
    print(f"Columns after     : {df.shape[1]:,}")
    print(f"Rows preserved    : {before_rows == after_rows}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src01_01_data_loading/relational_merge_summary.json")
    print("figures/src01_01_data_quality/relational_merge_feature_expansion.html")

    return df


# ==============================================================================
# Part 8: Initial Data Exploration
# ==============================================================================

def initial_data_exploration(df: pd.DataFrame) -> dict:
    print_section("STEP 4: INITIAL DATA EXPLORATION")

    print(
        "Purpose:\n"
        "Review the merged EV charging analytical table before cleaning and feature "
        "engineering. This step documents size, data types, memory usage, numeric "
        "columns, categorical columns, and target availability.\n"
    )

    dtype_counts = df.dtypes.astype(str).value_counts()

    dtype_counts.to_csv(
        RESULT_FOLDERS["data_exploration"] / "data_type_summary.csv"
    )

    save_bar_chart(
        data=dtype_counts,
        title="Merged Dataset Data Type Distribution",
        xlabel="Data Type",
        ylabel="Number of Columns",
        output_path=FIGURE_FOLDERS["data_quality"] / "data_type_distribution",
    )

    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = df.select_dtypes(include=["object"]).columns.tolist()

    summary = {
        "project": PROJECT_NAME,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "memory_usage_mb": round(float(df.memory_usage(deep=True).sum() / 1024**2), 2),
        "numeric_column_count": len(numeric_columns),
        "categorical_column_count": len(categorical_columns),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "regression_target_available": REGRESSION_TARGET in df.columns,
        "classification_target_available": CLASSIFICATION_TARGET in df.columns,
    }

    save_json(
        summary,
        RESULT_FOLDERS["data_exploration"] / "initial_data_exploration_summary.json",
    )

    print(f"Rows                         : {summary['rows']:,}")
    print(f"Columns                      : {summary['columns']:,}")
    print(f"Memory usage MB              : {summary['memory_usage_mb']}")
    print(f"Numeric columns              : {summary['numeric_column_count']:,}")
    print(f"Categorical columns          : {summary['categorical_column_count']:,}")
    print(f"Regression target available  : {summary['regression_target_available']}")
    print(f"Classification target exists : {summary['classification_target_available']}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src01_02_data_exploration/initial_data_exploration_summary.json")
    print("figures/src01_01_data_quality/data_type_distribution.html")

    return summary



# ==============================================================================
# Part 9: Missing Value Analysis
# ==============================================================================

def analyze_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    print_section("STEP 5: MISSING VALUE ANALYSIS")

    print(
        "Purpose:\n"
        "Measure missing values across the merged EV charging dataset. This step "
        "documents missingness but does not perform model imputation because "
        "imputation belongs in src02 after the train, validation, and test split.\n"
    )

    missing_report = pd.DataFrame({
        "Column": df.columns,
        "Missing_Count": df.isna().sum().values,
        "Missing_Percentage": (df.isna().mean().values * 100).round(2),
        "Data_Type": df.dtypes.astype(str).values,
        "Unique_Values": df.nunique(dropna=False).values,
    })

    def recommend_strategy(row: pd.Series) -> str:
        if row["Missing_Percentage"] == 0:
            return "No missing values"

        if row["Data_Type"] in ["int64", "int32", "float64", "float32"]:
            return "Impute after train/test split using training median"

        return "Impute after train/test split using training mode"

    missing_report["Recommended_Strategy"] = missing_report.apply(
        recommend_strategy,
        axis=1,
    )

    missing_report = missing_report.sort_values(
        "Missing_Percentage",
        ascending=False,
    )

    missing_report.to_csv(
        RESULT_FOLDERS["missing_values"] / "missing_value_report.csv",
        index=False,
    )

    top_missing = (
        missing_report[missing_report["Missing_Percentage"] > 0]
        .head(25)
        .set_index("Column")["Missing_Percentage"]
    )

    if not top_missing.empty:
        save_horizontal_bar_chart(
            data=top_missing,
            title="Top Columns by Missing Value Percentage",
            xlabel="Missing Percentage",
            ylabel="Column",
            output_path=FIGURE_FOLDERS["missing_values"] / "missing_value_percentages",
        )

    summary = {
        "total_missing_cells": int(df.isna().sum().sum()),
        "columns_with_missing_values": int((df.isna().sum() > 0).sum()),
        "total_columns": int(df.shape[1]),
        "total_rows": int(df.shape[0]),
        "important_note": (
            "Missing value imputation is intentionally deferred to src02 after "
            "the train/validation/test split to avoid leakage."
        ),
    }

    save_json(
        summary,
        RESULT_FOLDERS["missing_values"] / "missing_value_summary.json",
    )

    print(f"Total missing cells       : {summary['total_missing_cells']:,}")
    print(f"Columns with missing      : {summary['columns_with_missing_values']:,}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src01_03_missing_values/missing_value_report.csv")
    print("results/src01_03_missing_values/missing_value_summary.json")
    print("figures/src01_02_missing_values/missing_value_percentages.html")

    return missing_report


# ==============================================================================
# Part 10: Duplicate Analysis
# ==============================================================================

def analyze_duplicates(df: pd.DataFrame) -> dict:
    print_section("STEP 6: DUPLICATE ANALYSIS")

    print(
        "Purpose:\n"
        "Identify duplicate rows and duplicate session identifiers. Duplicate "
        "charging sessions can distort utilization, revenue, failure rates, and "
        "model training results.\n"
    )

    total_rows = len(df)
    duplicate_rows = int(df.duplicated().sum())

    duplicate_session_ids = 0
    unique_session_ids = total_rows

    if "Session_ID" in df.columns:
        duplicate_session_ids = int(df["Session_ID"].duplicated().sum())
        unique_session_ids = int(df["Session_ID"].nunique())

    duplicate_summary = {
        "total_rows": int(total_rows),
        "duplicate_rows": duplicate_rows,
        "duplicate_row_percentage": round((duplicate_rows / total_rows) * 100, 2),
        "unique_session_ids": unique_session_ids,
        "duplicate_session_ids": duplicate_session_ids,
        "duplicate_session_id_percentage": round(
            (duplicate_session_ids / total_rows) * 100,
            2,
        ),
        "all_records_unique": bool(
            duplicate_rows == 0 and duplicate_session_ids == 0
        ),
    }

    save_json(
        duplicate_summary,
        RESULT_FOLDERS["duplicates"] / "duplicate_summary.json",
    )

    duplicate_report = pd.DataFrame({
        "Check_Type": [
            "Full Row Duplicate Check",
            "Session ID Duplicate Check",
        ],
        "Duplicate_Count": [
            duplicate_rows,
            duplicate_session_ids,
        ],
        "Duplicate_Percentage": [
            duplicate_summary["duplicate_row_percentage"],
            duplicate_summary["duplicate_session_id_percentage"],
        ],
    })

    duplicate_report.to_csv(
        RESULT_FOLDERS["duplicates"] / "duplicate_report.csv",
        index=False,
    )

    if duplicate_rows > 0:
        df[df.duplicated(keep=False)].to_csv(
            RESULT_FOLDERS["duplicates"] / "duplicate_rows.csv",
            index=False,
        )

    if "Session_ID" in df.columns and duplicate_session_ids > 0:
        df[df["Session_ID"].duplicated(keep=False)].to_csv(
            RESULT_FOLDERS["duplicates"] / "duplicate_session_ids.csv",
            index=False,
        )

    chart_df = pd.DataFrame({
        "Duplicate_Check": ["Duplicate Rows", "Duplicate Session IDs"],
        "Count": [duplicate_rows, duplicate_session_ids],
    })

    fig = px.bar(
        chart_df,
        x="Duplicate_Check",
        y="Count",
        text="Count",
        title="Duplicate Analysis Summary",
        template="plotly_white",
    )

    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(
        title_x=0.5,
        height=600,
        showlegend=False,
        xaxis_title="Duplicate Check",
        yaxis_title="Duplicate Count",
    )

    fig.write_html(
        str(FIGURE_FOLDERS["data_quality"] / "duplicate_analysis_summary.html")
    )

    print(f"Total rows              : {total_rows:,}")
    print(f"Duplicate rows          : {duplicate_rows:,}")
    print(f"Duplicate Session_IDs   : {duplicate_session_ids:,}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src01_04_duplicate_analysis/duplicate_summary.json")
    print("results/src01_04_duplicate_analysis/duplicate_report.csv")
    print("figures/src01_01_data_quality/duplicate_analysis_summary.html")

    return duplicate_summary


# ==============================================================================
# Part 11: Business Rule Validation
# ==============================================================================

def validate_business_rules(df: pd.DataFrame) -> pd.DataFrame:
    print_section("STEP 7: BUSINESS RULE VALIDATION")

    print(
        "Purpose:\n"
        "Validate the EV charging dataset against realistic operational, electrical, "
        "financial, battery, and reliability constraints before modeling.\n"
    )

    checks = []

    def add_check(rule_name: str, invalid_condition: pd.Series) -> None:
        invalid_count = int(invalid_condition.fillna(False).sum())
        passed_count = int(len(df) - invalid_count)

        checks.append({
            "Rule": rule_name,
            "Passed_Count": passed_count,
            "Failed_Count": invalid_count,
            "Passed_Percentage": round((passed_count / len(df)) * 100, 2),
            "Failed_Percentage": round((invalid_count / len(df)) * 100, 2),
        })

    if "Initial_SOC" in df.columns:
        add_check(
            "Initial SOC outside 0 to 100",
            (df["Initial_SOC"] < 0) | (df["Initial_SOC"] > 100),
        )

    if "Target_SOC" in df.columns:
        add_check(
            "Target SOC outside 0 to 100",
            (df["Target_SOC"] < 0) | (df["Target_SOC"] > 100),
        )

    if {"Initial_SOC", "Target_SOC"}.issubset(df.columns):
        add_check(
            "Target SOC below Initial SOC",
            df["Target_SOC"] < df["Initial_SOC"],
        )

    if "Battery_Capacity_kWh" in df.columns:
        add_check(
            "Battery capacity <= 0",
            df["Battery_Capacity_kWh"] <= 0,
        )

    if "Battery_Health_Percent" in df.columns:
        add_check(
            "Battery health outside 0 to 100",
            (df["Battery_Health_Percent"] < 0)
            | (df["Battery_Health_Percent"] > 100),
        )

    if "Energy_Delivered_kWh" in df.columns:
        add_check(
            "Energy delivered < 0",
            df["Energy_Delivered_kWh"] < 0,
        )

    if "Charging_Power_kW" in df.columns:
        add_check(
            "Charging power <= 0",
            df["Charging_Power_kW"] <= 0,
        )

    if "Voltage_V" in df.columns:
        add_check(
            "Voltage outside realistic EV range",
            (df["Voltage_V"] < 200) | (df["Voltage_V"] > 1000),
        )

    if "Current_A" in df.columns:
        add_check(
            "Current outside realistic EV range",
            (df["Current_A"] < 0) | (df["Current_A"] > 1000),
        )

    if "Ambient_Temperature_C" in df.columns:
        add_check(
            "Ambient temperature outside realistic range",
            (df["Ambient_Temperature_C"] < -45)
            | (df["Ambient_Temperature_C"] > 60),
        )

    if "Queue_Length" in df.columns:
        add_check(
            "Queue length below 0",
            df["Queue_Length"] < 0,
        )

    if "Grid_Load_Percent" in df.columns:
        add_check(
            "Grid load outside 0 to 100",
            (df["Grid_Load_Percent"] < 0)
            | (df["Grid_Load_Percent"] > 100),
        )

    if "Revenue_USD" in df.columns:
        add_check(
            "Revenue below 0",
            df["Revenue_USD"] < 0,
        )

    if "Electricity_Cost_USD" in df.columns:
        add_check(
            "Electricity cost below 0",
            df["Electricity_Cost_USD"] < 0,
        )

    if REGRESSION_TARGET in df.columns:
        add_check(
            "Charging time <= 0",
            df[REGRESSION_TARGET] <= 0,
        )

    if CLASSIFICATION_TARGET in df.columns:
        add_check(
            "Charger failure not binary",
            ~df[CLASSIFICATION_TARGET].isin([0, 1]),
        )

    validation_report = pd.DataFrame(checks)

    validation_report.to_csv(
        RESULT_FOLDERS["business_rules"] / "business_rule_validation_report.csv",
        index=False,
    )

    summary = {
        "total_rules_checked": int(len(validation_report)),
        "total_failed_records_across_rules": int(
            validation_report["Failed_Count"].sum()
        ) if not validation_report.empty else 0,
        "all_rules_passed": bool(
            validation_report["Failed_Count"].sum() == 0
        ) if not validation_report.empty else True,
    }

    save_json(
        summary,
        RESULT_FOLDERS["business_rules"] / "business_rule_summary.json",
    )

    if not validation_report.empty:
        chart_df = validation_report.melt(
            id_vars="Rule",
            value_vars=["Passed_Count", "Failed_Count"],
            var_name="Validation_Status",
            value_name="Record_Count",
        )

        chart_df["Validation_Status"] = chart_df["Validation_Status"].replace({
            "Passed_Count": "Passed",
            "Failed_Count": "Failed",
        })

        fig = px.bar(
            chart_df,
            x="Record_Count",
            y="Rule",
            color="Validation_Status",
            orientation="h",
            text="Record_Count",
            title="Business Rule Validation: Pass vs Fail",
            template="plotly_white",
        )

        fig.update_traces(texttemplate="%{text:,}", textposition="inside")
        fig.update_layout(
            title_x=0.5,
            height=max(650, len(validation_report) * 55),
            barmode="stack",
            hovermode="y unified",
            margin=dict(l=260, r=80, t=90, b=60),
            legend_title_text="Validation Status",
        )

        fig.write_html(
            str(FIGURE_FOLDERS["data_quality"] / "business_rule_pass_vs_fail.html")
        )

    print(f"Rules checked               : {summary['total_rules_checked']:,}")
    print(f"Failed records across rules : {summary['total_failed_records_across_rules']:,}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src01_05_business_rules/business_rule_validation_report.csv")
    print("results/src01_05_business_rules/business_rule_summary.json")
    print("figures/src01_01_data_quality/business_rule_pass_vs_fail.html")

    return validation_report


# ==============================================================================
# Part 12: Basic Data Cleaning
# ==============================================================================

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print_section("STEP 8: BASIC DATA CLEANING")

    print(
        "Purpose:\n"
        "Remove duplicate sessions and records that violate hard business rules. "
        "Extreme but valid charging behavior is preserved because it can contain "
        "important predictive signal for anomaly detection and failure risk.\n"
    )

    df = df.copy()
    before_rows = len(df)

    if "Session_ID" in df.columns:
        df = df.drop_duplicates(subset=["Session_ID"])
    else:
        df = df.drop_duplicates()

    if "Initial_SOC" in df.columns:
        df = df[(df["Initial_SOC"] >= 0) & (df["Initial_SOC"] <= 100)]

    if "Target_SOC" in df.columns:
        df = df[(df["Target_SOC"] >= 0) & (df["Target_SOC"] <= 100)]

    if {"Initial_SOC", "Target_SOC"}.issubset(df.columns):
        df = df[df["Target_SOC"] >= df["Initial_SOC"]]

    if "Battery_Capacity_kWh" in df.columns:
        df = df[df["Battery_Capacity_kWh"] > 0]

    if "Battery_Health_Percent" in df.columns:
        df = df[
            (df["Battery_Health_Percent"] >= 0)
            & (df["Battery_Health_Percent"] <= 100)
        ]

    if "Energy_Delivered_kWh" in df.columns:
        df = df[df["Energy_Delivered_kWh"] >= 0]

    if "Charging_Power_kW" in df.columns:
        df = df[df["Charging_Power_kW"] > 0]

    if "Voltage_V" in df.columns:
        df = df[(df["Voltage_V"] >= 200) & (df["Voltage_V"] <= 1000)]

    if "Current_A" in df.columns:
        df = df[(df["Current_A"] >= 0) & (df["Current_A"] <= 1000)]

    if "Ambient_Temperature_C" in df.columns:
        df = df[
            (df["Ambient_Temperature_C"] >= -45)
            & (df["Ambient_Temperature_C"] <= 60)
        ]

    if "Queue_Length" in df.columns:
        df = df[df["Queue_Length"] >= 0]

    if "Grid_Load_Percent" in df.columns:
        df = df[
            (df["Grid_Load_Percent"] >= 0)
            & (df["Grid_Load_Percent"] <= 100)
        ]

    if "Revenue_USD" in df.columns:
        df = df[df["Revenue_USD"] >= 0]

    if "Electricity_Cost_USD" in df.columns:
        df = df[df["Electricity_Cost_USD"] >= 0]

    if REGRESSION_TARGET in df.columns:
        df = df[df[REGRESSION_TARGET] > 0]

    if CLASSIFICATION_TARGET in df.columns:
        df = df[df[CLASSIFICATION_TARGET].isin([0, 1])]

    after_rows = len(df)

    cleaning_summary = {
        "rows_before_cleaning": int(before_rows),
        "rows_after_cleaning": int(after_rows),
        "rows_removed": int(before_rows - after_rows),
        "rows_removed_percentage": round(
            ((before_rows - after_rows) / before_rows) * 100,
            2,
        ) if before_rows > 0 else 0,
    }

    save_json(
        cleaning_summary,
        RESULT_FOLDERS["data_cleaning"] / "cleaning_summary.json",
    )

    cleaning_series = pd.Series({
        "Before Cleaning": before_rows,
        "After Cleaning": after_rows,
        "Rows Removed": before_rows - after_rows,
    })

    save_bar_chart(
        data=cleaning_series,
        title="Rows Before and After Cleaning",
        xlabel="Cleaning Stage",
        ylabel="Row Count",
        output_path=FIGURE_FOLDERS["data_quality"] / "rows_before_after_cleaning",
    )

    print(f"Rows before cleaning : {before_rows:,}")
    print(f"Rows removed         : {before_rows - after_rows:,}")
    print(f"Rows after cleaning  : {after_rows:,}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src01_06_data_cleaning/cleaning_summary.json")
    print("figures/src01_01_data_quality/rows_before_after_cleaning.html")

    return df.reset_index(drop=True)


# ==============================================================================
# Part 13: Regression Target Analysis
# ==============================================================================

def analyze_regression_target(df: pd.DataFrame) -> dict:
    print_section("STEP 9: REGRESSION TARGET ANALYSIS")

    print(
        "Purpose:\n"
        "Analyze the charging time target used for regression modeling. This helps "
        "understand average charging duration, spread, extreme values, and whether "
        "the target distribution is skewed.\n"
    )

    if REGRESSION_TARGET not in df.columns:
        raise ValueError(f"Regression target missing: {REGRESSION_TARGET}")

    target = df[REGRESSION_TARGET]

    summary = {
        "target": REGRESSION_TARGET,
        "count": int(target.count()),
        "mean": round(float(target.mean()), 4),
        "median": round(float(target.median()), 4),
        "standard_deviation": round(float(target.std()), 4),
        "minimum": round(float(target.min()), 4),
        "maximum": round(float(target.max()), 4),
        "q1": round(float(target.quantile(0.25)), 4),
        "q3": round(float(target.quantile(0.75)), 4),
        "iqr": round(float(target.quantile(0.75) - target.quantile(0.25)), 4),
    }

    save_json(
        summary,
        RESULT_FOLDERS["target_analysis"] / "regression_target_summary.json",
    )

    target.describe().to_frame("Charging_Time_Minutes").to_csv(
        RESULT_FOLDERS["target_analysis"] / "regression_target_descriptive_statistics.csv"
    )

    save_histogram(
        df=df,
        column=REGRESSION_TARGET,
        title="Distribution of Charging Time Minutes",
        output_path=FIGURE_FOLDERS["target_analysis"] / "charging_time_distribution",
    )

    print(f"Target              : {REGRESSION_TARGET}")
    print(f"Mean charging time  : {summary['mean']:,.2f} minutes")
    print(f"Median charging time: {summary['median']:,.2f} minutes")
    print(f"Minimum             : {summary['minimum']:,.2f}")
    print(f"Maximum             : {summary['maximum']:,.2f}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src01_07_target_analysis/regression_target_summary.json")
    print("results/src01_07_target_analysis/regression_target_descriptive_statistics.csv")
    print("figures/src01_03_target_analysis/charging_time_distribution.html")

    return summary


# ==============================================================================
# Part 14: Classification Target Analysis
# ==============================================================================

def analyze_classification_target(df: pd.DataFrame) -> dict:
    print_section("STEP 10: CLASSIFICATION TARGET ANALYSIS")

    print(
        "Purpose:\n"
        "Analyze the charger failure classification target. This identifies the "
        "failure rate and class imbalance level before classification modeling.\n"
    )

    if CLASSIFICATION_TARGET not in df.columns:
        raise ValueError(f"Classification target missing: {CLASSIFICATION_TARGET}")

    class_counts = df[CLASSIFICATION_TARGET].value_counts().sort_index()

    normal_count = int(class_counts.get(0, 0))
    failure_count = int(class_counts.get(1, 0))
    total_count = int(len(df))

    failure_rate = failure_count / total_count if total_count > 0 else 0

    if failure_rate < 0.05:
        imbalance_status = "Highly Imbalanced"
    elif failure_rate < 0.15:
        imbalance_status = "Moderately Imbalanced"
    else:
        imbalance_status = "Mildly Imbalanced"

    summary = {
        "target": CLASSIFICATION_TARGET,
        "normal_count": normal_count,
        "failure_count": failure_count,
        "total_count": total_count,
        "failure_rate": round(float(failure_rate), 4),
        "failure_rate_percent": round(float(failure_rate * 100), 2),
        "imbalance_status": imbalance_status,
        "important_note": (
            "Any resampling or class weighting should be applied only after "
            "train/validation/test splitting in src02."
        ),
    }

    save_json(
        summary,
        RESULT_FOLDERS["target_analysis"] / "classification_target_summary.json",
    )

    class_report = pd.DataFrame({
        "Class_Label": ["Normal", "Failure"],
        "Target_Value": [0, 1],
        "Record_Count": [normal_count, failure_count],
        "Percentage": [
            round((normal_count / total_count) * 100, 2) if total_count > 0 else 0,
            round((failure_count / total_count) * 100, 2) if total_count > 0 else 0,
        ],
    })

    class_report.to_csv(
        RESULT_FOLDERS["target_analysis"] / "classification_target_distribution.csv",
        index=False,
    )

    fig = px.bar(
        class_report,
        x="Class_Label",
        y="Record_Count",
        text="Record_Count",
        title="Charger Failure Class Distribution",
        template="plotly_white",
    )

    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(
        title_x=0.5,
        height=600,
        showlegend=False,
        xaxis_title="Class",
        yaxis_title="Record Count",
    )

    fig.write_html(
        str(FIGURE_FOLDERS["target_analysis"] / "charger_failure_class_distribution.html")
    )

    fig_pct = px.bar(
        class_report,
        x="Class_Label",
        y="Percentage",
        text="Percentage",
        title="Charger Failure Class Percentage",
        template="plotly_white",
    )

    fig_pct.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_pct.update_layout(
        title_x=0.5,
        height=600,
        showlegend=False,
        xaxis_title="Class",
        yaxis_title="Percentage",
    )

    fig_pct.write_html(
        str(FIGURE_FOLDERS["target_analysis"] / "charger_failure_class_percentage.html")
    )

    print(f"Normal sessions  : {normal_count:,}")
    print(f"Failure sessions : {failure_count:,}")
    print(f"Failure rate     : {failure_rate:.2%}")
    print(f"Imbalance status : {imbalance_status}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src01_07_target_analysis/classification_target_summary.json")
    print("results/src01_07_target_analysis/classification_target_distribution.csv")
    print("figures/src01_03_target_analysis/charger_failure_class_distribution.html")

    return summary


# ==============================================================================
# Part 15: Outlier Analysis
# ==============================================================================

def analyze_outliers(df: pd.DataFrame) -> pd.DataFrame:
    print_section("STEP 11: OUTLIER ANALYSIS")

    print(
        "Purpose:\n"
        "Detect unusual numeric values using the IQR method. Outliers are documented "
        "but not automatically removed because abnormal charging behavior can be "
        "important for anomaly detection and charger failure prediction.\n"
    )

    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

    outlier_rows = []

    for col in numeric_columns:
        if col == CLASSIFICATION_TARGET:
            continue

        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_count = int(
            ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
        )

        outlier_rows.append({
            "Column": col,
            "Q1": round(float(q1), 4),
            "Q3": round(float(q3), 4),
            "IQR": round(float(iqr), 4),
            "Lower_Bound": round(float(lower_bound), 4),
            "Upper_Bound": round(float(upper_bound), 4),
            "Outlier_Count": outlier_count,
            "Outlier_Percentage": round((outlier_count / len(df)) * 100, 2),
        })

    outlier_report = pd.DataFrame(outlier_rows).sort_values(
        "Outlier_Percentage",
        ascending=False,
    )

    outlier_report.to_csv(
        RESULT_FOLDERS["outlier_analysis"] / "outlier_report.csv",
        index=False,
    )

    top_outliers = (
        outlier_report
        .head(25)
        .set_index("Column")["Outlier_Percentage"]
    )

    if not top_outliers.empty:
        save_horizontal_bar_chart(
            data=top_outliers,
            title="Top Numeric Features by Outlier Percentage",
            xlabel="Outlier Percentage",
            ylabel="Feature",
            output_path=FIGURE_FOLDERS["outliers"] / "top_outlier_features",
        )

    for col in [
        REGRESSION_TARGET,
        "Energy_Delivered_kWh",
        "Charging_Power_kW",
        "Voltage_V",
        "Current_A",
        "Ambient_Temperature_C",
        "Queue_Length",
        "Grid_Load_Percent",
        "Revenue_USD",
        "Profit_USD",
    ]:
        if col in df.columns:
            save_histogram(
                df=df,
                column=col,
                title=f"Distribution of {col}",
                output_path=FIGURE_FOLDERS["outliers"] / f"{col.lower()}_distribution",
            )

    print(outlier_report.head(10).to_string(index=False))

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src01_08_outlier_analysis/outlier_report.csv")
    print("figures/src01_04_outliers/top_outlier_features.html")

    return outlier_report



# ==============================================================================
# Part 16: Advanced Domain Feature Engineering
# ==============================================================================

def engineer_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    print_section("STEP 12: ADVANCED DOMAIN FEATURE ENGINEERING")

    print(
        "Purpose:\n"
        "Create EV charging domain features that support charging-time regression, "
        "charger-failure classification, anomaly detection, and executive analytics. "
        "These features are based on battery behavior, charging efficiency, grid "
        "stress, station congestion, profitability, maintenance history, and "
        "equipment reliability.\n"
    )

    df = df.copy()
    created_features = []

    # --------------------------------------------------------------------------
    # 1. Battery and SOC features
    # --------------------------------------------------------------------------
    print_subsection("1. Battery and State-of-Charge Features")

    if {"Target_SOC", "Initial_SOC"}.issubset(df.columns):
        df["SOC_Gap"] = (df["Target_SOC"] - df["Initial_SOC"]).round(2)
        df["Low_Initial_SOC_Flag"] = (df["Initial_SOC"] <= 20).astype(int)
        df["High_Target_SOC_Flag"] = (df["Target_SOC"] >= 90).astype(int)

        created_features.extend([
            "SOC_Gap",
            "Low_Initial_SOC_Flag",
            "High_Target_SOC_Flag",
        ])

    if {"SOC_Gap", "Battery_Capacity_kWh"}.issubset(df.columns):
        df["Energy_Requested_Estimate_kWh"] = (
            df["SOC_Gap"] / 100 * df["Battery_Capacity_kWh"]
        ).round(4)

        created_features.append("Energy_Requested_Estimate_kWh")

    if {"Energy_Delivered_kWh", "Battery_Capacity_kWh"}.issubset(df.columns):
        df["Energy_to_Battery_Capacity_Ratio"] = safe_divide(
            df["Energy_Delivered_kWh"],
            df["Battery_Capacity_kWh"],
        ).round(5)

        created_features.append("Energy_to_Battery_Capacity_Ratio")

    if "Battery_Health_Percent" in df.columns:
        df["Low_Battery_Health_Flag"] = (
            df["Battery_Health_Percent"] < 85
        ).astype(int)

        created_features.append("Low_Battery_Health_Flag")

    # --------------------------------------------------------------------------
    # 2. Charging performance features
    # --------------------------------------------------------------------------
    print_subsection("2. Charging Performance Features")

    if {"Energy_Delivered_kWh", REGRESSION_TARGET}.issubset(df.columns):
        df["Observed_Charging_Speed_kWh_per_Minute"] = safe_divide(
            df["Energy_Delivered_kWh"],
            df[REGRESSION_TARGET],
        ).round(6)

        df["Observed_Charging_Speed_kWh_per_Hour"] = (
            df["Observed_Charging_Speed_kWh_per_Minute"] * 60
        ).round(4)

        created_features.extend([
            "Observed_Charging_Speed_kWh_per_Minute",
            "Observed_Charging_Speed_kWh_per_Hour",
        ])

    if {"Charging_Power_kW", "Maximum_Power_kW"}.issubset(df.columns):
        df["Power_Utilization_Ratio"] = safe_divide(
            df["Charging_Power_kW"],
            df["Maximum_Power_kW"],
        ).round(5)

        df["Underpowered_Session_Flag"] = (
            df["Power_Utilization_Ratio"] < 0.50
        ).astype(int)

        created_features.extend([
            "Power_Utilization_Ratio",
            "Underpowered_Session_Flag",
        ])

    if {"Energy_Delivered_kWh", "Energy_Requested_Estimate_kWh"}.issubset(df.columns):
        df["Energy_Delivery_Efficiency_Ratio"] = safe_divide(
            df["Energy_Delivered_kWh"],
            df["Energy_Requested_Estimate_kWh"],
        ).round(5)

        created_features.append("Energy_Delivery_Efficiency_Ratio")

    # --------------------------------------------------------------------------
    # 3. Thermal risk features
    # --------------------------------------------------------------------------
    print_subsection("3. Thermal Risk Features")

    thermal_components = []

    if "Ambient_Temperature_C" in df.columns:
        df["High_Ambient_Temperature_Flag"] = (
            df["Ambient_Temperature_C"] >= 35
        ).astype(int)

        df["Cold_Ambient_Temperature_Flag"] = (
            df["Ambient_Temperature_C"] <= 0
        ).astype(int)

        thermal_components.extend([
            "High_Ambient_Temperature_Flag",
            "Cold_Ambient_Temperature_Flag",
        ])

        created_features.extend([
            "High_Ambient_Temperature_Flag",
            "Cold_Ambient_Temperature_Flag",
        ])

    if "Average_Internal_Temperature_C" in df.columns:
        df["High_Charger_Internal_Temperature_Flag"] = (
            df["Average_Internal_Temperature_C"] >= 38
        ).astype(int)

        thermal_components.append("High_Charger_Internal_Temperature_Flag")
        created_features.append("High_Charger_Internal_Temperature_Flag")

    if "Average_Battery_Temperature_C" in df.columns:
        df["High_Battery_Temperature_Flag"] = (
            df["Average_Battery_Temperature_C"] >= 40
        ).astype(int)

        thermal_components.append("High_Battery_Temperature_Flag")
        created_features.append("High_Battery_Temperature_Flag")

    if thermal_components:
        df["Thermal_Risk_Score"] = df[thermal_components].sum(axis=1)
        created_features.append("Thermal_Risk_Score")

    # --------------------------------------------------------------------------
    # 4. Electrical and grid stress features
    # --------------------------------------------------------------------------
    print_subsection("4. Electrical and Grid Stress Features")

    electrical_components = []

    if "Grid_Load_Percent" in df.columns:
        df["High_Grid_Load_Flag"] = (df["Grid_Load_Percent"] >= 85).astype(int)
        electrical_components.append("High_Grid_Load_Flag")
        created_features.append("High_Grid_Load_Flag")

    if "Voltage_V" in df.columns:
        df["Low_Voltage_Flag"] = (df["Voltage_V"] < 360).astype(int)
        df["High_Voltage_Flag"] = (df["Voltage_V"] > 450).astype(int)

        electrical_components.extend([
            "Low_Voltage_Flag",
            "High_Voltage_Flag",
        ])

        created_features.extend([
            "Low_Voltage_Flag",
            "High_Voltage_Flag",
        ])

    if "Current_A" in df.columns:
        df["High_Current_Flag"] = (df["Current_A"] >= 450).astype(int)
        electrical_components.append("High_Current_Flag")
        created_features.append("High_Current_Flag")

    if "Voltage_Stability_Index" in df.columns:
        df["Low_Voltage_Stability_Flag"] = (
            df["Voltage_Stability_Index"] < 90
        ).astype(int)

        electrical_components.append("Low_Voltage_Stability_Flag")
        created_features.append("Low_Voltage_Stability_Flag")

    if "Current_Stability_Index" in df.columns:
        df["Low_Current_Stability_Flag"] = (
            df["Current_Stability_Index"] < 90
        ).astype(int)

        electrical_components.append("Low_Current_Stability_Flag")
        created_features.append("Low_Current_Stability_Flag")

    if electrical_components:
        df["Electrical_Stress_Score"] = df[electrical_components].sum(axis=1)
        created_features.append("Electrical_Stress_Score")

    # --------------------------------------------------------------------------
    # 5. Station congestion and utilization features
    # --------------------------------------------------------------------------
    print_subsection("5. Station Congestion and Utilization Features")

    if "Queue_Length" in df.columns:
        df["High_Queue_Flag"] = (df["Queue_Length"] >= 5).astype(int)
        created_features.append("High_Queue_Flag")

    if "Average_Queue_Length" in df.columns:
        df["Station_High_Average_Queue_Flag"] = (
            df["Average_Queue_Length"] >= 5
        ).astype(int)

        created_features.append("Station_High_Average_Queue_Flag")

    if "Average_Utilization_Percent" in df.columns:
        df["High_Station_Utilization_Flag"] = (
            df["Average_Utilization_Percent"] >= 85
        ).astype(int)

        created_features.append("High_Station_Utilization_Flag")

    if {"Queue_Length", "Average_Utilization_Percent"}.issubset(df.columns):
        df["Congestion_Pressure_Score"] = (
            df["Queue_Length"].fillna(0)
            * df["Average_Utilization_Percent"].fillna(0)
        ).round(4)

        created_features.append("Congestion_Pressure_Score")

    # --------------------------------------------------------------------------
    # 6. Revenue, margin, and business features
    # --------------------------------------------------------------------------
    print_subsection("6. Revenue and Profitability Features")

    if {"Profit_USD", "Revenue_USD"}.issubset(df.columns):
        df["Profit_Margin_Ratio"] = safe_divide(
            df["Profit_USD"],
            df["Revenue_USD"],
        ).round(5)

        df["Low_Profit_Margin_Flag"] = (
            df["Profit_Margin_Ratio"] < 0.20
        ).astype(int)

        created_features.extend([
            "Profit_Margin_Ratio",
            "Low_Profit_Margin_Flag",
        ])

    if {"Revenue_USD", "Energy_Delivered_kWh"}.issubset(df.columns):
        df["Revenue_per_kWh"] = safe_divide(
            df["Revenue_USD"],
            df["Energy_Delivered_kWh"],
        ).round(5)

        created_features.append("Revenue_per_kWh")

    if {"Profit_USD", "Energy_Delivered_kWh"}.issubset(df.columns):
        df["Profit_per_kWh"] = safe_divide(
            df["Profit_USD"],
            df["Energy_Delivered_kWh"],
        ).round(5)

        created_features.append("Profit_per_kWh")

    # --------------------------------------------------------------------------
    # 7. Maintenance and reliability features
    # --------------------------------------------------------------------------
    print_subsection("7. Maintenance and Reliability Features")

    reliability_components = []

    if "Historical_Failure_Count" in df.columns:
        df["High_Historical_Failure_Flag"] = (
            df["Historical_Failure_Count"] >= 5
        ).astype(int)

        reliability_components.append("High_Historical_Failure_Flag")
        created_features.append("High_Historical_Failure_Flag")

    if "Historical_Downtime_Hours" in df.columns:
        df["High_Historical_Downtime_Flag"] = (
            df["Historical_Downtime_Hours"] >= 24
        ).astype(int)

        reliability_components.append("High_Historical_Downtime_Flag")
        created_features.append("High_Historical_Downtime_Flag")

    if "Last_Maintenance_Days_Ago" in df.columns:
        df["Maintenance_Overdue_Flag"] = (
            df["Last_Maintenance_Days_Ago"] >= 180
        ).astype(int)

        reliability_components.append("Maintenance_Overdue_Flag")
        created_features.append("Maintenance_Overdue_Flag")

    if "Maintenance_Record_Count" in df.columns:
        df["High_Maintenance_Record_Flag"] = (
            df["Maintenance_Record_Count"] >= 10
        ).astype(int)

        reliability_components.append("High_Maintenance_Record_Flag")
        created_features.append("High_Maintenance_Record_Flag")

    if "Maintenance_Total_Repair_Cost_USD" in df.columns:
        repair_cost_threshold = df["Maintenance_Total_Repair_Cost_USD"].quantile(0.75)

        df["High_Repair_Cost_History_Flag"] = (
            df["Maintenance_Total_Repair_Cost_USD"] >= repair_cost_threshold
        ).astype(int)

        reliability_components.append("High_Repair_Cost_History_Flag")
        created_features.append("High_Repair_Cost_History_Flag")

    if reliability_components:
        df["Reliability_Risk_Score"] = df[reliability_components].sum(axis=1)
        created_features.append("Reliability_Risk_Score")

    # --------------------------------------------------------------------------
    # 8. Composite EV operational risk score
    # --------------------------------------------------------------------------
    print_subsection("8. Composite Operational Risk Score")

    composite_components = {
        "Thermal_Risk_Score": 2,
        "Electrical_Stress_Score": 3,
        "Reliability_Risk_Score": 3,
        "High_Queue_Flag": 1,
        "High_Station_Utilization_Flag": 2,
        "Low_Battery_Health_Flag": 1,
        "Maintenance_Overdue_Flag": 2,
        "Low_Profit_Margin_Flag": 1,
    }

    available_components = [
        col for col in composite_components
        if col in df.columns
    ]

    if available_components:
        df["Composite_EV_Operational_Risk_Score"] = 0

        for col in available_components:
            df["Composite_EV_Operational_Risk_Score"] += (
                df[col].fillna(0) * composite_components[col]
            )

        created_features.append("Composite_EV_Operational_Risk_Score")

    # --------------------------------------------------------------------------
    # 9. Interaction features
    # --------------------------------------------------------------------------
    print_subsection("9. Domain Interaction Features")

    interaction_specs = [
        (
            "Thermal_Risk_Score",
            "Charging_Power_kW",
            "Thermal_Risk_x_Charging_Power",
        ),
        (
            "Electrical_Stress_Score",
            "Charging_Power_kW",
            "Electrical_Stress_x_Charging_Power",
        ),
        (
            "Reliability_Risk_Score",
            "Queue_Length",
            "Reliability_Risk_x_Queue_Length",
        ),
        (
            "Composite_EV_Operational_Risk_Score",
            "Grid_Load_Percent",
            "Composite_Risk_x_Grid_Load",
        ),
        (
            "SOC_Gap",
            "Battery_Capacity_kWh",
            "SOC_Gap_x_Battery_Capacity",
        ),
    ]

    for col_a, col_b, new_col in interaction_specs:
        if {col_a, col_b}.issubset(df.columns):
            df[new_col] = (
                df[col_a].fillna(0) * df[col_b].fillna(0)
            ).round(5)

            created_features.append(new_col)

    # --------------------------------------------------------------------------
    # 10. Save feature engineering outputs
    # --------------------------------------------------------------------------
    print_subsection("10. Save Domain Feature Engineering Outputs")

    created_features = sorted(list(set(created_features)))

    feature_report = pd.DataFrame({
        "Created_Feature": created_features,
        "Feature_Group": "Domain Feature Engineering",
    })

    feature_report.to_csv(
        RESULT_FOLDERS["feature_engineering"] / "domain_engineered_features.csv",
        index=False,
    )

    feature_summary = {
        "created_feature_count": len(created_features),
        "created_features": created_features,
        "feature_engineering_scope": [
            "Battery and SOC",
            "Charging performance",
            "Thermal risk",
            "Electrical stress",
            "Station congestion",
            "Revenue and profitability",
            "Maintenance and reliability",
            "Composite operational risk",
            "Interaction features",
        ],
    }

    save_json(
        feature_summary,
        RESULT_FOLDERS["feature_engineering"] / "domain_feature_engineering_summary.json",
    )

    feature_count_series = pd.Series({
        "Columns After Domain Features": df.shape[1],
        "Domain Features Created": len(created_features),
    })

    save_bar_chart(
        data=feature_count_series,
        title="Domain Feature Engineering Summary",
        xlabel="Feature Type",
        ylabel="Column Count",
        output_path=FIGURE_FOLDERS["feature_relationships"] / "domain_feature_count",
    )

    print(f"Domain features created: {len(created_features):,}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src01_09_feature_engineering/domain_engineered_features.csv")
    print("results/src01_09_feature_engineering/domain_feature_engineering_summary.json")
    print("figures/src01_05_feature_relationships/domain_feature_count.html")

    return df



    # ==============================================================================
# Part 17: Feature Relationship Visualizations
# ==============================================================================

def visualize_feature_relationships(df: pd.DataFrame) -> None:
    print_section("STEP 13: FEATURE RELATIONSHIP VISUALIZATIONS")

    print(
        "Purpose:\n"
        "Create interactive visualizations showing how charging, battery, thermal, "
        "electrical, congestion, maintenance, and business features relate to charging "
        "time and charger failure outcomes.\n"
    )

    # --------------------------------------------------------------------------
    # 1. Charging time by charger type
    # --------------------------------------------------------------------------
    if {"Charger_Type", REGRESSION_TARGET}.issubset(df.columns):
        chart_df = (
            df.groupby("Charger_Type")[REGRESSION_TARGET]
            .agg(["count", "mean", "median"])
            .reset_index()
        )

        chart_df.columns = [
            "Charger_Type",
            "Session_Count",
            "Average_Charging_Time",
            "Median_Charging_Time",
        ]

        fig = px.bar(
            chart_df,
            x="Charger_Type",
            y="Average_Charging_Time",
            text="Average_Charging_Time",
            hover_data=["Session_Count", "Median_Charging_Time"],
            title="Average Charging Time by Charger Type",
            template="plotly_white",
        )

        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig.update_layout(
            title_x=0.5,
            height=600,
            showlegend=False,
            xaxis_title="Charger Type",
            yaxis_title="Average Charging Time Minutes",
        )

        fig.write_html(
            str(
                FIGURE_FOLDERS["feature_relationships"]
                / "average_charging_time_by_charger_type.html"
            )
        )

    # --------------------------------------------------------------------------
    # 2. Failure rate by charger type
    # --------------------------------------------------------------------------
    if {"Charger_Type", CLASSIFICATION_TARGET}.issubset(df.columns):
        chart_df = (
            df.groupby("Charger_Type")[CLASSIFICATION_TARGET]
            .agg(["count", "sum", "mean"])
            .reset_index()
        )

        chart_df.columns = [
            "Charger_Type",
            "Session_Count",
            "Failure_Count",
            "Failure_Rate",
        ]

        chart_df["Failure_Rate"] = (chart_df["Failure_Rate"] * 100).round(2)

        fig = px.bar(
            chart_df,
            x="Charger_Type",
            y="Failure_Rate",
            text="Failure_Rate",
            hover_data=["Session_Count", "Failure_Count"],
            title="Charger Failure Rate by Charger Type",
            template="plotly_white",
        )

        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig.update_layout(
            title_x=0.5,
            height=600,
            showlegend=False,
            xaxis_title="Charger Type",
            yaxis_title="Failure Rate (%)",
        )

        fig.write_html(
            str(
                FIGURE_FOLDERS["feature_relationships"]
                / "failure_rate_by_charger_type.html"
            )
        )

    # --------------------------------------------------------------------------
    # 3. Charging time by station city
    # --------------------------------------------------------------------------
    if {"Station_City", REGRESSION_TARGET}.issubset(df.columns):
        chart_df = (
            df.groupby("Station_City")[REGRESSION_TARGET]
            .agg(["count", "mean"])
            .reset_index()
        )

        chart_df.columns = [
            "Station_City",
            "Session_Count",
            "Average_Charging_Time",
        ]

        chart_df = chart_df.sort_values(
            "Average_Charging_Time",
            ascending=True,
        )

        fig = px.bar(
            chart_df,
            x="Average_Charging_Time",
            y="Station_City",
            orientation="h",
            text="Average_Charging_Time",
            hover_data=["Session_Count"],
            title="Average Charging Time by Station City",
            template="plotly_white",
        )

        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig.update_layout(
            title_x=0.5,
            height=max(650, len(chart_df) * 45),
            showlegend=False,
            xaxis_title="Average Charging Time Minutes",
            yaxis_title="Station City",
            margin=dict(l=180, r=80, t=90, b=60),
        )

        fig.write_html(
            str(
                FIGURE_FOLDERS["feature_relationships"]
                / "average_charging_time_by_station_city.html"
            )
        )

    # --------------------------------------------------------------------------
    # 4. Failure rate by station city
    # --------------------------------------------------------------------------
    if {"Station_City", CLASSIFICATION_TARGET}.issubset(df.columns):
        chart_df = (
            df.groupby("Station_City")[CLASSIFICATION_TARGET]
            .agg(["count", "sum", "mean"])
            .reset_index()
        )

        chart_df.columns = [
            "Station_City",
            "Session_Count",
            "Failure_Count",
            "Failure_Rate",
        ]

        chart_df["Failure_Rate"] = (chart_df["Failure_Rate"] * 100).round(2)

        chart_df = chart_df.sort_values(
            "Failure_Rate",
            ascending=True,
        )

        fig = px.bar(
            chart_df,
            x="Failure_Rate",
            y="Station_City",
            orientation="h",
            text="Failure_Rate",
            hover_data=["Session_Count", "Failure_Count"],
            title="Failure Rate by Station City",
            template="plotly_white",
        )

        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig.update_layout(
            title_x=0.5,
            height=max(650, len(chart_df) * 45),
            showlegend=False,
            xaxis_title="Failure Rate (%)",
            yaxis_title="Station City",
            margin=dict(l=180, r=80, t=90, b=60),
        )

        fig.write_html(
            str(
                FIGURE_FOLDERS["feature_relationships"]
                / "failure_rate_by_station_city.html"
            )
        )

    # --------------------------------------------------------------------------
    # 5. Charging power vs charging time
    # --------------------------------------------------------------------------
    if {"Charging_Power_kW", REGRESSION_TARGET, CLASSIFICATION_TARGET}.issubset(df.columns):
        sample_df = df.sample(
            n=min(5000, len(df)),
            random_state=42,
        ).copy()

        sample_df["Failure_Class"] = sample_df[CLASSIFICATION_TARGET].map({
            0: "Normal",
            1: "Failure",
        })

        fig = px.scatter(
            sample_df,
            x="Charging_Power_kW",
            y=REGRESSION_TARGET,
            color="Failure_Class",
            hover_data=[
                col for col in [
                    "Session_ID",
                    "Charger_ID",
                    "Station_ID",
                    "Energy_Delivered_kWh",
                    "Ambient_Temperature_C",
                    "Grid_Load_Percent",
                ]
                if col in sample_df.columns
            ],
            title="Charging Power vs Charging Time by Failure Class",
            template="plotly_white",
            opacity=0.65,
        )

        fig.update_layout(
            title_x=0.5,
            height=700,
            xaxis_title="Charging Power kW",
            yaxis_title="Charging Time Minutes",
            legend_title_text="Failure Class",
        )

        fig.write_html(
            str(
                FIGURE_FOLDERS["feature_relationships"]
                / "charging_power_vs_charging_time.html"
            )
        )

    # --------------------------------------------------------------------------
    # 6. Composite risk score by failure class
    # --------------------------------------------------------------------------
    if {"Composite_EV_Operational_Risk_Score", CLASSIFICATION_TARGET}.issubset(df.columns):
        box_df = df.copy()

        box_df["Failure_Class"] = box_df[CLASSIFICATION_TARGET].map({
            0: "Normal",
            1: "Failure",
        })

        fig = px.box(
            box_df,
            x="Failure_Class",
            y="Composite_EV_Operational_Risk_Score",
            points="outliers",
            title="Composite EV Operational Risk Score by Failure Class",
            template="plotly_white",
        )

        fig.update_layout(
            title_x=0.5,
            height=650,
            xaxis_title="Failure Class",
            yaxis_title="Composite EV Operational Risk Score",
        )

        fig.write_html(
            str(
                FIGURE_FOLDERS["feature_relationships"]
                / "composite_risk_score_by_failure_class.html"
            )
        )

    # --------------------------------------------------------------------------
    # 7. Thermal risk by failure class
    # --------------------------------------------------------------------------
    if {"Thermal_Risk_Score", CLASSIFICATION_TARGET}.issubset(df.columns):
        box_df = df.copy()

        box_df["Failure_Class"] = box_df[CLASSIFICATION_TARGET].map({
            0: "Normal",
            1: "Failure",
        })

        fig = px.box(
            box_df,
            x="Failure_Class",
            y="Thermal_Risk_Score",
            points="outliers",
            title="Thermal Risk Score by Failure Class",
            template="plotly_white",
        )

        fig.update_layout(
            title_x=0.5,
            height=650,
            xaxis_title="Failure Class",
            yaxis_title="Thermal Risk Score",
        )

        fig.write_html(
            str(
                FIGURE_FOLDERS["feature_relationships"]
                / "thermal_risk_score_by_failure_class.html"
            )
        )

    # --------------------------------------------------------------------------
    # 8. Business relationship: revenue by station city
    # --------------------------------------------------------------------------
    if {"Station_City", "Revenue_USD", "Profit_USD"}.issubset(df.columns):
        chart_df = (
            df.groupby("Station_City")
            .agg(
                Total_Revenue_USD=("Revenue_USD", "sum"),
                Total_Profit_USD=("Profit_USD", "sum"),
                Sessions=("Revenue_USD", "count"),
            )
            .reset_index()
            .sort_values("Total_Revenue_USD", ascending=True)
        )

        fig = px.bar(
            chart_df,
            x="Total_Revenue_USD",
            y="Station_City",
            orientation="h",
            text="Total_Revenue_USD",
            hover_data=["Total_Profit_USD", "Sessions"],
            title="Total Revenue by Station City",
            template="plotly_white",
        )

        fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
        fig.update_layout(
            title_x=0.5,
            height=max(650, len(chart_df) * 45),
            showlegend=False,
            xaxis_title="Total Revenue USD",
            yaxis_title="Station City",
            margin=dict(l=180, r=80, t=90, b=60),
        )

        fig.write_html(
            str(
                FIGURE_FOLDERS["feature_relationships"]
                / "total_revenue_by_station_city.html"
            )
        )

    print("Feature relationship visualizations saved.")

    print("\nSaved outputs")
    print("-" * 60)
    print("figures/src01_05_feature_relationships/")


    
# ==============================================================================
# Part 18: Feature Dictionary
# ==============================================================================

def create_feature_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    print_section("STEP 14: FEATURE DICTIONARY")

    print(
        "Purpose:\n"
        "Create a transparent feature dictionary documenting every column in the "
        "prepared EV charging dataset. This improves model governance, GitHub "
        "readability, and recruiter-facing project clarity.\n"
    )

    feature_dictionary = pd.DataFrame({
        "Column": df.columns,
        "Data_Type": df.dtypes.astype(str).values,
        "Missing_Count": df.isna().sum().values,
        "Missing_Percentage": (df.isna().mean().values * 100).round(2),
        "Unique_Values": df.nunique(dropna=False).values,
    })

    def assign_role(column: str) -> str:
        if column == REGRESSION_TARGET:
            return "Regression Target"

        if column == CLASSIFICATION_TARGET:
            return "Classification Target"

        if column in ["Session_ID", "Charger_ID", "Station_ID", "Vehicle_ID"]:
            return "Traceability Identifier"

        if column.startswith("Composite") or column.endswith("_Score"):
            return "Risk Score Feature"

        if column.endswith("_Flag"):
            return "Binary Risk Flag"

        return "Model Feature"

    feature_dictionary["Role"] = feature_dictionary["Column"].apply(assign_role)

    feature_dictionary.to_csv(
        RESULT_FOLDERS["prepared_dataset"] / "feature_dictionary.csv",
        index=False,
    )

    role_counts = feature_dictionary["Role"].value_counts()

    save_bar_chart(
        data=role_counts,
        title="Feature Dictionary Role Counts",
        xlabel="Feature Role",
        ylabel="Column Count",
        output_path=FIGURE_FOLDERS["data_quality"] / "feature_role_counts",
    )

    print(f"Features documented: {feature_dictionary.shape[0]:,}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src01_11_prepared_dataset/feature_dictionary.csv")
    print("figures/src01_01_data_quality/feature_role_counts.html")

    return feature_dictionary


# ==============================================================================
# Part 19: Correlation Analysis
# ==============================================================================

def save_correlation_analysis(df: pd.DataFrame) -> None:
    print_section("STEP 15: CORRELATION ANALYSIS")

    print(
        "Purpose:\n"
        "Measure numeric correlations with charging time and charger failure. This "
        "provides an initial statistical view of predictive signal before modeling.\n"
    )

    numeric_df = df.select_dtypes(include=[np.number]).copy()

    if numeric_df.shape[1] <= 1:
        print("Not enough numeric columns for correlation analysis.")
        return

    correlation_matrix = numeric_df.corr().round(4)

    correlation_matrix.to_csv(
        RESULT_FOLDERS["prepared_dataset"] / "correlation_matrix.csv"
    )

    target_correlation_outputs = {}

    for target in [REGRESSION_TARGET, CLASSIFICATION_TARGET]:
        if target in correlation_matrix.columns:
            target_corr = (
                correlation_matrix[target]
                .drop(target, errors="ignore")
                .abs()
                .sort_values(ascending=False)
                .reset_index()
            )

            target_corr.columns = [
                "Feature",
                f"Absolute_Correlation_With_{target}",
            ]

            output_path = (
                RESULT_FOLDERS["prepared_dataset"]
                / f"{target.lower()}_correlation_summary.csv"
            )

            target_corr.to_csv(output_path, index=False)

            top_corr = target_corr.head(25).set_index("Feature")[
                f"Absolute_Correlation_With_{target}"
            ]

            save_horizontal_bar_chart(
                data=top_corr,
                title=f"Top Numeric Correlations with {target}",
                xlabel="Absolute Correlation",
                ylabel="Feature",
                output_path=(
                    FIGURE_FOLDERS["feature_relationships"]
                    / f"top_correlations_with_{target.lower()}"
                ),
            )

            target_correlation_outputs[target] = str(output_path)

            print(f"\nTop correlations with {target}:")
            print(target_corr.head(10).to_string(index=False))

    save_json(
        {
            "correlation_matrix": str(
                RESULT_FOLDERS["prepared_dataset"] / "correlation_matrix.csv"
            ),
            "target_correlation_outputs": target_correlation_outputs,
        },
        RESULT_FOLDERS["prepared_dataset"] / "correlation_analysis_summary.json",
    )

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src01_11_prepared_dataset/correlation_matrix.csv")
    print("results/src01_11_prepared_dataset/*_correlation_summary.csv")
    print("figures/src01_05_feature_relationships/top_correlations_with_*.html")


# ==============================================================================
# Part 20: Save Prepared Dataset
# ==============================================================================

def save_prepared_dataset(df: pd.DataFrame) -> None:
    print_section("STEP 16: SAVE PREPARED DATASET")

    print(
        "Purpose:\n"
        "Save the final prepared EV charging dataset for src02 modeling. This dataset "
        "contains cleaned records, merged relational attributes, domain-engineered "
        "features, regression target, and classification target.\n"
    )

    df.to_csv(PREPARED_DATA_PATH, index=False)

    print(f"Prepared dataset saved : {PREPARED_DATA_PATH}")
    print(f"Rows                   : {df.shape[0]:,}")
    print(f"Columns                : {df.shape[1]:,}")


# ==============================================================================
# Part 21: Save Preparation Summary
# ==============================================================================

def save_preparation_summary(
    raw_summary: dict,
    duplicate_summary: dict,
    regression_summary: dict,
    classification_summary: dict,
    final_df: pd.DataFrame,
) -> None:
    print_section("STEP 17: SAVE DATA PREPARATION SUMMARY")

    print(
        "Purpose:\n"
        "Create a final metadata summary of the complete data preparation workflow, "
        "including row counts, feature counts, target summaries, feature engineering, "
        "and output locations.\n"
    )

    engineered_features_path = (
        RESULT_FOLDERS["feature_engineering"]
        / "domain_engineered_features.csv"
    )

    engineered_features = []

    if engineered_features_path.exists():
        engineered_features = (
            pd.read_csv(engineered_features_path)["Created_Feature"]
            .dropna()
            .tolist()
        )

    summary = {
        "project": PROJECT_NAME,
        "script": "01_data_preparation.py",
        "raw_rows": raw_summary["rows"],
        "raw_columns": raw_summary["columns"],
        "final_rows": int(final_df.shape[0]),
        "final_columns": int(final_df.shape[1]),
        "regression_target": REGRESSION_TARGET,
        "classification_target": CLASSIFICATION_TARGET,
        "average_charging_time_minutes": regression_summary.get("mean"),
        "failure_rate_percent": classification_summary.get("failure_rate_percent"),
        "classification_imbalance_status": classification_summary.get(
            "imbalance_status"
        ),
        "duplicate_summary": duplicate_summary,
        "domain_engineered_feature_count": len(engineered_features),
        "domain_engineered_features": engineered_features,
        "prepared_dataset": str(PREPARED_DATA_PATH),
        "result_folders": {
            key: str(value)
            for key, value in RESULT_FOLDERS.items()
        },
        "figure_folders": {
            key: str(value)
            for key, value in FIGURE_FOLDERS.items()
        },
    }

    save_json(
        summary,
        RESULT_FOLDERS["prepared_dataset"] / "data_preparation_summary.json",
    )

    print(f"Prepared dataset       : {PREPARED_DATA_PATH}")
    print(f"Final rows             : {final_df.shape[0]:,}")
    print(f"Final columns          : {final_df.shape[1]:,}")
    print(f"Domain features        : {len(engineered_features):,}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src01_11_prepared_dataset/data_preparation_summary.json")


# ==============================================================================
# Part 22: Save Runtime Summary
# ==============================================================================

def save_runtime_summary(
    runtime_summary: dict,
    original_rows: int,
    prepared_rows: int,
    prepared_columns: int,
) -> None:
    print_section("STEP 18: SAVE RUNTIME SUMMARY")

    print(
        "Purpose:\n"
        "Save runtime information for each data preparation step. Runtime tracking "
        "supports reproducibility, debugging, and professional GitHub documentation.\n"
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
        "script": "01_data_preparation.py",
        "status": "Completed Successfully",
        "original_records": int(original_rows),
        "prepared_records": int(prepared_rows),
        "rows_removed": int(original_rows - prepared_rows),
        "prepared_columns": int(prepared_columns),
        "total_runtime_seconds": round(float(runtime_summary["Total Runtime"]), 2),
        "total_runtime_formatted": str(
            timedelta(seconds=round(runtime_summary["Total Runtime"]))
        ),
    }

    save_json(
        pipeline_statistics,
        RESULT_FOLDERS["runtime"] / "pipeline_statistics.json",
    )

    print("Runtime outputs saved:")
    print("results/src01_0_runtime/runtime_summary.csv")
    print("results/src01_0_runtime/pipeline_statistics.json")


# ==============================================================================
# Part 23: Main Pipeline
# ==============================================================================

def main() -> None:
    overall_start = time.perf_counter()
    runtime_summary = {}

    create_project_folders()

    print_section("ENTERPRISE EV CHARGING DATA PREPARATION PIPELINE")

    datasets = run_timed_step(
        "Load Source Datasets",
        runtime_summary,
        load_source_datasets,
    )

    df = run_timed_step(
        "Merge Relational Datasets",
        runtime_summary,
        merge_relational_datasets,
        datasets,
    )

    original_rows = len(df)

    raw_summary = run_timed_step(
        "Initial Data Exploration",
        runtime_summary,
        initial_data_exploration,
        df,
    )

    run_timed_step(
        "Missing Value Analysis",
        runtime_summary,
        analyze_missing_values,
        df,
    )

    duplicate_summary = run_timed_step(
        "Duplicate Analysis",
        runtime_summary,
        analyze_duplicates,
        df,
    )

    run_timed_step(
        "Business Rule Validation",
        runtime_summary,
        validate_business_rules,
        df,
    )

    df = run_timed_step(
        "Basic Data Cleaning",
        runtime_summary,
        clean_data,
        df,
    )

    regression_summary = run_timed_step(
        "Regression Target Analysis",
        runtime_summary,
        analyze_regression_target,
        df,
    )

    classification_summary = run_timed_step(
        "Classification Target Analysis",
        runtime_summary,
        analyze_classification_target,
        df,
    )

    run_timed_step(
        "Outlier Analysis",
        runtime_summary,
        analyze_outliers,
        df,
    )

    df = run_timed_step(
        "Advanced Domain Feature Engineering",
        runtime_summary,
        engineer_domain_features,
        df,
    )

    run_timed_step(
        "Feature Relationship Visualizations",
        runtime_summary,
        visualize_feature_relationships,
        df,
    )

    run_timed_step(
        "Feature Dictionary",
        runtime_summary,
        create_feature_dictionary,
        df,
    )

    run_timed_step(
        "Correlation Analysis",
        runtime_summary,
        save_correlation_analysis,
        df,
    )

    run_timed_step(
        "Save Prepared Dataset",
        runtime_summary,
        save_prepared_dataset,
        df,
    )

    run_timed_step(
        "Save Preparation Summary",
        runtime_summary,
        save_preparation_summary,
        raw_summary,
        duplicate_summary,
        regression_summary,
        classification_summary,
        df,
    )

    total_runtime = time.perf_counter() - overall_start
    runtime_summary["Total Runtime"] = total_runtime

    save_runtime_summary(
        runtime_summary=runtime_summary,
        original_rows=original_rows,
        prepared_rows=len(df),
        prepared_columns=df.shape[1],
    )

    print_section("01_DATA_PREPARATION.PY COMPLETED SUCCESSFULLY")

    print(f"Total Runtime: {timedelta(seconds=round(total_runtime))}")

    print("\nNext script:")
    print("python src/02_analysis_or_modeling.py")


if __name__ == "__main__":
    main()


