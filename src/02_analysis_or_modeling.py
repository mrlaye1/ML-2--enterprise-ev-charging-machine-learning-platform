"""
Project: Enterprise EV Charging Analytics Platform
File: 02_analysis_or_modeling.py
Purpose: Build regression, classification, and anomaly detection models for EV charging analytics.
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

import random
from itertools import product

import numpy as np
import pandas as pd
import plotly.express as px
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV,
    KFold,
    StratifiedKFold,
    cross_val_score,
)

from sklearn.base import clone

from scipy.stats import randint, uniform, loguniform

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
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
)
from sklearn.linear_model import LinearRegression, ElasticNet, LogisticRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    ExtraTreesRegressor,
    ExtraTreesClassifier,
    GradientBoostingRegressor,
    GradientBoostingClassifier,
    IsolationForest,
)

from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.covariance import EllipticEnvelope
from sklearn.neural_network import MLPRegressor, MLPClassifier

try:
    from xgboost import XGBRegressor, XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBRegressor = None
    XGBClassifier = None
    XGBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMRegressor, LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LGBMRegressor = None
    LGBMClassifier = None
    LIGHTGBM_AVAILABLE = False

try:
    from catboost import CatBoostRegressor, CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CatBoostRegressor = None
    CatBoostClassifier = None
    CATBOOST_AVAILABLE = False

try:
    import optuna
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    optuna = None
    TPESampler = None
    OPTUNA_AVAILABLE = False

warnings.filterwarnings("ignore")


# ==============================================================================
# Part 2: Constants
# ==============================================================================

PROJECT_NAME = "Enterprise EV Charging Analytics Platform"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

PREPARED_DATA_PATH = (
    RESULTS_DIR
    / "src01_11_prepared_dataset"
    / "prepared_ev_charging_dataset.csv"
)

REGRESSION_TARGET = "Charging_Time_Minutes"
CLASSIFICATION_TARGET = "Charger_Failure"

RANDOM_STATE = 42
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20

# ==============================================================================
# Hyperparameter Optimization Configuration
# ==============================================================================

HYPERPARAMETER_SEARCH_METHODS = {
    "Manual Baseline": True,
    "GridSearchCV": False,
    "RandomizedSearchCV": True,
    "Bayesian Optimization": True,
    "Genetic Optimization": True,
}

TUNE_REGRESSION_MODELS = True
TUNE_CLASSIFICATION_MODELS = True
TUNE_ANOMALY_MODELS = False

TOP_REGRESSION_MODELS_TO_TUNE = 2
TOP_CLASSIFICATION_MODELS_TO_TUNE = 2

CV_FOLDS = 5

GRID_SEARCH_MAX_COMBINATIONS = 60
RANDOM_SEARCH_ITERATIONS = 25
BAYESIAN_OPTIMIZATION_TRIALS = 25

GENETIC_POPULATION_SIZE = 12
GENETIC_GENERATIONS = 6
GENETIC_MUTATION_RATE = 0.20
GENETIC_ELITE_COUNT = 3

OPTIMIZATION_RANDOM_STATE = 42


REGRESSION_MODEL_PATH = MODELS_DIR / "best_charging_time_regression_model.joblib"
CLASSIFICATION_MODEL_PATH = MODELS_DIR / "best_charger_failure_classification_model.joblib"
ANOMALY_MODEL_PATH = MODELS_DIR / "best_charging_anomaly_detector.joblib"

# ==============================================================================
# Part 3: Output Folders
# ==============================================================================

RESULT_FOLDERS = {
    "dataset_split": RESULTS_DIR / "src02_01_dataset_split",
    "historical_features": RESULTS_DIR / "src02_02_historical_features",
    "algorithmic_features": RESULTS_DIR / "src02_03_algorithmic_features",
    "preprocessing": RESULTS_DIR / "src02_04_preprocessing",
    "regression_models": RESULTS_DIR / "src02_05_regression_models",
    "classification_models": RESULTS_DIR / "src02_06_classification_models",
    "anomaly_detection": RESULTS_DIR / "src02_07_anomaly_detection",

    "hyperparameter_optimization": (RESULTS_DIR / "src02_08_hyperparameter_optimization"),
    "model_selection": RESULTS_DIR / "src02_09_model_selection",
    "model_artifacts": RESULTS_DIR / "src02_10_model_artifacts",
    "runtime": RESULTS_DIR / "src02_0_runtime",
}

FIGURE_FOLDERS = {
    "dataset_split": FIGURES_DIR / "src02_01_dataset_split",
    "historical_features": FIGURES_DIR / "src02_02_historical_features",
    "algorithmic_features": FIGURES_DIR / "src02_03_algorithmic_features",
    "regression_models": FIGURES_DIR / "src02_04_regression_models",
    "classification_models": FIGURES_DIR / "src02_05_classification_models",
    "anomaly_detection": FIGURES_DIR / "src02_06_anomaly_detection",
    "model_selection": FIGURES_DIR / "src02_07_model_selection",
    "hyperparameter_optimization": (FIGURES_DIR / "src02_08_hyperparameter_optimization"),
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
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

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


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Safely divide two series while avoiding division by zero."""
    return numerator / denominator.replace(0, np.nan)


def rmse(y_true, y_pred) -> float:
    """Compute root mean squared error."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def save_bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    output_path: Path,
    color: str | None = None,
) -> None:
    """Save an interactive Plotly bar chart."""
    fig = px.bar(
        df,
        x=x,
        y=y,
        color=color,
        text=y,
        title=title,
        template="plotly_white",
    )

    fig.update_traces(textposition="outside")
    fig.update_layout(
        title_x=0.5,
        height=650,
        hovermode="x unified",
    )

    fig.write_html(str(output_path.with_suffix(".html")))


def save_horizontal_bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    output_path: Path,
    color: str | None = None,
) -> None:
    """Save an interactive horizontal Plotly bar chart."""
    fig = px.bar(
        df,
        x=x,
        y=y,
        color=color,
        orientation="h",
        text=x,
        title=title,
        template="plotly_white",
    )

    fig.update_traces(textposition="outside")
    fig.update_layout(
        title_x=0.5,
        height=max(650, len(df) * 35),
        hovermode="y unified",
        margin=dict(l=220, r=80, t=80, b=60),
    )

    fig.write_html(str(output_path.with_suffix(".html")))



# ==============================================================================
# Cross-Validation Helpers
# ==============================================================================

def get_regression_cv() -> KFold:
    """Create deterministic regression cross-validation folds."""

    return KFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=OPTIMIZATION_RANDOM_STATE,
    )


def get_classification_cv() -> StratifiedKFold:
    """Create deterministic stratified classification folds."""

    return StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=OPTIMIZATION_RANDOM_STATE,
    )




# ==============================================================================
# Part 5: Load Prepared Dataset
# ==============================================================================

def load_prepared_dataset() -> pd.DataFrame:
    print_section("STEP 1: LOAD PREPARED DATASET")

    print(
        "Purpose:\n"
        "Load the prepared EV charging analytical dataset created by "
        "01_data_preparation.py. This dataset contains merged charging session, "
        "charger, station, vehicle, and maintenance attributes.\n"
    )

    if not PREPARED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found: {PREPARED_DATA_PATH}\n"
            "Run this first:\n"
            "python src/01_data_preparation.py"
        )

    df = pd.read_csv(PREPARED_DATA_PATH)

    print(f"Dataset loaded from : {PREPARED_DATA_PATH}")
    print(f"Rows                : {df.shape[0]:,}")
    print(f"Columns             : {df.shape[1]:,}")

    required_targets = [
        REGRESSION_TARGET,
        CLASSIFICATION_TARGET,
    ]

    missing_targets = [
        target for target in required_targets
        if target not in df.columns
    ]

    if missing_targets:
        raise ValueError(
            f"Missing required target columns: {missing_targets}"
        )

    return df


# ==============================================================================
# Part 6: Basic Modeling Readiness Check
# ==============================================================================

def validate_modeling_readiness(df: pd.DataFrame) -> dict:
    print_section("STEP 2: MODELING READINESS CHECK")

    print(
        "Purpose:\n"
        "Confirm that the prepared dataset is suitable for multi-task machine "
        "learning. This project requires one regression target, one classification "
        "target, and enough records for train, validation, and test splitting.\n"
    )

    checks = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "regression_target": REGRESSION_TARGET,
        "classification_target": CLASSIFICATION_TARGET,
        "regression_target_available": REGRESSION_TARGET in df.columns,
        "classification_target_available": CLASSIFICATION_TARGET in df.columns,
        "regression_target_missing_count": int(df[REGRESSION_TARGET].isna().sum()),
        "classification_target_missing_count": int(df[CLASSIFICATION_TARGET].isna().sum()),
        "classification_positive_count": int(df[CLASSIFICATION_TARGET].sum()),
        "classification_positive_rate": round(float(df[CLASSIFICATION_TARGET].mean()), 4),
        "ready_for_modeling": True,
    }

    if checks["rows"] < 100:
        checks["ready_for_modeling"] = False

    if checks["regression_target_missing_count"] > 0:
        checks["ready_for_modeling"] = False

    if checks["classification_target_missing_count"] > 0:
        checks["ready_for_modeling"] = False

    if checks["classification_positive_count"] == 0:
        checks["ready_for_modeling"] = False

    save_json(
        checks,
        RESULT_FOLDERS["dataset_split"] / "modeling_readiness_check.json",
    )

    print(f"Rows                         : {checks['rows']:,}")
    print(f"Columns                      : {checks['columns']:,}")
    print(f"Regression target            : {REGRESSION_TARGET}")
    print(f"Classification target        : {CLASSIFICATION_TARGET}")
    print(f"Failure cases                : {checks['classification_positive_count']:,}")
    print(f"Failure rate                 : {checks['classification_positive_rate']:.2%}")
    print(f"Ready for modeling           : {checks['ready_for_modeling']}")

    if not checks["ready_for_modeling"]:
        raise ValueError(
            "Dataset failed modeling readiness checks. Review "
            "results/src02_01_dataset_split/modeling_readiness_check.json"
        )

    return checks


# ==============================================================================
# Part 7: Remove Non-Modeling Columns
# ==============================================================================

def separate_features_and_targets(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    print_section("STEP 3: SEPARATE FEATURES AND TARGETS")

    print(
        "Purpose:\n"
        "Separate model features from regression and classification targets. "
        "Identifier columns are preserved separately for traceability but excluded "
        "from model training.\n"
    )

    df = df.copy()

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
        if col in df.columns
    ]

    traceability_df = df[traceability_columns].copy()

    target_columns = [
        REGRESSION_TARGET,
        CLASSIFICATION_TARGET,
    ]

    leakage_or_identifier_columns = [
        col for col in traceability_columns + target_columns
        if col in df.columns
    ]

    X = df.drop(
        columns=leakage_or_identifier_columns,
        errors="ignore",
    )

    y_regression = df[REGRESSION_TARGET].copy()
    y_classification = df[CLASSIFICATION_TARGET].copy()

    separation_summary = {
        "feature_columns": int(X.shape[1]),
        "traceability_columns": traceability_columns,
        "excluded_columns": leakage_or_identifier_columns,
        "regression_target": REGRESSION_TARGET,
        "classification_target": CLASSIFICATION_TARGET,
        "regression_target_mean": round(float(y_regression.mean()), 4),
        "regression_target_median": round(float(y_regression.median()), 4),
        "classification_positive_rate": round(float(y_classification.mean()), 4),
    }

    save_json(
        separation_summary,
        RESULT_FOLDERS["dataset_split"] / "feature_target_separation_summary.json",
    )

    pd.DataFrame({
        "Feature": X.columns,
        "Data_Type": X.dtypes.astype(str).values,
        "Missing_Count": X.isna().sum().values,
        "Missing_Percentage": (X.isna().mean().values * 100).round(2),
    }).to_csv(
        RESULT_FOLDERS["dataset_split"] / "modeling_feature_dictionary.csv",
        index=False,
    )

    print(f"Modeling features      : {X.shape[1]:,}")
    print(f"Traceability columns   : {len(traceability_columns):,}")
    print(f"Regression target mean : {y_regression.mean():,.2f}")
    print(f"Failure rate           : {y_classification.mean():.2%}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src02_01_dataset_split/feature_target_separation_summary.json")
    print("results/src02_01_dataset_split/modeling_feature_dictionary.csv")

    return X, y_regression, y_classification, traceability_df


# ==============================================================================
# Part 8: Train / Validation / Test Split
# ==============================================================================

def split_datasets(
    X: pd.DataFrame,
    y_regression: pd.Series,
    y_classification: pd.Series,
    traceability_df: pd.DataFrame,
) -> dict:
    print_section("STEP 4: TRAIN / VALIDATION / TEST SPLIT")

    print(
        "Purpose:\n"
        "Create train, validation, and test datasets for regression, classification, "
        "and anomaly detection. The test set is held out for independent evaluation "
        "and is not used during model selection.\n"
    )

    split_frame = X.copy()
    split_frame[REGRESSION_TARGET] = y_regression
    split_frame[CLASSIFICATION_TARGET] = y_classification

    for col in traceability_df.columns:
        split_frame[col] = traceability_df[col].values

    train_valid_df, test_df = train_test_split(
        split_frame,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=split_frame[CLASSIFICATION_TARGET],
    )

    validation_relative_size = VALIDATION_SIZE / (1 - TEST_SIZE)

    train_df, valid_df = train_test_split(
        train_valid_df,
        test_size=validation_relative_size,
        random_state=RANDOM_STATE,
        stratify=train_valid_df[CLASSIFICATION_TARGET],
    )

    X_train = train_df[X.columns].copy()
    X_valid = valid_df[X.columns].copy()
    X_test = test_df[X.columns].copy()

    y_train_reg = train_df[REGRESSION_TARGET].copy()
    y_valid_reg = valid_df[REGRESSION_TARGET].copy()
    y_test_reg = test_df[REGRESSION_TARGET].copy()

    y_train_cls = train_df[CLASSIFICATION_TARGET].copy()
    y_valid_cls = valid_df[CLASSIFICATION_TARGET].copy()
    y_test_cls = test_df[CLASSIFICATION_TARGET].copy()

    trace_train = train_df[traceability_df.columns].copy()
    trace_valid = valid_df[traceability_df.columns].copy()
    trace_test = test_df[traceability_df.columns].copy()

    split_summary = pd.DataFrame({
        "Dataset": ["Train", "Validation", "Test"],
        "Rows": [len(X_train), len(X_valid), len(X_test)],
        "Failure_Rate": [
            y_train_cls.mean(),
            y_valid_cls.mean(),
            y_test_cls.mean(),
        ],
        "Average_Charging_Time_Minutes": [
            y_train_reg.mean(),
            y_valid_reg.mean(),
            y_test_reg.mean(),
        ],
    })

    split_summary["Failure_Rate"] = split_summary["Failure_Rate"].round(4)
    split_summary["Average_Charging_Time_Minutes"] = (
        split_summary["Average_Charging_Time_Minutes"].round(2)
    )

    split_summary.to_csv(
        RESULT_FOLDERS["dataset_split"] / "dataset_split_summary.csv",
        index=False,
    )

    fig = px.bar(
        split_summary,
        x="Dataset",
        y="Rows",
        text="Rows",
        title="Train, Validation, and Test Dataset Split",
        template="plotly_white",
    )

    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(
        title_x=0.5,
        height=600,
        showlegend=False,
        xaxis_title="Dataset Partition",
        yaxis_title="Number of Records",
    )

    fig.write_html(
        str(FIGURE_FOLDERS["dataset_split"] / "dataset_split_distribution.html")
    )

    fig_failure = px.bar(
        split_summary,
        x="Dataset",
        y="Failure_Rate",
        text="Failure_Rate",
        title="Failure Rate by Dataset Split",
        template="plotly_white",
    )

    fig_failure.update_traces(texttemplate="%{text:.2%}", textposition="outside")
    fig_failure.update_layout(
        title_x=0.5,
        height=600,
        showlegend=False,
        xaxis_title="Dataset Partition",
        yaxis_title="Charger Failure Rate",
    )

    fig_failure.write_html(
        str(FIGURE_FOLDERS["dataset_split"] / "failure_rate_by_split.html")
    )

    print(split_summary.to_string(index=False))

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src02_01_dataset_split/dataset_split_summary.csv")
    print("figures/src02_01_dataset_split/dataset_split_distribution.html")
    print("figures/src02_01_dataset_split/failure_rate_by_split.html")

    return {
        "X_train": X_train,
        "X_valid": X_valid,
        "X_test": X_test,
        "y_train_reg": y_train_reg,
        "y_valid_reg": y_valid_reg,
        "y_test_reg": y_test_reg,
        "y_train_cls": y_train_cls,
        "y_valid_cls": y_valid_cls,
        "y_test_cls": y_test_cls,
        "trace_train": trace_train,
        "trace_valid": trace_valid,
        "trace_test": trace_test,
    }


# ==============================================================================
# Part 9: Identify Feature Types
# ==============================================================================

def identify_feature_types(
    X_train: pd.DataFrame,
) -> dict:
    print_section("STEP 5: IDENTIFY FEATURE TYPES")

    print(
        "Purpose:\n"
        "Classify features into numeric and categorical groups for preprocessing. "
        "This step defines which features are imputed, scaled, and encoded in the "
        "modeling pipeline.\n"
    )

    numeric_features = X_train.select_dtypes(
        include=["int64", "int32", "float64", "float32", "bool"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    high_cardinality_features = [
        col for col in categorical_features
        if X_train[col].nunique(dropna=False) > 25
    ]

    feature_type_summary = {
        "numeric_feature_count": len(numeric_features),
        "categorical_feature_count": len(categorical_features),
        "high_cardinality_feature_count": len(high_cardinality_features),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "high_cardinality_features": high_cardinality_features,
    }

    save_json(
        feature_type_summary,
        RESULT_FOLDERS["preprocessing"] / "feature_type_summary.json",
    )

    feature_type_df = pd.DataFrame({
        "Feature_Type": [
            "Numeric",
            "Categorical",
            "High Cardinality Categorical",
        ],
        "Feature_Count": [
            len(numeric_features),
            len(categorical_features),
            len(high_cardinality_features),
        ],
    })

    feature_type_df.to_csv(
        RESULT_FOLDERS["preprocessing"] / "feature_type_summary.csv",
        index=False,
    )

    fig = px.bar(
        feature_type_df,
        x="Feature_Type",
        y="Feature_Count",
        text="Feature_Count",
        title="Modeling Feature Type Summary",
        template="plotly_white",
    )

    fig.update_traces(textposition="outside")
    fig.update_layout(
        title_x=0.5,
        height=600,
        showlegend=False,
        xaxis_title="Feature Type",
        yaxis_title="Number of Features",
    )

    fig.write_html(
        str(FIGURE_FOLDERS["dataset_split"] / "feature_type_summary.html")
    )

    print(f"Numeric features                 : {len(numeric_features):,}")
    print(f"Categorical features             : {len(categorical_features):,}")
    print(f"High-cardinality categorical     : {len(high_cardinality_features):,}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src02_04_preprocessing/feature_type_summary.json")
    print("results/src02_04_preprocessing/feature_type_summary.csv")
    print("figures/src02_01_dataset_split/feature_type_summary.html")

    return feature_type_summary



# ==============================================================================
# Part 10: Historical Behavioral Feature Engineering
# ==============================================================================

def create_historical_behavioral_features(
    split_data: dict,
) -> dict:
    print_section("STEP 6: HISTORICAL BEHAVIORAL FEATURE ENGINEERING")

    print(
        "Purpose:\n"
        "Create leakage-safe historical behavioral features using training data only. "
        "These features summarize charger, station, vehicle, city, charger type, and "
        "connector behavior, then map those learned statistics to validation and test "
        "sets without using future information.\n"
    )

    X_train = split_data["X_train"].copy()
    X_valid = split_data["X_valid"].copy()
    X_test = split_data["X_test"].copy()

    y_train_reg = split_data["y_train_reg"].copy()
    y_train_cls = split_data["y_train_cls"].copy()

    train_reference = X_train.copy()
    train_reference[REGRESSION_TARGET] = y_train_reg.values
    train_reference[CLASSIFICATION_TARGET] = y_train_cls.values

    created_features = []

    group_columns = [
        "Charger_ID",
        "Station_ID",
        "Vehicle_ID",
        "Station_City",
        "Charger_Type",
        "Connector_Type",
        "Vehicle_Brand",
        "Vehicle_Type",
        "Customer_Segment",
    ]

    group_columns = [
        col for col in group_columns
        if col in train_reference.columns
    ]

    numeric_behavior_columns = [
        "Energy_Delivered_kWh",
        "Charging_Power_kW",
        "Voltage_V",
        "Current_A",
        "Ambient_Temperature_C",
        "Queue_Length",
        "Grid_Load_Percent",
        "Revenue_USD",
        "Profit_USD",
        "Battery_Capacity_kWh",
        "Battery_Health_Percent",
        "Initial_SOC",
        "Target_SOC",
    ]

    numeric_behavior_columns = [
        col for col in numeric_behavior_columns
        if col in train_reference.columns
        and pd.api.types.is_numeric_dtype(train_reference[col])
    ]

    for group_col in group_columns:
        print_subsection(f"Historical Features by {group_col}")

        aggregation_dict = {
            REGRESSION_TARGET: ["mean", "median", "std", "count"],
            CLASSIFICATION_TARGET: ["mean", "sum"],
        }

        for numeric_col in numeric_behavior_columns:
            aggregation_dict[numeric_col] = ["mean", "median", "std"]

        history_table = (
            train_reference
            .groupby(group_col)
            .agg(aggregation_dict)
        )

        history_table.columns = [
            f"HIST_{group_col}_{source_col}_{stat}"
            for source_col, stat in history_table.columns
        ]

        history_table = history_table.reset_index()

        new_cols = [
            col for col in history_table.columns
            if col != group_col
        ]

        created_features.extend(new_cols)

        for dataset_name, frame in [
            ("train", X_train),
            ("valid", X_valid),
            ("test", X_test),
        ]:
            merged = frame.merge(
                history_table,
                on=group_col,
                how="left",
            )

            if dataset_name == "train":
                X_train = merged
            elif dataset_name == "valid":
                X_valid = merged
            else:
                X_test = merged

    # --------------------------------------------------------------------------
    # Fill missing historical values using training-derived global values.
    # This happens when validation/test contain categories unseen in training.
    # --------------------------------------------------------------------------
    print_subsection("Fill Unseen Category Historical Values")

    created_features = sorted(list(set(created_features)))

    for col in created_features:
        if col in X_train.columns:
            fallback_value = X_train[col].median()

            X_train[col] = X_train[col].fillna(fallback_value)
            X_valid[col] = X_valid[col].fillna(fallback_value)
            X_test[col] = X_test[col].fillna(fallback_value)

    historical_summary = {
        "method": "Leakage-safe historical behavioral feature engineering",
        "created_feature_count": len(created_features),
        "created_features": created_features,
        "grouping_columns_used": group_columns,
        "numeric_behavior_columns_used": numeric_behavior_columns,
        "important_note": (
            "Historical statistics were learned from the training set only and "
            "mapped to validation and test sets to avoid data leakage."
        ),
    }

    save_json(
        historical_summary,
        RESULT_FOLDERS["historical_features"] / "historical_feature_summary.json",
    )

    pd.DataFrame({
        "Created_Historical_Feature": created_features,
    }).to_csv(
        RESULT_FOLDERS["historical_features"] / "historical_feature_names.csv",
        index=False,
    )

    feature_count_df = pd.DataFrame({
        "Feature_Set": [
            "Before Historical Features",
            "After Historical Features",
        ],
        "Feature_Count": [
            split_data["X_train"].shape[1],
            X_train.shape[1],
        ],
    })

    feature_count_df.to_csv(
        RESULT_FOLDERS["historical_features"] / "historical_feature_count_summary.csv",
        index=False,
    )

    fig = px.bar(
        feature_count_df,
        x="Feature_Set",
        y="Feature_Count",
        text="Feature_Count",
        title="Feature Count Before and After Historical Behavioral Features",
        template="plotly_white",
    )

    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(
        title_x=0.5,
        height=600,
        showlegend=False,
        xaxis_title="Feature Set",
        yaxis_title="Feature Count",
    )

    fig.write_html(
        str(FIGURE_FOLDERS["historical_features"] / "historical_feature_count.html")
    )

    split_data["X_train"] = X_train
    split_data["X_valid"] = X_valid
    split_data["X_test"] = X_test

    print(f"Historical features created : {len(created_features):,}")
    print(f"Train columns before        : {feature_count_df.iloc[0]['Feature_Count']:,}")
    print(f"Train columns after         : {feature_count_df.iloc[1]['Feature_Count']:,}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src02_02_historical_features/historical_feature_summary.json")
    print("results/src02_02_historical_features/historical_feature_names.csv")
    print("figures/src02_02_historical_features/historical_feature_count.html")

    return split_data


# ==============================================================================
# Part 11: Algorithmic Feature Engineering
# ==============================================================================

def create_algorithmic_features(
    split_data: dict,
) -> dict:
    print_section("STEP 7: ALGORITHMIC FEATURE ENGINEERING")

    print(
        "Purpose:\n"
        "Create leakage-safe algorithmic features using training-derived rules. "
        "This layer adds log transforms, squared terms, percentile ranks, frequency "
        "encodings, ratios, and interaction variables to complement domain and "
        "historical behavioral features.\n"
    )

    X_train = split_data["X_train"].copy()
    X_valid = split_data["X_valid"].copy()
    X_test = split_data["X_test"].copy()

    created_features = []

    # --------------------------------------------------------------------------
    # 1. Numeric transformation features
    # --------------------------------------------------------------------------
    print_subsection("1. Numeric Transform Features")

    numeric_candidates = [
        "Energy_Delivered_kWh",
        "Charging_Power_kW",
        "Voltage_V",
        "Current_A",
        "Ambient_Temperature_C",
        "Queue_Length",
        "Grid_Load_Percent",
        "Revenue_USD",
        "Profit_USD",
        "Battery_Capacity_kWh",
        "Battery_Health_Percent",
        "Initial_SOC",
        "Target_SOC",
        "Maintenance_Total_Downtime_Hours",
        "Maintenance_Total_Repair_Cost_USD",
        "Maintenance_Record_Count",
    ]

    numeric_candidates = [
        col for col in numeric_candidates
        if col in X_train.columns
        and pd.api.types.is_numeric_dtype(X_train[col])
    ]

    for col in numeric_candidates:
        for frame in [X_train, X_valid, X_test]:
            safe_values = frame[col].clip(lower=0)
            frame[f"ALG_Log_{col}"] = np.log1p(safe_values).round(5)
            frame[f"ALG_Squared_{col}"] = np.square(frame[col].fillna(0)).round(5)

        created_features.extend([
            f"ALG_Log_{col}",
            f"ALG_Squared_{col}",
        ])

    # --------------------------------------------------------------------------
    # 2. Training-based percentile ranks
    # --------------------------------------------------------------------------
    print_subsection("2. Training-Based Percentile Features")

    for col in numeric_candidates:
        train_values = X_train[col].dropna().sort_values().values

        if len(train_values) == 0:
            continue

        fallback_value = float(np.nanmedian(train_values))

        def percentile_rank(series: pd.Series) -> pd.Series:
            filled = series.fillna(fallback_value)
            return pd.Series(
                np.searchsorted(train_values, filled, side="right") / len(train_values),
                index=series.index,
            ).round(5)

        for frame in [X_train, X_valid, X_test]:
            frame[f"ALG_Percentile_{col}"] = percentile_rank(frame[col])

        created_features.append(f"ALG_Percentile_{col}")

    # --------------------------------------------------------------------------
    # 3. Training-based categorical frequency encoding
    # --------------------------------------------------------------------------
    print_subsection("3. Frequency Encoding Features")

    categorical_candidates = [
        "Station_City",
        "Station_Province",
        "Charger_Type",
        "Connector_Type",
        "Vehicle_Brand",
        "Vehicle_Model",
        "Vehicle_Type",
        "Customer_Segment",
        "Manufacturer",
        "Cooling_System",
        "Operational_Status",
        "Predictive_Maintenance_Risk",
    ]

    categorical_candidates = [
        col for col in categorical_candidates
        if col in X_train.columns
    ]

    for col in categorical_candidates:
        frequency_map = X_train[col].value_counts(normalize=True, dropna=False)

        for frame in [X_train, X_valid, X_test]:
            frame[f"ALG_Frequency_{col}"] = (
                frame[col]
                .map(frequency_map)
                .fillna(0)
                .round(5)
            )

        created_features.append(f"ALG_Frequency_{col}")

    # --------------------------------------------------------------------------
    # 4. EV charging ratio features
    # --------------------------------------------------------------------------
    print_subsection("4. Ratio Features")

    ratio_specs = [
        (
            "Energy_Delivered_kWh",
            "Battery_Capacity_kWh",
            "ALG_Energy_to_Battery_Capacity_Ratio",
        ),
        (
            "Charging_Power_kW",
            "Maximum_Power_kW",
            "ALG_Power_to_Maximum_Power_Ratio",
        ),
        (
            "Revenue_USD",
            "Energy_Delivered_kWh",
            "ALG_Revenue_per_kWh",
        ),
        (
            "Profit_USD",
            "Revenue_USD",
            "ALG_Profit_to_Revenue_Ratio",
        ),
        (
            "Queue_Length",
            "Available_Chargers",
            "ALG_Queue_to_Available_Charger_Ratio",
        ),
        (
            "Maintenance_Total_Downtime_Hours",
            "Total_Lifetime_Sessions",
            "ALG_Downtime_per_Lifetime_Session",
        ),
    ]

    for numerator, denominator, new_col in ratio_specs:
        if {numerator, denominator}.issubset(X_train.columns):
            for frame in [X_train, X_valid, X_test]:
                frame[new_col] = (
                    frame[numerator].fillna(0)
                    / frame[denominator].replace(0, np.nan)
                ).replace([np.inf, -np.inf], np.nan).round(5)

            created_features.append(new_col)

    # --------------------------------------------------------------------------
    # 5. EV charging interaction features
    # --------------------------------------------------------------------------
    print_subsection("5. Interaction Features")

    interaction_specs = [
        (
            "Ambient_Temperature_C",
            "Charging_Power_kW",
            "ALG_Temperature_x_Charging_Power",
        ),
        (
            "Grid_Load_Percent",
            "Charging_Power_kW",
            "ALG_Grid_Load_x_Charging_Power",
        ),
        (
            "Queue_Length",
            "Station_Utilization_Percent",
            "ALG_Queue_x_Station_Utilization",
        ),
        (
            "Battery_Health_Percent",
            "Charging_Power_kW",
            "ALG_Battery_Health_x_Charging_Power",
        ),
        (
            "Maintenance_Record_Count",
            "Maintenance_Total_Downtime_Hours",
            "ALG_Maintenance_Count_x_Downtime",
        ),
        (
            "Connector_Wear_Percent",
            "Contact_Resistance_mOhm",
            "ALG_Connector_Wear_x_Contact_Resistance",
        ),
    ]

    for col_a, col_b, new_col in interaction_specs:
        if {col_a, col_b}.issubset(X_train.columns):
            for frame in [X_train, X_valid, X_test]:
                frame[new_col] = (
                    frame[col_a].fillna(0) * frame[col_b].fillna(0)
                ).round(5)

            created_features.append(new_col)

    # --------------------------------------------------------------------------
    # 6. Align datasets
    # --------------------------------------------------------------------------
    print_subsection("6. Align Train, Validation, and Test Columns")

    X_train, X_valid = X_train.align(
        X_valid,
        join="left",
        axis=1,
        fill_value=np.nan,
    )

    X_train, X_test = X_train.align(
        X_test,
        join="left",
        axis=1,
        fill_value=np.nan,
    )

    X_valid = X_valid[X_train.columns]
    X_test = X_test[X_train.columns]

    created_features = sorted(list(set(created_features)))

    algorithmic_summary = {
        "method": "Leakage-safe algorithmic feature engineering",
        "created_feature_count": len(created_features),
        "created_features": created_features,
        "important_note": (
            "Percentile ranks and frequency encodings were derived from training "
            "data only and mapped to validation and test sets."
        ),
    }

    save_json(
        algorithmic_summary,
        RESULT_FOLDERS["algorithmic_features"] / "algorithmic_feature_summary.json",
    )

    pd.DataFrame({
        "Created_Algorithmic_Feature": created_features,
    }).to_csv(
        RESULT_FOLDERS["algorithmic_features"] / "algorithmic_feature_names.csv",
        index=False,
    )

    feature_count_df = pd.DataFrame({
        "Feature_Set": [
            "Before Algorithmic Features",
            "After Algorithmic Features",
        ],
        "Feature_Count": [
            split_data["X_train"].shape[1],
            X_train.shape[1],
        ],
    })

    feature_count_df.to_csv(
        RESULT_FOLDERS["algorithmic_features"] / "algorithmic_feature_count_summary.csv",
        index=False,
    )

    fig = px.bar(
        feature_count_df,
        x="Feature_Set",
        y="Feature_Count",
        text="Feature_Count",
        title="Feature Count Before and After Algorithmic Feature Engineering",
        template="plotly_white",
    )

    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(
        title_x=0.5,
        height=600,
        showlegend=False,
        xaxis_title="Feature Set",
        yaxis_title="Feature Count",
    )

    fig.write_html(
        str(FIGURE_FOLDERS["algorithmic_features"] / "algorithmic_feature_count.html")
    )

    split_data["X_train"] = X_train
    split_data["X_valid"] = X_valid
    split_data["X_test"] = X_test

    print(f"Algorithmic features created : {len(created_features):,}")
    print(f"Train columns before         : {feature_count_df.iloc[0]['Feature_Count']:,}")
    print(f"Train columns after          : {feature_count_df.iloc[1]['Feature_Count']:,}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src02_03_algorithmic_features/algorithmic_feature_summary.json")
    print("results/src02_03_algorithmic_features/algorithmic_feature_names.csv")
    print("figures/src02_03_algorithmic_features/algorithmic_feature_count.html")

    return split_data


# ==============================================================================
# Part 12: Build Preprocessing Pipeline
# ==============================================================================

def build_preprocessor(
    X_train: pd.DataFrame,
) -> tuple[ColumnTransformer, dict]:
    print_section("STEP 8: BUILD PREPROCESSING PIPELINE")

    print(
        "Purpose:\n"
        "Create a reusable preprocessing pipeline for numeric and categorical "
        "features. Numeric features are imputed and scaled. Categorical features "
        "are imputed and one-hot encoded. The pipeline is fit only on training data "
        "inside each model pipeline to prevent leakage.\n"
    )

    numeric_features = X_train.select_dtypes(
        include=["int64", "int32", "float64", "float32", "bool"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    preprocessing_summary = {
        "numeric_feature_count": len(numeric_features),
        "categorical_feature_count": len(categorical_features),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "numeric_strategy": "Median imputation + RobustScaler",
        "categorical_strategy": "Most frequent imputation + OneHotEncoder",
    }

    save_json(
        preprocessing_summary,
        RESULT_FOLDERS["preprocessing"] / "preprocessing_summary.json",
    )

    feature_type_df = pd.DataFrame({
        "Feature_Type": ["Numeric", "Categorical"],
        "Feature_Count": [len(numeric_features), len(categorical_features)],
    })

    feature_type_df.to_csv(
        RESULT_FOLDERS["preprocessing"] / "preprocessing_feature_type_summary.csv",
        index=False,
    )

    fig = px.bar(
        feature_type_df,
        x="Feature_Type",
        y="Feature_Count",
        text="Feature_Count",
        title="Preprocessing Feature Type Summary",
        template="plotly_white",
    )

    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(
        title_x=0.5,
        height=600,
        showlegend=False,
        xaxis_title="Feature Type",
        yaxis_title="Feature Count",
    )

    fig.write_html(
        str(FIGURE_FOLDERS["model_selection"] / "preprocessing_feature_type_summary.html")
    )

    print(f"Numeric features     : {len(numeric_features):,}")
    print(f"Categorical features : {len(categorical_features):,}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src02_04_preprocessing/preprocessing_summary.json")
    print("results/src02_04_preprocessing/preprocessing_feature_type_summary.csv")

    return preprocessor, preprocessing_summary


# ==============================================================================
# Part 13: Define Regression Models
# ==============================================================================

def define_regression_models() -> dict:
    print_section("STEP 9: DEFINE REGRESSION MODELS")

    print(
        "Purpose:\n"
        "Define candidate regression models for predicting charging time. The goal "
        "is to compare linear models, tree ensembles, gradient boosting models, and "
        "a neural network benchmark under the same preprocessing workflow.\n"
    )

    models = {
        "Linear Regression": LinearRegression(),

        "ElasticNet": ElasticNet(
            alpha=0.05,
            l1_ratio=0.5,
            random_state=RANDOM_STATE,
            max_iter=5000,
        ),

        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=14,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Extra Trees Regressor": ExtraTreesRegressor(
            n_estimators=200,
            max_depth=14,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),

        "Neural Network Regressor": MLPRegressor(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=0.0005,
            learning_rate_init=0.001,
            max_iter=300,
            early_stopping=True,
            random_state=RANDOM_STATE,
        ),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost Regressor"] = XGBRegressor(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    if LIGHTGBM_AVAILABLE:
        models["LightGBM Regressor"] = LGBMRegressor(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=5,
            num_leaves=31,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )

    if CATBOOST_AVAILABLE:
        models["CatBoost Regressor"] = CatBoostRegressor(
            iterations=250,
            learning_rate=0.05,
            depth=5,
            loss_function="RMSE",
            random_state=RANDOM_STATE,
            verbose=False,
        )

    model_summary = pd.DataFrame({
        "Model": list(models.keys()),
        "Task": "Regression",
        "Purpose": "Predict Charging_Time_Minutes",
    })

    model_summary.to_csv(
        RESULT_FOLDERS["regression_models"] / "regression_candidate_models.csv",
        index=False,
    )

    print("Regression models defined:")
    for model_name in models:
        print(f"- {model_name}")

    return models


# ==============================================================================
# Part 14: Evaluate Regression Predictions
# ==============================================================================

def evaluate_regression_predictions(
    model_name: str,
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    model_rmse = rmse(y_true, y_pred)
    r2 = float(r2_score(y_true, y_pred))

    mape = float(
        np.mean(
            np.abs((y_true - y_pred) / y_true.replace(0, np.nan))
        ) * 100
    )

    business_score = (
        (1 / (1 + model_rmse)) * 0.40
        + (1 / (1 + mae)) * 0.30
        + max(r2, 0) * 0.30
    )

    return {
        "Model": model_name,
        "MAE": round(mae, 4),
        "RMSE": round(model_rmse, 4),
        "MAPE": round(mape, 4),
        "R2": round(r2, 4),
        "Regression_Business_Score": round(float(business_score), 6),
    }


# ==============================================================================
# Part 15: Train Regression Models
# ==============================================================================

def train_regression_models(
    split_data: dict,
    preprocessor: ColumnTransformer,
    regression_models: dict,
) -> tuple[pd.DataFrame, dict]:
    print_section("STEP 10: TRAIN REGRESSION MODELS")

    print(
        "Purpose:\n"
        "Train and evaluate regression models for charging time prediction using the "
        "validation set. The best model will be selected based on a business-oriented "
        "score that rewards low RMSE, low MAE, and high R².\n"
    )

    X_train = split_data["X_train"]
    X_valid = split_data["X_valid"]
    y_train = split_data["y_train_reg"]
    y_valid = split_data["y_valid_reg"]

    results = []
    pipelines = {}

    for model_name, model in regression_models.items():
        print_subsection(f"Training {model_name}")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        try:
            pipeline.fit(X_train, y_train)
            valid_pred = pipeline.predict(X_valid)

            metrics = evaluate_regression_predictions(
                model_name=model_name,
                y_true=y_valid,
                y_pred=valid_pred,
            )

            metrics["Status"] = "Success"
            metrics["Error_Message"] = ""

            pipelines[model_name] = pipeline
            results.append(metrics)

            print(
                f"RMSE: {metrics['RMSE']:.4f} | "
                f"MAE: {metrics['MAE']:.4f} | "
                f"R²: {metrics['R2']:.4f} | "
                f"Business Score: {metrics['Regression_Business_Score']:.6f}"
            )

        except Exception as error:
            results.append({
                "Model": model_name,
                "MAE": np.nan,
                "RMSE": np.nan,
                "MAPE": np.nan,
                "R2": np.nan,
                "Regression_Business_Score": np.nan,
                "Status": "Failed",
                "Error_Message": str(error),
            })

            print(f"Model failed: {error}")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "Regression_Business_Score",
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)

    results_df["Rank"] = range(1, len(results_df) + 1)

    results_df.to_csv(
        RESULT_FOLDERS["regression_models"] / "regression_model_comparison.csv",
        index=False,
    )

    if not results_df.empty:
        fig = px.bar(
            results_df,
            x="Model",
            y="Regression_Business_Score",
            text="Regression_Business_Score",
            title="Regression Model Comparison by Business Score",
            template="plotly_white",
        )

        fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig.update_layout(
            title_x=0.5,
            height=700,
            xaxis_title="Regression Model",
            yaxis_title="Business Score",
            showlegend=False,
        )

        fig.write_html(
            str(FIGURE_FOLDERS["regression_models"] / "regression_model_comparison.html")
        )

        metric_long = results_df.melt(
            id_vars=["Model"],
            value_vars=["MAE", "RMSE", "MAPE", "R2"],
            var_name="Metric",
            value_name="Value",
        )

        fig_metrics = px.bar(
            metric_long,
            x="Model",
            y="Value",
            color="Metric",
            barmode="group",
            title="Regression Model Metric Comparison",
            template="plotly_white",
        )

        fig_metrics.update_layout(
            title_x=0.5,
            height=750,
            xaxis_title="Regression Model",
            yaxis_title="Metric Value",
            legend_title_text="Metric",
        )

        fig_metrics.write_html(
            str(FIGURE_FOLDERS["regression_models"] / "regression_metric_comparison.html")
        )

    print("\nTop regression models:")
    print(results_df.head(5).to_string(index=False))

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src02_05_regression_models/regression_model_comparison.csv")
    print("figures/src02_04_regression_models/regression_model_comparison.html")
    print("figures/src02_04_regression_models/regression_metric_comparison.html")

    return results_df, pipelines


# ==============================================================================
# Part 16: Define Classification Models
# ==============================================================================

def define_classification_models() -> dict:
    print_section("STEP 11: DEFINE CLASSIFICATION MODELS")

    print(
        "Purpose:\n"
        "Define candidate classification models for predicting charger failure. "
        "The project compares linear models, ensemble models, gradient boosting "
        "models, and a neural network benchmark using the same preprocessing workflow.\n"
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=250,
            max_depth=14,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Extra Trees Classifier": ExtraTreesClassifier(
            n_estimators=250,
            max_depth=14,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Gradient Boosting Classifier": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),

        "Neural Network Classifier": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=0.0005,
            learning_rate_init=0.001,
            max_iter=300,
            early_stopping=True,
            random_state=RANDOM_STATE,
        ),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost Classifier"] = XGBClassifier(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    if LIGHTGBM_AVAILABLE:
        models["LightGBM Classifier"] = LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=5,
            num_leaves=31,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )

    if CATBOOST_AVAILABLE:
        models["CatBoost Classifier"] = CatBoostClassifier(
            iterations=250,
            learning_rate=0.05,
            depth=5,
            loss_function="Logloss",
            auto_class_weights="Balanced",
            random_state=RANDOM_STATE,
            verbose=False,
        )

    model_summary = pd.DataFrame({
        "Model": list(models.keys()),
        "Task": "Classification",
        "Purpose": "Predict Charger_Failure",
    })

    model_summary.to_csv(
        RESULT_FOLDERS["classification_models"] / "classification_candidate_models.csv",
        index=False,
    )

    print("Classification models defined:")
    for model_name in models:
        print(f"- {model_name}")

    return models


# ==============================================================================
# Part 17: Evaluate Classification Predictions
# ==============================================================================

def evaluate_classification_predictions(
    model_name: str,
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict:
    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        roc_auc = np.nan

    try:
        pr_auc = float(average_precision_score(y_true, y_prob))
    except Exception:
        pr_auc = np.nan

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    business_score = (
        recall * 0.35
        + pr_auc * 0.25
        + f1 * 0.20
        + precision * 0.10
        + roc_auc * 0.10
    )

    return {
        "Model": model_name,
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1_Score": round(f1, 4),
        "ROC_AUC": round(roc_auc, 4),
        "PR_AUC": round(pr_auc, 4),
        "True_Negative": int(tn),
        "False_Positive": int(fp),
        "False_Negative": int(fn),
        "True_Positive": int(tp),
        "Classification_Business_Score": round(float(business_score), 6),
    }


# ==============================================================================
# Part 18: Train Classification Models
# ==============================================================================

def train_classification_models(
    split_data: dict,
    preprocessor: ColumnTransformer,
    classification_models: dict,
) -> tuple[pd.DataFrame, dict]:
    print_section("STEP 12: TRAIN CLASSIFICATION MODELS")

    print(
        "Purpose:\n"
        "Train and evaluate charger failure classification models on the validation "
        "set. The final model is selected using a business score that prioritizes "
        "Recall and PR-AUC while still considering Precision, F1, and ROC-AUC.\n"
    )

    X_train = split_data["X_train"]
    X_valid = split_data["X_valid"]
    y_train = split_data["y_train_cls"]
    y_valid = split_data["y_valid_cls"]

    results = []
    pipelines = {}

    for model_name, model in classification_models.items():
        print_subsection(f"Training {model_name}")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        try:
            pipeline.fit(X_train, y_train)

            valid_pred = pipeline.predict(X_valid)

            if hasattr(pipeline, "predict_proba"):
                valid_prob = pipeline.predict_proba(X_valid)[:, 1]
            else:
                valid_prob = valid_pred

            metrics = evaluate_classification_predictions(
                model_name=model_name,
                y_true=y_valid,
                y_pred=valid_pred,
                y_prob=valid_prob,
            )

            metrics["Status"] = "Success"
            metrics["Error_Message"] = ""

            pipelines[model_name] = pipeline
            results.append(metrics)

            print(
                f"Recall: {metrics['Recall']:.4f} | "
                f"Precision: {metrics['Precision']:.4f} | "
                f"PR-AUC: {metrics['PR_AUC']:.4f} | "
                f"Business Score: {metrics['Classification_Business_Score']:.6f}"
            )

        except Exception as error:
            results.append({
                "Model": model_name,
                "Accuracy": np.nan,
                "Precision": np.nan,
                "Recall": np.nan,
                "F1_Score": np.nan,
                "ROC_AUC": np.nan,
                "PR_AUC": np.nan,
                "True_Negative": np.nan,
                "False_Positive": np.nan,
                "False_Negative": np.nan,
                "True_Positive": np.nan,
                "Classification_Business_Score": np.nan,
                "Status": "Failed",
                "Error_Message": str(error),
            })

            print(f"Model failed: {error}")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "Classification_Business_Score",
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)

    results_df["Rank"] = range(1, len(results_df) + 1)

    results_df.to_csv(
        RESULT_FOLDERS["classification_models"] / "classification_model_comparison.csv",
        index=False,
    )

    if not results_df.empty:
        fig = px.bar(
            results_df,
            x="Model",
            y="Classification_Business_Score",
            text="Classification_Business_Score",
            title="Classification Model Comparison by Business Score",
            template="plotly_white",
        )

        fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig.update_layout(
            title_x=0.5,
            height=700,
            xaxis_title="Classification Model",
            yaxis_title="Business Score",
            showlegend=False,
        )

        fig.write_html(
            str(
                FIGURE_FOLDERS["classification_models"]
                / "classification_model_comparison.html"
            )
        )

        metric_long = results_df.melt(
            id_vars=["Model"],
            value_vars=[
                "Precision",
                "Recall",
                "F1_Score",
                "ROC_AUC",
                "PR_AUC",
            ],
            var_name="Metric",
            value_name="Value",
        )

        fig_metrics = px.bar(
            metric_long,
            x="Model",
            y="Value",
            color="Metric",
            barmode="group",
            title="Classification Model Metric Comparison",
            template="plotly_white",
        )

        fig_metrics.update_layout(
            title_x=0.5,
            height=750,
            xaxis_title="Classification Model",
            yaxis_title="Metric Value",
            legend_title_text="Metric",
        )

        fig_metrics.write_html(
            str(
                FIGURE_FOLDERS["classification_models"]
                / "classification_metric_comparison.html"
            )
        )

    print("\nTop classification models:")
    print(results_df.head(5).to_string(index=False))

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src02_06_classification_models/classification_model_comparison.csv")
    print("figures/src02_05_classification_models/classification_model_comparison.html")
    print("figures/src02_05_classification_models/classification_metric_comparison.html")

    return results_df, pipelines


# ==============================================================================
# Part 19: Hyperparameter Search Spaces
# ==============================================================================

# Grid Search Space
def get_regression_grid_search_space(model_name: str) -> dict:
    """Return a compact parameter grid for regression GridSearchCV."""

    spaces = {
        "Random Forest Regressor": {
            "model__n_estimators": [150, 300],
            "model__max_depth": [8, 14, None],
            "model__min_samples_leaf": [2, 5],
            "model__max_features": ["sqrt", 0.8],
        },

        "Extra Trees Regressor": {
            "model__n_estimators": [150, 300],
            "model__max_depth": [8, 14, None],
            "model__min_samples_leaf": [2, 5],
            "model__max_features": ["sqrt", 0.8],
        },

        "Gradient Boosting Regressor": {
            "model__n_estimators": [100, 250],
            "model__learning_rate": [0.03, 0.08],
            "model__max_depth": [2, 4],
            "model__min_samples_leaf": [3, 8],
        },

        "XGBoost Regressor": {
            "model__n_estimators": [150, 350],
            "model__learning_rate": [0.03, 0.08],
            "model__max_depth": [3, 6],
            "model__subsample": [0.75, 1.0],
        },

        "LightGBM Regressor": {
            "model__n_estimators": [150, 350],
            "model__learning_rate": [0.03, 0.08],
            "model__max_depth": [4, 8],
            "model__num_leaves": [20, 40],
        },

        "CatBoost Regressor": {
            "model__iterations": [150, 350],
            "model__learning_rate": [0.03, 0.08],
            "model__depth": [4, 7],
            "model__l2_leaf_reg": [3, 7],
        },
    }

    return spaces.get(model_name, {})


def get_classification_grid_search_space(model_name: str) -> dict:
    """Return a compact parameter grid for classification GridSearchCV."""

    spaces = {
        "Logistic Regression": {
            "model__C": [0.1, 1.0, 10.0],
            "model__solver": ["liblinear", "lbfgs"],
        },

        "Random Forest Classifier": {
            "model__n_estimators": [150, 300],
            "model__max_depth": [8, 14, None],
            "model__min_samples_leaf": [2, 5],
            "model__max_features": ["sqrt", 0.8],
        },

        "Extra Trees Classifier": {
            "model__n_estimators": [150, 300],
            "model__max_depth": [8, 14, None],
            "model__min_samples_leaf": [2, 5],
            "model__max_features": ["sqrt", 0.8],
        },

        "Gradient Boosting Classifier": {
            "model__n_estimators": [100, 250],
            "model__learning_rate": [0.03, 0.08],
            "model__max_depth": [2, 4],
            "model__min_samples_leaf": [3, 8],
        },

        "XGBoost Classifier": {
            "model__n_estimators": [150, 350],
            "model__learning_rate": [0.03, 0.08],
            "model__max_depth": [3, 6],
            "model__subsample": [0.75, 1.0],
        },

        "LightGBM Classifier": {
            "model__n_estimators": [150, 350],
            "model__learning_rate": [0.03, 0.08],
            "model__max_depth": [4, 8],
            "model__num_leaves": [20, 40],
        },

        "CatBoost Classifier": {
            "model__iterations": [150, 350],
            "model__learning_rate": [0.03, 0.08],
            "model__depth": [4, 7],
            "model__l2_leaf_reg": [3, 7],
        },
    }

    return spaces.get(model_name, {})


# Random Search Space:
def get_regression_random_search_space(model_name: str) -> dict:
    """Return parameter distributions for regression RandomizedSearchCV."""

    spaces = {
        "Random Forest Regressor": {
            "model__n_estimators": randint(100, 700),
            "model__max_depth": randint(5, 25),
            "model__min_samples_leaf": randint(1, 10),
            "model__max_features": ["sqrt", "log2", 0.7, 1.0],
        },

        "Extra Trees Regressor": {
            "model__n_estimators": randint(100, 700),
            "model__max_depth": randint(5, 25),
            "model__min_samples_leaf": randint(1, 10),
            "model__max_features": ["sqrt", "log2", 0.7, 1.0],
        },

        "Gradient Boosting Regressor": {
            "model__n_estimators": randint(100, 500),
            "model__learning_rate": loguniform(0.01, 0.20),
            "model__max_depth": randint(2, 7),
            "model__min_samples_leaf": randint(2, 15),
        },

        "XGBoost Regressor": {
            "model__n_estimators": randint(100, 600),
            "model__learning_rate": loguniform(0.01, 0.20),
            "model__max_depth": randint(3, 10),
            "model__subsample": uniform(0.65, 0.35),
            "model__colsample_bytree": uniform(0.65, 0.35),
        },

        "LightGBM Regressor": {
            "model__n_estimators": randint(100, 600),
            "model__learning_rate": loguniform(0.01, 0.20),
            "model__max_depth": randint(3, 12),
            "model__num_leaves": randint(15, 80),
        },

        "CatBoost Regressor": {
            "model__iterations": randint(100, 600),
            "model__learning_rate": loguniform(0.01, 0.20),
            "model__depth": randint(3, 10),
            "model__l2_leaf_reg": loguniform(1.0, 15.0),
        },
    }

    return spaces.get(model_name, {})


def get_classification_random_search_space(model_name: str) -> dict:
    """Return parameter distributions for classification RandomizedSearchCV."""

    spaces = {
        "Logistic Regression": {
            "model__C": loguniform(0.01, 20.0),
            "model__solver": ["liblinear", "lbfgs"],
        },

        "Random Forest Classifier": {
            "model__n_estimators": randint(100, 700),
            "model__max_depth": randint(5, 25),
            "model__min_samples_leaf": randint(1, 10),
            "model__max_features": ["sqrt", "log2", 0.7, 1.0],
        },

        "Extra Trees Classifier": {
            "model__n_estimators": randint(100, 700),
            "model__max_depth": randint(5, 25),
            "model__min_samples_leaf": randint(1, 10),
            "model__max_features": ["sqrt", "log2", 0.7, 1.0],
        },

        "Gradient Boosting Classifier": {
            "model__n_estimators": randint(100, 500),
            "model__learning_rate": loguniform(0.01, 0.20),
            "model__max_depth": randint(2, 7),
            "model__min_samples_leaf": randint(2, 15),
        },

        "XGBoost Classifier": {
            "model__n_estimators": randint(100, 600),
            "model__learning_rate": loguniform(0.01, 0.20),
            "model__max_depth": randint(3, 10),
            "model__subsample": uniform(0.65, 0.35),
            "model__colsample_bytree": uniform(0.65, 0.35),
        },

        "LightGBM Classifier": {
            "model__n_estimators": randint(100, 600),
            "model__learning_rate": loguniform(0.01, 0.20),
            "model__max_depth": randint(3, 12),
            "model__num_leaves": randint(15, 80),
        },

        "CatBoost Classifier": {
            "model__iterations": randint(100, 600),
            "model__learning_rate": loguniform(0.01, 0.20),
            "model__depth": randint(3, 10),
            "model__l2_leaf_reg": loguniform(1.0, 15.0),
        },
    }

    return spaces.get(model_name, {})


# ==============================================================================
# GridSearchCV Optimization
# ==============================================================================

def run_grid_search(
    task: str,
    model_name: str,
    baseline_pipeline: Pipeline,
    split_data: dict,
) -> dict:
    """Run GridSearchCV for one regression or classification model."""

    print_subsection(f"GridSearchCV — {task} — {model_name}")

    start = time.perf_counter()

    if task == "Regression":
        parameter_space = get_regression_grid_search_space(model_name)
        X_train = split_data["X_train"]
        y_train = split_data["y_train_reg"]
        X_valid = split_data["X_valid"]
        y_valid = split_data["y_valid_reg"]
        scoring = "neg_root_mean_squared_error"
        cv = get_regression_cv()

    else:
        parameter_space = get_classification_grid_search_space(model_name)
        X_train = split_data["X_train"]
        y_train = split_data["y_train_cls"]
        X_valid = split_data["X_valid"]
        y_valid = split_data["y_valid_cls"]
        scoring = "average_precision"
        cv = get_classification_cv()

    if not parameter_space:
        return {
            "Task": task,
            "Base_Model": model_name,
            "Search_Method": "GridSearchCV",
            "Status": "Skipped",
            "Error_Message": "No GridSearchCV parameter space defined.",
        }

    search = GridSearchCV(
        estimator=clone(baseline_pipeline),
        param_grid=parameter_space,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=0,
        return_train_score=False,
    )

    try:
        search.fit(X_train, y_train)

        best_pipeline = search.best_estimator_
        runtime_seconds = time.perf_counter() - start

        if task == "Regression":
            valid_predictions = best_pipeline.predict(X_valid)

            validation_metrics = evaluate_regression_predictions(
                model_name=f"{model_name} | GridSearchCV",
                y_true=y_valid,
                y_pred=valid_predictions,
            )

            validation_business_score = validation_metrics[
                "Regression_Business_Score"
            ]

        else:
            valid_predictions = best_pipeline.predict(X_valid)
            valid_probabilities = best_pipeline.predict_proba(X_valid)[:, 1]

            validation_metrics = evaluate_classification_predictions(
                model_name=f"{model_name} | GridSearchCV",
                y_true=y_valid,
                y_pred=valid_predictions,
                y_prob=valid_probabilities,
            )

            validation_business_score = validation_metrics[
                "Classification_Business_Score"
            ]

        return {
            "Task": task,
            "Base_Model": model_name,
            "Search_Method": "GridSearchCV",
            "CV_Best_Score": float(search.best_score_),
            "Validation_Business_Score": validation_business_score,
            "Runtime_Seconds": round(runtime_seconds, 4),
            "Best_Parameters": search.best_params_,
            "Best_Pipeline": best_pipeline,
            "Validation_Metrics": validation_metrics,
            "Status": "Success",
            "Error_Message": "",
        }

    except Exception as error:
        return {
            "Task": task,
            "Base_Model": model_name,
            "Search_Method": "GridSearchCV",
            "Status": "Failed",
            "Error_Message": str(error),
        }


# ==============================================================================
# RandomizedSearchCV Optimization
# ==============================================================================

def run_random_search(
    task: str,
    model_name: str,
    baseline_pipeline: Pipeline,
    split_data: dict,
) -> dict:
    """Run RandomizedSearchCV for one model."""

    print_subsection(f"RandomizedSearchCV — {task} — {model_name}")

    start = time.perf_counter()

    if task == "Regression":
        parameter_space = get_regression_random_search_space(model_name)
        X_train = split_data["X_train"]
        y_train = split_data["y_train_reg"]
        X_valid = split_data["X_valid"]
        y_valid = split_data["y_valid_reg"]
        scoring = "neg_root_mean_squared_error"
        cv = get_regression_cv()

    else:
        parameter_space = get_classification_random_search_space(model_name)
        X_train = split_data["X_train"]
        y_train = split_data["y_train_cls"]
        X_valid = split_data["X_valid"]
        y_valid = split_data["y_valid_cls"]
        scoring = "average_precision"
        cv = get_classification_cv()

    if not parameter_space:
        return {
            "Task": task,
            "Base_Model": model_name,
            "Search_Method": "RandomizedSearchCV",
            "Status": "Skipped",
            "Error_Message": "No random-search parameter space defined.",
        }

    search = RandomizedSearchCV(
        estimator=clone(baseline_pipeline),
        param_distributions=parameter_space,
        n_iter=RANDOM_SEARCH_ITERATIONS,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        refit=True,
        random_state=OPTIMIZATION_RANDOM_STATE,
        verbose=0,
        return_train_score=False,
    )

    try:
        search.fit(X_train, y_train)

        best_pipeline = search.best_estimator_
        runtime_seconds = time.perf_counter() - start

        if task == "Regression":
            valid_predictions = best_pipeline.predict(X_valid)

            validation_metrics = evaluate_regression_predictions(
                model_name=f"{model_name} | RandomizedSearchCV",
                y_true=y_valid,
                y_pred=valid_predictions,
            )

            validation_business_score = validation_metrics[
                "Regression_Business_Score"
            ]

        else:
            valid_predictions = best_pipeline.predict(X_valid)
            valid_probabilities = best_pipeline.predict_proba(X_valid)[:, 1]

            validation_metrics = evaluate_classification_predictions(
                model_name=f"{model_name} | RandomizedSearchCV",
                y_true=y_valid,
                y_pred=valid_predictions,
                y_prob=valid_probabilities,
            )

            validation_business_score = validation_metrics[
                "Classification_Business_Score"
            ]

        return {
            "Task": task,
            "Base_Model": model_name,
            "Search_Method": "RandomizedSearchCV",
            "CV_Best_Score": float(search.best_score_),
            "Validation_Business_Score": validation_business_score,
            "Runtime_Seconds": round(runtime_seconds, 4),
            "Best_Parameters": search.best_params_,
            "Best_Pipeline": best_pipeline,
            "Validation_Metrics": validation_metrics,
            "Status": "Success",
            "Error_Message": "",
        }

    except Exception as error:
        return {
            "Task": task,
            "Base_Model": model_name,
            "Search_Method": "RandomizedSearchCV",
            "Status": "Failed",
            "Error_Message": str(error),
        }



# ==============================================================================
# Bayesian Optimization
# ==============================================================================
def suggest_optuna_parameters(
    trial,
    task: str,
    model_name: str,
) -> dict:
    """Create Optuna parameter suggestions for supported models."""

    if "Random Forest" in model_name or "Extra Trees" in model_name:
        return {
            "model__n_estimators": trial.suggest_int(
                "n_estimators",
                100,
                700,
            ),
            "model__max_depth": trial.suggest_int(
                "max_depth",
                5,
                25,
            ),
            "model__min_samples_leaf": trial.suggest_int(
                "min_samples_leaf",
                1,
                10,
            ),
            "model__max_features": trial.suggest_categorical(
                "max_features",
                ["sqrt", "log2", 0.7, 1.0],
            ),
        }

    if "Gradient Boosting" in model_name:
        return {
            "model__n_estimators": trial.suggest_int(
                "n_estimators",
                100,
                500,
            ),
            "model__learning_rate": trial.suggest_float(
                "learning_rate",
                0.01,
                0.20,
                log=True,
            ),
            "model__max_depth": trial.suggest_int(
                "max_depth",
                2,
                7,
            ),
            "model__min_samples_leaf": trial.suggest_int(
                "min_samples_leaf",
                2,
                15,
            ),
        }

    if "XGBoost" in model_name:
        return {
            "model__n_estimators": trial.suggest_int(
                "n_estimators",
                100,
                600,
            ),
            "model__learning_rate": trial.suggest_float(
                "learning_rate",
                0.01,
                0.20,
                log=True,
            ),
            "model__max_depth": trial.suggest_int(
                "max_depth",
                3,
                10,
            ),
            "model__subsample": trial.suggest_float(
                "subsample",
                0.65,
                1.0,
            ),
            "model__colsample_bytree": trial.suggest_float(
                "colsample_bytree",
                0.65,
                1.0,
            ),
        }

    if "LightGBM" in model_name:
        return {
            "model__n_estimators": trial.suggest_int(
                "n_estimators",
                100,
                600,
            ),
            "model__learning_rate": trial.suggest_float(
                "learning_rate",
                0.01,
                0.20,
                log=True,
            ),
            "model__max_depth": trial.suggest_int(
                "max_depth",
                3,
                12,
            ),
            "model__num_leaves": trial.suggest_int(
                "num_leaves",
                15,
                80,
            ),
        }

    if "CatBoost" in model_name:
        return {
            "model__iterations": trial.suggest_int(
                "iterations",
                100,
                600,
            ),
            "model__learning_rate": trial.suggest_float(
                "learning_rate",
                0.01,
                0.20,
                log=True,
            ),
            "model__depth": trial.suggest_int(
                "depth",
                3,
                10,
            ),
            "model__l2_leaf_reg": trial.suggest_float(
                "l2_leaf_reg",
                1.0,
                15.0,
                log=True,
            ),
        }

    if model_name == "Logistic Regression":
        return {
            "model__C": trial.suggest_float(
                "C",
                0.01,
                20.0,
                log=True,
            ),
            "model__solver": trial.suggest_categorical(
                "solver",
                ["liblinear", "lbfgs"],
            ),
        }

    return {}



def run_bayesian_optimization(
    task: str,
    model_name: str,
    baseline_pipeline: Pipeline,
    split_data: dict,
) -> dict:
    """Run Bayesian hyperparameter optimization using Optuna."""

    print_subsection(f"Bayesian Optimization — {task} — {model_name}")

    if not OPTUNA_AVAILABLE:
        return {
            "Task": task,
            "Base_Model": model_name,
            "Search_Method": "Bayesian Optimization",
            "Status": "Skipped",
            "Error_Message": "Optuna is not installed.",
        }

    start = time.perf_counter()

    if task == "Regression":
        X_train = split_data["X_train"]
        y_train = split_data["y_train_reg"]
        X_valid = split_data["X_valid"]
        y_valid = split_data["y_valid_reg"]
        cv = get_regression_cv()

    else:
        X_train = split_data["X_train"]
        y_train = split_data["y_train_cls"]
        X_valid = split_data["X_valid"]
        y_valid = split_data["y_valid_cls"]
        cv = get_classification_cv()

    def objective(trial) -> float:
        parameters = suggest_optuna_parameters(
            trial,
            task,
            model_name,
        )

        if not parameters:
            raise ValueError(
                f"No Optuna parameter space defined for {model_name}"
            )

        candidate_pipeline = clone(baseline_pipeline)
        candidate_pipeline.set_params(**parameters)

        if task == "Regression":
            scores = cross_val_score(
                candidate_pipeline,
                X_train,
                y_train,
                scoring="neg_root_mean_squared_error",
                cv=cv,
                n_jobs=-1,
            )

            return float(scores.mean())

        scores = cross_val_score(
            candidate_pipeline,
            X_train,
            y_train,
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
        )

        return float(scores.mean())

    try:
        study = optuna.create_study(
            direction="maximize",
            sampler=TPESampler(
                seed=OPTIMIZATION_RANDOM_STATE
            ),
        )

        study.optimize(
            objective,
            n_trials=BAYESIAN_OPTIMIZATION_TRIALS,
            show_progress_bar=False,
        )

        best_parameters = {
            f"model__{key}": value
            for key, value in study.best_params.items()
        }

        best_pipeline = clone(baseline_pipeline)
        best_pipeline.set_params(**best_parameters)
        best_pipeline.fit(X_train, y_train)

        runtime_seconds = time.perf_counter() - start

        if task == "Regression":
            valid_predictions = best_pipeline.predict(X_valid)

            validation_metrics = evaluate_regression_predictions(
                model_name=f"{model_name} | Bayesian Optimization",
                y_true=y_valid,
                y_pred=valid_predictions,
            )

            validation_business_score = validation_metrics[
                "Regression_Business_Score"
            ]

        else:
            valid_predictions = best_pipeline.predict(X_valid)
            valid_probabilities = best_pipeline.predict_proba(X_valid)[:, 1]

            validation_metrics = evaluate_classification_predictions(
                model_name=f"{model_name} | Bayesian Optimization",
                y_true=y_valid,
                y_pred=valid_predictions,
                y_prob=valid_probabilities,
            )

            validation_business_score = validation_metrics[
                "Classification_Business_Score"
            ]

        return {
            "Task": task,
            "Base_Model": model_name,
            "Search_Method": "Bayesian Optimization",
            "CV_Best_Score": float(study.best_value),
            "Validation_Business_Score": validation_business_score,
            "Runtime_Seconds": round(runtime_seconds, 4),
            "Best_Parameters": best_parameters,
            "Best_Pipeline": best_pipeline,
            "Validation_Metrics": validation_metrics,
            "Status": "Success",
            "Error_Message": "",
        }

    except Exception as error:
        return {
            "Task": task,
            "Base_Model": model_name,
            "Search_Method": "Bayesian Optimization",
            "Status": "Failed",
            "Error_Message": str(error),
        }



# ==============================================================================
# Genetic Optimization
# ==============================================================================

def create_parameter_population(
    parameter_space: dict,
    population_size: int,
) -> list[dict]:
    """Create an initial random population of parameter combinations."""

    population = []

    parameter_names = list(parameter_space.keys())

    for _ in range(population_size):
        individual = {
            parameter_name: random.choice(parameter_space[parameter_name])
            for parameter_name in parameter_names
        }

        population.append(individual)

    return population


def mutate_individual(
    individual: dict,
    parameter_space: dict,
) -> dict:
    """Randomly mutate parameters in one genetic individual."""

    mutated = individual.copy()

    for parameter_name, possible_values in parameter_space.items():
        if random.random() < GENETIC_MUTATION_RATE:
            mutated[parameter_name] = random.choice(possible_values)

    return mutated


def crossover_individuals(
    parent_a: dict,
    parent_b: dict,
) -> dict:
    """Create one child using parameters from two parents."""

    child = {}

    for parameter_name in parent_a:
        child[parameter_name] = (
            parent_a[parameter_name]
            if random.random() < 0.50
            else parent_b[parameter_name]
        )

    return child


def run_genetic_optimization(
    task: str,
    model_name: str,
    baseline_pipeline: Pipeline,
    split_data: dict,
) -> dict:
    """Run evolutionary hyperparameter optimization."""

    print_subsection(f"Genetic Optimization — {task} — {model_name}")

    random.seed(OPTIMIZATION_RANDOM_STATE)
    np.random.seed(OPTIMIZATION_RANDOM_STATE)

    start = time.perf_counter()

    if task == "Regression":
        parameter_space = get_regression_grid_search_space(model_name)
        X_train = split_data["X_train"]
        y_train = split_data["y_train_reg"]
        X_valid = split_data["X_valid"]
        y_valid = split_data["y_valid_reg"]
        cv = get_regression_cv()
        scoring = "neg_root_mean_squared_error"

    else:
        parameter_space = get_classification_grid_search_space(model_name)
        X_train = split_data["X_train"]
        y_train = split_data["y_train_cls"]
        X_valid = split_data["X_valid"]
        y_valid = split_data["y_valid_cls"]
        cv = get_classification_cv()
        scoring = "average_precision"

    if not parameter_space:
        return {
            "Task": task,
            "Base_Model": model_name,
            "Search_Method": "Genetic Optimization",
            "Status": "Skipped",
            "Error_Message": "No genetic parameter space defined.",
        }

    try:
        population = create_parameter_population(
            parameter_space,
            GENETIC_POPULATION_SIZE,
        )

        best_individual = None
        best_cv_score = -np.inf

        for generation in range(GENETIC_GENERATIONS):
            scored_population = []

            for individual in population:
                candidate_pipeline = clone(baseline_pipeline)
                candidate_pipeline.set_params(**individual)

                scores = cross_val_score(
                    candidate_pipeline,
                    X_train,
                    y_train,
                    scoring=scoring,
                    cv=cv,
                    n_jobs=-1,
                )

                mean_score = float(scores.mean())

                scored_population.append(
                    (mean_score, individual)
                )

                if mean_score > best_cv_score:
                    best_cv_score = mean_score
                    best_individual = individual.copy()

            scored_population.sort(
                key=lambda item: item[0],
                reverse=True,
            )

            elites = [
                individual
                for _, individual in scored_population[
                    :GENETIC_ELITE_COUNT
                ]
            ]

            next_population = elites.copy()

            while len(next_population) < GENETIC_POPULATION_SIZE:
                parent_a = random.choice(elites)
                parent_b = random.choice(elites)

                child = crossover_individuals(
                    parent_a,
                    parent_b,
                )

                child = mutate_individual(
                    child,
                    parameter_space,
                )

                next_population.append(child)

            population = next_population

            print(
                f"Generation {generation + 1}/{GENETIC_GENERATIONS} | "
                f"Best CV Score: {best_cv_score:.6f}"
            )

        best_pipeline = clone(baseline_pipeline)
        best_pipeline.set_params(**best_individual)
        best_pipeline.fit(X_train, y_train)

        runtime_seconds = time.perf_counter() - start

        if task == "Regression":
            valid_predictions = best_pipeline.predict(X_valid)

            validation_metrics = evaluate_regression_predictions(
                model_name=f"{model_name} | Genetic Optimization",
                y_true=y_valid,
                y_pred=valid_predictions,
            )

            validation_business_score = validation_metrics[
                "Regression_Business_Score"
            ]

        else:
            valid_predictions = best_pipeline.predict(X_valid)
            valid_probabilities = best_pipeline.predict_proba(X_valid)[:, 1]

            validation_metrics = evaluate_classification_predictions(
                model_name=f"{model_name} | Genetic Optimization",
                y_true=y_valid,
                y_pred=valid_predictions,
                y_prob=valid_probabilities,
            )

            validation_business_score = validation_metrics[
                "Classification_Business_Score"
            ]

        return {
            "Task": task,
            "Base_Model": model_name,
            "Search_Method": "Genetic Optimization",
            "CV_Best_Score": best_cv_score,
            "Validation_Business_Score": validation_business_score,
            "Runtime_Seconds": round(runtime_seconds, 4),
            "Best_Parameters": best_individual,
            "Best_Pipeline": best_pipeline,
            "Validation_Metrics": validation_metrics,
            "Status": "Success",
            "Error_Message": "",
        }

    except Exception as error:
        return {
            "Task": task,
            "Base_Model": model_name,
            "Search_Method": "Genetic Optimization",
            "Status": "Failed",
            "Error_Message": str(error),
        }


# ==============================================================================
# Hyperparameter Optimization Orchestrator
# ==============================================================================

def optimize_top_models(
    task: str,
    baseline_results: pd.DataFrame,
    baseline_pipelines: dict,
    split_data: dict,
) -> tuple[pd.DataFrame, dict]:
    """Optimize top baseline models using activated search methods."""

    print_section(f"HYPERPARAMETER OPTIMIZATION — {task.upper()}")

    if task == "Regression":
        score_column = "Regression_Business_Score"
        top_model_count = TOP_REGRESSION_MODELS_TO_TUNE
    else:
        score_column = "Classification_Business_Score"
        top_model_count = TOP_CLASSIFICATION_MODELS_TO_TUNE

    successful_baselines = baseline_results[
        baseline_results["Status"] == "Success"
    ].copy()

    successful_baselines = successful_baselines.sort_values(
        score_column,
        ascending=False,
    )

    top_model_names = successful_baselines.head(
        top_model_count
    )["Model"].tolist()

    print("Models selected for optimization:")

    for model_name in top_model_names:
        print(f"- {model_name}")

    optimization_results = []
    optimized_pipelines = {}

    for model_name in top_model_names:
        baseline_pipeline = baseline_pipelines[model_name]

        if HYPERPARAMETER_SEARCH_METHODS["GridSearchCV"]:
            result = run_grid_search(
                task,
                model_name,
                baseline_pipeline,
                split_data,
            )

            optimization_results.append(result)

        if HYPERPARAMETER_SEARCH_METHODS["RandomizedSearchCV"]:
            result = run_random_search(
                task,
                model_name,
                baseline_pipeline,
                split_data,
            )

            optimization_results.append(result)

        if HYPERPARAMETER_SEARCH_METHODS["Bayesian Optimization"]:
            result = run_bayesian_optimization(
                task,
                model_name,
                baseline_pipeline,
                split_data,
            )

            optimization_results.append(result)

        if HYPERPARAMETER_SEARCH_METHODS["Genetic Optimization"]:
            result = run_genetic_optimization(
                task,
                model_name,
                baseline_pipeline,
                split_data,
            )

            optimization_results.append(result)

    flat_results = []

    for index, result in enumerate(optimization_results):
        validation_metrics = result.get(
            "Validation_Metrics",
            {},
        )

        row = {
            "Task": result.get("Task"),
            "Base_Model": result.get("Base_Model"),
            "Search_Method": result.get("Search_Method"),
            "CV_Best_Score": result.get("CV_Best_Score", np.nan),
            "Validation_Business_Score": result.get(
                "Validation_Business_Score",
                np.nan,
            ),
            "Runtime_Seconds": result.get(
                "Runtime_Seconds",
                np.nan,
            ),
            "Best_Parameters": json.dumps(
                result.get("Best_Parameters", {}),
                default=str,
            ),
            "Status": result.get("Status"),
            "Error_Message": result.get("Error_Message", ""),
        }

        row.update(validation_metrics)

        flat_results.append(row)

        if result.get("Status") == "Success":
            pipeline_key = (
                f"{result['Base_Model']} | "
                f"{result['Search_Method']}"
            )

            optimized_pipelines[pipeline_key] = result[
                "Best_Pipeline"
            ]

    optimization_df = pd.DataFrame(flat_results)

    if not optimization_df.empty:
        optimization_df = optimization_df.sort_values(
            "Validation_Business_Score",
            ascending=False,
            na_position="last",
        ).reset_index(drop=True)

        optimization_df["Optimization_Rank"] = (
            range(1, len(optimization_df) + 1)
        )

    output_name = (
        "regression_hyperparameter_optimization.csv"
        if task == "Regression"
        else "classification_hyperparameter_optimization.csv"
    )

    optimization_df.to_csv(
        RESULT_FOLDERS["hyperparameter_optimization"]
        / output_name,
        index=False,
    )

    return optimization_df, optimized_pipelines


def combine_baseline_and_optimized_results(
    task: str,
    baseline_results: pd.DataFrame,
    baseline_pipelines: dict,
    optimization_results: pd.DataFrame,
    optimized_pipelines: dict,
) -> tuple[pd.DataFrame, dict]:
    """Combine manual baseline and optimized model results."""

    baseline_df = baseline_results.copy()

    baseline_df["Base_Model"] = baseline_df["Model"]
    baseline_df["Search_Method"] = "Manual Baseline"
    baseline_df["CV_Best_Score"] = np.nan
    baseline_df["Runtime_Seconds"] = np.nan
    baseline_df["Best_Parameters"] = "Manual configuration"

    if task == "Regression":
        baseline_df["Validation_Business_Score"] = baseline_df[
            "Regression_Business_Score"
        ]
    else:
        baseline_df["Validation_Business_Score"] = baseline_df[
            "Classification_Business_Score"
        ]

    optimized_df = optimization_results.copy()

    if not optimized_df.empty:
        optimized_df["Model"] = (
            optimized_df["Base_Model"]
            + " | "
            + optimized_df["Search_Method"]
        )

    common_columns = sorted(
        set(baseline_df.columns)
        | set(optimized_df.columns)
    )

    baseline_df = baseline_df.reindex(
        columns=common_columns
    )

    optimized_df = optimized_df.reindex(
        columns=common_columns
    )

    combined_df = pd.concat(
        [baseline_df, optimized_df],
        ignore_index=True,
    )

    combined_df = combined_df.sort_values(
        "Validation_Business_Score",
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)

    combined_df["Final_Rank"] = range(
        1,
        len(combined_df) + 1,
    )

    combined_pipelines = baseline_pipelines.copy()
    combined_pipelines.update(optimized_pipelines)

    output_name = (
        "final_regression_model_comparison.csv"
        if task == "Regression"
        else "final_classification_model_comparison.csv"
    )

    combined_df.to_csv(
        RESULT_FOLDERS["hyperparameter_optimization"]
        / output_name,
        index=False,
    )

    return combined_df, combined_pipelines


# ==============================================================================
# Part 20: Anomaly Detection Model Comparison
# ==============================================================================

def define_anomaly_detection_models() -> dict:
    print_section("STEP 13A: DEFINE ANOMALY DETECTION MODELS")

    models = {
        "Isolation Forest": IsolationForest(
            n_estimators=300,
            contamination=0.05,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Local Outlier Factor": LocalOutlierFactor(
            n_neighbors=35,
            contamination=0.05,
            novelty=True,
            n_jobs=-1,
        ),

        "One-Class SVM": OneClassSVM(
            kernel="rbf",
            gamma="scale",
            nu=0.05,
        ),

        "Elliptic Envelope": EllipticEnvelope(
            contamination=0.05,
            random_state=RANDOM_STATE,
        ),
    }

    pd.DataFrame({
        "Model": list(models.keys()),
        "Task": "Anomaly Detection",
        "Learning_Type": "Unsupervised",
        "Purpose": "Detect abnormal EV charging sessions",
    }).to_csv(
        RESULT_FOLDERS["anomaly_detection"] / "anomaly_candidate_models.csv",
        index=False,
    )

    print("Anomaly detection models defined:")
    for model_name in models:
        print(f"- {model_name}")

    return models


def train_anomaly_detection_models(
    split_data: dict,
    preprocessor: ColumnTransformer,
    anomaly_models: dict,
) -> tuple[pd.DataFrame, dict, Pipeline]:
    print_section("STEP 13B: TRAIN ANOMALY DETECTION MODELS")

    X_train = split_data["X_train"]
    X_valid = split_data["X_valid"]

    results = []
    pipelines = {}
    anomaly_outputs = {}

    for model_name, model in anomaly_models.items():
        print_subsection(f"Training {model_name}")

        start = time.perf_counter()

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        try:
            pipeline.fit(X_train)

            valid_labels = pipeline.predict(X_valid)

            if hasattr(pipeline, "decision_function"):
                raw_scores = pipeline.decision_function(X_valid)
                anomaly_scores = -raw_scores
            else:
                raw_scores = valid_labels
                anomaly_scores = -valid_labels

            is_anomaly = (valid_labels == -1).astype(int)

            runtime_seconds = time.perf_counter() - start

            anomaly_count = int(is_anomaly.sum())
            anomaly_rate = float(is_anomaly.mean())
            mean_anomaly_score = float(np.mean(anomaly_scores))
            median_anomaly_score = float(np.median(anomaly_scores))
            score_std = float(np.std(anomaly_scores))

            business_score = (
                abs(anomaly_rate - 0.05) * -0.40
                + min(score_std, 10) * 0.20
                + min(mean_anomaly_score, 10) * 0.20
                + (1 / (1 + runtime_seconds)) * 0.20
            )

            results.append({
                "Model": model_name,
                "Learning_Type": "Unsupervised",
                "Validation_Records": int(len(X_valid)),
                "Anomaly_Count": anomaly_count,
                "Anomaly_Rate": round(anomaly_rate, 4),
                "Mean_Anomaly_Score": round(mean_anomaly_score, 6),
                "Median_Anomaly_Score": round(median_anomaly_score, 6),
                "Anomaly_Score_Std": round(score_std, 6),
                "Runtime_Seconds": round(runtime_seconds, 4),
                "Anomaly_Business_Score": round(float(business_score), 6),
                "Status": "Success",
                "Error_Message": "",
            })

            anomaly_result = X_valid.copy()
            anomaly_result["Anomaly_Model"] = model_name
            anomaly_result["Anomaly_Label"] = valid_labels
            anomaly_result["Anomaly_Score"] = anomaly_scores
            anomaly_result["Is_Anomaly"] = is_anomaly

            for col in ["Session_ID", "Charger_ID", "Station_ID", "Vehicle_ID"]:
                if col in split_data["trace_valid"].columns:
                    anomaly_result[col] = split_data["trace_valid"][col].values

            anomaly_outputs[model_name] = anomaly_result
            pipelines[model_name] = pipeline

            print(
                f"Anomalies: {anomaly_count:,} | "
                f"Rate: {anomaly_rate:.2%} | "
                f"Runtime: {runtime_seconds:.2f}s | "
                f"Score: {business_score:.6f}"
            )

        except Exception as error:
            results.append({
                "Model": model_name,
                "Learning_Type": "Unsupervised",
                "Validation_Records": int(len(X_valid)),
                "Anomaly_Count": np.nan,
                "Anomaly_Rate": np.nan,
                "Mean_Anomaly_Score": np.nan,
                "Median_Anomaly_Score": np.nan,
                "Anomaly_Score_Std": np.nan,
                "Runtime_Seconds": np.nan,
                "Anomaly_Business_Score": np.nan,
                "Status": "Failed",
                "Error_Message": str(error),
            })

            print(f"Model failed: {error}")

    comparison_df = pd.DataFrame(results)

    comparison_df = comparison_df.sort_values(
        "Anomaly_Business_Score",
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)

    comparison_df["Rank"] = range(1, len(comparison_df) + 1)

    comparison_df.to_csv(
        RESULT_FOLDERS["anomaly_detection"] / "anomaly_model_comparison.csv",
        index=False,
    )

    best_model_name = comparison_df.iloc[0]["Model"]
    best_pipeline = pipelines[best_model_name]
    best_anomaly_results = anomaly_outputs[best_model_name]

    best_anomaly_results.sort_values(
        "Anomaly_Score",
        ascending=False,
    ).head(100).to_csv(
        RESULT_FOLDERS["anomaly_detection"] / "top_anomalous_sessions.csv",
        index=False,
    )

    save_json(
        {
            "selected_anomaly_model": best_model_name,
            "selection_metric": "Anomaly_Business_Score",
            "comparison_table": "results/src02_07_anomaly_detection/anomaly_model_comparison.csv",
            "important_note": "Anomaly detection is unsupervised, so the champion is selected using anomaly rate stability, score separation, and runtime.",
        },
        RESULT_FOLDERS["anomaly_detection"] / "anomaly_detection_summary.json",
    )

    fig = px.bar(
        comparison_df,
        x="Model",
        y="Anomaly_Business_Score",
        text="Anomaly_Business_Score",
        title="Anomaly Detection Model Comparison",
        template="plotly_white",
    )

    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig.update_layout(
        title_x=0.5,
        height=700,
        xaxis_title="Anomaly Detection Model",
        yaxis_title="Business Score",
        showlegend=False,
    )

    fig.write_html(
        str(FIGURE_FOLDERS["anomaly_detection"] / "anomaly_model_comparison.html")
    )

    print("\nSelected anomaly detection model:")
    print(f"- {best_model_name}")

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src02_07_anomaly_detection/anomaly_model_comparison.csv")
    print("results/src02_07_anomaly_detection/anomaly_detection_summary.json")
    print("results/src02_07_anomaly_detection/top_anomalous_sessions.csv")
    print("figures/src02_06_anomaly_detection/anomaly_model_comparison.html")

    return best_anomaly_results, pipelines, best_pipeline


# ==============================================================================
# Part 21: Select Champion Models
# ==============================================================================

def select_champion_models(
    regression_results: pd.DataFrame,
    regression_pipelines: dict,
    classification_results: pd.DataFrame,
    classification_pipelines: dict,
    anomaly_pipeline: Pipeline,
    selected_anomaly_model_name: str,
) -> dict:
    print_section("STEP 14: SELECT CHAMPION MODELS")

    print(
        "Purpose:\n"
        "Select the best regression, classification, and anomaly detection models. "
        "The regression champion is selected by charging-time business score. The "
        "classification champion is selected by charger-failure business score. "
        "The anomaly detector is retained as the unsupervised monitoring model.\n"
    )

    best_regression_row = regression_results.iloc[0].to_dict()
    best_classification_row = classification_results.iloc[0].to_dict()

    best_regression_model_name = best_regression_row["Model"]
    best_classification_model_name = best_classification_row["Model"]

    best_regression_search_method = best_regression_row.get(
        "Search_Method",
        "Manual Baseline",
    )

    best_classification_search_method = best_classification_row.get(
        "Search_Method",
        "Manual Baseline",
    )

    best_regression_parameters = best_regression_row.get(
        "Best_Parameters",
        "Manual configuration",
    )

    best_classification_parameters = best_classification_row.get(
        "Best_Parameters",
        "Manual configuration",
    )

    champion_summary = {
        "project": PROJECT_NAME,

        "regression_task": {
            "target": REGRESSION_TARGET,
            "selected_model": best_regression_model_name,
            "optimization_method": best_regression_search_method,
            "best_parameters": best_regression_parameters,
            "mae": best_regression_row.get("MAE"),
            "rmse": best_regression_row.get("RMSE"),
            "mape": best_regression_row.get("MAPE"),
            "r2": best_regression_row.get("R2"),
            "business_score": best_regression_row.get(
                "Validation_Business_Score",
                best_regression_row.get("Regression_Business_Score"),
            ),
        },

        "classification_task": {
            "target": CLASSIFICATION_TARGET,
            "selected_model": best_classification_model_name,
            "optimization_method": best_classification_search_method,
            "best_parameters": best_classification_parameters,
            "precision": best_classification_row.get("Precision"),
            "recall": best_classification_row.get("Recall"),
            "f1_score": best_classification_row.get("F1_Score"),
            "roc_auc": best_classification_row.get("ROC_AUC"),
            "pr_auc": best_classification_row.get("PR_AUC"),
            "business_score": best_classification_row.get(
                "Validation_Business_Score",
                best_classification_row.get(
                    "Classification_Business_Score"
                ),
            ),
        },

        "anomaly_detection_task": {
            "selected_model": selected_anomaly_model_name,
            "purpose": "Detect abnormal charging sessions and equipment behavior",
        },
        "uses_historical_behavioral_features": True,
        "uses_algorithmic_feature_engineering": True,
        "includes_neural_network_benchmark": True,
        "includes_gradient_boosting_models": True,
        "ready_for_evaluation_script": "python src/03_model_evaluation.py",
    }

    save_json(
        champion_summary,
        RESULT_FOLDERS["model_selection"] / "champion_model_summary.json",
    )

    champion_table = pd.DataFrame([
        {
            "Task": "Regression",
            "Target": REGRESSION_TARGET,
            "Selected_Model": best_regression_model_name,
            "Search_Method": best_regression_search_method,
            "Primary_Metric": "Regression_Business_Score",
            "Score": best_regression_row.get(
                "Validation_Business_Score",
                best_regression_row.get("Regression_Business_Score"),
            ),
            "Best_Parameters": best_regression_parameters,
        },

        {
            "Task": "Classification",
            "Target": CLASSIFICATION_TARGET,
            "Selected_Model": best_classification_model_name,
            "Search_Method": best_classification_search_method,
            "Primary_Metric": "Classification_Business_Score",
            "Score": best_classification_row.get(
                "Validation_Business_Score",
                best_classification_row.get(
                    "Classification_Business_Score"
                ),
            ),
            "Best_Parameters": best_classification_parameters,
        },

        {
            "Task": "Anomaly Detection",
            "Target": "Unsupervised",
            "Selected_Model": selected_anomaly_model_name,
            "Search_Method": "Manual Multi-Model Benchmark",
            "Primary_Metric": "Anomaly_Business_Score",
            "Score": np.nan,
            "Best_Parameters": "Manual configuration",
        },
    ])

    champion_table.to_csv(
        RESULT_FOLDERS["model_selection"] / "champion_model_table.csv",
        index=False,
    )

    fig = px.bar(
        champion_table.dropna(subset=["Score"]),
        x="Task",
        y="Score",
        color="Selected_Model",
        text="Score",
        title="Champion Model and Optimization Method Selection",
        template="plotly_white",
    )

    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig.update_layout(
        title_x=0.5,
        height=650,
        xaxis_title="Machine Learning Task",
        yaxis_title="Business Score",
        legend_title_text="Champion Model",
    )

    fig.write_html(
        str(FIGURE_FOLDERS["model_selection"] / "champion_model_selection.html")
    )

    print("Champion models selected:")

    print(
        f"- Regression     : {best_regression_model_name} "
        f"| Search Method: {best_regression_search_method}"
    )

    print(
        f"- Classification : {best_classification_model_name} "
        f"| Search Method: {best_classification_search_method}"
    )

    print(
        f"- Anomaly        : {selected_anomaly_model_name} "
        "| Search Method: Manual Multi-Model Benchmark"
    )

    print("\nSaved outputs")
    print("-" * 60)
    print("results/src02_08_model_selection/champion_model_summary.json")
    print("results/src02_08_model_selection/champion_model_table.csv")
    print("figures/src02_07_model_selection/champion_model_selection.html")

    return {
        "best_regression_model_name": best_regression_model_name,
        "best_regression_search_method": best_regression_search_method,
        "best_regression_parameters": best_regression_parameters,
        "best_regression_pipeline": regression_pipelines[
            best_regression_model_name
        ],

        "best_classification_model_name": best_classification_model_name,
        "best_classification_search_method": best_classification_search_method,
        "best_classification_parameters": best_classification_parameters,
        "best_classification_pipeline": classification_pipelines[
            best_classification_model_name
        ],

        "best_anomaly_model_name": selected_anomaly_model_name,
        "best_anomaly_pipeline": anomaly_pipeline,

        "champion_summary": champion_summary,
    }


# ==============================================================================
# Part 22: Save Production Artifacts
# ==============================================================================

def save_production_artifacts(
    champion_models: dict,
    split_data: dict,
) -> None:
    print_section("STEP 15: SAVE PRODUCTION ARTIFACTS")

    print(
        "Purpose:\n"
        "Save the selected regression, classification, and anomaly detection "
        "pipelines so the evaluation script can load them and evaluate performance "
        "on the untouched test dataset.\n"
    )

    joblib.dump(
        champion_models["best_regression_pipeline"],
        REGRESSION_MODEL_PATH,
    )

    joblib.dump(
        champion_models["best_classification_pipeline"],
        CLASSIFICATION_MODEL_PATH,
    )

    joblib.dump(
        champion_models["best_anomaly_pipeline"],
        ANOMALY_MODEL_PATH,
    )

    test_dataset = split_data["X_test"].copy()
    test_dataset[REGRESSION_TARGET] = split_data["y_test_reg"].values
    test_dataset[CLASSIFICATION_TARGET] = split_data["y_test_cls"].values

    for col in split_data["trace_test"].columns:
        test_dataset[col] = split_data["trace_test"][col].values

    test_dataset.to_csv(
        RESULT_FOLDERS["model_artifacts"] / "test_dataset_for_evaluation.csv",
        index=False,
    )

    artifact_summary = {
        "project": PROJECT_NAME,

        "regression_model_path": str(
            REGRESSION_MODEL_PATH
        ),

        "classification_model_path": str(
            CLASSIFICATION_MODEL_PATH
        ),

        "anomaly_model_path": str(
            ANOMALY_MODEL_PATH
        ),

        "selected_regression_model": champion_models[
            "best_regression_model_name"
        ],

        "regression_optimization_method": champion_models[
            "best_regression_search_method"
        ],

        "regression_best_parameters": champion_models[
            "best_regression_parameters"
        ],

        "selected_classification_model": champion_models[
            "best_classification_model_name"
        ],

        "classification_optimization_method": champion_models[
            "best_classification_search_method"
        ],

        "classification_best_parameters": champion_models[
            "best_classification_parameters"
        ],

        "selected_anomaly_model": champion_models[
            "best_anomaly_model_name"
        ],

        "anomaly_optimization_method": (
            "Manual Multi-Model Benchmark"
        ),

        "hyperparameter_search_methods": (
            HYPERPARAMETER_SEARCH_METHODS
        ),

        "includes_grid_search": (
            HYPERPARAMETER_SEARCH_METHODS["GridSearchCV"]
        ),

        "includes_randomized_search": (
            HYPERPARAMETER_SEARCH_METHODS[
                "RandomizedSearchCV"
            ]
        ),

        "includes_bayesian_optimization": (
            HYPERPARAMETER_SEARCH_METHODS[
                "Bayesian Optimization"
            ]
        ),

        "includes_genetic_optimization": (
            HYPERPARAMETER_SEARCH_METHODS[
                "Genetic Optimization"
            ]
        ),

        "cross_validation_folds": CV_FOLDS,

        "contains_preprocessing": True,
        "uses_historical_behavioral_features": True,
        "uses_algorithmic_feature_engineering": True,
        "includes_neural_network_benchmark": True,
        "includes_gradient_boosting_models": True,

        "ready_for_evaluation_script": (
            "python src/03_model_evaluation.py"
        ),

        "test_dataset_for_evaluation": str(
            RESULT_FOLDERS["model_artifacts"]
            / "test_dataset_for_evaluation.csv"
        ),
    }

    save_json(
        artifact_summary,
        RESULT_FOLDERS["model_artifacts"] / "production_artifact_summary.json",
    )

    print("Production artifacts saved successfully.")
    print(f"Regression model     : {REGRESSION_MODEL_PATH}")
    print(f"Classification model : {CLASSIFICATION_MODEL_PATH}")
    print(f"Anomaly model        : {ANOMALY_MODEL_PATH}")
    print("Test dataset         : results/src02_09_model_artifacts/test_dataset_for_evaluation.csv")


# ==============================================================================
# Part 23: Save Runtime Summary
# ==============================================================================

def save_runtime_summary(
    runtime_summary: dict,
    split_data: dict,
) -> None:
    print_section("STEP 16: SAVE RUNTIME SUMMARY")

    print(
        "Purpose:\n"
        "Save runtime metadata for the complete multi-task modeling pipeline. "
        "This supports reproducibility, debugging, governance, and GitHub review.\n"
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
        "script": "02_analysis_or_modeling.py",
        "status": "Completed Successfully",
        "train_rows": int(split_data["X_train"].shape[0]),
        "validation_rows": int(split_data["X_valid"].shape[0]),
        "test_rows": int(split_data["X_test"].shape[0]),
        "final_feature_count": int(split_data["X_train"].shape[1]),
        "regression_target": REGRESSION_TARGET,
        "classification_target": CLASSIFICATION_TARGET,
        "uses_historical_behavioral_features": True,
        "uses_algorithmic_feature_engineering": True,
        "includes_regression_models": True,
        "includes_classification_models": True,
        "includes_anomaly_detection": True,
        "includes_neural_network_benchmark": True,
        "includes_gradient_boosting_models": True,
        "xgboost_available": XGBOOST_AVAILABLE,
        "lightgbm_available": LIGHTGBM_AVAILABLE,
        "catboost_available": CATBOOST_AVAILABLE,
        "optuna_available": OPTUNA_AVAILABLE,
        "hyperparameter_optimization_enabled": any(
            enabled
            for method_name, enabled
            in HYPERPARAMETER_SEARCH_METHODS.items()
            if method_name != "Manual Baseline"
        ),

        "manual_baseline_enabled": HYPERPARAMETER_SEARCH_METHODS[
            "Manual Baseline"
        ],

        "grid_search_enabled": HYPERPARAMETER_SEARCH_METHODS[
            "GridSearchCV"
        ],

        "randomized_search_enabled": HYPERPARAMETER_SEARCH_METHODS[
            "RandomizedSearchCV"
        ],

        "bayesian_optimization_enabled": HYPERPARAMETER_SEARCH_METHODS[
            "Bayesian Optimization"
        ],

        "genetic_optimization_enabled": HYPERPARAMETER_SEARCH_METHODS[
            "Genetic Optimization"
        ],

        "tune_regression_models": TUNE_REGRESSION_MODELS,

        "tune_classification_models": TUNE_CLASSIFICATION_MODELS,

        "tune_anomaly_models": TUNE_ANOMALY_MODELS,

        "top_regression_models_tuned": (
            TOP_REGRESSION_MODELS_TO_TUNE
        ),

        "top_classification_models_tuned": (
            TOP_CLASSIFICATION_MODELS_TO_TUNE
        ),

        "cross_validation_folds": CV_FOLDS,

        "random_search_iterations": (
            RANDOM_SEARCH_ITERATIONS
        ),

        "bayesian_optimization_trials": (
            BAYESIAN_OPTIMIZATION_TRIALS
        ),

        "genetic_population_size": (
            GENETIC_POPULATION_SIZE
        ),

        "genetic_generations": (
            GENETIC_GENERATIONS
        ),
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
    print("results/src02_0_runtime/runtime_summary.csv")
    print("results/src02_0_runtime/pipeline_statistics.json")


# ==============================================================================
# Part 24: Main Pipeline
# ==============================================================================

def main() -> None:
    overall_start = time.perf_counter()
    runtime_summary = {}

    create_project_folders()

    print_section("ENTERPRISE EV CHARGING MODELING PIPELINE")

    # --------------------------------------------------------------------------
    # Step 1: Load prepared dataset
    # --------------------------------------------------------------------------
    df = run_timed_step(
        "Load Prepared Dataset",
        runtime_summary,
        load_prepared_dataset,
    )

    # --------------------------------------------------------------------------
    # Step 2: Validate modeling readiness
    # --------------------------------------------------------------------------
    run_timed_step(
        "Modeling Readiness Check",
        runtime_summary,
        validate_modeling_readiness,
        df,
    )

    # --------------------------------------------------------------------------
    # Step 3: Separate features and targets
    # --------------------------------------------------------------------------
    (
        X,
        y_regression,
        y_classification,
        traceability_df,
    ) = run_timed_step(
        "Separate Features and Targets",
        runtime_summary,
        separate_features_and_targets,
        df,
    )

    # --------------------------------------------------------------------------
    # Step 4: Create train, validation, and test splits
    # --------------------------------------------------------------------------
    split_data = run_timed_step(
        "Train Validation Test Split",
        runtime_summary,
        split_datasets,
        X,
        y_regression,
        y_classification,
        traceability_df,
    )

    # --------------------------------------------------------------------------
    # Step 5: Identify feature types
    # --------------------------------------------------------------------------
    run_timed_step(
        "Identify Feature Types",
        runtime_summary,
        identify_feature_types,
        split_data["X_train"],
    )

    # --------------------------------------------------------------------------
    # Step 6: Historical behavioral feature engineering
    # --------------------------------------------------------------------------
    split_data = run_timed_step(
        "Historical Behavioral Feature Engineering",
        runtime_summary,
        create_historical_behavioral_features,
        split_data,
    )

    # --------------------------------------------------------------------------
    # Step 7: Algorithmic feature engineering
    # --------------------------------------------------------------------------
    split_data = run_timed_step(
        "Algorithmic Feature Engineering",
        runtime_summary,
        create_algorithmic_features,
        split_data,
    )

    # --------------------------------------------------------------------------
    # Step 8: Build preprocessing pipeline
    # --------------------------------------------------------------------------
    preprocessor, preprocessing_summary = run_timed_step(
        "Build Preprocessing Pipeline",
        runtime_summary,
        build_preprocessor,
        split_data["X_train"],
    )

    # --------------------------------------------------------------------------
    # Step 9: Define regression models
    # --------------------------------------------------------------------------
    regression_models = run_timed_step(
        "Define Regression Models",
        runtime_summary,
        define_regression_models,
    )

    # --------------------------------------------------------------------------
    # Step 10: Train manual baseline regression models
    # --------------------------------------------------------------------------
    regression_results, regression_pipelines = run_timed_step(
        "Train Regression Models",
        runtime_summary,
        train_regression_models,
        split_data,
        preprocessor,
        regression_models,
    )

    # --------------------------------------------------------------------------
    # Step 11: Optionally optimize top regression models
    # --------------------------------------------------------------------------
    if TUNE_REGRESSION_MODELS:
        (
            regression_optimization_results,
            optimized_regression_pipelines,
        ) = run_timed_step(
            "Optimize Regression Models",
            runtime_summary,
            optimize_top_models,
            "Regression",
            regression_results,
            regression_pipelines,
            split_data,
        )

        (
            regression_results,
            regression_pipelines,
        ) = run_timed_step(
            "Combine Regression Baseline and Optimized Results",
            runtime_summary,
            combine_baseline_and_optimized_results,
            "Regression",
            regression_results,
            regression_pipelines,
            regression_optimization_results,
            optimized_regression_pipelines,
        )

    # --------------------------------------------------------------------------
    # Step 12: Define classification models
    # --------------------------------------------------------------------------
    classification_models = run_timed_step(
        "Define Classification Models",
        runtime_summary,
        define_classification_models,
    )

    # --------------------------------------------------------------------------
    # Step 13: Train manual baseline classification models
    # --------------------------------------------------------------------------
    classification_results, classification_pipelines = run_timed_step(
        "Train Classification Models",
        runtime_summary,
        train_classification_models,
        split_data,
        preprocessor,
        classification_models,
    )

    # --------------------------------------------------------------------------
    # Step 14: Optionally optimize top classification models
    # --------------------------------------------------------------------------
    if TUNE_CLASSIFICATION_MODELS:
        (
            classification_optimization_results,
            optimized_classification_pipelines,
        ) = run_timed_step(
            "Optimize Classification Models",
            runtime_summary,
            optimize_top_models,
            "Classification",
            classification_results,
            classification_pipelines,
            split_data,
        )

        (
            classification_results,
            classification_pipelines,
        ) = run_timed_step(
            "Combine Classification Baseline and Optimized Results",
            runtime_summary,
            combine_baseline_and_optimized_results,
            "Classification",
            classification_results,
            classification_pipelines,
            classification_optimization_results,
            optimized_classification_pipelines,
        )

    # --------------------------------------------------------------------------
    # Step 15: Define anomaly detection models
    # --------------------------------------------------------------------------
    anomaly_models = run_timed_step(
        "Define Anomaly Detection Models",
        runtime_summary,
        define_anomaly_detection_models,
    )

    # --------------------------------------------------------------------------
    # Step 16: Train and compare anomaly detection models
    # --------------------------------------------------------------------------
    (
        anomaly_results,
        anomaly_pipelines,
        anomaly_pipeline,
    ) = run_timed_step(
        "Train Anomaly Detection Models",
        runtime_summary,
        train_anomaly_detection_models,
        split_data,
        preprocessor,
        anomaly_models,
    )

    selected_anomaly_model_name = pd.read_csv(
        RESULT_FOLDERS["anomaly_detection"]
        / "anomaly_model_comparison.csv"
    ).iloc[0]["Model"]

    # --------------------------------------------------------------------------
    # Step 17: Select final champion models
    # --------------------------------------------------------------------------
    champion_models = run_timed_step(
        "Select Champion Models",
        runtime_summary,
        select_champion_models,
        regression_results,
        regression_pipelines,
        classification_results,
        classification_pipelines,
        anomaly_pipeline,
        selected_anomaly_model_name,
    )

    # --------------------------------------------------------------------------
    # Step 18: Save production artifacts
    # --------------------------------------------------------------------------
    run_timed_step(
        "Save Production Artifacts",
        runtime_summary,
        save_production_artifacts,
        champion_models,
        split_data,
    )

    # --------------------------------------------------------------------------
    # Step 19: Save runtime and pipeline metadata
    # --------------------------------------------------------------------------
    total_runtime = time.perf_counter() - overall_start
    runtime_summary["Total Runtime"] = total_runtime

    save_runtime_summary(
        runtime_summary=runtime_summary,
        split_data=split_data,
    )

    print_section("02_ANALYSIS_OR_MODELING.PY COMPLETED SUCCESSFULLY")

    print(f"Total Runtime: {timedelta(seconds=round(total_runtime))}")

    print("\nSaved models")
    print("-" * 60)
    print(f"Regression model     : {REGRESSION_MODEL_PATH}")
    print(f"Classification model : {CLASSIFICATION_MODEL_PATH}")
    print(f"Anomaly model        : {ANOMALY_MODEL_PATH}")

    print("\nNext script:")
    print("python src/03_model_evaluation.py")


if __name__ == "__main__":
    main()