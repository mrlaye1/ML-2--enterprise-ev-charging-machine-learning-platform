# Enterprise EV Charging Analytics Platform

> **End-to-end enterprise machine learning platform for EV charging analytics featuring charging-time prediction, charger failure prediction, anomaly detection, automated feature engineering, optional hyperparameter optimization, business impact analysis, model governance, and an executive interactive dashboard.**


---

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Regression%20%7C%20Classification%20%7C%20Anomaly%20Detection-success)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Dashboard-blue?logo=plotly)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)


---

# Overview

This project demonstrates an enterprise-grade machine learning workflow for electric vehicle (EV) charging infrastructure. The platform combines predictive analytics, anomaly detection, business intelligence, and executive reporting into a reproducible analytics solution suitable for large-scale charging networks.

Unlike a traditional machine learning project that focuses solely on predictive accuracy, this platform emphasizes **business value**, **operational decision-making**, **governance**, and **production readiness**.

The workflow supports:

- Charging duration prediction (Regression)
- Charger failure prediction (Classification)
- Charging session anomaly detection (Unsupervised Learning)
- Historical behavioral feature engineering
- Algorithmic feature engineering
- Cross-validation
- Optional hyperparameter optimization
- Production pipeline generation
- Independent test-set evaluation
- Business impact analysis
- Executive dashboard generation

---

# Business Problem

Enterprise EV charging operators manage thousands of charging sessions daily across geographically distributed charging stations.

Operational challenges include:

- Unexpected charger failures
- Long charging durations
- Increasing maintenance costs
- Operational anomalies
- Customer dissatisfaction
- Difficulty prioritizing maintenance resources

The objective is to leverage machine learning to improve operational reliability while maximizing financial value.

---

# Project Objectives

This project was designed to:

- Predict charging duration accurately.
- Predict charger failures before they occur.
- Detect anomalous charging sessions automatically.
- Benchmark multiple machine learning algorithms.
- Compare manual model configurations against automated hyperparameter optimization.
- Evaluate business impact instead of relying solely on predictive metrics.
- Produce production-ready machine learning pipelines.
- Generate an executive analytics dashboard suitable for business stakeholders.

---

# Enterprise Machine Learning Architecture

```
Raw EV Charging Data
        │
        ▼
Data Preparation
        │
        ▼
Feature Engineering
    • Historical Features
    • Algorithmic Features
        │
        ▼
Train / Validation / Test Split
        │
        ▼
Preprocessing Pipeline
        │
        ▼
Model Training
        │
        ├─────────────── Regression
        │
        ├─────────────── Classification
        │
        └─────────────── Anomaly Detection
        │
        ▼
(Optional)
Hyperparameter Optimization
        │
        ▼
Champion Model Selection
        │
        ▼
Independent Test Evaluation
        │
        ▼
Business Impact Analysis
        │
        ▼
Executive Dashboard
```

---

# Machine Learning Tasks

## 1. Regression

Predicts:

- Charging Time (minutes)

Business application:

- Capacity planning
- Queue management
- Customer wait time estimation
- Energy demand forecasting

---

## 2. Classification

Predicts:

- Charger Failure

Business application:

- Predictive maintenance
- Preventive servicing
- Asset reliability
- Service continuity

---

## 3. Unsupervised Learning

Detects:

- Abnormal charging sessions

Business application:

- Operational monitoring
- Fraud detection
- Equipment diagnostics
- Outlier investigation

---

# Machine Learning Models

## Regression Models

- Linear Regression
- Ridge Regression
- Lasso Regression
- Elastic Net
- Decision Tree Regressor
- Random Forest Regressor
- Extra Trees Regressor
- Gradient Boosting Regressor
- XGBoost Regressor*
- LightGBM Regressor*
- CatBoost Regressor*
- HistGradientBoosting Regressor
- MLP Regressor

---

## Classification Models

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees
- Gradient Boosting
- AdaBoost
- XGBoost*
- LightGBM*
- CatBoost*
- HistGradientBoosting
- Support Vector Machine
- K-Nearest Neighbors
- Multi-layer Perceptron

---

## Anomaly Detection Models

- Isolation Forest
- Local Outlier Factor
- One-Class SVM
- Elliptic Envelope

The platform automatically compares all anomaly detection models using operational evaluation metrics before selecting the final monitoring model.

---

# Hyperparameter Optimization

The platform preserves manually configured baseline models while optionally evaluating automated hyperparameter optimization techniques.

Supported optimization methods include:

- Manual Baseline Configuration
- GridSearchCV
- RandomizedSearchCV
- Bayesian Optimization (Optuna)
- Evolutionary / Genetic Algorithms (optional)

Optimization is fully configurable through project settings, allowing baseline-only execution or automated tuning.

Regression and classification models are optimized independently before final champion selection.

---

# Model Selection Strategy

Regression models are ranked using a business-oriented score combining:

- MAE
- RMSE
- R²

Classification models are ranked using a business score combining:

- Recall
- Precision
- F1 Score
- PR-AUC
- ROC-AUC

Anomaly detection models are ranked using:

- Runtime
- Score separation
- Operational anomaly rate
- Business score

Only validation data is used during model selection.

The independent test dataset remains untouched until final evaluation.

---

# Business Impact Analysis

The platform evaluates financial performance rather than relying solely on predictive metrics.

Estimated business value includes:

- Detected failure savings
- Missed failure cost
- False alarm review cost
- Anomaly investigation cost
- Net estimated business value

The executive dashboard automatically interprets these results and generates data-driven recommendations.

---

# Model Governance

The project includes enterprise governance features supporting reproducibility and responsible machine learning.

Governance includes:

- Independent train / validation / test separation
- Leakage prevention
- Cross-validation
- Manual baseline benchmarking
- Hyperparameter optimization traceability
- Champion model documentation
- Production pipeline serialization
- Model metadata
- Runtime logging
- Executive reporting

---

# Executive Dashboard

The project automatically generates an interactive HTML executive dashboard containing:

- Executive KPI overview
- Champion model summary
- Charging time regression analytics
- Charger failure classification analytics
- Hyperparameter optimization summary
- Threshold analysis
- Anomaly detection analytics
- High-risk charging sessions
- Business impact assessment
- Feature engineering summary
- Model governance
- Interactive visualizations
- Dynamic executive conclusion

The executive conclusion is generated automatically based on current model performance and business outcomes.

---

# Project Structure

```
enterprise-ev-charging-analytics-platform/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── 01_data_preparation.py
│   ├── 02_analysis_or_modeling.py
│   ├── 03_model_evaluation.py
│   └── 04_executive_dashboard.py
│
├── results/
│
├── figures/
│
├── dashboard/
│   └── ev_charging_executive_dashboard.html
│
└── models/
```

---

# Reproducibility

The project is fully reproducible.

Key reproducibility features include:

- Fixed random seeds
- Deterministic train / validation / test splits
- Serialized preprocessing pipelines
- Saved production models
- Saved evaluation datasets
- Versioned runtime summaries
- Automatic metadata generation
- Saved business impact reports
- Saved executive dashboard
- Relative file paths throughout the project

Running the pipeline multiple times with the same input data produces reproducible outputs.

---

# Execution Order

Execute the scripts in the following order:

```python
python src/01_data_preparation.py

python src/02_analysis_or_modeling.py

python src/03_model_evaluation.py

python src/04_executive_dashboard.py
```

Outputs are generated automatically in:

- `results/`
- `figures/`
- `dashboard/`

---

# Technologies

Programming

- Python

Machine Learning

- Scikit-learn
- XGBoost*
- LightGBM*
- CatBoost*
- Optuna*
- DEAP* (optional)

Data Processing

- Pandas
- NumPy

Visualization

- Plotly
- Matplotlib

Model Persistence

- Joblib

Dashboard

- HTML
- CSS

---

# Key Project Features

- Enterprise machine learning architecture
- Multi-model benchmarking
- Manual and automated model optimization
- Cross-validation
- Production-ready preprocessing pipelines
- Dynamic champion model selection
- Independent model evaluation
- Business value analysis
- Interactive executive dashboard
- Automatic executive assessment
- Enterprise governance reporting
- Fully reproducible workflow

---

# Future Enhancements

Potential future extensions include:

- Time-series forecasting
- Real-time model inference
- Drift detection
- Explainable AI (SHAP)
- Online learning
- Automated model retraining
- MLOps deployment
- Cloud deployment
- API integration
- Streaming analytics

---


# Author

**Abdoulaye Diop**

MBA | Data Scientist | AI Engineer | Machine Learning | Operations Research | Supply Chain Analytics | Predictive Analytics



---
