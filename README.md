# NYC Taxi Fare Prediction & Data Drift Monitoring

## Project Overview

This project develops an end-to-end Machine Learning solution to predict NYC taxi fares and monitor changes in data distributions and model performance.

The project uses the NYC Yellow Taxi January 2019 dataset and implements Ridge Regression for fare prediction. It also incorporates Explainable AI (SHAP), data drift detection, and a Streamlit dashboard for interactive monitoring.

## Objectives

- Predict taxi fares using Machine Learning.
- Identify important features influencing fare predictions.
- Compare reference and production data distributions.
- Monitor model performance using evaluation metrics.
- Build an interactive dashboard for predictions and monitoring.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- SciPy
- Matplotlib and Seaborn
- SHAP
- Streamlit
- Jupyter Notebook

## Project Workflow

1. Exploratory Data Analysis (EDA)
2. Data Cleaning and Preprocessing
3. Feature Engineering
4. Model Training using Linear Regression and Ridge Regression
5. Model Evaluation
6. Explainable AI using SHAP
7. Data Drift Detection
8. Model Performance Monitoring
9. Interactive Streamlit Dashboard

## Machine Learning Model

**Selected Model:** Ridge Regression

**Target Variable:** `fare_amount`

**Numerical Features:**
- trip_distance
- passenger_count
- pickup_hour

**Categorical Features:**
- RatecodeID
- PULocationID
- DOLocationID
- pickup_dow
- is_weekend

## Model Performance

The Ridge Regression model achieved the following results on the production dataset:

| Metric | Result |
|---|---:|
| MAE | 1.4941 |
| RMSE | 2.4416 |
| R² Score | 0.9408 |

## Explainable AI – SHAP

SHAP was used to understand the contribution of individual features to model predictions.

The project includes:
- SHAP Feature Importance Plot
- SHAP Beeswarm Plot
- SHAP Waterfall Plot

## Data Drift Monitoring

Reference dataset: January 1–14, 2019

Production dataset: January 15–31, 2019

Monitoring techniques include:
- Kolmogorov–Smirnov (KS) Test
- Wasserstein Distance
- Cramér's V
- Machine Learning-based Drift Detection

The drift classifier achieved an ROC-AUC of approximately 0.5475.

## Streamlit Dashboard

The interactive dashboard includes:

1. Taxi Fare Prediction
2. Model Evaluation
3. Explainable AI
4. Data Drift Monitoring
5. Performance Alerts

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd taxi_fare_drift_monitor
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit dashboard

```bash
streamlit run App.py
```

## Project Note

This project uses an offline reference and production dataset split for retrospective drift and performance monitoring. The performance alerts use project-defined demonstration thresholds and do not represent a live production monitoring system.

## Author

Data Science Portfolio Project

