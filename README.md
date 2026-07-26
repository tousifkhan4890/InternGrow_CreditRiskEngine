# InternGrow Machine Learning Track — Task 1
## Predictive Credit Risk Engine

**Intern:** Tousif Khan
**Internship:** InternGrow — Machine Learning Track
**Task:** Evaluate creditworthiness using classification models and handle
imbalanced financial data with SMOTE.

## Overview

This project builds a credit-risk classifier that predicts whether a borrower
will experience serious financial distress / **default** within 2 years. It
compares two models — **Logistic Regression** and a **Decision Tree** — and
evaluates them using **F1-Score** and **ROC-AUC**, which are more meaningful
than plain accuracy on imbalanced data.

## Dataset

**Give Me Some Credit** (Kaggle, 2011 competition) — ~150,000 real anonymized
borrower records with 10 financial features (revolving credit utilization,
age, debt ratio, monthly income, number of open credit lines, late-payment
history, real estate loans, dependents) and a binary target
(`SeriousDlqin2yrs`, renamed to `default`). The dataset is realistically
imbalanced — only ~7% of borrowers actually default.

## What it does

1. **Exploratory Data Analysis (EDA)**
   - Checks shape, data types, missing values, and summary statistics
   - Plots the target class distribution
   - Flags data quality issues found in the raw data: impossible `age == 0`
     rows, placeholder error codes (96/98) in the late-payment columns, and
     extreme outliers in `RevolvingUtilizationOfUnsecuredLines`
   - Plots a correlation heatmap across all features

2. **Data Cleaning**
   - Removes rows with `age == 0`
   - Replaces the 96/98 placeholder error codes in late-payment columns with
     the column median
   - Caps extreme outliers in `RevolvingUtilizationOfUnsecuredLines` at the
     99th percentile
   - Fills missing `MonthlyIncome` and `NumberOfDependents` with the median

3. **Modeling pipeline**
   - Stratified train/test split (keeps the real-world class ratio in both sets)
   - Feature scaling with `StandardScaler`
   - **SMOTE** (Synthetic Minority Oversampling Technique) applied to the
     *training* data only, to balance the classes before model training
   - Trains **Logistic Regression** and a **Decision Tree** classifier
   - Evaluates both models with **F1-Score**, **ROC-AUC**, and a full
     classification report

4. **Visualizations**
   - Target distribution bar chart
   - Outlier boxplot
   - Correlation heatmap
   - ROC curve comparison for both models
   - Confusion matrix for the best-performing model
   - Feature importance for both models (tree importances + logistic
     regression coefficients)

## How to run

1. Download `cs-training.csv` from the "Give Me Some Credit" Kaggle dataset
   and place it in the project folder.
2. Install dependencies and run:

```bash
pip install -r requirements.txt
jupyter notebook InternGrow_CreditRiskEngine.ipynb
```

(Or open and run the notebook directly in Google Colab.)

This produces the following plots:
- `eda_target_distribution.png`
- `eda_outliers_utilization.png`
- `eda_correlation_heatmap.png`
- `roc_curve_comparison.png`
- `confusion_matrix.png`
- `feature_importance.png`

## Results (example run)

| Model | F1-Score | ROC-AUC |
|---|---|---|
| Logistic Regression | ~0.33 | ~0.80 |
| Decision Tree | ~0.35 | ~0.81 |

*(exact numbers vary slightly depending on cleaning thresholds)*

Both models show strong ROC-AUC despite the heavy class imbalance (~7%
default rate), showing SMOTE successfully helped the models learn to
identify defaulters that would otherwise be missed.

## Tech stack
- Python, pandas, NumPy
- scikit-learn (Logistic Regression, Decision Tree, metrics)
- imbalanced-learn (SMOTE)
- matplotlib, seaborn (visualization)
