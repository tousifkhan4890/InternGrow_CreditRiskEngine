# InternGrow Machine Learning Track — Task 1
## Predictive Credit Risk Engine

**Intern:** Tousif Khan
**Internship:** InternGrow — Machine Learning Track
**Task:** Evaluate creditworthiness using classification models and handle
imbalanced financial data with SMOTE.

---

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

## Project Workflow

1. **Exploratory Data Analysis (EDA)** — understand the data before touching it
2. **Data Cleaning** — fix real data quality issues found during EDA
3. **Modeling** — scale features, balance classes with SMOTE, train 2 models
4. **Evaluation** — compare models with F1-Score, ROC-AUC, and visual plots

## How to run

1. Download `cs-training.csv` from the "Give Me Some Credit" Kaggle dataset
   and place it in the project folder.
2. Install dependencies and run:

```bash
pip install -r requirements.txt
jupyter notebook InternGrow_CreditRiskEngine.ipynb
```

(Or open and run the notebook directly in Google Colab.)

---

## Visualizations & Explanations

### 1. Target Distribution
![Target Distribution](images/eda_target_distribution.png)

**Why this graph:** Before building any model, it's important to see how
balanced (or imbalanced) the outcome we're predicting actually is.

**What it shows:** The vast majority of borrowers (~93%) did **not** default,
while only a small minority (~7%) did. This confirms the dataset is heavily
imbalanced.

**Why it matters:** A model trained on this data as-is would be tempted to
just predict "no default" every time and still score ~93% accuracy — while
being completely useless at catching actual defaulters. This single chart is
the justification for why SMOTE is used later in the pipeline.

---

### 2. Outlier Detection (Boxplot)
![Outliers](images/eda_outliers_utilization.png)

**Why this graph:** Financial datasets often contain extreme or invalid
entries caused by data-entry errors or edge cases. A boxplot is the fastest
way to visually spot these.

**What it shows:** The `RevolvingUtilizationOfUnsecuredLines` column
(credit card balance ÷ credit limit) should logically stay close to 0–1, but
the boxplot reveals several extreme outliers going far beyond that range.

**Why it matters:** Without capping these outliers, they would disproportionately
skew the scaling step and confuse the models into overweighting a few broken
data points instead of learning real patterns. This graph is the evidence
behind the outlier-capping step done during data cleaning.

---

### 3. Correlation Heatmap
![Correlation Heatmap](images/eda_correlation_heatmap.png)

**Why this graph:** Understanding how features relate to each other — and to
the target — helps sanity-check the data and spot redundant features.

**What it shows:** A grid of correlation values between every pair of
features. Warmer colors (closer to +1) indicate features that increase
together; cooler colors (closer to -1) indicate an inverse relationship.

**Why it matters:** This confirms which features (e.g. late-payment history
columns) are most related to `default`, and checks that no two features are
so highly correlated with each other that they'd cause redundancy in the
model. It's a standard EDA checkpoint before modeling.

---

### 4. ROC Curve Comparison
![ROC Curve](images/roc_curve_comparison.png)

**Why this graph:** Since the dataset is imbalanced, plain accuracy is
misleading. The ROC curve shows how well each model separates defaulters
from non-defaulters across every possible decision threshold.

**What it shows:** Both Logistic Regression and Decision Tree curves plotted
together, bowing toward the top-left corner (better) rather than the
diagonal "chance" line.

**Why it matters:** The Area Under the Curve (AUC) summarizes each model's
overall ability to distinguish the two classes in a single number —
this is the primary metric used to judge which model performs better
overall, independent of any single threshold choice.

---

### 5. Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

**Why this graph:** Numbers like F1-Score and ROC-AUC are useful summaries,
but a confusion matrix shows exactly *where* the best model is right and
wrong.

**What it shows:** A 2x2 grid comparing actual vs. predicted labels —
how many defaulters were correctly caught (true positives), how many
were missed (false negatives), how many good borrowers were incorrectly
flagged (false positives), and how many were correctly cleared (true
negatives).

**Why it matters:** In credit risk, missing an actual defaulter (false
negative) is usually far more costly to a bank than incorrectly flagging a
safe borrower (false positive). This chart makes that trade-off visible and
concrete, rather than hidden inside one aggregate score.

---

### 6. Feature Importance
![Feature Importance](images/feature_importance.png)

**Why this graph:** Beyond just knowing *that* a model works, it's important
to understand *what* it's actually basing its decisions on.

**What it shows:** Two side-by-side bar charts — one showing which features
the Decision Tree relied on most (built-in importance scores), and one
showing which features had the largest absolute coefficients in the
Logistic Regression model.

**Why it matters:** This turns the model from a "black box" into something
explainable — for example, showing that late-payment history and credit
utilization are the strongest predictors of default makes intuitive sense
to a human reviewer, and this kind of explainability is often a requirement
in real-world credit scoring systems (regulators require lenders to justify
why credit was denied).

---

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

## Author
**Tousif Khan** — InternGrow Machine Learning Track, 2026
