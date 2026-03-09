# CS422 — Data Mining
### Loan Credit Worthiness Analysis
**Northeastern Illinois University | Spring 2026**

---

## Overview

This repository contains the coursework notebook for CS422 Data Mining, applying foundational data science techniques to a real-world loan application dataset. The project demonstrates a complete data pipeline — from raw ingestion through cleaning, encoding, modeling, and evaluation — using two complementary classification approaches to assess applicant credit worthiness.

The models in this notebook are built to showcase semester learnings and are illustrative in nature. They are not validated against real-world credit values and should not be interpreted as a production-ready credit decisioning system.

---

## Repository Structure

```
├── CS422V2.ipynb          # Main analysis notebook
├── loan_data.csv          # Source dataset (76,808 loan application records)
└── README.md
```

---

## Dataset

| Attribute | Detail |
|---|---|
| Source | `loan_data.csv` |
| Records | 76,808 (76,807 after cleaning) |
| Domain | Consumer loan applications |
| Key features | Credit score, income, employment experience, loan intent, home ownership, prior defaults |

---

## What This Notebook Covers

The notebook is organized into the following data science structures:

- **Data Cleaning & Wrangling** — null handling, type coercion, duplicate removal
- **Conversion Encoding to Numeric** — one-hot encoding (logistic regression) and label encoding (decision tree)
- **Logistic Regression** — training, testing, coefficient analysis, and performance evaluation
- **Decision Tree** — training, testing, tree visualization, and feature importance

These tools combined are used to determine whether a loan applicant may be considered credit worthy based on the features available in the dataset.

---

## Models

### Logistic Regression

Predicts `loan_status` (approved / denied) using all encoded features.

| Metric | Score |
|---|---|
| Accuracy | 0.8293 |
| Precision | 0.7186 |
| Recall | 0.3876 |
| F1-Score | 0.5036 |

The high accuracy of 82.9% indicates the model has meaningful learning from the data. However, the F1 score of 0.50 signals a class imbalance issue — the model is better at predicting denials than approvals, which is the less operationally useful outcome. The recall of 38.8% means the model missed 61% of genuinely creditworthy applicants in the test set. Known improvement areas include feature scaling via `StandardScaler`, class weight balancing, and regularisation tuning via `GridSearchCV`.

---

### Decision Tree

Predicts `previous_loan_defaults_on_file` using all encoded features.

| Metric | Score |
|---|---|
| Accuracy | 0.7375 |
| Approval Recall | 0.96 |
| Denial Recall | 0.51 |
| Macro F1 | 0.72 |

The decision tree surfaces a primary credit score threshold of **623.5** at the root node — applicants scoring at or above this value are classified as credit worthy. The high approval recall of 96% means the model catches nearly all eligible applicants. The visualization is clearly illustrated and the threshold is directly interpretable without statistical background.

> **Important Disclaimer:** The 623.5 credit score threshold is not a definitive pass/fail rule. It is a primary signal which informs the credit decision in conjunction with supplementary qualitative analysis. Employment stability, debt-to-income ratio, payment history, and broader economic context are examples of the inputs a human underwriter would layer on top of any model output before a final determination is made.

---

## Why Two Different Target Variables

The two models intentionally predict different target variables — `loan_status` versus `previous_loan_defaults_on_file`. This was done by design. Running logistic regression across all columns targeting the same outcome would crowd the data and introduce noise that obscures the analysis. By isolating the target variables, each model answers a more focused question and produces more interpretable results.

Both metrics need to be utilized together to perform a thorough analysis of loanability for any applicant. The logistic regression and decision tree are not competing tools — they are complementary ones. The decision tree excels at producing an interpretable, threshold-driven classification. The logistic regression adds probabilistic depth and captures the directional influence of individual features. Used in conjunction with one another, and alongside qualitative underwriting judgment, they form a more complete picture of credit risk than either could produce alone.

---

## Known Limitations

- Models are not validated against real-world credit benchmarks
- Feature scaling not yet applied to logistic regression inputs
- `GridSearchCV` hyperparameter tuning not yet implemented
- No cross-validation — metrics reflect a single train/test split
- Class imbalance in target variables not yet addressed
- Models predict different targets — direct metric comparisons should be interpreted with caution

---

## Dependencies

```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

Install all dependencies with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## How to Run

1. Clone the repository
2. Place `loan_data.csv` in the same directory as the notebook
3. Launch Jupyter Notebook or JupyterLab
4. Run all cells sequentially from top to bottom

> **Note:** Cells must be run in order. Running cells out of sequence will produce `NameError` exceptions due to variable dependencies across cells.

---

## Academic Context

This project was completed as part of CS422 — Data Mining at Northeastern Illinois University. The dataset is used for educational purposes. The findings are illustrative of the data science workflow and should be read in that context.
