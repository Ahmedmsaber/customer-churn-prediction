# Customer Churn Prediction — Telecom

An end-to-end machine learning project that predicts which telecom customers are likely to cancel their subscription (churn), so a retention team can act before they leave.

## Overview

The project covers the full workflow:

1. **Exploratory data analysis** — churn distribution and how churn varies by contract type, internet service, tenure and monthly charges.
2. **Data cleaning & feature engineering** — fixing the text-formatted `TotalCharges` column, dropping incomplete rows and the ID column, and encoding all categorical variables with one-hot encoding inside an sklearn `Pipeline` (so preprocessing is fitted on training data only — no leakage).
3. **Model comparison** — Logistic Regression, Random Forest and XGBoost trained on the same stratified 80/20 split and compared on five metrics.
4. **Evaluation** — ROC curves for all models, a confusion matrix and the most influential features for the best model.

## Dataset

- **Source:** the well-known IBM Telco Customer Churn dataset (public sample data from IBM), downloaded from IBM's GitHub repository (`IBM/telco-customer-churn-on-icp4d`).
- **Size:** 7,043 customers × 21 columns. After cleaning (11 rows with blank `TotalCharges` removed): **7,032 customers**.
- **Target:** `Churn` (Yes/No). Overall churn rate: **26.5%**.

## Key EDA findings

| Segment | Churn rate |
|---|---|
| Month-to-month contract | **42.7%** |
| One-year contract | 11.3% |
| Two-year contract | **2.8%** |
| Fiber optic internet | **41.9%** |
| DSL internet | 19.0% |
| No internet service | 7.4% |

Churn is heavily concentrated among new customers (short tenure), month-to-month contracts and fiber-optic subscribers.

**Churn rate by tenure band:**

| Tenure | Churn rate |
|---|---|
| 0–12 months | 39.7% |
| 13–24 months | 28.4% |
| 25–48 months | 19.0% |
| 49–72 months | 10.2% |

## Results

Test set: 1,407 customers (stratified 20% split, `random_state=42`).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.805** | **0.650** | **0.575** | **0.610** | **0.836** |
| XGBoost | 0.785 | 0.607 | 0.537 | 0.570 | 0.828 |
| Random Forest | 0.788 | 0.624 | 0.505 | 0.558 | 0.815 |

Logistic Regression was the best model on this dataset — a useful reminder that a well-prepared linear model can beat ensembles on tabular data of this size. Its confusion matrix (threshold 0.5): 917 true negatives, 215 true positives, 116 false positives, 159 false negatives. The strongest single predictor was **tenure** (longer-tenured customers churn far less), followed by contract type and total charges.

**Confusion matrix — Logistic Regression (threshold 0.5):**

| | Predicted: stays | Predicted: churns |
|---|---|---|
| **Actually stays** | 917 | 116 |
| **Actually churns** | 159 | 215 |

**Most influential features (Logistic Regression):**

- **Tenure** — the strongest single predictor; longer-tenured customers churn far less
- **Contract type**
- **Total charges**

## Conclusion

- Contract type is the clearest lever: moving customers from month-to-month to annual contracts is associated with roughly a **4× lower** churn rate, and two-year contracts with a **15× lower** rate.
- Fiber-optic customers churn at 41.9% despite paying the highest charges — a pricing or service-quality problem worth investigating.
- The model catches about 57% of churners at the default threshold; lowering the decision threshold would trade precision for recall if the retention team prefers to contact more at-risk customers.

## Project structure

```
customer-churn-prediction/
├── data/telco_churn.csv     # raw dataset
├── analysis.py              # EDA — prints summary, saves charts to images/
├── train_model.py           # training, evaluation, model charts
├── model_results.csv        # metrics table produced by train_model.py
├── images/                  # all generated charts
└── requirements.txt
```

## How to run

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

python analysis.py              # EDA charts -> images/
python train_model.py           # metrics table, ROC curves, confusion matrix
```

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · matplotlib · seaborn
