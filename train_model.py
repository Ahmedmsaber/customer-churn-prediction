"""
Model training and evaluation for Telco Customer Churn prediction.

Pipeline:
    clean data -> encode/scale features -> stratified train/test split ->
    train Logistic Regression, Random Forest and XGBoost ->
    compare metrics -> save confusion matrix, ROC curves and feature
    importance charts for the best model.

Run:
    python train_model.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DATA_PATH = os.path.join("data", "telco_churn.csv")
IMG_DIR = "images"
RANDOM_STATE = 42


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # TotalCharges arrives as text with a few blank values -> coerce to float
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])
    df = df.drop(columns=["customerID"])
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df


def main() -> None:
    os.makedirs(IMG_DIR, exist_ok=True)
    df = load_and_clean(DATA_PATH)
    print(f"Clean dataset: {df.shape[0]} rows, churn rate {df['Churn'].mean():.1%}")

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical_features = [c for c in X.columns if c not in numeric_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }

    rows = []
    fitted = {}
    plt.figure(figsize=(7, 5))
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_proba),
        })

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {rows[-1]['ROC-AUC']:.3f})")

    results = pd.DataFrame(rows).set_index("Model").round(4)
    print("\n=== Model comparison (test set) ===")
    print(results.to_string())
    results.to_csv("model_results.csv")

    # ROC curves for all models
    plt.plot([0, 1], [0, 1], "k--", label="Random (AUC = 0.500)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Churn Prediction")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "roc_curves.png"), dpi=120)
    plt.close()

    # Best model by ROC-AUC -> confusion matrix + feature importance
    best_name = results["ROC-AUC"].idxmax()
    best_pipe = fitted[best_name]
    print(f"\nBest model by ROC-AUC: {best_name}")

    cm = confusion_matrix(y_test, best_pipe.predict(X_test))
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Stayed", "Churned"],
                yticklabels=["Stayed", "Churned"])
    plt.title(f"Confusion Matrix — {best_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "confusion_matrix.png"), dpi=120)
    plt.close()
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(cm)

    feature_names = best_pipe.named_steps["prep"].get_feature_names_out()
    best_model = best_pipe.named_steps["model"]
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
    else:  # linear model -> use absolute coefficient magnitude
        importances = np.abs(best_model.coef_[0])
    fi = (pd.Series(importances, index=feature_names)
          .sort_values(ascending=False).head(10))
    plt.figure(figsize=(7, 4))
    sns.barplot(x=fi.values, y=[n.split("__", 1)[-1] for n in fi.index],
                hue=[n.split("__", 1)[-1] for n in fi.index],
                palette="viridis", legend=False)
    plt.title(f"Top 10 Feature Importances — {best_name}")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "feature_importance.png"), dpi=120)
    plt.close()
    print("\nTop 10 features:")
    print(fi.round(4).to_string())

    print(f"\nCharts saved to {IMG_DIR}/ and metrics to model_results.csv")


if __name__ == "__main__":
    main()
