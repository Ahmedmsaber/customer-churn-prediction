"""
Exploratory Data Analysis for the Telco Customer Churn dataset.

Loads the raw data, prints a summary, and saves EDA charts to images/.

Run:
    python analysis.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA_PATH = os.path.join("data", "telco_churn.csv")
IMG_DIR = "images"
sns.set_theme(style="whitegrid")


def main() -> None:
    os.makedirs(IMG_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nChurn distribution:")
    print(df["Churn"].value_counts())
    churn_rate = (df["Churn"] == "Yes").mean()
    print(f"Overall churn rate: {churn_rate:.1%}")

    # --- Chart 1: churn distribution -------------------------------------
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Churn", hue="Churn", palette="viridis", legend=False)
    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Customers")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "churn_distribution.png"), dpi=120)
    plt.close()

    # --- Chart 2: churn rate by contract type ----------------------------
    plt.figure(figsize=(7, 4))
    contract_churn = df.groupby("Contract")["Churn"].apply(
        lambda s: (s == "Yes").mean() * 100
    ).sort_values(ascending=False)
    sns.barplot(x=contract_churn.index, y=contract_churn.values, hue=contract_churn.index,
                palette="magma", legend=False)
    plt.title("Churn Rate by Contract Type (%)")
    plt.ylabel("Churn rate (%)")
    plt.xlabel("Contract")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "churn_by_contract.png"), dpi=120)
    plt.close()
    print("\nChurn rate by contract type (%):")
    print(contract_churn.round(1).to_string())

    # --- Chart 3: tenure distribution by churn ---------------------------
    plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x="tenure", hue="Churn", bins=30,
                 multiple="dodge", palette="viridis")
    plt.title("Tenure Distribution by Churn")
    plt.xlabel("Tenure (months)")
    plt.ylabel("Customers")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "tenure_by_churn.png"), dpi=120)
    plt.close()

    # --- Chart 4: monthly charges by churn -------------------------------
    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x="Churn", y="MonthlyCharges", hue="Churn",
                palette="viridis", legend=False)
    plt.title("Monthly Charges by Churn")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "monthly_charges_by_churn.png"), dpi=120)
    plt.close()

    # --- Chart 5: churn rate by internet service -------------------------
    plt.figure(figsize=(7, 4))
    net_churn = df.groupby("InternetService")["Churn"].apply(
        lambda s: (s == "Yes").mean() * 100
    ).sort_values(ascending=False)
    sns.barplot(x=net_churn.index, y=net_churn.values, hue=net_churn.index,
                palette="magma", legend=False)
    plt.title("Churn Rate by Internet Service (%)")
    plt.ylabel("Churn rate (%)")
    plt.xlabel("Internet service")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "churn_by_internet_service.png"), dpi=120)
    plt.close()
    print("\nChurn rate by internet service (%):")
    print(net_churn.round(1).to_string())

    print(f"\nEDA charts saved to {IMG_DIR}/")


if __name__ == "__main__":
    main()
