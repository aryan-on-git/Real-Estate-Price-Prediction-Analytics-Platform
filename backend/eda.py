import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "housing_data.csv")
REPORT_DIR = os.path.join(BASE_DIR, "reports")


def run_eda() -> None:
    os.makedirs(REPORT_DIR, exist_ok=True)

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            "Dataset not found. Run train_model.py once to generate sample data or add data/housing_data.csv"
        )

    df = pd.read_csv(DATA_PATH)

    summary_path = os.path.join(REPORT_DIR, "eda_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as fp:
        fp.write("Dataset shape: " + str(df.shape) + "\n\n")
        fp.write("Missing values:\n")
        fp.write(str(df.isna().sum()) + "\n\n")
        fp.write("Numerical summary:\n")
        fp.write(str(df.describe(include="all")) + "\n")

    plt.figure(figsize=(10, 6))
    sns.histplot(df["price"], bins=40, kde=True)
    plt.title("Price Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "price_distribution.png"), dpi=130)
    plt.close()

    numeric_df = df.select_dtypes(include=["number"])
    plt.figure(figsize=(11, 8))
    sns.heatmap(numeric_df.corr(numeric_only=True), annot=True, cmap="YlGnBu", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "correlation_heatmap.png"), dpi=130)
    plt.close()

    print("EDA artifacts generated in backend/reports")


if __name__ == "__main__":
    run_eda()
