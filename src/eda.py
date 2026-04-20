import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def run_eda(file_path):
    df = pd.read_csv(file_path)
    os.makedirs("outputs/plots", exist_ok=True)

    # Loan status distribution
    plt.figure(figsize=(6,4))
    sns.countplot(x='loan_status', data=df)
    plt.title("Loan Status Distribution (0=Rejected, 1=Approved)")
    plt.savefig("outputs/plots/loan_status_distribution.png")
    plt.close()

    # Income vs Loan Status
    plt.figure(figsize=(6,4))
    sns.boxplot(x='loan_status', y='income_annum', data=df)
    plt.title("Income vs Loan Status")
    plt.savefig("outputs/plots/income_vs_status.png")
    plt.close()

    # CIBIL vs Loan Status
    plt.figure(figsize=(6,4))
    sns.boxplot(x='loan_status', y='cibil_score', data=df)
    plt.title("CIBIL Score vs Loan Status")
    plt.savefig("outputs/plots/cibil_vs_status.png")
    plt.close()

    # Correlation heatmap
    plt.figure(figsize=(8,6))
    sns.heatmap(df.corr(numeric_only=True), cmap='coolwarm')
    plt.title("Correlation Heatmap")
    plt.savefig("outputs/plots/correlation_heatmap.png")
    plt.close()

    print("EDA done. Plots saved in outputs/plots/")