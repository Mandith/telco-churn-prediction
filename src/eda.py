"""Task 1: Exploratory Data Analysis. Saves figures to outputs/figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from preprocess import ROOT, NUMERIC_COLS, load_clean_data

FIG_DIR = ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")


def save(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / name, dpi=150)
    plt.close()


def main():
    df = load_clean_data()
    lines = []
    lines.append(f"Shape after cleaning: {df.shape}")
    lines.append(f"Missing values per column:\n{df.isna().sum().to_string()}")
    lines.append(f"\nNumeric summary:\n{df[NUMERIC_COLS].describe().round(2).to_string()}")
    churn_rate = df["Churn"].mean()
    lines.append(f"\nChurn rate: {churn_rate:.2%}")

    # 1. Class distribution
    plt.figure(figsize=(5, 4))
    ax = sns.countplot(x=df["Churn"].map({0: "No", 1: "Yes"}), order=["No", "Yes"])
    for p in ax.patches:
        ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom")
    plt.title("Class distribution (Churn)")
    plt.xlabel("Churn")
    save("01_class_distribution.png")

    # 2. Numeric distributions by churn
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, NUMERIC_COLS):
        sns.histplot(data=df, x=col, hue=df["Churn"].map({0: "No", 1: "Yes"}),
                     kde=True, ax=ax, element="step")
        ax.set_title(f"{col} by churn")
    save("02_numeric_distributions.png")

    # 3. Boxplots (outlier check)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, col in zip(axes, NUMERIC_COLS):
        sns.boxplot(x=df["Churn"].map({0: "No", 1: "Yes"}), y=df[col], ax=ax)
        ax.set_xlabel("Churn")
        ax.set_title(col)
    save("03_boxplots.png")

    # 4. Churn rate by key categorical features
    cat_cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
                "OnlineSecurity", "PaperlessBilling", "SeniorCitizen", "gender"]
    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    for ax, col in zip(axes.ravel(), cat_cols):
        rates = df.groupby(col)["Churn"].mean().sort_values(ascending=False) * 100
        sns.barplot(x=rates.index.astype(str), y=rates.values, ax=ax)
        ax.set_title(f"Churn rate (%) by {col}")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=25)
        lines.append(f"\nChurn rate (%) by {col}:\n{rates.round(1).to_string()}")
    save("04_churn_rate_by_category.png")

    # 5. Correlation heatmap (numeric + target)
    plt.figure(figsize=(6, 5))
    corr = df[NUMERIC_COLS + ["SeniorCitizen", "Churn"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation matrix")
    save("05_correlation_heatmap.png")
    lines.append(f"\nCorrelation with Churn:\n{corr['Churn'].round(3).to_string()}")

    (ROOT / "outputs" / "eda_summary.txt").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nFigures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
