# analysis.py
# CSC381 Term Project - Statistical Analysis
# Name: Carson

import os
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

DATA_PATH = os.path.join("data", "student_performance.csv")

def main():
    # -----------------------------
    # 1) Load dataset
    # -----------------------------
    df = pd.read_csv(DATA_PATH)

    # -----------------------------
    # 2) Basic preprocessing
    # -----------------------------
    # Drop rows with missing values in columns we use (simple + reproducible)
    # NOTE: update these column names to match your CSV exactly
    group_col = "sex"         # example categorical: 'F'/'M'
    score_col = "G3"          # example numeric outcome: final grade
    numeric_x = "studytime"   # example numeric
    numeric_y = "G3"          # example numeric (can be same as score_col)

    needed_cols = [group_col, score_col, numeric_x, numeric_y]
    df = df.dropna(subset=needed_cols)

    # Ensure numeric columns are numeric
    for col in [score_col, numeric_x, numeric_y]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[score_col, numeric_x, numeric_y])

    # -----------------------------
    # 3) Print dataset info (nice for report)
    # -----------------------------
    print("Dataset shape:", df.shape)
    print("Columns used:", needed_cols)
    print()

    # -----------------------------
    # 4) Research Question #1: Group difference (t-test)
    # Example: Do final grades differ between male and female students?
    # -----------------------------
    groups = df[group_col].unique()
    if len(groups) != 2:
        raise ValueError(f"{group_col} must have exactly 2 groups for a t-test. Found: {groups}")

    g1, g2 = groups[0], groups[1]
    data_g1 = df.loc[df[group_col] == g1, score_col]
    data_g2 = df.loc[df[group_col] == g2, score_col]

    print("Group comparison (t-test)")
    print(f"Group 1 ({group_col}={g1}) n={len(data_g1)} mean={data_g1.mean():.4f}")
    print(f"Group 2 ({group_col}={g2}) n={len(data_g2)} mean={data_g2.mean():.4f}")
    print()

    # 4a) Normality test (Shapiro-Wilk) on each group
    # H0: data is normal, H1: data is not normal
    shapiro_g1 = stats.shapiro(data_g1)
    shapiro_g2 = stats.shapiro(data_g2)
    print("Normality (Shapiro-Wilk)")
    print(f"{group_col}={g1}: W={shapiro_g1.statistic:.6f}, p={shapiro_g1.pvalue:.6f}")
    print(f"{group_col}={g2}: W={shapiro_g2.statistic:.6f}, p={shapiro_g2.pvalue:.6f}")
    print()

    # 4b) Homogeneity of variance (Levene)
    # H0: equal variances, H1: variances differ
    levene_res = stats.levene(data_g1, data_g2)
    print("Homogeneity (Levene)")
    print(f"W={levene_res.statistic:.6f}, p={levene_res.pvalue:.6f}")
    print()

    # 4c) t-test (use Welch if variances unequal)
    equal_var = levene_res.pvalue >= 0.05
    t_res = stats.ttest_ind(data_g1, data_g2, equal_var=equal_var)
    print("t-test result")
    print(f"equal_var={equal_var}")
    print(f"t={t_res.statistic:.6f}, p={t_res.pvalue:.6f}")
    print()

    # -----------------------------
    # 5) Research Question #2: Correlation (Pearson)
    # Example: Is study time related to final grade?
    # -----------------------------
    x = df[numeric_x]
    y = df[numeric_y]

    # Normality check for correlation variables (common to report)
    shapiro_x = stats.shapiro(x)
    shapiro_y = stats.shapiro(y)
    print("Correlation analysis (Pearson)")
    print("Normality (Shapiro-Wilk) for correlation variables")
    print(f"{numeric_x}: W={shapiro_x.statistic:.6f}, p={shapiro_x.pvalue:.6f}")
    print(f"{numeric_y}: W={shapiro_y.statistic:.6f}, p={shapiro_y.pvalue:.6f}")
    print()

    pearson_r = stats.pearsonr(x, y)
    print("Pearson correlation result")
    print(f"r={pearson_r.statistic:.6f}, p={pearson_r.pvalue:.6f}")
    print()

    # -----------------------------
    # 6) Simple plots (saved, not shown)
    # -----------------------------
    os.makedirs("plots", exist_ok=True)

    # Boxplot for group comparison
    plt.figure()
    df.boxplot(column=score_col, by=group_col)
    plt.title(f"{score_col} by {group_col}")
    plt.suptitle("")  # remove auto title
    plt.ylabel(score_col)
    plt.savefig(os.path.join("plots", "boxplot_group_comparison.png"), dpi=200)
    plt.close()

    # Scatter plot for correlation
    plt.figure()
    plt.scatter(x, y)
    plt.xlabel(numeric_x)
    plt.ylabel(numeric_y)
    plt.title(f"Scatter: {numeric_x} vs {numeric_y}")
    plt.savefig(os.path.join("plots", "scatter_correlation.png"), dpi=200)
    plt.close()

    print("Saved plots to /plots")
    print("Done.")

if __name__ == "__main__":
    main()