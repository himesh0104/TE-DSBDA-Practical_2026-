# Practical 10: Iris Feature Visualization and Outlier Detection

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris


OUTPUT_DIR = Path(__file__).with_name("plots")
OUTPUT_DIR.mkdir(exist_ok=True)

iris_bunch = load_iris(as_frame=True)
df = iris_bunch.frame.rename(
    columns={
        "sepal length (cm)": "sepal_length",
        "sepal width (cm)": "sepal_width",
        "petal length (cm)": "petal_length",
        "petal width (cm)": "petal_width",
        "target": "species",
    }
)
df["species"] = df["species"].map(dict(enumerate(iris_bunch.target_names)))
features = [column for column in df.columns if column != "species"]

print("Iris dataset features and types:")
print(df.dtypes)

print("\nFirst 5 rows:")
print(df.head())

print("\nSummary statistics:")
print(df.describe())

sns.set_theme(style="whitegrid")

outlier_summary = []

for column in features:
    plt.figure(figsize=(7, 5))
    sns.histplot(df[column], kde=True, bins=20, color="steelblue")
    plt.title(f"Histogram of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{column}_histogram.png")
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.boxplot(x=df[column], color="lightgreen")
    plt.title(f"Boxplot of {column}")
    plt.xlabel(column)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{column}_boxplot.png")
    plt.close()

    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr
    outlier_count = df[(df[column] < lower_limit) | (df[column] > upper_limit)].shape[0]
    outlier_summary.append(
        {
            "feature": column,
            "lower_limit": lower_limit,
            "upper_limit": upper_limit,
            "outlier_count": outlier_count,
        }
    )

    plt.figure(figsize=(7, 5))
    sns.boxplot(x="species", y=column, data=df, hue="species", palette="Set2", legend=False)
    plt.title(f"{column} Distribution by Species")
    plt.xlabel("Species")
    plt.ylabel(column)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{column}_by_species_boxplot.png")
    plt.close()

print("\nOutlier summary using IQR method:")
print(pd.DataFrame(outlier_summary))

print("\nDistribution comparison:")
print("Petal length and petal width separate Iris species more clearly than sepal measurements.")
print(f"\nPlots saved in: {OUTPUT_DIR}")
