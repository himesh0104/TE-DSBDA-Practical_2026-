# Practical 8: Titanic Data Visualization

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


OUTPUT_DIR = Path(__file__).with_name("plots")
OUTPUT_DIR.mkdir(exist_ok=True)
DATA_PATH = Path(__file__).with_name("titanic.csv")

titanic = pd.read_csv(DATA_PATH) if DATA_PATH.exists() else sns.load_dataset("titanic")

print("First 5 rows:")
print(titanic.head())

print("\nDataset information:")
titanic.info()

print("\nMissing values:")
print(titanic.isnull().sum())

print("\nImportant patterns to observe:")
print("1. More females survived than males.")
print("2. First-class passengers generally had a higher survival rate.")
print("3. Age and fare distributions are skewed, so visual inspection helps.")

sns.set_theme(style="whitegrid")

plots = [
    ("survival_count.png", lambda: sns.countplot(x="survived", data=titanic), "Survival Count (0 = No, 1 = Yes)"),
    ("survival_by_gender.png", lambda: sns.countplot(x="sex", hue="survived", data=titanic), "Survival by Gender"),
    ("survival_by_class.png", lambda: sns.countplot(x="pclass", hue="survived", data=titanic), "Survival by Passenger Class"),
    ("age_distribution.png", lambda: sns.histplot(titanic["age"].dropna(), bins=30, kde=True), "Age Distribution"),
    ("fare_distribution.png", lambda: sns.histplot(titanic["fare"], bins=30, kde=True), "Fare Distribution"),
]

for filename, plot_function, title in plots:
    plt.figure(figsize=(8, 5))
    plot_function()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename)
    plt.close()

print(f"\nPlots saved in: {OUTPUT_DIR}")
