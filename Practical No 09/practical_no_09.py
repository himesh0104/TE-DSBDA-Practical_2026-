# Practical 9: Titanic Boxplot by Gender and Survival

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


OUTPUT_DIR = Path(__file__).with_name("plots")
OUTPUT_DIR.mkdir(exist_ok=True)
DATA_PATH = Path(__file__).with_name("titanic.csv")

titanic = pd.read_csv(DATA_PATH) if DATA_PATH.exists() else sns.load_dataset("titanic")
titanic_clean = titanic.dropna(subset=["age"]).copy()
titanic_clean["survived_label"] = titanic_clean["survived"].map({0: "Not Survived", 1: "Survived"})

print("Columns used for this practical: sex, age, survived")
print("\nMissing age values removed:", titanic["age"].isnull().sum())
print("\nClean dataset shape:", titanic_clean.shape)

sns.set_theme(style="whitegrid")

plt.figure(figsize=(9, 6))
sns.boxplot(x="sex", y="age", hue="survived_label", data=titanic_clean, palette="Set2")
plt.title("Age Distribution by Gender and Survival")
plt.xlabel("Gender")
plt.ylabel("Age")
plt.legend(title="Survival Status")
plt.tight_layout()
output_path = OUTPUT_DIR / "age_by_gender_survival_boxplot.png"
plt.savefig(output_path)
plt.close()

print("\nBoxplot inference:")
print("The plot compares age spread for male and female passengers and separates them by survival status.")
print("Outlier points, if present, show unusually high or low ages within each group.")
print(f"\nPlot saved at: {output_path}")
