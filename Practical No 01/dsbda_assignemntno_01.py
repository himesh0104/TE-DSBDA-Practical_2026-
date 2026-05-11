# Practical 1: Data Wrangling I

from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path(__file__).with_name("StudentsPerformance.csv")


def min_max_normalize(series: pd.Series) -> pd.Series:
    return (series - series.min()) / (series.max() - series.min())


df = pd.read_csv(DATA_PATH)

print("Dataset source:")
print("Students Performance in Exams dataset, available on Kaggle.")
print(f"Local file used for this practical: {DATA_PATH}")

print("\nFirst 5 rows:")
print(df.head())

print("\nVariable descriptions:")
variable_descriptions = {
    "gender": "Student gender, categorical",
    "race/ethnicity": "Student group, categorical",
    "parental level of education": "Parents' education level, categorical",
    "lunch": "Lunch type, categorical",
    "test preparation course": "Whether test preparation was completed, categorical",
    "math score": "Math marks, numeric",
    "reading score": "Reading marks, numeric",
    "writing score": "Writing marks, numeric",
}
for column, description in variable_descriptions.items():
    print(f"{column}: {description}")

print("\nMissing values:")
print(df.isnull().sum())

print("\nInitial statistics:")
print(df.describe(include="all"))

print("\nDataFrame dimensions:")
print("Shape:", df.shape)
print("Size:", df.size)
print("Number of dimensions:", df.ndim)

print("\nOriginal data types:")
print(df.dtypes)

categorical_columns = [
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course",
]
score_columns = ["math score", "reading score", "writing score"]

for column in categorical_columns:
    df[column] = df[column].astype("category")

for column in score_columns:
    df[f"{column}_normalized"] = min_max_normalize(df[column])

df["average_score"] = df[score_columns].mean(axis=1)
df["passed"] = np.where(df["average_score"] >= 40, "yes", "no")

encoded_df = pd.get_dummies(df, columns=categorical_columns + ["passed"], drop_first=True)

print("\nData types after formatting:")
print(df.dtypes)

print("\nDataset after normalization:")
print(df.head())

print("\nDataset after converting categorical variables to quantitative dummy variables:")
print(encoded_df.head())
