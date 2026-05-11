# Practical 2: Data Wrangling II

import numpy as np
import pandas as pd


data = {
    "Student_ID": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Name": ["Amit", "Ravi", "Sita", "Geeta", "Rahul", "Kiran", "Anita", "Vikas", "Neha", "Rohit"],
    "Math": [78, 85, np.nan, 95, 60, 72, 88, 200, 55, 66],
    "Science": [82, 90, 75, 85, np.nan, 70, 95, 88, 60, 65],
    "English": [70, 88, 92, 80, 75, 85, 90, 95, 60, 50],
    "Attendance": [85, 90, 80, 95, 88, 92, 87, 300, 75, 70],
}

df = pd.DataFrame(data)
numeric_columns = ["Math", "Science", "English", "Attendance"]

print("Original academic performance dataset:")
print(df)

print("\nMissing values before cleaning:")
print(df.isnull().sum())

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nOutliers detected with IQR method:")
for column in numeric_columns:
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr

    outliers = df[(df[column] < lower_limit) | (df[column] > upper_limit)][["Student_ID", "Name", column]]
    print(f"\n{column}:")
    print("Lower limit:", lower_limit)
    print("Upper limit:", upper_limit)
    print(outliers if not outliers.empty else "No outliers")

    df[column] = df[column].clip(lower=lower_limit, upper=upper_limit)

df["Attendance"] = df["Attendance"].clip(lower=0, upper=100)
df["Math_log"] = np.log1p(df["Math"])
df["Average"] = df[["Math", "Science", "English"]].mean(axis=1)

print("\nCleaned dataset after missing value treatment, outlier treatment, and transformation:")
print(df)

print("\nSummary statistics after preprocessing:")
print(df.describe())
