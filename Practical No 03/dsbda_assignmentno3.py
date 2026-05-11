# Practical 3: Descriptive Statistics

import pandas as pd
from sklearn.datasets import load_iris


data = {
    "Name": ["Amit", "Ravi", "Sita", "Geeta", "Rahul", "Kiran", "Anita", "Vikas", "Neha", "Rohit"],
    "Department": ["IT", "HR", "IT", "HR", "IT", "Sales", "Sales", "HR", "IT", "Sales"],
    "Age": [22, 25, 23, 26, 24, 27, 28, 29, 23, 26],
    "Income": [25000, 30000, 27000, 32000, 26000, 35000, 36000, 34000, 28000, 33000],
}

df = pd.DataFrame(data)

print("Dataset:")
print(df)

print("\nDepartment-wise income summary:")
summary = df.groupby("Department")["Income"].agg(["mean", "median", "min", "max", "std"])
print(summary)

print("\nDepartment-wise age summary:")
print(df.groupby("Department")["Age"].describe())

iris_bunch = load_iris(as_frame=True)
iris = iris_bunch.frame.rename(columns={"target": "species"})
iris["species"] = iris["species"].map(dict(enumerate(iris_bunch.target_names)))

print("\nIris dataset basic statistical details grouped by species:")
for species, species_df in iris.groupby("species"):
    print(f"\nSpecies: {species}")
    print(species_df.drop(columns="species").describe(percentiles=[0.25, 0.5, 0.75]))
