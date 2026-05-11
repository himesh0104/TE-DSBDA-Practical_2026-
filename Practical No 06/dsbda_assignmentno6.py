# Practical 6: Naive Bayes Classification on Iris Dataset

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB


DATA_PATH = Path(__file__).with_name("Iris.csv")

dataset = pd.read_csv(DATA_PATH)

dataset = dataset.drop(columns=["Id"], errors="ignore")
dataset.columns = [column.strip().lower().replace(" ", "_") for column in dataset.columns]

if "species" not in dataset.columns:
    raise ValueError("The Iris dataset must contain a species column.")

print("Iris dataset:")
print(dataset.head())
print("\nDataset shape:", dataset.shape)
print("\nClass distribution:")
print(dataset["species"].value_counts())

X = dataset.drop("species", axis=1)
y = dataset["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y
)

model = GaussianNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

print("\nClasses:", list(model.classes_))
print("\nConfusion Matrix:")
print(cm)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Sample predictions:")
sample_results = X_test.copy()
sample_results["Actual"] = y_test.values
sample_results["Predicted"] = y_pred
print(sample_results.head(10))
