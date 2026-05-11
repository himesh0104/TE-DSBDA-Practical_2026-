# Practical 4: Linear Regression on Boston Housing

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


DATA_URL = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"
DATA_PATH = Path(__file__).with_name("BostonHousing.csv")


df = pd.read_csv(DATA_PATH if DATA_PATH.exists() else DATA_URL)

print("Dataset source:")
print(DATA_PATH if DATA_PATH.exists() else DATA_URL)
print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())

X = df.drop("medv", axis=1)
y = df["medv"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

results = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred})

print("\nModel coefficients:")
print(pd.Series(model.coef_, index=X.columns))
print("Intercept:", model.intercept_)

print("\nActual vs predicted values:")
print(results.head(10))

print("\nEvaluation metrics:")
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("Root Mean Squared Error:", mean_squared_error(y_test, y_pred) ** 0.5)
print("R2 Score:", r2_score(y_test, y_pred))
