import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Dataset path
project_folder = Path(__file__).resolve().parent
dataset_path = project_folder / "bank-full.csv"

# Load dataset
df = pd.read_csv(dataset_path, sep=";")

# Convert target
df["y"] = df["y"].map({"yes": 1, "no": 0})

# Create artificial missing values
df_missing = df.copy()

for col in ["age", "balance", "campaign"]:
    df_missing.loc[
        df_missing.sample(frac=0.1, random_state=42).index,
        col
    ] = np.nan

# Fill missing values
imputer = SimpleImputer(strategy="mean")

df_missing[["age", "balance", "campaign"]] = imputer.fit_transform(
    df_missing[["age", "balance", "campaign"]]
)

# Convert categorical data
df_encoded = pd.get_dummies(df_missing, drop_first=True)

# Features and target
X = df_encoded.drop("y", axis=1)
y = df_encoded["y"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestClassifier(random_state=42)

model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("PROJECT 2 COMPLETED SUCCESSFULLY")
print("Model Accuracy:", accuracy)