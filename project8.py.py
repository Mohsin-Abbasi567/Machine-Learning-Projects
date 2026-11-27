import pandas as pd
from pathlib import Path

# Dataset path
project_folder = Path(__file__).resolve().parent
dataset_path = project_folder / "bank-full.csv"

# Load dataset
df = pd.read_csv(dataset_path, sep=";")

# Select numeric columns
numeric_cols = [
    "age",
    "balance",
    "duration",
    "campaign",
    "pdays",
    "previous"
]

# Simple anomaly detection using IQR
anomaly_count = 0

for col in numeric_cols:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    anomalies = df[
        (df[col] < lower) |
        (df[col] > upper)
    ]

    print(f"{col} -> Anomalies Found: {len(anomalies)}")

    anomaly_count += len(anomalies)

print("\nPROJECT 8 COMPLETED SUCCESSFULLY")
print("Total Detected Anomalies:", anomaly_count)