import pandas as pd
from pathlib import Path

# Dataset path
project_folder = Path(__file__).resolve().parent
dataset_path = project_folder / "bank-full.csv"

# Load dataset
df = pd.read_csv(dataset_path, sep=";")

# Convert target
df["y"] = df["y"].map({"yes": 1, "no": 0})

# Simulated probability scores
df["predicted_probability"] = (
    df["duration"] / df["duration"].max()
)

# Calibration groups
df["probability_bin"] = pd.cut(
    df["predicted_probability"],
    bins=5
)

calibration_table = df.groupby(
    "probability_bin",
    observed=False
)["y"].mean()

print("PROJECT 12 COMPLETED SUCCESSFULLY")
print("\nCalibration Table:")
print(calibration_table)

print("\nAverage Actual Positive Rate:")
print(round(df["y"].mean(), 4))