import pandas as pd
from pathlib import Path

# Dataset path
project_folder = Path(__file__).resolve().parent
dataset_path = project_folder / "bank-full.csv"

# Load dataset
df = pd.read_csv(dataset_path, sep=";")

# Target distribution
target_counts = df["y"].value_counts()

total_records = len(df)

yes_count = target_counts["yes"]
no_count = target_counts["no"]

yes_percentage = (yes_count / total_records) * 100
no_percentage = (no_count / total_records) * 100

imbalance_ratio = no_count / yes_count

print("PROJECT 10 COMPLETED SUCCESSFULLY")

print("\nTarget Class Distribution:")
print("Yes Class:", yes_count)
print("No Class:", no_count)

print("\nPercentages:")
print("Yes Percentage:", round(yes_percentage, 2))
print("No Percentage:", round(no_percentage, 2))

print("\nImbalance Ratio:", round(imbalance_ratio, 2))

print("\nRecommended Strategies:")
print("1. Oversampling")
print("2. Undersampling")
print("3. Class Weighting")
print("4. Threshold Tuning")