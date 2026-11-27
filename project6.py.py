import pandas as pd
from pathlib import Path

# Dataset path
project_folder = Path(__file__).resolve().parent
dataset_path = project_folder / "bank-full.csv"

# Load dataset
df = pd.read_csv(dataset_path, sep=";")

# Convert target
df["y"] = df["y"].map({"yes": 1, "no": 0})

# Create age groups
df["age_group"] = df["age"].apply(
    lambda x: "Young" if x < 40 else "Old"
)

# Approval rates
young_rate = df[df["age_group"] == "Young"]["y"].mean()
old_rate = df[df["age_group"] == "Old"]["y"].mean()

fairness_gap = abs(young_rate - old_rate)

overall_rate = df["y"].mean()

print("PROJECT 6 COMPLETED SUCCESSFULLY")

print("\nOverall Positive Rate:", round(overall_rate, 4))
print("Young Approval Rate:", round(young_rate, 4))
print("Old Approval Rate:", round(old_rate, 4))
print("Fairness Gap:", round(fairness_gap, 4))
