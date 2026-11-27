import pandas as pd
from pathlib import Path

# Dataset path
project_folder = Path(__file__).resolve().parent
dataset_path = project_folder / "bank-full.csv"

# Load dataset
df = pd.read_csv(dataset_path, sep=";")

# Convert target
df["y"] = df["y"].map({"yes": 1, "no": 0})

# Treatment variable
df["treatment"] = df["campaign"].apply(
    lambda x: 1 if x >= 3 else 0
)

# Average outcomes
treated_group = df[df["treatment"] == 1]
control_group = df[df["treatment"] == 0]

treated_rate = treated_group["y"].mean()
control_rate = control_group["y"].mean()

causal_effect = treated_rate - control_rate

print("PROJECT 13 COMPLETED SUCCESSFULLY")

print("\nTreated Group Size:", len(treated_group))
print("Control Group Size:", len(control_group))

print("\nTreated Conversion Rate:", round(treated_rate, 4))
print("Control Conversion Rate:", round(control_rate, 4))

print("\nEstimated Causal Effect:", round(causal_effect, 4))