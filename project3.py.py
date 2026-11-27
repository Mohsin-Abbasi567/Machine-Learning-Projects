import pandas as pd
from pathlib import Path
from scipy.stats import ks_2samp

# Dataset path
project_folder = Path(__file__).resolve().parent
dataset_path = project_folder / "bank-full.csv"

# Load dataset
df = pd.read_csv(dataset_path, sep=";")

# Split historical and future data
old_data = df.iloc[:30000]
new_data = df.iloc[30000:]

# Numerical columns
numeric_cols = old_data.select_dtypes(include="number").columns

print("PROJECT 3 COMPLETED SUCCESSFULLY")
print("Feature Stability Report")
print("-" * 50)

for col in numeric_cols:

    statistic, p_value = ks_2samp(
        old_data[col],
        new_data[col]
    )

    print(f"{col} -> p-value = {p_value:.4f}")

    if p_value < 0.05:
        print("UNSTABLE FEATURE")
    else:
        print("STABLE FEATURE")

    print("-" * 50)