import pandas as pd
import numpy as np
from pathlib import Path

# Dataset path
project_folder = Path(__file__).resolve().parent
dataset_path = project_folder / "bank-full.csv"

# Load dataset
df = pd.read_csv(dataset_path, sep=";")

# Original statistics
original_balance_mean = df["balance"].mean()

# Inject noise
np.random.seed(42)

noise = np.random.normal(
    0,
    500,
    len(df)
)

df["balance_noisy"] = df["balance"] + noise

# New statistics
noisy_balance_mean = df["balance_noisy"].mean()

# Robustness measure
difference = abs(
    original_balance_mean -
    noisy_balance_mean
)

print("PROJECT 15 COMPLETED SUCCESSFULLY")

print("\nOriginal Balance Mean:")
print(round(original_balance_mean, 2))

print("\nNoisy Balance Mean:")
print(round(noisy_balance_mean, 2))

print("\nRobustness Difference:")
print(round(difference, 2))