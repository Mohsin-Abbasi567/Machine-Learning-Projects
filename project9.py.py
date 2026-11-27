import pandas as pd
from pathlib import Path

# Dataset path
project_folder = Path(__file__).resolve().parent
dataset_path = project_folder / "bank-full.csv"

# Load dataset
df = pd.read_csv(dataset_path, sep=";")

# Split historical and future data
split_point = int(len(df) * 0.7)

historical_data = df.iloc[:split_point]
future_data = df.iloc[split_point:]

# Drift calculation
historical_balance = historical_data["balance"].mean()
future_balance = future_data["balance"].mean()

historical_duration = historical_data["duration"].mean()
future_duration = future_data["duration"].mean()

balance_drift = abs(
    historical_balance - future_balance
)

duration_drift = abs(
    historical_duration - future_duration
)

print("PROJECT 9 COMPLETED SUCCESSFULLY")
print("Historical Records:", len(historical_data))
print("Future Records:", len(future_data))

print("\nHistorical Average Balance:", historical_balance)
print("Future Average Balance:", future_balance)

print("\nHistorical Average Duration:", historical_duration)
print("Future Average Duration:", future_duration)

print("\nBalance Drift:", balance_drift)
print("Duration Drift:", duration_drift)