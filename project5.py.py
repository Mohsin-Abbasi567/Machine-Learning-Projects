import pandas as pd
from pathlib import Path

project_folder = Path(__file__).resolve().parent
dataset_path = project_folder / "bank-full.csv"

df = pd.read_csv(dataset_path, sep=";")

total_records = len(df)
split_size = total_records // 5

print("PROJECT 5 COMPLETED SUCCESSFULLY")

for i in range(5):
    start = i * split_size
    end = min((i + 1) * split_size, total_records)

    print(f"Fold {i+1}: {start} to {end}")

print("\nCustom Cross Validation Created Successfully")
