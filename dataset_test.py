from pathlib import Path
import pandas as pd

project_folder = Path(__file__).resolve().parent
dataset_path = project_folder / "bank-full.csv"

df = pd.read_csv(dataset_path, sep=";")

print("Dataset Loaded Successfully")
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())