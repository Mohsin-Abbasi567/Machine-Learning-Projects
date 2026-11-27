import pandas as pd
from pathlib import Path

# Dataset path
project_folder = Path(__file__).resolve().parent
dataset_path = project_folder / "bank-full.csv"

# Load dataset
df = pd.read_csv(dataset_path, sep=";")

# Convert target
df["y"] = df["y"].map({"yes": 1, "no": 0})

# Encode categorical features
df = pd.get_dummies(df, drop_first=True)

# Correlation with target
correlation = df.corr()["y"].abs()

# Remove target itself
correlation = correlation.drop("y")

# Top 10 features
top_features = correlation.sort_values(
    ascending=False
).head(10)

print("PROJECT 7 COMPLETED SUCCESSFULLY")
print("Total Features:", len(df.columns) - 1)
print("Selected Features:", len(top_features))

print("\nTop 10 Selected Features:")

for feature in top_features.index:
    print(feature)