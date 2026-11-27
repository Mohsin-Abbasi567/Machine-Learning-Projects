import pandas as pd
from pathlib import Path

# Dataset path
project_folder = Path(__file__).resolve().parent
dataset_path = project_folder / "bank-full.csv"

# Load dataset
df = pd.read_csv(dataset_path, sep=";")

# Create a synthetic text field from existing columns
df["text_log"] = (
    df["job"].astype(str) + " " +
    df["marital"].astype(str) + " " +
    df["education"].astype(str)
)

# Text feature engineering
df["text_length"] = df["text_log"].str.len()
df["word_count"] = df["text_log"].str.split().apply(len)

# Most common words
all_words = " ".join(df["text_log"]).split()

word_freq = pd.Series(all_words).value_counts().head(10)

print("PROJECT 11 COMPLETED SUCCESSFULLY")
print("Total Records:", len(df))

print("\nAverage Text Length:")
print(round(df["text_length"].mean(), 2))

print("\nAverage Word Count:")
print(round(df["word_count"].mean(), 2))

print("\nTop 10 Most Frequent Words:")
print(word_freq)