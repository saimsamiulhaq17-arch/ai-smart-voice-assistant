
import pandas as pd

# Load ESC-50 dataset metadata
csv_path = "ESC-50-master/meta/esc50.csv"

df = pd.read_csv(csv_path)

print("ESC-50 Dataset Loaded Successfully!")

print("\nFirst 5 Records:")
print(df.head())

print("\nTotal Audio Records:", len(df))

print("\nTotal Sound Categories:", df["category"].nunique())

print("\nAvailable Sound Categories:")
print(df["category"].unique())
