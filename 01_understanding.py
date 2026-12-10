import os
import pandas as pd

print("SALES DATA UNDERSTANDING")

for name in ["train", "stores", "holidays_events", "oil", "transactions"]:
    if not os.path.exists(f"dataset/{name}.csv"):
        raise FileNotFoundError(f"{name}.csv not found in the dataset folder")

data = pd.read_csv("dataset/train.csv")

print("\nFIRST FIVE RECORDS")
print(data.head())
print("\nLAST FIVE RECORDS")
print(data.tail())
print("\nDATASET SHAPE")
print(data.shape)
print("\nCOLUMN NAMES")
print(data.columns.tolist())
print("\nDATA TYPES")
print(data.dtypes)
print("\nMISSING VALUES")
print(data.isnull().sum())
print("\nDUPLICATE RECORDS")
print(data.duplicated().sum())
print("\nSALES STATISTICS")
print(data["sales"].describe())

dates = pd.to_datetime(data["date"], errors="coerce")
print("\nDATE RANGE")
print("Start Date:", dates.min())
print("End Date:", dates.max())
print("Unique stores:", data["store_nbr"].nunique())
print("Product families:", data["family"].nunique())

print("\nOTHER FILES")
for name in ["stores", "holidays_events", "oil", "transactions"]:
    df = pd.read_csv(f"dataset/{name}.csv")
    print(f"{name}.csv -> {df.shape[0]} rows, columns: {df.columns.tolist()}")

print("\nDATA UNDERSTANDING COMPLETED")
