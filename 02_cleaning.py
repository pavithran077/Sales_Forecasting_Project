import os
import pandas as pd

print("SALES DATA CLEANING")
os.makedirs("output", exist_ok=True)

data = pd.read_csv("dataset/train.csv")
stores = pd.read_csv("dataset/stores.csv")

print("\nBEFORE CLEANING")
print("Records:", len(data))
print(data.isnull().sum())

# Remove duplicate rows
data = data.drop_duplicates()

# Convert date and sales columns
data["date"] = pd.to_datetime(data["date"], errors="coerce")
data["sales"] = pd.to_numeric(data["sales"], errors="coerce")

# Remove invalid dates and missing sales
data = data.dropna(subset=["date", "sales"])

# Remove impossible negative sales
data = data[data["sales"] >= 0]

# Add store information (city, state, type, cluster)
data = data.merge(stores, on="store_nbr", how="left")
data = data.rename(columns={"date": "Date", "sales": "Sales"})

data.to_csv("output/cleaned_sales.csv", index=False)

print("\nAFTER CLEANING")
print("Records:", len(data))
print(data.isnull().sum())
print("\nCleaned dataset saved successfully!")
print("Location: output/cleaned_sales.csv")
