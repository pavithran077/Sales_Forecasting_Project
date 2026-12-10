import os
import pandas as pd

print("SALES EXPLORATORY DATA ANALYSIS")
os.makedirs("output", exist_ok=True)

data = pd.read_csv("output/cleaned_sales.csv", parse_dates=["Date"])
transactions = pd.read_csv("dataset/transactions.csv")

# Total business performance
total_revenue = round(data["Sales"].sum(), 2)
total_records = len(data)
total_promo = int(data["onpromotion"].sum())
total_transactions = int(transactions["transactions"].sum())

print("\nBUSINESS SUMMARY")
print("Total Sales:", total_revenue)
print("Total Records:", total_records)
print("Items On Promotion (total):", total_promo)
print("Total Customer Transactions:", total_transactions)

pd.DataFrame([{
    "total_sales": total_revenue,
    "total_records": total_records,
    "total_promotions": total_promo,
    "total_transactions": total_transactions,
    "stores": data["store_nbr"].nunique(),
    "families": data["family"].nunique(),
}]).to_csv("output/summary.csv", index=False)

# Product family (category) sales
family_sales = (data.groupby("family")["Sales"].sum()
                .sort_values(ascending=False).rename_axis("Family"))
print("\nFAMILY-WISE SALES (TOP 10)")
print(family_sales.head(10))

# State (region) sales
state_sales = (data.groupby("state")["Sales"].sum()
               .sort_values(ascending=False).rename_axis("State"))
print("\nSTATE-WISE SALES")
print(state_sales)

# Store sales
store_sales = (data.groupby("store_nbr")["Sales"].sum()
               .sort_values(ascending=False).rename_axis("Store"))
print("\nTOP 10 STORES")
print(store_sales.head(10))

# Daily sales (all stores and families combined)
daily_sales = data.groupby(data["Date"].dt.normalize())["Sales"].sum().reset_index()

# Dates with no records (stores are closed on 25 December) become zero sales
all_dates = pd.date_range(daily_sales["Date"].min(), daily_sales["Date"].max(), freq="D")
daily_sales = (daily_sales.set_index("Date")
               .reindex(all_dates, fill_value=0)
               .rename_axis("Date").reset_index())

# Monthly sales
monthly_sales = daily_sales.copy()
monthly_sales["Month"] = monthly_sales["Date"].dt.to_period("M").astype(str)
monthly_sales = monthly_sales.groupby("Month")["Sales"].sum().reset_index()

# Save analysis files
family_sales.to_csv("output/family_sales.csv")
state_sales.to_csv("output/state_sales.csv")
store_sales.to_csv("output/store_sales.csv")
daily_sales.to_csv("output/daily_sales.csv", index=False)
monthly_sales.to_csv("output/monthly_sales.csv", index=False)

print("\nDAILY SALES")
print(daily_sales.head())
print("\nMONTHLY SALES")
print(monthly_sales.head())
print("\nEDA COMPLETED SUCCESSFULLY")
