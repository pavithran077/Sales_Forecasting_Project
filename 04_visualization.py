import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

print("SALES DATA VISUALIZATION")
os.makedirs("graphs", exist_ok=True)
sns.set_theme(style="whitegrid")

daily = pd.read_csv("output/daily_sales.csv", parse_dates=["Date"])
monthly = pd.read_csv("output/monthly_sales.csv")
family = pd.read_csv("output/family_sales.csv")
state = pd.read_csv("output/state_sales.csv")

# 1. Daily sales
plt.figure(figsize=(12, 5))
plt.plot(daily["Date"], daily["Sales"], linewidth=0.8)
plt.title("Daily Sales (all stores)")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.tight_layout()
plt.savefig("graphs/daily_sales.png", dpi=150)
plt.close()

# 2. Monthly sales
plt.figure(figsize=(12, 5))
plt.plot(monthly["Month"], monthly["Sales"], marker="o")
plt.title("Monthly Sales")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.xticks(range(0, len(monthly), 3), monthly["Month"][::3], rotation=90)
plt.tight_layout()
plt.savefig("graphs/monthly_sales.png", dpi=150)
plt.close()

# 3. Product family sales (33 families, so horizontal bars)
plt.figure(figsize=(10, 9))
sns.barplot(x="Sales", y="Family", data=family, color="steelblue")
plt.title("Product Family-wise Sales")
plt.tight_layout()
plt.savefig("graphs/family_sales.png", dpi=150)
plt.close()

# 4. State sales
plt.figure(figsize=(10, 6))
sns.barplot(x="Sales", y="State", data=state, color="seagreen")
plt.title("State-wise Sales")
plt.tight_layout()
plt.savefig("graphs/state_sales.png", dpi=150)
plt.close()

# 5. Sales trend
plt.figure(figsize=(12, 5))
plt.plot(daily["Date"], daily["Sales"].rolling(30).mean())
plt.title("30-Day Sales Trend")
plt.xlabel("Date")
plt.ylabel("Average Sales")
plt.tight_layout()
plt.savefig("graphs/sales_trend.png", dpi=150)
plt.close()

print("\nALL GRAPHS CREATED SUCCESSFULLY!")
print("Check the graphs folder.")
