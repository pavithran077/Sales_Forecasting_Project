import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils import load_holidays, forecast_next_days

print("FUTURE SALES PREDICTION")

saved = joblib.load("models/sales_model.pkl")
model, features = saved["model"], saved["features"]

daily = pd.read_csv("output/daily_sales.csv", parse_dates=["Date"])
holidays = load_holidays()

forecast = forecast_next_days(model, features, daily, holidays, days=30)
forecast.to_csv("output/next_30_days_forecast.csv", index=False)

print("\nNEXT 30 DAYS SALES FORECAST")
print(forecast)
print("\nTotal Predicted Sales:", round(forecast["Predicted_Sales"].sum(), 2))

# Graph: last 90 days of history + forecast
os.makedirs("graphs", exist_ok=True)
recent = daily.tail(90)
plt.figure(figsize=(12, 5))
plt.plot(recent["Date"], recent["Sales"], label="Actual")
plt.plot(forecast["Date"], forecast["Predicted_Sales"], label="Forecast", linestyle="--")
plt.title("Sales Forecast - Next 30 Days")
plt.legend()
plt.tight_layout()
plt.savefig("graphs/forecast.png", dpi=150)
plt.close()

print("\nFORECAST COMPLETED!")
print("Saved: output/next_30_days_forecast.csv and graphs/forecast.png")
