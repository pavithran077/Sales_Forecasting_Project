import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from utils import FEATURES, load_holidays, date_features, forecast_next_days

print("SALES MODEL TRAINING")

holidays = load_holidays()

# Load daily sales
data = pd.read_csv("output/daily_sales.csv", parse_dates=["Date"])
data = data.sort_values("Date").reset_index(drop=True)

# Date features
date_df = pd.DataFrame([date_features(d, holidays) for d in data["Date"]])
data = pd.concat([data, date_df], axis=1)

# Previous-sales features (shift(1) so today's sales are never used to predict today)
data["lag_1"] = data["Sales"].shift(1)
data["lag_7"] = data["Sales"].shift(7)
data["lag_14"] = data["Sales"].shift(14)
data["lag_28"] = data["Sales"].shift(28)
data["rolling_mean_7"] = data["Sales"].shift(1).rolling(7).mean()
data["rolling_mean_28"] = data["Sales"].shift(1).rolling(28).mean()

data = data.dropna().reset_index(drop=True)
X = data[FEATURES]
y = data["Sales"]

# Chronological split: do not shuffle time-series data
split_index = int(len(data) * 0.80)
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
print("\nTraining Model...")
model.fit(X_train, y_train)

# One-day-ahead evaluation
pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)
print("\nMODEL EVALUATION (one-day-ahead)")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 3))

# Simple baseline: 'same weekday last week'
base_mae = mean_absolute_error(y_test, X_test["lag_7"])
print("Baseline MAE (same day last week):", round(base_mae, 2))

# Honest 30-day check: retrain on everything before the last 30 days,
# forecast those 30 days recursively and compare with what really happened.
cut = len(data) - 30
check_model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
check_model.fit(X.iloc[:cut], y.iloc[:cut])
history = data.iloc[:cut][["Date", "Sales"]]
fc = forecast_next_days(check_model, FEATURES, history, holidays, days=30)
actual = data.iloc[cut:]["Sales"].values
mape = np.mean(np.abs(fc["Predicted_Sales"].values - actual) / np.maximum(actual, 1)) * 100
print("\n30-DAY RECURSIVE CHECK (last 30 days of history)")
print("MAE:", round(mean_absolute_error(actual, fc["Predicted_Sales"]), 2))
print("MAPE:", round(mape, 1), "%")

# Save model and features
os.makedirs("models", exist_ok=True)
joblib.dump({"model": model, "features": FEATURES}, "models/sales_model.pkl")
print("\nMODEL SAVED SUCCESSFULLY!")
print("Location: models/sales_model.pkl")
