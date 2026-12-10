import os
import joblib
import pandas as pd
import streamlit as st
from utils import load_holidays, forecast_next_days

st.set_page_config(page_title="Sales Forecasting Dashboard", page_icon="📊", layout="wide")
st.title("📊 Sales Forecasting Dashboard")
st.write("Store Sales (Favorita) - Analysis and Future Sales Prediction")

required = ["output/summary.csv", "output/daily_sales.csv", "output/monthly_sales.csv",
            "output/family_sales.csv", "output/state_sales.csv",
            "output/next_30_days_forecast.csv", "models/sales_model.pkl"]
missing = [f for f in required if not os.path.exists(f)]
if missing:
    st.error("Run scripts 01 to 06 first. Missing: " + ", ".join(missing))
    st.stop()

summary = pd.read_csv("output/summary.csv").iloc[0]
daily = pd.read_csv("output/daily_sales.csv", parse_dates=["Date"])
monthly = pd.read_csv("output/monthly_sales.csv")
family = pd.read_csv("output/family_sales.csv").set_index("Family")
state = pd.read_csv("output/state_sales.csv").set_index("State")
forecast = pd.read_csv("output/next_30_days_forecast.csv", parse_dates=["Date"])
saved = joblib.load("models/sales_model.pkl")
model, features = saved["model"], saved["features"]

st.subheader("Business Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Sales", f"{summary['total_sales']:,.0f}")
c2.metric("Total Records", f"{int(summary['total_records']):,}")
c3.metric("Items On Promotion", f"{int(summary['total_promotions']):,}")
c4.metric("Customer Transactions", f"{int(summary['total_transactions']):,}")

st.divider()
st.subheader("Daily Sales")
st.line_chart(daily.set_index("Date")["Sales"])

st.subheader("Monthly Sales")
st.line_chart(monthly.set_index("Month")["Sales"])

left, right = st.columns(2)
with left:
    st.subheader("Product Family-wise Sales")
    st.bar_chart(family["Sales"])
with right:
    st.subheader("State-wise Sales")
    st.bar_chart(state["Sales"])

st.subheader("Sales Visualizations")
for title, path in [("30-Day Sales Trend", "graphs/sales_trend.png"),
                    ("Forecast vs Recent Actuals", "graphs/forecast.png")]:
    if os.path.exists(path):
        st.write(title)
        st.image(path)

st.divider()
st.subheader("Next 30 Days Sales Forecast")
st.line_chart(forecast.set_index("Date")["Predicted_Sales"])
st.metric("Total Predicted Sales (30 Days)", f"{forecast['Predicted_Sales'].sum():,.0f}")
st.dataframe(forecast)

st.divider()
st.subheader("Predict Next 30 Days Again")
if st.button("Generate Forecast"):
    result = forecast_next_days(model, features, daily, load_holidays(), days=30)
    st.success("Forecast generated successfully!")
    st.dataframe(result)
    st.line_chart(result.set_index("Date")["Predicted_Sales"])
    st.download_button("Download Forecast CSV", result.to_csv(index=False),
                       file_name="sales_forecast.csv", mime="text/csv")

st.divider()
st.caption("Sales Forecasting Project | Python | Pandas | Scikit-learn | Streamlit")
st.caption("Forecasts are estimates based on historical data, not guaranteed future sales.")
