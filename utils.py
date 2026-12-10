"""Shared helpers used by the training script, the forecast script and the dashboard."""
import pandas as pd

FEATURES = [
    "day", "month", "dayofweek", "dayofyear", "year",
    "is_payday", "is_holiday",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28",
]


def load_holidays(path="dataset/holidays_events.csv"):
    """Return a set of dates that are national holidays in Ecuador.

    - 'Transfer' rows are the days a moved holiday is actually celebrated.
    - Rows with transferred == True are NOT celebrated on that date, so skip them.
    - 'Work Day' rows are normal working days, so skip them.
    """
    h = pd.read_csv(path, parse_dates=["date"])
    h = h[(h["locale"] == "National") & (h["transferred"] == False)]
    h = h[h["type"].isin(["Holiday", "Additional", "Bridge", "Transfer", "Event"])]
    return set(h["date"].dt.normalize())


def is_payday(date):
    """Public-sector wages in Ecuador are paid on the 15th and the last day of the month."""
    return int(date.day == 15 or date.is_month_end)


def date_features(date, holidays):
    return {
        "day": date.day,
        "month": date.month,
        "dayofweek": date.dayofweek,
        "dayofyear": date.dayofyear,
        "year": date.year,
        "is_payday": is_payday(date),
        "is_holiday": int(date.normalize() in holidays),
    }


def forecast_next_days(model, features, daily, holidays, days=30):
    """Recursive forecast: each predicted day becomes history for the next day."""
    history = daily["Sales"].astype(float).tolist()
    last_date = pd.to_datetime(daily["Date"]).max()
    rows = []
    for i in range(1, days + 1):
        d = last_date + pd.Timedelta(days=i)
        row = date_features(d, holidays)
        row.update({
            "lag_1": history[-1],
            "lag_7": history[-7],
            "lag_14": history[-14],
            "lag_28": history[-28],
            "rolling_mean_7": sum(history[-7:]) / 7,
            "rolling_mean_28": sum(history[-28:]) / 28,
        })
        pred = max(0.0, float(model.predict(pd.DataFrame([row])[features])[0]))
        rows.append({"Date": d, "Predicted_Sales": round(pred, 2)})
        history.append(pred)
    return pd.DataFrame(rows)
