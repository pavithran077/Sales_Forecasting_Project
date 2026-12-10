# Sales Forecasting System

Analyzes historical store sales (Kaggle **Store Sales - Time Series Forecasting**, Favorita, Ecuador)
and predicts total sales for the next 30 days using a Random Forest model, with a Streamlit dashboard.

## Technologies
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Streamlit

## Project Features
- Sales data cleaning (merged with store details)
- Exploratory data analysis (family, state, store, daily, monthly)
- Sales visualization (5 graphs + forecast graph)
- Machine learning model with lag, rolling-average, holiday and payday features
- 30-day sales forecasting
- Interactive Streamlit dashboard

## Dataset
The `dataset/` folder already contains `train.csv`, `stores.csv`, `holidays_events.csv`,
`oil.csv`, `transactions.csv` and `test.csv`. If you move the project, keep these files there.

## How to Run (Windows, VS Code terminal)
```
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt

python 01_understanding.py
python 02_cleaning.py
python 03_eda.py
python 04_visualization.py
python 05_model_training.py
python 06_test_prediction.py

python -m streamlit run app.py
```
Dashboard: http://localhost:8501

## Notes
- Data is split by date (80% oldest for training, 20% newest for testing), never shuffled.
- The 30-day forecast is recursive: each predicted day is used as history for the next day.
- Dec 25 has no records (stores closed), so it is filled with 0 sales.
- `05_model_training.py` prints a baseline (same weekday last week) and a 30-day backtest so you can see whether the model is actually useful.
- This is a beginner educational model. It does not use future promotions, oil prices or weather, so forecasts are estimates, not guarantees.
