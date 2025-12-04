# Scenario 2 – Energy Demand Robust Forecasting

This project demonstrates how robust preprocessing improves
time-series forecasting under noisy sensor readings.

Dataset:
- Reduced from the UCI Electricity Load dataset
- One high-variance sensor
- 20,000 15-minute samples

Pipeline:
- Z-score outlier detection
- Winsorization of extreme spikes
- Rolling median smoothing
- ARIMA forecasting
- Raw vs Cleaned MAE comparison

Run locally:

pip install -r requirements.txt
python run_lab.py
streamlit run app.py
