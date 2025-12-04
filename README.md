# Energy Demand – Robust Time-Series Forecast

Real-world hourly energy demand forecasting with sensor noise, spikes,
and drops. This project demonstrates:

- Raw vs cleaned signal visualization
- Robust outlier handling:
  - Winsorization
  - Z-score flags
  - Rolling median smoothing
- ARIMA forecasting
- Rolling walk-forward validation
- Stability comparison before vs after cleaning

Live interactive demo via Streamlit.

## Run Locally

```bash
pip install -r requirements.txt
python run_lab.py
streamlit run app.py
