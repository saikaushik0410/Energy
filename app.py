import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
from energy_lab import *

st.set_page_config(layout="wide")
st.title("⚡ Energy Demand – Robust Forecasting")

series = load_energy_data()

subset_len = st.sidebar.slider(
    "Use last N points",
    min_value=2000,
    max_value=len(series),
    value=8000,
    step=1000,
)

train_frac = st.sidebar.slider(
    "Train fraction",
    min_value=0.6,
    max_value=0.9,
    value=0.8,
    step=0.05,
)

series = series.iloc[-subset_len:]
cleaned, outliers = clean_series(series)

st.subheader("Raw Energy Demand")
st.line_chart(series)

st.subheader("Cleaned Energy Demand")
st.line_chart(cleaned)

st.markdown("---")
st.subheader("ARIMA Evaluation")

if st.button("Run Forecast"):
    with st.spinner("Training ARIMA..."):
        pred_raw, y_raw = simple_train_test_forecast(series, train_frac)
        pred_clean, y_clean = simple_train_test_forecast(cleaned, train_frac)

        mae_raw = mean_absolute_error(y_raw, pred_raw)
        mae_clean = mean_absolute_error(y_clean, pred_clean)

    col1, col2 = st.columns(2)
    col1.metric("MAE (Raw)", f"{mae_raw:.3f}")
    col2.metric("MAE (Cleaned)", f"{mae_clean:.3f}")

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(y_clean[:300], label="Actual")
    ax.plot(pred_clean[:300], label="Forecast")
    ax.legend()
    ax.set_title("ARIMA Forecast – Cleaned Series")
    st.pyplot(fig)
