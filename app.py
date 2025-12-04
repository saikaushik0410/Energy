import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

from energy_lab import (
    load_energy_data,
    clean_series,
    simple_train_test_forecast,
)


st.set_page_config(
    page_title="Energy Demand – Robust Forecasting Lab",
    layout="wide",
)

st.title("⚡ Energy Demand – Robust Time-Series Forecasting")

st.markdown(
    """
This app uses the **UCI Electricity Load dataset** (15-min sensor data) to show how
**robust preprocessing** (winsorization + rolling median smoothing) can stabilize
a simple ARIMA forecast.

**Pipeline:**
1. Load raw demand from sensor `MT_001`
2. Detect and cap extreme spikes/drops
3. Smooth with a rolling median
4. Train a single ARIMA model on raw vs cleaned series
5. Compare MAE on the held-out test window
"""
)

# ---------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------
st.sidebar.header("⚙️ Settings")

subset_len = st.sidebar.slider(
    "Use last N points for demo (smaller = faster)",
    min_value=2000,
    max_value=20000,
    value=8000,
    step=1000,
)

train_frac = st.sidebar.slider(
    "Train fraction",
    min_value=0.5,
    max_value=0.9,
    value=0.8,
    step=0.05,
)

smooth_window = st.sidebar.slider(
    "Rolling median window (steps)",
    min_value=8,
    max_value=96,
    value=24,
    step=4,
)

st.sidebar.markdown(
    """
The dataset has a **15-minute frequency**, so:
- 4 steps ≈ 1 hour
- 24 steps ≈ 6 hours
"""
)

# ---------------------------------------------------------
# Load and prepare data
# ---------------------------------------------------------
series_full = load_energy_data()              # MT_001 series
series = series_full.iloc[-subset_len:]      # tail slice for faster demo

st.subheader("Raw Energy Demand (demo slice)")
st.line_chart(series)

# Override cleaning to use chosen window
def clean_series_with_window(series, window):
    from energy_lab import detect_outliers_zscore, winsorize_series, rolling_smooth
    outliers = detect_outliers_zscore(series)
    s = winsorize_series(series)
    s = rolling_smooth(s, window=window)
    return s, outliers

cleaned, outliers = clean_series_with_window(series, smooth_window)

st.subheader("Cleaned Energy Demand (after robust preprocessing)")
st.line_chart(cleaned)

st.markdown("---")
st.subheader("🧪 ARIMA Evaluation: Raw vs Cleaned")

if st.button("Run ARIMA evaluation"):
    with st.spinner("Fitting ARIMA models and forecasting..."):
        # Raw
        pred_raw, y_raw = simple_train_test_forecast(series, train_frac=train_frac)
        # Cleaned
        pred_clean, y_clean = simple_train_test_forecast(cleaned, train_frac=train_frac)

        mae_raw = mean_absolute_error(y_raw, pred_raw)
        mae_clean = mean_absolute_error(y_clean, pred_clean)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("MAE (Raw series)", f"{mae_raw:.3f}")
    with col2:
        st.metric("MAE (Cleaned series)", f"{mae_clean:.3f}")

    st.info(
        "We fit the **same ARIMA model** on the raw vs cleaned series. "
        "Lower MAE on the cleaned series indicates the robust preprocessing "
        "helps stabilize the forecast under spikes & noise."
    )

    # Plot actual vs forecast (cleaned)
    st.subheader("Actual vs Forecast (Cleaned series, test window)")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(y_clean[:300], label="Actual", linewidth=1)
    ax.plot(pred_clean[:300], label="Forecast", linewidth=1)
    ax.set_xlabel("Time steps in test window")
    ax.set_ylabel("Demand")
    ax.legend()
    ax.set_title("ARIMA Forecast on Cleaned Series (first 300 test points)")
    st.pyplot(fig)

st.markdown("---")
st.subheader("📚 How to talk about this project")

st.markdown(
    """
In your portfolio / artifact, you can frame this as:

> **Scenario 2: Energy Demand – Robust Forecasting Under Noisy Sensors**
>
> - Worked with 15-minute resolution electricity load data (UCI dataset, sensor `MT_001`)
> - Built a robust preprocessing pipeline:
>   - Z-score based outlier detection
>   - Winsorization of extreme spikes/drops
>   - Rolling median smoothing (configurable window)
> - Trained ARIMA models on raw vs cleaned series with a fixed train/test split
> - Showed that MAE on the cleaned series was lower / more stable than the raw series,
>   demonstrating how robust preprocessing improves model reliability under sensor noise.
"""
)
