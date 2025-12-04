import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error


# ============================================================
# DATA LOADER — UCI SEMICOLON MULTI-SENSOR FILE
# ============================================================

def load_energy_data(path="data/energy.csv"):
    """
    Loads the UCI Electricity Load dataset (multi-sensor, semicolon-separated).

    Steps:
    - Read semicolon-separated file
    - Parse timestamps
    - Use sensor MT_001 as the demand series
    - Interpolate any gaps
    """
    df = pd.read_csv(path, sep=";")

    # First column is timestamp
    df.rename(columns={df.columns[0]: "timestamp"}, inplace=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    df.set_index("timestamp", inplace=True)

    # Convert sensors to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "MT_001" not in df.columns:
        raise ValueError("Sensor 'MT_001' not found in dataset columns.")

    series = df["MT_362"]
    series = series.interpolate().bfill().ffill()

    return series


# ============================================================
# ROBUST OUTLIER DETECTION & CLEANING
# ============================================================

def detect_outliers_zscore(series, threshold=3):
    z = (series - series.mean()) / series.std()
    return np.abs(z) > threshold


def winsorize_series(series, lower_q=0.01, upper_q=0.99):
    lower = series.quantile(lower_q)
    upper = series.quantile(upper_q)
    return series.clip(lower, upper)


def rolling_smooth(series, window=24):
    return series.rolling(window=window, center=True).median().bfill().ffill()


def clean_series(series):
    """
    Full robust cleaning:
    1. Z-score outlier detection (for flags)
    2. Winsorization of extremes
    3. Rolling median smoothing
    """
    outliers = detect_outliers_zscore(series)
    s = winsorize_series(series)
    s = rolling_smooth(s)
    return s, outliers


# ============================================================
# SIMPLE TRAIN/TEST FORECAST (FAST)
# ============================================================

def simple_train_test_forecast(series, train_frac=0.8, order=(2, 1, 2)):
    """
    Fast ARIMA evaluation:
    - Single train/test split
    - Fit once on train
    - Forecast full test window
    """
    n = len(series)
    split_idx = int(n * train_frac)

    train = series.iloc[:split_idx]
    test = series.iloc[split_idx:]

    model = ARIMA(train, order=order)
    fit = model.fit()

    forecast = fit.forecast(steps=len(test))

    return forecast.values, test.values


# ============================================================
# FULL PIPELINE EVALUATION
# ============================================================

def evaluate_pipeline(series, train_frac=0.8):
    """
    Compare MAE before vs after cleaning using a single ARIMA fit.
    """

    # Cleaned series
    cleaned, outliers = clean_series(series)

    # Raw
    pred_raw, y_raw = simple_train_test_forecast(series, train_frac=train_frac)

    # Cleaned
    pred_clean, y_clean = simple_train_test_forecast(cleaned, train_frac=train_frac)

    mae_raw = mean_absolute_error(y_raw, pred_raw)
    mae_clean = mean_absolute_error(y_clean, pred_clean)

    return mae_raw, mae_clean, cleaned, outliers
