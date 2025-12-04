import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error

def load_energy_data(path="data/energy_small.csv"):
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    df.set_index("timestamp", inplace=True)

    series = df["demand"].interpolate().bfill().ffill()
    return series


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
    outliers = detect_outliers_zscore(series)
    s = winsorize_series(series)
    s = rolling_smooth(s)
    return s, outliers


def simple_train_test_forecast(series, train_frac=0.8, order=(2, 1, 2)):
    n = len(series)
    split_idx = int(n * train_frac)

    train = series.iloc[:split_idx]
    test = series.iloc[split_idx:]

    model = ARIMA(train, order=order)
    fit = model.fit()
    forecast = fit.forecast(steps=len(test))

    return forecast.values, test.values


def evaluate_pipeline(series):
    cleaned, outliers = clean_series(series)

    pred_raw, y_raw = simple_train_test_forecast(series)
    pred_clean, y_clean = simple_train_test_forecast(cleaned)

    mae_raw = mean_absolute_error(y_raw, pred_raw)
    mae_clean = mean_absolute_error(y_clean, pred_clean)

    return mae_raw, mae_clean, cleaned, outliers
