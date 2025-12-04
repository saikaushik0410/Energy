from energy_lab import *
import matplotlib.pyplot as plt

# 1. Load series
series = load_energy_data()

# (Optional) If you want to limit to a smaller subset for speed in dev:
# series = series.iloc[:5000]

# 2. Evaluate raw vs cleaned
mae_raw, mae_clean, cleaned, outliers = evaluate_pipeline(series)

print("\n=== Energy Demand – Robust Forecasting Lab ===")
print(f"MAE (raw series):    {mae_raw:.3f}")
print(f"MAE (cleaned series): {mae_clean:.3f}")

# 3. Plot raw vs cleaned (first chunk)
plt.figure(figsize=(14, 5))
plt.plot(series.iloc[:1000], label="Raw")
plt.plot(cleaned.iloc[:1000], label="Cleaned")
plt.legend()
plt.title("Raw vs Cleaned Energy Demand (first 1000 points)")
plt.tight_layout()
plt.show()
