from energy_lab import *
import matplotlib.pyplot as plt

series = load_energy_data()

mae_raw, mae_clean, cleaned, outliers = evaluate_pipeline(series)

print("\n=== Energy Demand – Robust Forecasting Lab ===")
print(f"MAE (Raw):     {mae_raw:.3f}")
print(f"MAE (Cleaned): {mae_clean:.3f}")

plt.figure(figsize=(14, 5))
plt.plot(series.iloc[:1000], label="Raw")
plt.plot(cleaned.iloc[:1000], label="Cleaned")
plt.legend()
plt.title("Raw vs Cleaned Energy Demand")
plt.tight_layout()
plt.show()
