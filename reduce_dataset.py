import pandas as pd

INPUT_PATH = "data/energy.csv"        # big file (ignored)
OUTPUT_PATH = "data/energy_small.csv"
ROWS_TO_KEEP = 20000                  # ~5 days of 15-min data

print("Loading large dataset...")
df = pd.read_csv(INPUT_PATH, sep=";")

df.rename(columns={df.columns[0]: "timestamp"}, inplace=True)
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp")

# Convert all sensors to numeric
df.iloc[:, 1:] = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")

# Pick sensor with highest variance
variances = df.iloc[:, 1:].var()
best_sensor = variances.idxmax()
print("Selected best sensor:", best_sensor)

# Keep only timestamp + best sensor
df_small = df[["timestamp", best_sensor]].tail(ROWS_TO_KEEP)
df_small.rename(columns={best_sensor: "demand"}, inplace=True)

df_small.to_csv(OUTPUT_PATH, index=False)
print("Saved reduced dataset to:", OUTPUT_PATH)
print("File size:", round(df_small.memory_usage(deep=True).sum()/1024/1024, 2), "MB")
