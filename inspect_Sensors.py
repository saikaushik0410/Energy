import pandas as pd

df = pd.read_csv("data/energy.csv", sep=";")

print("First 20 columns:\n", df.columns[:20])

# compute variance to detect which sensors have actual signal
vars = {}
for col in df.columns[1:]:
    vars[col] = pd.to_numeric(df[col], errors="coerce").var()

sorted_vars = sorted(vars.items(), key=lambda x: x[1], reverse=True)

print("\nTop sensors by variance:")
for i in range(10):
    print(sorted_vars[i])
