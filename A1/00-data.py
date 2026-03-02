# %% Load raw CSV, prepare train/test splits, save as parquet
import pandas as pd

data = pd.read_csv("Data/DST_BIL54.csv")
data = data[["time", "total"]]
data["time"] = pd.to_datetime(data["time"])
data = data.sort_values("time")

# Time variable: x = year + (month - 1) / 12
data["x"] = data["time"].dt.year + (data["time"].dt.month - 1) / 12

train = data[data["time"] <= "2023-12-31"].copy()
test = data[data["time"] >= "2024-01-01"].copy()

train.to_parquet("Data/train.parquet")
test.to_parquet("Data/test.parquet")

print(f"Train: {len(train)} rows, Test: {len(test)} rows")
