# %% Imports
import matplotlib.pyplot as plt
import pandas as pd

plt.style.use("science.mplstyle")

# %% Load data
train = pd.read_parquet("Data/train.parquet")

# %% 1.1 — Plot training data
plt.figure()
plt.plot(train["x"], train["total"], label="Training data")
plt.xlabel("x (time in years)")
plt.ylabel("Total number of vehicles")
plt.title("Number of driven motor vehicles in Denmark")
plt.legend()
plt.savefig("figures/01-plot-data/data_set_driven_vehicles.pdf")
