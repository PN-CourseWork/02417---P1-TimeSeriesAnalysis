# %% Imports
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.style.use("science.mplstyle")

# %% Load data
train = pd.read_parquet("Data/train.parquet")
test = pd.read_parquet("Data/test.parquet")

y_train = train["total"].values
x_train = train["x"].values
N = len(y_train)

X_train = np.column_stack((np.ones(N), x_train))

x_test = test["x"].values
y_test = test["total"].values
X_test = np.column_stack((np.ones(len(x_test)), x_test))

# OLS estimate (needed for comparison)
theta_ols = np.linalg.inv(X_train.T @ X_train) @ X_train.T @ y_train

# %% 4.2 — Lambda weights plot
lambda_ = 0.9
weights = np.array([lambda_ ** (N - 1 - i) for i in range(N)])

plt.figure()
plt.plot(train["x"], weights, label=r"$\lambda^{N-1-i}$")
plt.xlabel("$x$ (time in years)")
plt.ylabel("Weight")
plt.title(r"Lambda-weights vs time ($\lambda = 0.9$)")
plt.legend()
plt.savefig("figures/03-wls/lambda_weights.pdf")

max_weight_index = np.argmax(weights)
print("====== 4.2 Lambda Weights ======")
print(f"Time-point with highest weight: {train['time'].iloc[max_weight_index]}")
print(f"Highest weight value: {weights[max_weight_index]}")

# %% 4.3 — Sum of lambda-weights vs OLS
print("====== 4.3 Sum of Weights ======")
print(f"Sum of lambda-weights: {np.sum(weights):.4f}")
print(f"Sum of weights in OLS: {N}")

# %% 4.4 — WLS estimation (lambda = 0.9)
W = np.diag(weights)
theta_wls = np.linalg.inv(X_train.T @ W @ X_train) @ (X_train.T @ W @ y_train)

print("====== 4.4 WLS Estimates (lambda = 0.9) ======")
print(f"theta_1_hat: {theta_wls[0]:.4f}")
print(f"theta_2_hat: {theta_wls[1]:.4f}")

# %% 4.5 — OLS vs WLS forecast plot
y_pred_ols = X_test @ theta_ols
y_pred_wls = X_test @ theta_wls

plt.figure()
plt.scatter(x_train, y_train, label="Training data")
plt.plot(x_test, y_pred_ols, label="OLS forecast")
plt.plot(x_test, y_pred_wls, linestyle="--", label=r"WLS forecast ($\lambda=0.9$)")
plt.xlabel("$x$ (time in years)")
plt.ylabel("Total number of vehicles")
plt.title("OLS vs WLS Forecasts (Next 12 Months)")
plt.legend()
plt.savefig("figures/03-wls/ols_vs_wls_forecast.pdf")

# %% 4.6 — Effect of lambda on WLS forecasts
lambdas = [0.99, 0.8, 0.7, 0.6]
forecast_dict = {}

for lam in lambdas:
    w = np.array([lam ** (N - 1 - i) for i in range(N)])
    W_lam = np.diag(w)
    theta_lam = np.linalg.inv(X_train.T @ W_lam @ X_train) @ (X_train.T @ W_lam @ y_train)
    forecast_dict[lam] = X_test @ theta_lam

plt.figure()
plt.scatter(x_train, y_train, label="Training data")
plt.plot(x_test, y_pred_ols, label="OLS")
for lam in lambdas:
    plt.plot(x_test, forecast_dict[lam], linestyle="--", label=rf"WLS $\lambda={lam}$")
plt.xlabel("$x$ (time in years)")
plt.ylabel("Total number of vehicles")
plt.title(r"Effect of $\lambda$ on WLS Forecasts")
plt.legend()
plt.savefig("figures/03-wls/wls_lambda_comparison.pdf")
