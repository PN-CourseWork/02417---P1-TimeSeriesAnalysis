# %% Imports
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

plt.style.use("science.mplstyle")

# %% Load data
train = pd.read_parquet("Data/train.parquet")
test = pd.read_parquet("Data/test.parquet")

y_train = train["total"].values
x_train = train["x"].values
n = len(y_train)

X_train = np.column_stack((np.ones(n), x_train))

x_test = test["x"].values
y_test = test["total"].values
m = len(x_test)

X_test = np.column_stack((np.ones(m), x_test))

# %% 3.1 — OLS estimation
theta_hat = np.linalg.inv(X_train.T @ X_train) @ X_train.T @ y_train
theta_1_hat, theta_2_hat = theta_hat

print("====== 3.1 OLS Estimates ======")
print(f"theta_1 (intercept): {theta_1_hat:.4f}")
print(f"theta_2 (slope):     {theta_2_hat:.4f}")

# %% 3.2 — Standard errors and plot of estimated mean
y_hat_train = X_train @ theta_hat
residuals = y_train - y_hat_train

sigma2_hat = (residuals @ residuals) / (n - 2)

XtX_inv = np.linalg.inv(X_train.T @ X_train)
var_theta = sigma2_hat * XtX_inv

se_theta_1 = np.sqrt(var_theta[0, 0])
se_theta_2 = np.sqrt(var_theta[1, 1])

print("====== 3.2 Standard Errors ======")
print(f"theta_1_hat: {theta_1_hat:.4f}  SE: {se_theta_1:.4f}")
print(f"theta_2_hat: {theta_2_hat:.4f}  SE: {se_theta_2:.4f}")

plt.figure()
plt.scatter(x_train, y_train, label="Observations")
plt.plot(x_train, y_hat_train, label="Estimated mean")
plt.xlabel("$x$ (time in years)")
plt.ylabel("Total number of vehicles")
plt.title("Linear trend model: fitted mean and observations")
plt.legend()
plt.savefig("figures/02-ols/linear_trend_mean_fit.pdf")

# %% 3.3 — Forecast test set with prediction intervals
y_pred = X_test @ theta_hat

se_pred = np.sqrt(sigma2_hat * (1 + np.sum(X_test @ XtX_inv * X_test, axis=1)))

alpha = 0.05
t_crit = stats.t.ppf(1 - alpha / 2, df=n - 2)
lower = y_pred - t_crit * se_pred
upper = y_pred + t_crit * se_pred

forecast_table = pd.DataFrame({
    "time": test["time"].dt.strftime("%Y-%b").values,
    "x": np.round(x_test, 3),
    "prediction": np.round(y_pred, 0).astype(int),
    "lower_PI": np.round(lower, 0).astype(int),
    "upper_PI": np.round(upper, 0).astype(int),
})

print("====== 3.3 Forecast Table ======")
print(forecast_table.to_string(index=False))
print("\nLaTeX table:")
print(forecast_table.to_latex(index=False))

# %% 3.4 — Plot fit + forecasts + prediction intervals
plt.figure()
plt.scatter(x_train, y_train, label="Training data")
plt.plot(x_train, y_hat_train, label="Fitted linear trend")
plt.scatter(x_test, y_pred, label="Forecast (2024)")
plt.fill_between(x_test, lower, upper, alpha=0.2, label="95\\% prediction interval")
plt.xlabel("$x$ (time in years)")
plt.ylabel("Total number of vehicles")
plt.title("Linear trend model: fit, forecasts, and prediction intervals")
plt.legend()
plt.savefig("figures/02-ols/linear_trend_forecast.pdf")

# %% 3.6 — Residual analysis
fig, axes = plt.subplots(1, 2)

axes[0].plot(x_train, residuals, label="Residuals")
axes[0].axhline(0, color="black", linewidth=0.8, label="Zero line")
axes[0].set_title("Residuals vs time")
axes[0].set_xlabel("$x$ (time in years)")
axes[0].set_ylabel("Residual")
axes[0].legend()

(osm, osr), (slope, intercept, _) = stats.probplot(residuals, dist="norm")
axes[1].scatter(osm, osr, s=15, label="Residuals")
axes[1].plot(osm, slope * np.array(osm) + intercept, color="black", linewidth=0.8, label="Reference line")
axes[1].set_title("Normal Q-Q plot of residuals")
axes[1].set_xlabel("Theoretical quantiles")
axes[1].set_ylabel("Ordered values")
axes[1].legend()

fig.tight_layout()
fig.savefig("figures/02-ols/residuals.pdf")
