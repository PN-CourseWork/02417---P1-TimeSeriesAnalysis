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


# %% Helper: RLS with forgetting
def rls_forgetting(x_vals, y_vals, lambda_):
    """Run RLS with forgetting factor, return parameter path."""
    n = len(y_vals)
    R = np.array([[0.1, 0.0],
                  [0.0, 0.1]])
    theta = np.array([0.0, 0.0])
    theta_path = np.zeros((n, 2))

    for t in range(n):
        x_t = np.array([1.0, x_vals[t]])
        y_t = y_vals[t]

        R = lambda_ * R + np.outer(x_t, x_t)
        error = y_t - x_t @ theta
        theta = theta + np.linalg.inv(R) @ x_t * error
        theta_path[t] = theta

    return theta_path


def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


# %% 5.2 — RLS: first 3 steps (table)
y_first3 = train["total"].iloc[:3].values
x_first3 = train["x"].iloc[:3].values

R = np.array([[0.1, 0.0],
              [0.0, 0.1]])
theta = np.array([0.0, 0.0])
rows = []

for t in range(3):
    x_t = np.array([1.0, x_first3[t]])
    y_t = y_first3[t]

    R = R + np.outer(x_t, x_t)
    error = y_t - x_t @ theta
    theta = theta + np.linalg.inv(R) @ x_t * error

    rows.append({
        "t": t + 1,
        "R11": R[0, 0], "R12": R[0, 1],
        "R21": R[1, 0], "R22": R[1, 1],
        "theta1": theta[0], "theta2": theta[1],
    })

rls_table = pd.DataFrame(rows).round(3)

print("====== 5.2 RLS First 3 Steps ======")
print(rls_table.to_string(index=False))
print("\nLaTeX table:")
print(rls_table.to_latex(index=False))

# %% 5.3 — Full RLS (lambda=1) vs OLS
R = np.eye(2) * 1e-8
theta = np.array([0.0, 0.0])

for t in range(N):
    x_t = np.array([1.0, x_train[t]])
    y_t = y_train[t]

    R = R + np.outer(x_t, x_t)
    error = y_t - x_t @ theta
    theta = theta + np.linalg.inv(R) @ x_t * error

theta_rls_full = theta

print("====== 5.3 RLS vs OLS ======")
print(f"RLS theta_N:  {theta_rls_full}")
print(f"OLS theta:    {theta_ols}")
print(f"Difference:   {theta_rls_full - theta_ols}")

# %% 5.4 — RLS with forgetting: theta paths for lambda=0.7 and 0.99
theta_path_07 = rls_forgetting(x_train, y_train, 0.7)
theta_path_099 = rls_forgetting(x_train, y_train, 0.99)

burn_in = 10

plt.figure()
plt.plot(theta_path_07[burn_in:, 0], label=r"$\lambda = 0.7$")
plt.plot(theta_path_099[burn_in:, 0], label=r"$\lambda = 0.99$")
plt.xlabel("Time index (after burn-in)")
plt.ylabel(r"$\hat{\theta}_1$")
plt.title(r"Recursive estimates of $\theta_1$ (intercept)")
plt.legend()
plt.savefig("figures/04-rls/theta1_recursive.pdf")

plt.figure()
plt.plot(theta_path_07[burn_in:, 1], label=r"$\lambda = 0.7$")
plt.plot(theta_path_099[burn_in:, 1], label=r"$\lambda = 0.99$")
plt.xlabel("Time index (after burn-in)")
plt.ylabel(r"$\hat{\theta}_2$")
plt.title(r"Recursive estimates of $\theta_2$ (trend)")
plt.legend()
plt.savefig("figures/04-rls/theta2_recursive.pdf")

print("====== 5.4 Final RLS Estimates ======")
print(f"lambda = 0.7  : {theta_path_07[-1]}")
print(f"lambda = 0.99 : {theta_path_099[-1]}")

# %% 5.5 — One-step-ahead residuals
resid_07 = []
resid_099 = []

for t in range(N - 1):
    x_next = np.array([1.0, x_train[t + 1]])
    resid_07.append(x_next @ theta_path_07[t] - y_train[t + 1])
    resid_099.append(x_next @ theta_path_099[t] - y_train[t + 1])

resid_07 = np.array(resid_07)
resid_099 = np.array(resid_099)

burn_in_resid = 5

plt.figure()
plt.plot(resid_07[burn_in_resid:], label=r"$\lambda = 0.7$")
plt.plot(resid_099[burn_in_resid:], label=r"$\lambda = 0.99$")
plt.axhline(0, color="black", linewidth=0.8)
plt.xlabel("Time index (after burn-in)")
plt.ylabel("Residual")
plt.title("One-step-ahead residuals")
plt.legend()
plt.savefig("figures/04-rls/one_step_ahead_residuals.pdf")

# %% 5.6 — RMSE optimization over lambda grid
lambda_grid = np.arange(0.5, 1.0, 0.01)
rmse_matrix = np.zeros((12, len(lambda_grid)))

for i, lam in enumerate(lambda_grid):
    theta_path = rls_forgetting(x_train, y_train, lam)

    for k in range(1, 13):
        errors = []
        for t in range(N - k):
            x_future = np.array([1.0, x_train[t + k]])
            y_pred = x_future @ theta_path[t]
            errors.append(y_pred - y_train[t + k])
        rmse_matrix[k - 1, i] = np.sqrt(np.mean(np.array(errors) ** 2))

plt.figure()
for k in range(12):
    plt.plot(lambda_grid, rmse_matrix[k], label=f"$k = {k + 1}$")
plt.xlabel(r"$\lambda$")
plt.ylabel(r"$\mathrm{RMSE}_k$")
plt.title(r"$\mathrm{RMSE}_k$ as function of $\lambda$")
plt.legend(ncol=2)
plt.savefig("figures/04-rls/rmse_optimization.pdf")

print("====== 5.6 Optimal Lambda ======")
for k in range(12):
    best_idx = np.argmin(rmse_matrix[k])
    print(f"k={k+1:2d}: best lambda = {lambda_grid[best_idx]:.2f}, RMSE = {rmse_matrix[k, best_idx]:.1f}")

# %% 5.7 — Test-set forecast comparison: OLS vs WLS vs RLS
lambda_opt = 0.5

theta_path_opt = rls_forgetting(x_train, y_train, lambda_opt)
theta_rls_final = theta_path_opt[-1]

lambda_wls = 0.9
wls_weights = np.array([lambda_wls ** (N - 1 - i) for i in range(N)])
W_wls = np.diag(wls_weights)
theta_wls = np.linalg.inv(X_train.T @ W_wls @ X_train) @ (X_train.T @ W_wls @ y_train)

y_pred_ols = X_test @ theta_ols
y_pred_wls = X_test @ theta_wls
y_pred_rls = X_test @ theta_rls_final

plt.figure()
plt.plot(x_test, y_test, label="Actual (test)")
plt.plot(x_test, y_pred_ols, label="OLS")
plt.plot(x_test, y_pred_wls, label=r"WLS ($\lambda=0.9$)")
plt.plot(x_test, y_pred_rls, label=rf"RLS ($\lambda={lambda_opt}$)")
plt.xlabel("$x$ (time in years)")
plt.ylabel("Total vehicles")
plt.title("Test-set Forecast Comparison")
plt.legend()
plt.savefig("figures/04-rls/test_forecast_comparison.pdf")

print("====== 5.7 Test RMSE ======")
print(f"OLS : {rmse(y_test, y_pred_ols):.2f}")
print(f"WLS : {rmse(y_test, y_pred_wls):.2f}")
print(f"RLS : {rmse(y_test, y_pred_rls):.2f}")
