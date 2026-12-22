import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)


def load(fname):
    df = pd.read_csv(fname)
    return df["x"].values.astype(float), df["y"].values.astype(float)


def phi3(x):
    return np.vander(x, 4, increasing=True)


alpha, beta = 0.05, 100.0
xg = np.linspace(0, 1, 200)
true_g = np.sin(2 * np.pi * xg)  # plotting only


def bayes_fit(x, t):
    Phi = phi3(x)
    # posterior covariance S_N is needed itself, so it is formed here
    SN = np.linalg.inv(alpha * np.eye(4) + beta * Phi.T @ Phi)
    mN = beta * SN @ Phi.T @ t
    return mN, SN


def predict(xq, mN, SN):
    P = phi3(xq)
    s2 = 1 / beta + np.sum((P @ SN) * P, axis=1)
    return P @ mN, np.sqrt(s2)


# D1: predictive mean and 95% interval for N = 10
x, t = load("p4_train_N10.csv")
mN, SN = bayes_fit(x, t)
m, s = predict(xg, mN, SN)

# D2: MAP / ridge with lam = alpha / beta
Phi = phi3(x)
w_map = np.linalg.solve(Phi.T @ Phi + (alpha / beta) * np.eye(4), Phi.T @ t)

plt.figure(figsize=(8, 5))
plt.fill_between(xg, m - 1.96 * s, m + 1.96 * s, color="orange", alpha=0.3, label="95% predictive interval")
plt.plot(xg, m, "r", lw=2, label="predictive mean m(x)")
plt.plot(xg, phi3(xg) @ w_map, "b--", label="MAP / ridge fit")
plt.plot(xg, true_g, "g:", lw=2, label="sin(2πx)")
plt.scatter(x, t, c="k", zorder=3, label="train (N=10)")
plt.xlabel("x")
plt.ylabel("t")
plt.title("Bayesian regression, degree 3, α = 0.05, β = 100")
plt.legend()
plt.savefig("figures/p4_predictive.png")
plt.show()
print("||w_MAP - m_N|| =", np.linalg.norm(w_map - mN))

# D3: interval width vs N
plt.figure(figsize=(8, 5))
for N in [5, 10, 20, 50]:
    xn, tn = load(f"p4_train_N{N}.csv")
    mN_, SN_ = bayes_fit(xn, tn)
    s_ = predict(xg, mN_, SN_)[1]
    plt.plot(xg, 2 * 1.96 * s_, label=f"N = {N}")
    print(f"N = {N}: mean interval width = {np.mean(2 * 1.96 * s_):.4f}")
plt.axhline(2 * 1.96 / np.sqrt(beta), color="k", ls="--", label="noise floor 2·1.96·β^(-1/2)")
plt.xlabel("x")
plt.ylabel("95% interval width")
plt.title("Predictive interval width vs N")
plt.legend()
plt.savefig("figures/p4_width_vs_N.png")
plt.show()
print("noise floor =", 2 * 1.96 / np.sqrt(beta))
