import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)


def load(fname):
    df = pd.read_csv(fname)
    return df["x"].values.astype(float), df["y"].values.astype(float)


def vander(x, d):
    return np.vander(x, d + 1, increasing=True)


def rmse(Phi, w, t):
    return np.sqrt(np.mean((Phi @ w - t) ** 2))


def ridge(Phi, t, lam):
    # solve (Phi^T Phi + lam I) w = Phi^T t without explicit inverse
    return np.linalg.solve(Phi.T @ Phi + lam * np.eye(Phi.shape[1]), Phi.T @ t)


x_tr, t_tr = load("poly_train.csv")
x_te, t_te = load("poly_test.csv")
xg = np.linspace(0, 1, 200)
true_g = np.sin(2 * np.pi * xg)  # plotting only

lams = np.logspace(-10, 2, 49)
Phi = vander(x_tr, 9)
Phi_te = vander(x_te, 9)

# D1: closed form on the whole grid
W = np.array([ridge(Phi, t_tr, l) for l in lams])


def ridge_obj(w, lam):
    return 0.5 * np.sum((Phi @ w - t_tr) ** 2) + 0.5 * lam * np.sum(w ** 2)


# D2: GD in the original basis at lam = 1e-2
lam, eta = 1e-2, 0.04
w_cf = ridge(Phi, t_tr, lam)
w = np.zeros(10)
E = [ridge_obj(w, lam)]
it = 0
while np.linalg.norm(w - w_cf) / np.linalg.norm(w_cf) >= 1e-6:
    w = w - eta * (Phi.T @ (Phi @ w - t_tr) + lam * w)
    E.append(ridge_obj(w, lam))
    it += 1
print(f"GD iterations to reach relative error < 1e-6: {it}")
print("cond(Phi^T Phi)         =", np.linalg.cond(Phi.T @ Phi))
print("cond(Phi^T Phi + lam I) =", np.linalg.cond(Phi.T @ Phi + lam * np.eye(10)))

plt.figure(figsize=(8, 5))
plt.semilogy(E)
plt.xlabel("iteration")
plt.ylabel("ridge objective")
plt.title("Ridge GD, λ = 1e-2, η = 0.04")
plt.grid(True, which="both", alpha=0.3)
plt.savefig("figures/p2_ridge_gd.png")
plt.show()

# D3: RMSE sweep
tr = np.array([rmse(Phi, w, t_tr) for w in W])
te = np.array([rmse(Phi_te, w, t_te) for w in W])
plt.figure(figsize=(8, 5))
plt.semilogx(lams, tr, "o-", label="train RMSE")
plt.semilogx(lams, te, "s-", label="test RMSE")
plt.axhline(0.1, color="k", ls="--", label="noise level 0.1")
plt.xlabel("λ")
plt.ylabel("RMSE")
plt.title("Ridge (monomial, d = 9)")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.savefig("figures/p2_rmse_sweep.png")
plt.show()

# D3: selecting lambda*
i = np.argmin(te)
lam_star = lams[i]
ok = te <= 1.05 * te.min()
lo, hi = i, i
# grow the contiguous run around lambda*
while lo > 0 and ok[lo - 1]:
    lo -= 1
while hi < len(lams) - 1 and ok[hi + 1]:
    hi += 1
others = [lams[k] for k in np.where(ok)[0] if k < lo or k > hi]
print(f"\nλ* = {lam_star:.3e}, test RMSE at λ* = {te[i]:.4f}")
print(f"interval around λ* with test RMSE <= 1.05 x min: [{lams[lo]:.3e}, {lams[hi]:.3e}] ({hi - lo + 1} grid points)")
print("isolated grid points also within 1.05 x min:", [f"{l:.3e}" for l in others])

# D4: fitted curves for three lambdas
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, l, lab in zip(axes, [1e-10, lam_star, 1e-2], ["overfit", "λ*", "underfit"]):
    w = ridge(Phi, t_tr, l)
    ax.scatter(x_tr, t_tr, c="k", zorder=3, label="train")
    ax.plot(xg, true_g, "g--", label="sin(2πx)")
    ax.plot(xg, vander(xg, 9) @ w, "r", label="ridge fit")
    ax.set_ylim(-1.5, 1.5)
    ax.set_title(f"{lab}: λ = {l:.1e}")
    print(f"λ = {l:.1e} ({lab}): ||w|| = {np.linalg.norm(w):.4e}")
axes[0].legend()
plt.tight_layout()
plt.savefig("figures/p2_fitted_curves.png")
plt.show()
