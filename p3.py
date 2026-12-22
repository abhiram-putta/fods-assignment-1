import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)


def load(fname):
    df = pd.read_csv(fname)
    return df["x"].values.astype(float), df["y"].values.astype(float)


def rmse(Phi, w, t):
    return np.sqrt(np.mean((Phi @ w - t) ** 2))


def ridge(Phi, t, lam):
    # solve (Phi^T Phi + lam I) w = Phi^T t without explicit inverse
    return np.linalg.solve(Phi.T @ Phi + lam * np.eye(Phi.shape[1]), Phi.T @ t)


def leg(x):
    return np.polynomial.legendre.legvander(2 * x - 1, 9)


x_tr, t_tr = load("poly_train.csv")
x_te, t_te = load("poly_test.csv")
xg = np.linspace(0, 1, 200)
true_g = np.sin(2 * np.pi * xg)  # plotting only

L_tr, L_te, L_g = leg(x_tr), leg(x_te), leg(xg)
eta, iters = 0.05, 20000
lams = np.logspace(-4, 0, 21)


def lasso_obj(w, lam):
    return 0.5 * np.sum((L_tr @ w - t_tr) ** 2) + lam * np.sum(np.abs(w))


def lasso_subgd(lam, track=False):
    w = np.zeros(10)
    E, best, b = [], [], np.inf
    for _ in range(iters):
        # np.sign gives sign(0) = 0
        w = w - eta * (L_tr.T @ (L_tr @ w - t_tr) + lam * np.sign(w))
        if track:
            e = lasso_obj(w, lam)
            b = min(b, e)
            E.append(e)
            best.append(b)
    return w, np.array(E), np.array(best)


def near_zero(w, lam):
    return np.abs(w) < 2 * eta * lam


np.set_printoptions(precision=4, suppress=True, linewidth=120)

# D1a: convergence at lam = 0.1
lam = 0.1
w01, E01, B01 = lasso_subgd(lam, track=True)
plt.figure(figsize=(8, 5))
plt.semilogy(E01, alpha=0.6, label="E(w)")
plt.semilogy(B01, label="best-so-far E")
plt.xlabel("iteration")
plt.ylabel("Lasso objective")
plt.title("Subgradient descent, λ = 0.1")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.savefig("figures/p3_convergence.png")
plt.show()

# D1b: optimality conditions
r = t_tr - L_tr @ w01
c = L_tr.T @ r
z = near_zero(w01, lam)
print("final w =", w01)
print("≈0 coefficient indices:", np.where(z)[0].tolist())
print("max |Phi_j^T r - λ sign(w_j)| (non-≈0 coefs):", np.max(np.abs(c[~z] - lam * np.sign(w01[~z]))))
print("max |Phi_j^T r| / λ (≈0 coefs):", np.max(np.abs(c[z])) / lam if z.any() else "no ≈0 coefficients")

# D1c: compare with reference optimum
w_star = np.array([0, -0.928, 0.045, 1.117, 0.032, -0.201, 0, -0.026, 0, 0])
print(f"final E = {E01[-1]:.4f}, best E = {B01[-1]:.4f}, E* = 0.2625")
print("||w - w*|| =", np.linalg.norm(w01 - w_star))

# D2: RMSE sweep (final iterates)
W = np.array([lasso_subgd(l)[0] for l in lams])
tr = np.array([rmse(L_tr, w, t_tr) for w in W])
te = np.array([rmse(L_te, w, t_te) for w in W])
plt.figure(figsize=(8, 5))
plt.semilogx(lams, tr, "o-", label="train RMSE")
plt.semilogx(lams, te, "s-", label="test RMSE")
plt.axhline(0.1, color="k", ls="--", label="noise level 0.1")
plt.xlabel("λ")
plt.ylabel("RMSE")
plt.title("Lasso (Legendre, d = 9)")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.savefig("figures/p3_rmse_sweep.png")
plt.show()

# D3: coefficient path and ≈0 counts
plt.figure(figsize=(9, 5))
for j in range(10):
    plt.semilogx(lams, W[:, j], "o-", ms=3, label=f"w{j}")
plt.axhline(0, color="k", lw=0.8)
plt.xlabel("λ")
plt.ylabel("coefficient")
plt.title("Lasso coefficient path")
plt.legend(ncol=2, fontsize=8)
plt.grid(True, which="both", alpha=0.3)
plt.savefig("figures/p3_coef_path.png")
plt.show()

print("\nλ          #≈0")
for l, w in zip(lams, W):
    print(f"{l:.2e}   {near_zero(w, l).sum()}")

# D4: best Lasso lambda
i = np.argmin(te)
lam_star, w_lasso = lams[i], W[i]
zl = np.where(near_zero(w_lasso, lam_star))[0]
print(f"\nLasso λ* = {lam_star:.3e}, test RMSE = {te[i]:.4f}")
print(f"≈0 coefficients at λ*: {len(zl)}, indices {zl.tolist()}")

# D5: Ridge in the same Legendre basis
Wr = np.array([ridge(L_tr, t_tr, l) for l in lams])
ter = np.array([rmse(L_te, w, t_te) for w in Wr])
ir = np.argmin(ter)
lam_ridge, w_ridge = lams[ir], Wr[ir]
print(f"\n{'method':8s} {'best λ':>10s} {'test RMSE':>10s} {'||w||2':>8s} {'#|wj|<0.01':>11s}")
for name, l, e, w in [("Lasso", lam_star, te[i], w_lasso), ("Ridge", lam_ridge, ter[ir], w_ridge)]:
    print(f"{name:8s} {l:10.3e} {e:10.4f} {np.linalg.norm(w):8.4f} {np.sum(np.abs(w) < 0.01):11d}")

# D6: fitted curves
plt.figure(figsize=(8, 5))
plt.scatter(x_tr, t_tr, c="k", zorder=3, label="train")
plt.plot(xg, true_g, "g--", label="sin(2πx)")
plt.plot(xg, L_g @ w_lasso, "r", label=f"Lasso, λ = {lam_star:.1e}")
plt.plot(xg, L_g @ w_ridge, "b", label=f"Ridge, λ = {lam_ridge:.1e}")
plt.ylim(-1.5, 1.5)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Lasso vs Ridge at their best λ")
plt.legend()
plt.savefig("figures/p3_fitted_curves.png")
plt.show()
