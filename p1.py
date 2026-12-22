import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

SEED = 42
print("Random seed used for shuffling:", SEED)


def load(fname):
    df = pd.read_csv(fname)
    return df["x"].values.astype(float), df["y"].values.astype(float)


def vander(x, d):
    return np.vander(x, d + 1, increasing=True)


x_tr, t_tr = load("poly_train.csv")
xg = np.linspace(0, 1, 200)
true_g = np.sin(2 * np.pi * xg)  # plotting only

# D1: closed-form fits for d = 1..9
W_closed = {}
fig, axes = plt.subplots(3, 3, figsize=(12, 10))
for d, ax in zip(range(1, 10), axes.ravel()):
    w = np.linalg.lstsq(vander(x_tr, d), t_tr, rcond=None)[0]
    W_closed[d] = w
    ax.scatter(x_tr, t_tr, c="k", zorder=3, label="train")
    ax.plot(xg, true_g, "g--", label="sin(2πx)")
    ax.plot(xg, vander(xg, d) @ w, "r", label="fit")
    ax.set_ylim(-1.5, 1.5)
    ax.set_title(f"d = {d}")
axes[0, 0].legend()
plt.tight_layout()
plt.savefig("figures/p1_closed_form_fits.png")
plt.show()

# QR reparametrisation for d = 9
Phi9 = vander(x_tr, 9)
Q, R = np.linalg.qr(Phi9)
w_closed = W_closed[9]
print("cond(Phi) for d=9:", np.linalg.cond(Phi9))


def loss_q(a):
    return 0.5 * np.sum((Q @ a - t_tr) ** 2)


# D2: Batch, SGD and Mini-batch GD on the QR problem
def run_gd(method, eta, epochs, seed=SEED):
    rng = np.random.default_rng(seed)
    a = np.zeros(Q.shape[1])
    E = [loss_q(a)]
    N = len(t_tr)
    for _ in range(epochs):
        if method == "batch":
            # full-sum gradient, not divided by N
            a = a - eta * Q.T @ (Q @ a - t_tr)
        else:
            idx = rng.permutation(N)
            bs = 1 if method == "sgd" else 3
            for s in range(0, N, bs):
                b = idx[s:s + bs]
                # averaged gradient over the batch (size 1 for SGD)
                a = a - eta * Q[b].T @ (Q[b] @ a - t_tr[b]) / len(b)
        E.append(loss_q(a))
    return a, np.array(E)


# D3: loss curves, same eta for all three
eta, epochs = 0.1, 2000
results = {m: run_gd(m, eta, epochs) for m in ["batch", "sgd", "minibatch"]}
names = {"batch": "Batch GD", "sgd": "Stochastic GD", "minibatch": "Mini-batch GD (b=3)"}
styles = {"batch": "-", "sgd": "--", "minibatch": "-"}

plt.figure(figsize=(8, 5))
for m, (a, E) in results.items():
    plt.semilogy(E, styles[m], label=names[m])
plt.xlabel("epoch")
plt.ylabel("E (SSE/2)")
plt.title(f"Loss curves, d = 9, η = {eta}")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.savefig("figures/p1_loss_curves.png")
plt.show()

# D4: learning-rate study
lr_epochs = 100
lr_cases = {0.01: "too small (η=0.01)", 0.5: "well-chosen (η=0.5)", 2.1: "too large (η=2.1)"}
plt.figure(figsize=(8, 5))
for e_, lab in lr_cases.items():
    plt.semilogy(run_gd("batch", e_, lr_epochs)[1], label=lab)
plt.xlabel("epoch")
plt.ylabel("E (SSE/2)")
plt.title("Batch GD learning-rate study (QR, d = 9)")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.savefig("figures/p1_learning_rates.png")
plt.show()

a_div, E_div = run_gd("batch", 2.1, lr_epochs)
np.set_printoptions(precision=4, suppress=False, linewidth=120)
print(f"\nη = 2.1 after {lr_epochs} epochs: E = {E_div[-1]:.4e}")
print("w =", np.linalg.solve(R, a_div))
E_two = run_gd("batch", 2.0, lr_epochs)[1]
print("η = 2.0: E at epochs 0,1,2,99,100 =", E_two[[0, 1, 2, 99, 100]])

# D5: verification against closed form
print(f"\nVerification after {epochs} epochs at η = {eta}:")
for m, (a, E) in results.items():
    w_gd = np.linalg.solve(R, a)
    err = np.linalg.norm(w_gd - w_closed)
    print(f"{names[m]:22s} ||w_GD - w_closed|| = {err:.3e}, relative = {err / np.linalg.norm(w_closed):.3e}")
print("||w_closed|| =", np.linalg.norm(w_closed))

# D6: evidence for discussion, rows of Q are orthonormal
print("\nQ shape:", Q.shape, "| Q Q^T = I:", np.allclose(Q @ Q.T, np.eye(len(t_tr))))
