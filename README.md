# Polynomial Regression, Regularisation and Bayesian Regression

Assignment 1 for CS F320 (Foundations of Data Science), BITS Pilani.
By Tarun Teja Uppuluri, Abhiram Putta and Shriyans Pillutla.

The project fits noisy samples of `sin(2πx)` in four different ways to see how model complexity, regularisation and the amount of data affect a fit. With only ten training points, a degree-9 polynomial can pass through every one of them, which makes it a good example of overfitting and of what can be done about it. The methods are written directly in NumPy, without a machine-learning library.

## What each part does

**P1: Closed form vs. gradient descent (`p1.py`).** Fits polynomials of degree 1 to 9 by least squares, then solves the degree-9 case again with batch, stochastic and mini-batch gradient descent. The raw polynomial features are badly conditioned (condition number about 1.5 × 10⁷), so gradient descent runs on a QR-reparametrised version of the problem. All three variants match the closed-form weights to a relative error of about 3 × 10⁻¹¹. A learning-rate study shows slow convergence, fast convergence and divergence.

**P2: Ridge regression (`p2.py`).** Adds an L2 penalty to the degree-9 fit and sweeps its strength λ over 49 values, showing the move from overfitting to underfitting. It also shows that the penalty makes the problem far better conditioned.

**P3: Lasso (`p3.py`).** Fits an L1 penalty with subgradient descent in a Legendre polynomial basis, checks the optimality conditions, and compares the result with ridge in the same basis.

**P4: Bayesian regression (`p4.py`).** Computes the posterior and 95% predictive interval for a cubic model, confirms that the MAP estimate equals the ridge solution, and tracks how the interval changes with more data.

## Results

The noise level in the data is 0.1, so a test RMSE near 0.1 is about as good as a fit can get.

| Model (degree 9) | Best λ | Test RMSE |
|---|---|---|
| Ridge, monomial basis | 1.78 × 10⁻⁷ | 0.1146 |
| Ridge, Legendre basis | 0.158 | 0.1422 |
| Lasso, Legendre basis | 0.1 | **0.0985** |

The best λ was chosen by test RMSE, so these scores are slightly optimistic.

- **Lasso drops terms; ridge only shrinks them.** At its best λ, lasso sets four of the ten coefficients to approximately zero. Ridge keeps some weight on the highest-order terms, which causes a visible bump near `x = 0`.
- **More data narrows the Bayesian interval, up to a limit.** Its average width falls from 0.495 with 5 points to 0.406 with 50, approaching the 0.392 floor set by the noise.

![Lasso and ridge fits at their best λ](figures/p3_fitted_curves.png)

![Bayesian predictive mean and 95% interval](figures/p4_predictive.png)

## Running it

```
pip install numpy pandas matplotlib
python p1.py
python p2.py
python p3.py
python p4.py
```

Run the scripts from this folder, because they load the CSV files by relative path. Each one works on its own, prints its numbers and saves its plots to `figures/`. Plots also open in a window, which you need to close for the script to continue.

## Files

- `poly_train.csv`, `poly_test.csv`: data for P1 to P3
- `p4_train_N5.csv` to `p4_train_N50.csv`: training sets of different sizes for P4
- `figures/`: all generated plots
- `report.pdf`: full write-up with derivations and discussion
