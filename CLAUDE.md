# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

This is a Jupyter notebook-based ML fundamentals learning project. Each notebook implements algorithms from scratch using NumPy, derives the math in markdown cells, then compares results against scikit-learn equivalents.

## Running Notebooks

```bash
jupyter notebook        # classic interface
jupyter lab             # JupyterLab interface
```

To run a single notebook non-interactively:
```bash
jupyter nbconvert --to notebook --execute Linear_Regression.ipynb
```

## Required Data Files

The notebooks expect these CSV files (no header, numeric columns) to be present in the same directory:
- `Uni_linear.txt` — univariate dataset: `[population, profit]`
- `Multi_linear.txt` — multivariate dataset: `[size, bedrooms, price]`
- `ex2data1.txt` — logistic regression dataset: `[exam1_score, exam2_score, admitted]`

These files are not committed to the repo; they must be sourced separately (e.g., from the Andrew Ng ML course datasets).

## Notebook Structure Convention

Each notebook follows a fixed pattern:
1. **Markdown cell** — LaTeX derivation of the algorithm's math (hypothesis, cost function, gradient)
2. **Scratch implementation** — pure NumPy implementation of `CostFunction`, `gradientDescent`, and `predict`
3. **Feature normalization** — Z-score standardization applied manually before gradient descent on multivariate data
4. **Visualization** — matplotlib plots of data, cost convergence, and fitted model
5. **Sklearn comparison** — equivalent result using sklearn to validate the scratch implementation

## Key Implementation Details

**Gradient descent signature (both notebooks):**
```python
gradientDescent(X, y, theta, alpha, iter_num)  # Linear
gradientDescent(X, y, theta, iter_num, alpha_rate)  # Logistic (note arg order differs)
```
Theta is updated simultaneously (vectorized via `np.dot`), not per-parameter in a loop.

**Design of X matrix:** A column of ones is always prepended to X to absorb the bias term θ₀, so `theta` has shape `(n_features + 1, 1)`.

**Feature normalization** uses Z-score (mean/std), not min-max. The mean and std computed on the training set are stored separately and reused at prediction time to transform new inputs before calling `predict`.

**Decision boundary in Logistic_Regression** is derived analytically (solving θ₀ + θ₁x₁ + θ₂x₂ = 0 for x₂) rather than via a grid scan, which is more numerically stable than the `descisionBoundary` brute-force function also present in the notebook.

## Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```
