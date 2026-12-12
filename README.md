# Numerical Linear System Solvers & Performance Benchmark

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square" alt="Matplotlib" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter Notebook" />
</p>

## Overview

This repository implements core direct and iterative algorithms for solving linear systems $Ax = b$ in pure Python (standard library), alongside an empirical benchmarking and numerical stability suite comparing runtime scaling and solution accuracy across matrix sizes and condition numbers.

---

## Implemented Solvers (`solvers.py`)

All solvers evaluate solution quality using the relative residual metric:

$$\text{relative\_residual}(A, x, b) = \frac{\|Ax - b\|_2}{\|b\|_2}$$

| Function | Method | Matrix Requirements | Complexity / Stopping Criteria | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `gaussian_solve_pp` | Gaussian Elimination with Partial Pivoting + Back Substitution | Non-singular square matrix | $\mathcal{O}(n^3)$ direct, pivot threshold `eps = 1e-12` | Pure Python stdlib; mitigates pivot instability |
| `solve_cholesky` | Cholesky Decomposition ($A = LL^T$) + Forward/Back Substitution | Symmetric Positive Definite (SPD) | $\mathcal{O}(\frac{1}{3}n^3)$ direct, `eps = 1e-12` | Validates symmetry and positive pivots |
| `gauss_seidel` | Gauss-Seidel Iterative Solver | Strictly row diagonally dominant (or SPD) | Iterative, `tol = 1e-8`, `max_iter = 10000` | Checks `is_strictly_row_diagonally_dominant(A)` |
| `gaussian_solve_part1` | Adapter to Part 1 exact Gaussian solver | Non-singular square matrix | Direct (`Fraction` → `float`) | Dynamically loads `../part1/gaussian.py` if present |

> **Note:** `gaussian_solve_pp`, `solve_cholesky`, and `gauss_seidel` are **100% self-contained** in `solvers.py` using only Python's standard library (`math`, `typing`, `pathlib`, `importlib`). `gaussian_solve_part1` is an optional adapter that dynamically imports `../part1/gaussian.py` when executed inside the full multi-part course directory tree.

---

## Repository Structure

```text
TUDTK-PROJECT1/
├── solvers.py        # Pure-Python linear system solvers & matrix/residual utilities
├── benchmark.py      # Runtime scaling benchmark (O(n^3)) & Hilbert vs. SPD stability study
├── analysis.ipynb    # Interactive notebook exploring benchmarks, conditioning, and plots
├── report.tex        # LaTeX technical report
└── README.md         # Project documentation
```

---

## Getting Started

### Prerequisites

- **Python 3.10+**
- **Packages** (for benchmarking plots, condition number calculation, and notebook analysis):

```bash
pip install numpy matplotlib jupyter
```

### Usage

1. **Run the built-in solver verification (`3×3` SPD system):**

```bash
python solvers.py
```

2. **Run the runtime benchmark & numerical stability study:**

```bash
python benchmark.py
```

- **Runtime benchmark:** Tests matrix sizes `n ∈ [50, 100, 200, 500, 1000]` (`repeats = 5`), prints average execution times and relative residuals, and plots a log-log scaling chart against a theoretical $\mathcal{O}(n^3)$ reference line.
- **Stability case study:** Compares ill-conditioned **Hilbert matrices** against well-conditioned **SPD matrices** for `n ∈ [5, 8, 10]` (`seed = 42`), reporting 2-norm condition numbers (`cond2`), solver residuals (`res_gauss`, `res_cholesky`, `res_gs`), and Gauss-Seidel convergence status.

3. **Open the interactive analysis notebook:**

```bash
jupyter notebook analysis.ipynb
```

---

## Benchmark & Stability Results

> Export plots from `analysis.ipynb` into a `docs/` folder and uncomment the image tags below to display charts directly on GitHub:

<!--
![Log-Log Runtime Scaling](docs/runtime_loglog.png)
![Hilbert vs SPD Numerical Stability](docs/stability_study.png)
-->

- **Runtime Scaling:** Direct solvers (`gaussian_solve_pp` / `solve_cholesky`) follow the expected $\mathcal{O}(n^3)$ asymptotic slope on log-log plots, with Cholesky avoiding row swaps on SPD inputs.
- **Numerical Conditioning:** On Hilbert matrices, $\kappa_2(H_n)$ grows rapidly with $n$, amplifying floating-point rounding errors in contrast to well-conditioned SPD matrices.
