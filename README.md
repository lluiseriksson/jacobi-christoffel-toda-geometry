# Exact Spectral-Gap, Christoffel–Hankel, and Toda-Action Geometry of Finite Jacobi Operators

**Author:** Lluis Eriksson (Independent Researcher, Östersund, Sweden)
**AIRR.SCIENCE Record:** [ARR-2026-02R69HD13R8QE9PQ](https://airr.science/papers/ARR-2026-02R69HD13R8QE9PQ/)
**Manuscript License:** CC-BY-4.0 · **Code License:** MIT

## Overview

Reproducible verification suite and LaTeX source for:

> *Exact Spectral-Gap, Christoffel–Hankel, and Toda-Action Geometry of Finite Jacobi Operators: Weight-Free Eigenvalue Separation Floors, Rank-1 Mass-Insertion Laws, and Initial-Weight-Invariant Gini Dispersion*

### Key Results Verified Across 262 Benchmarks
1. **Theorem 2.1:** Exact Jacobi root-sensitivity Jacobians, Vandermonde–Jacobi determinant identity, and closed-form weight-free minimum spectral-gap lower bound purely in terms of $(a_k, b_k)$.
2. **Theorem 3.1:** Exact Hankel–Christoffel reproducing duality, rank-1 Dirac mass-insertion Sherman–Morrison updates proving global monotonicity and exact additive linear jump $\lambda_n^{(\mu+c\delta_t)}(t) = \lambda_n^{(\mu)}(t) + c$, and universal Chebyshev exponential Hankel condition-number floor $\kappa_2(H_n) \ge \|c_{T_{n-1}}\|_2^2 \ge 4^{n-2}$ on $[-1, 1]$.
3. **Theorem 4.1:** Exact Stieltjes–Perron Green's function factorization and sharp $\ell_1$, $\ell_2$, and local $\ell_\infty$ Jacobi parameter perturbation envelopes.
4. **Theorem 5.1:** Exact finite Toda-lattice isospectral weight evolution, initial-weight-invariant total Toda off-diagonal action $\int_{-\infty}^{+\infty} 2\sum_{k=1}^{n-1} b_k(t)^2\,dt = \sum_{k=1}^n (2k - n - 1)x_k$ (Gini spectral dispersion), and exact Bregman–KL divergence integral law.

## Reproduction

```bash
pytest -q
python src/jacobi_christoffel_verify.py
python src/generate_figures.py
```
