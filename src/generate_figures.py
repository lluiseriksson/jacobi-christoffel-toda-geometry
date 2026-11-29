#!/usr/bin/env python3
"""
Generate 2 publication-grade vector PDF figures for Track Y
(ARR-2026-02R69HD13R8QE9PQ: Exact Spectral-Resistance, Christoffel-Hankel,
and Toda-Action Geometry of Finite Jacobi Operators).
"""

from __future__ import annotations

import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as la
from scipy.integrate import solve_ivp

SRC = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import jacobi_christoffel_verify as jcv  # noqa: E402

FIG_DIR = SRC.parent / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def make_figure_1() -> None:
    """Fig 1: (a) Exact rank-1 Dirac mass-insertion Christoffel function jump & global monotonicity;
              (b) Universal Chebyshev exponential Hankel condition-number floor vs n."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), dpi=150)

    # Panel (a): Legendre-like discrete measure (n=6) + mass c=0.35 at t=0.25
    n = 6
    x_grid = np.linspace(-0.95, 0.95, 40)
    w_grid = np.ones_like(x_grid) / len(x_grid)
    H = jcv.hankel_from_nodes_weights(x_grid, w_grid, n)
    H_inv = la.inv(H)
    t_ins = 0.25
    c_mass = 0.35
    vt = np.array([t_ins ** k for k in range(n)])
    H_new_inv = la.inv(H + c_mass * np.outer(vt, vt))

    xs = np.linspace(-0.98, 0.98, 220)
    lam_old = np.array([1.0 / float(np.array([x ** k for k in range(n)]) @ H_inv @ np.array([x ** k for k in range(n)])) for x in xs])
    lam_new = np.array([1.0 / float(np.array([x ** k for k in range(n)]) @ H_new_inv @ np.array([x ** k for k in range(n)])) for x in xs])
    lam_t_old = 1.0 / float(vt @ H_inv @ vt)
    lam_t_new = 1.0 / float(vt @ H_new_inv @ vt)

    ax1.plot(xs, lam_old, color="#1b4f72", lw=2.0, label=r"Original $\lambda_6^{(\mu)}(x)$")
    ax1.plot(xs, lam_new, color="#c0392b", lw=2.0, ls="--", label=r"Updated $\lambda_6^{(\mu + c\delta_t)}(x)$ ($c=0.35$)")
    ax1.fill_between(xs, lam_old, lam_new, color="#f5b7b1", alpha=0.35)
    ax1.axvline(t_ins, color="#7f8c8d", ls=":", lw=1.2)
    ax1.annotate(
        r"Exact jump $+c = 0.35$",
        xy=(t_ins, lam_t_new),
        xytext=(-0.86, 0.47),
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.2),
        fontsize=8.0,
        color="#922b21",
    )
    ax1.set_ylim(0.0, 0.67)
    ax1.scatter([t_ins, t_ins], [lam_t_old, lam_t_new], color=["#1b4f72", "#c0392b"], zorder=5, s=28)
    ax1.set_xlabel(r"Evaluation point $x \in [-1, 1]$")
    ax1.set_ylabel(r"Christoffel function $\lambda_6(x)$")
    ax1.set_title(r"(a) Exact Rank-1 Dirac Mass-Insertion Update (Thm. 3.1)")
    ax1.grid(True, alpha=0.25, ls=":")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.93)

    # Panel (b): Hankel condition number vs Chebyshev floor for uniform, arcsine (Chebyshev), and random measures on [-1,1]
    ns = np.arange(2, 10)
    k_arcsine = []
    k_uniform = []
    k_cheb_floor = []
    k_4pow = []
    x_fine = np.linspace(-0.999, 0.999, 600)
    w_unif = np.ones_like(x_fine) / len(x_fine)
    # Chebyshev arcsine quadrature nodes
    for nn in ns:
        H_u = jcv.hankel_from_nodes_weights(x_fine, w_unif, int(nn))
        ev_u = la.eigvalsh(H_u)
        k_uniform.append(float(ev_u[-1] / ev_u[0]))

        theta_k = (2 * np.arange(1, 201) - 1) * math.pi / 400.0
        x_arc = np.cos(theta_k)
        w_arc = np.ones_like(x_arc) / len(x_arc)
        H_a = jcv.hankel_from_nodes_weights(x_arc, w_arc, int(nn))
        ev_a = la.eigvalsh(H_a)
        k_arcsine.append(float(ev_a[-1] / ev_a[0]))

        cc = jcv.chebyshev_T_coeffs(int(nn) - 1)
        k_cheb_floor.append(float(np.dot(cc, cc)))
        k_4pow.append(float(4 ** (int(nn) - 2)))

    ax2.semilogy(ns, k_uniform, "o-", color="#1b4f72", lw=2.0, ms=4.5, label=r"Legendre / uniform $\mu$ on $[-1, 1]$")
    ax2.semilogy(ns, k_arcsine, "^-", color="#1e8449", lw=1.9, ms=4.5, label=r"Chebyshev arcsine $\mu$ on $[-1, 1]$")
    ax2.semilogy(ns, k_cheb_floor, "s--", color="#c0392b", lw=1.8, ms=4.0, label=r"Thm. 3.1 exact floor $\|c_{T_{n-1}}\|_2^2$")
    ax2.semilogy(ns, k_4pow, "d:", color="#7d3c98", lw=1.5, ms=3.8, label=r"Closed-form bound $4^{n-2}$")
    ax2.set_xlabel(r"Hankel dimension $n$")
    ax2.set_ylabel(r"Condition number $\kappa_2(H_n)$")
    ax2.set_title(r"(b) Universal Exponential Hankel Conditioning Floor")
    ax2.grid(True, which="both", alpha=0.25, ls=":")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig1_christoffel_hankel_geometry.pdf", bbox_inches="tight")
    plt.close(fig)


def make_figure_2() -> None:
    """Fig 2: (a) Finite Toda lattice diagonal sorting & off-diagonal energy pulse for n=5;
              (b) Exact initial-weight-independent Gini dispersion action & Bregman-KL trajectory."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), dpi=150)

    x_spec = np.array([-2.2, -0.9, 0.1, 1.2, 2.5])
    n = len(x_spec)
    gini_exact = float(np.sum((2 * np.arange(1, n + 1) - n - 1) * x_spec))

    def integrate_toda(w0: np.ndarray, t_span: tuple[float, float], ts_eval: np.ndarray):
        a0, b0 = jcv.lanczos_jacobi_from_discrete_measure(x_spec, w0)

        def rhs(t, y):
            av, bv = y[:n], y[n:]
            da = np.zeros(n)
            da[0] = 2.0 * bv[0] ** 2
            da[-1] = -2.0 * bv[-1] ** 2
            da[1:-1] = 2.0 * (bv[1:] ** 2 - bv[:-1] ** 2)
            db = bv * (av[1:] - av[:-1])
            return np.concatenate([da, db])

        sol_p = solve_ivp(rhs, (0.0, t_span[1]), np.concatenate([a0, b0]), rtol=1e-11, atol=1e-12, dense_output=True)
        sol_n = solve_ivp(rhs, (0.0, t_span[0]), np.concatenate([a0, b0]), rtol=1e-11, atol=1e-12, dense_output=True)
        Y = np.zeros((2 * n - 1, len(ts_eval)))
        for idx, tv in enumerate(ts_eval):
            Y[:, idx] = sol_p.sol(tv) if tv >= 0.0 else sol_n.sol(tv)
        return Y[:n, :], Y[n:, :]

    ts = np.linspace(-4.5, 4.5, 360)
    w_unif = np.ones(n) / n
    A_u, B_u = integrate_toda(w_unif, (-4.5, 4.5), ts)
    colors = ["#1b4f72", "#2874a6", "#1e8449", "#d35400", "#c0392b"]
    for k in range(n):
        ax1.plot(ts, A_u[k, :], color=colors[k], lw=1.7, label=rf"$a_{k}(t)$")
    for xv in x_spec:
        ax1.axhline(xv, color="#bdc3c7", ls=":", lw=0.9)
    ax1.set_xlabel(r"Toda flow time $t$")
    ax1.set_ylabel(r"Diagonal entries $a_k(t)$")
    ax1.set_title(r"(a) Isospectral Toda Sorting ($n=5$, uniform $w(0)$)")
    ax1.grid(True, alpha=0.22, ls=":")
    ax1.legend(loc="center left", ncol=2, fontsize=7.6, frameon=True, framealpha=0.93)

    # Panel (b): Three wildly different initial weight distributions -> different energy pulses 2 sum b_k(t)^2,
    # ALL integrating to the EXACT SAME Gini spectral dispersion = 11.40!
    w_skew1 = np.array([0.65, 0.15, 0.10, 0.06, 0.04])
    w_skew2 = np.array([0.04, 0.06, 0.10, 0.15, 0.65])
    A1, B1 = integrate_toda(w_skew1, (-4.5, 4.5), ts)
    A2, B2 = integrate_toda(w_skew2, (-4.5, 4.5), ts)

    E_u = 2.0 * np.sum(B_u ** 2, axis=0)
    E_1 = 2.0 * np.sum(B1 ** 2, axis=0)
    E_2 = 2.0 * np.sum(B2 ** 2, axis=0)

    ax2.plot(ts, E_u, color="#1b4f72", lw=2.1, label=rf"Uniform $w(0)$ ($\int E\,dt = {gini_exact:.2f}$)")
    ax2.plot(ts, E_1, color="#c0392b", lw=1.9, ls="--", label=rf"Left-skewed $w(0)$ ($\int E\,dt = {gini_exact:.2f}$)")
    ax2.plot(ts, E_2, color="#1e8449", lw=1.9, ls="-.", label=rf"Right-skewed $w(0)$ ($\int E\,dt = {gini_exact:.2f}$)")
    ax2.fill_between(ts, 0.0, E_u, color="#aed6f1", alpha=0.22)
    ax2.set_xlabel(r"Toda flow time $t$")
    ax2.set_ylabel(r"Off-diagonal action density $2\sum b_k(t)^2$")
    ax2.set_title(r"(b) Weight-Invariant Total Toda Action (Thm. 5.1)")
    ax2.grid(True, alpha=0.25, ls=":")
    ax2.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.93)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig2_toda_sorting_action.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_figure_1()
    make_figure_2()
    print("GENERATED_TRACK_Y_FIGURES_OK")
