"""Publication-quality plots for shooting method numerical analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analysis import sample_shooting_residual_curve
from .integrators import integrate_ivp
from .problems import BRATU_LAMBDA_CRIT, make_bratu_bvp
from .solvers import shoot_newton_variational


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 180,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_shooting_concept_bratu(out_path: Path) -> None:
    """Visualize shooting trial trajectories and residual curve Phi(s) for Bratu (lam=2)."""
    _apply_style()
    bvp = make_bratu_bvp(lam=2.0)
    res_low = shoot_newton_variational(bvp, s0=0.2, integrator="rk4", n_steps=200)
    res_up = shoot_newton_variational(bvp, s0=9.5, integrator="rk4", n_steps=200)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # Left: trial shots showing how initial slope s aims toward y(1) = 0
    ax = axes[0]
    for idx, entry in enumerate(res_low.history[:4]):
        s_val = np.array(entry["s"], dtype=float)
        traj = integrate_ivp(
            bvp.rhs, bvp.domain, bvp.initial_state(s_val), integrator="rk4", n_steps=200
        )
        style = "--" if idx < len(res_low.history[:4]) - 1 else "-"
        lw = 1.5 if idx < 3 else 2.2
        ax.plot(
            traj.x,
            traj.y[:, 0],
            linestyle=style,
            linewidth=lw,
            label=f"Iter {entry['iter']}: s={s_val[0]:.4f}, y(1)={traj.y[-1, 0]:+.3f}",
        )
    if res_up.converged:
        ax.plot(
            res_up.x,
            res_up.y[:, 0],
            color="#d62728",
            linewidth=2.0,
            linestyle="-.",
            label=f"Upper branch: s={res_up.s[0]:.4f}",
        )
    ax.scatter([1.0], [0.0], color="black", zorder=6, s=45, label="Target BC: y(1)=0")
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_title("Bratu (lambda=2.0): Shooting Trajectories y(x; s)")
    ax.set_xlabel("x")
    ax.set_ylabel("y(x)")
    ax.legend(loc="best", framealpha=0.92)

    # Right: Phi(s) vs s showing both roots and blowup boundary
    ax = axes[1]
    s_grid = np.linspace(-1.0, 12.5, 220)
    phi_vals, valid = sample_shooting_residual_curve(
        bvp, s_grid, integrator="rk4", n_steps=200, blowup_bound=50.0
    )
    ax.plot(s_grid[valid], phi_vals[valid], color="#1f77b4", linewidth=2.0, label="Phi(s) = y(1; s)")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.scatter(
        [res_low.s[0], res_up.s[0]],
        [0.0, 0.0],
        color=["#2ca02c", "#d62728"],
        s=60,
        zorder=5,
        label=f"Roots: s1={res_low.s[0]:.3f}, s2={res_up.s[0]:.3f}",
    )
    if np.any(~valid):
        first_blowup = s_grid[~valid][0]
        ax.axvspan(first_blowup, s_grid[-1], color="#ff9896", alpha=0.25, label="ODE blowup / |y|>50")
    ax.set_title("Scalar Shooting Residual Function Phi(s)")
    ax.set_xlabel("Initial slope guess s = y'(0)")
    ax.set_ylabel("Terminal miss Phi(s) = y(1; s)")
    ax.set_ylim(-6.0, 2.5)
    ax.legend(loc="lower left", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_bratu_bifurcation(bif_data: dict[str, list[dict]], out_path: Path) -> None:
    """Plot Bratu fold bifurcation curve and lower/upper branch temperature profiles."""
    _apply_style()
    lower = bif_data["lower"]
    upper = bif_data["upper"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    ax = axes[0]
    ax.plot(
        [r["lambda"] for r in lower],
        [r["y_max"] for r in lower],
        "o-",
        color="#1f77b4",
        linewidth=2.0,
        label="Lower (stable) branch",
    )
    ax.plot(
        [r["lambda"] for r in upper],
        [r["y_max"] for r in upper],
        "s--",
        color="#d62728",
        linewidth=2.0,
        label="Upper (unstable) branch",
    )
    ax.axvline(
        BRATU_LAMBDA_CRIT,
        color="black",
        linestyle=":",
        linewidth=1.5,
        label=f"Critical lambda_c = {BRATU_LAMBDA_CRIT:.4f}",
    )
    ax.axvspan(BRATU_LAMBDA_CRIT, 3.85, color="#ff9896", alpha=0.22, label="Thermal runaway (no steady sol)")
    ax.set_title("Bratu Bifurcation Diagram (y_max vs lambda)")
    ax.set_xlabel("Frank-Kamenetskii parameter lambda")
    ax.set_ylabel("Peak temperature y(0.5)")
    ax.set_xlim(0.3, 3.85)
    ax.set_ylim(-0.2, 6.5)
    ax.legend(loc="upper left", framealpha=0.92)

    ax = axes[1]
    selected = {0.5, 2.0, 3.5}
    colors = {0.5: "#2ca02c", 2.0: "#1f77b4", 3.5: "#9467bd"}
    for row in lower:
        if row["lambda"] in selected:
            lam = row["lambda"]
            ax.plot(row["x"], row["y"][:, 0], color=colors[lam], linewidth=2.0, label=f"lam={lam} (lower)")
    for row in upper:
        if row["lambda"] in selected:
            lam = row["lambda"]
            ax.plot(row["x"], row["y"][:, 0], color=colors[lam], linestyle="--", linewidth=1.8, label=f"lam={lam} (upper)")
    ax.set_title("Bratu Spatial Temperature Profiles y(x)")
    ax.set_xlabel("x")
    ax.set_ylabel("y(x)")
    ax.set_ylim(-0.2, 6.3)
    ax.legend(loc="upper right", ncol=2, fontsize=8, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_radiative_fin(fin_rows: list[dict], out_path: Path) -> None:
    """Plot convective-radiative fin temperature profiles and performance metrics."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    ax = axes[0]
    for row in fin_rows:
        if row["Nr"] in (0.0, 0.5, 0.8, 1.5, 4.0):
            ax.plot(
                row["x"],
                row["y"][:, 0],
                linewidth=2.0,
                label=f"Nr={row['Nr']:.2f} (tip={row['tip_temperature']:.3f})",
            )
    ax.set_title("Convective-Radiative Fin Temperature theta(X)")
    ax.set_xlabel("Dimensionless position X = x / L")
    ax.set_ylabel("Dimensionless temperature theta = T / T_b")
    ax.legend(loc="best", framealpha=0.92)

    ax = axes[1]
    nrs = [r["Nr"] for r in fin_rows]
    effs = [r["fin_efficiency"] for r in fin_rows]
    tips = [r["tip_temperature"] for r in fin_rows]
    fluxes = [r["base_heat_flux"] for r in fin_rows]

    ax.plot(nrs, effs, "o-", color="#1f77b4", linewidth=2.0, label="Fin efficiency eta_f")
    ax.plot(nrs, tips, "s--", color="#2ca02c", linewidth=2.0, label="Tip temperature theta(1)")
    ax.set_xlabel("Radiation-conduction parameter Nr")
    ax.set_ylabel("Efficiency eta_f / Tip temp theta(1)")
    ax.set_ylim(0.0, 1.05)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(nrs, fluxes, "^-.", color="#d62728", linewidth=1.8, label="Base heat flux -theta'(0)")
    ax2.set_ylabel("Dimensionless base heat flux -theta'(0)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper center", framealpha=0.92)
    ax.set_title("Fin Thermal Performance vs Radiation Nr")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_falkner_skan(fs_data: dict[str, list[dict]], out_path: Path) -> None:
    """Plot Falkner-Skan velocity and shear profiles across pressure-gradient parameter beta."""
    _apply_style()
    rows = fs_data["beta_sweep"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    for row in rows:
        beta = row["beta"]
        label = f"beta={beta:+.2f} (f''(0)={row['wall_shear_f2_0']:.4f})"
        axes[0].plot(row["x"], row["y"][:, 1], linewidth=2.0, label=label)
        axes[1].plot(row["x"], row["y"][:, 2], linewidth=2.0, label=f"beta={beta:+.2f}")

    axes[0].axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    axes[0].set_title("Falkner-Skan Velocity Profiles f'(eta) = u / U_inf")
    axes[0].set_xlabel("Similarity coordinate eta")
    axes[0].set_ylabel("f'(eta)")
    axes[0].set_xlim(0.0, 6.0)
    axes[0].legend(loc="lower right", fontsize=8, framealpha=0.92)

    axes[1].set_title("Falkner-Skan Shear Stress Profiles f''(eta)")
    axes[1].set_xlabel("Similarity coordinate eta")
    axes[1].set_ylabel("f''(eta)")
    axes[1].set_xlim(0.0, 6.0)
    axes[1].legend(loc="upper right", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_troesch_comparison(troesch_rows: list[dict], out_path: Path) -> None:
    """Plot Troesch solutions and Multiple Shooting convergence vs Single Shooting blowup."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    ax = axes[0]
    for row in troesch_rows:
        res = row["multi_result"]
        if res.converged:
            ax.plot(
                res.x,
                res.y[:, 0],
                linewidth=2.0,
                label=f"mu={row['mu']:.0f} (y'(0)={row['initial_slope']:.2e})",
            )
    ax.set_title("Troesch Plasma Problem y(x) via Multiple Shooting (M=20)")
    ax.set_xlabel("x")
    ax.set_ylabel("y(x)")
    ax.legend(loc="upper left", framealpha=0.92)

    ax = axes[1]
    for row in troesch_rows:
        if row["mu"] in (3.0, 5.0, 7.0, 10.0) and row["multi_result"].converged:
            hist = row["multi_result"].history
            iters = [h["iter"] for h in hist]
            norms = [max(h["residual_norm"], 1e-16) for h in hist]
            single_tag = "SS OK" if row["single_damped_converged"] else "SS BLOWUP"
            mode_tag = "MS-M20" if (row["multi_uniform_converged"] and row["mu"] <= 7.0) else "MS-Cont(M40)"
            ax.semilogy(
                iters,
                norms,
                "o-",
                linewidth=1.9,
                label=f"mu={row['mu']:.0f} {mode_tag} ({single_tag})",
            )
    ax.axhline(1e-10, color="black", linestyle="--", linewidth=1.0, label="Tolerance 1e-10")
    ax.set_title("Multiple Shooting Convergence on Stiff Troesch Problem")
    ax.set_xlabel("Newton iteration")
    ax.set_ylabel("Defect norm ||F(S)||_2")
    ax.legend(loc="lower left", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_convergence_analysis(
    method_rows: list[dict],
    rk4_grid_rows: list[dict],
    out_path: Path,
) -> None:
    """Plot root-finding convergence rates and RK4 O(h^4) spatial error scaling."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    ax = axes[0]
    for row in method_rows:
        hist = row["result"].history
        iters = [h["iter"] for h in hist]
        norms = [max(h["residual_norm"], 1e-16) for h in hist]
        ax.semilogy(
            iters,
            norms,
            "o-",
            linewidth=1.9,
            label=f"{row['method']} ({row['iterations']} iters, {row['ode_evals']} evals)",
        )
    ax.axhline(1e-10, color="black", linestyle="--", linewidth=1.0)
    ax.set_title("Root-Finding Convergence (Bratu lambda=2.0, s0=0.5)")
    ax.set_xlabel("Iteration k")
    ax.set_ylabel("Shooting residual ||Phi_k||")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.92)

    ax = axes[1]
    hs = np.array([r["h"] for r in rk4_grid_rows], dtype=float)
    errs = np.array([r["max_state_error"] for r in rk4_grid_rows], dtype=float)
    ref_h4 = errs[0] * (hs / hs[0]) ** 4
    ax.loglog(hs, errs, "o-", color="#1f77b4", linewidth=2.0, label="RK4 shooting max error")
    ax.loglog(hs, ref_h4, "--", color="#d62728", linewidth=1.6, label="Reference O(h^4) slope")
    ax.invert_xaxis()
    ax.set_title("RK4 Spatial Convergence Verification (Bratu Analytical)")
    ax.set_xlabel("Step size h = 1 / N (decreasing left to right)")
    ax.set_ylabel("Max error ||y_h - y_exact||_inf")
    ax.legend(loc="lower left", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
