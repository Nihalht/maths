"""Numerical analysis, convergence studies, parameter sweeps, and solve_bvp cross-validation."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_bvp

from .integrators import integrate_ivp
from .multiple_shooting import solve_multiple_shooting
from .problems import (
    NonlinearBVP,
    make_bratu_bvp,
    make_falkner_skan_bvp,
    make_radiative_fin_bvp,
    make_troesch_bvp,
)
from .solvers import (
    ShootingResult,
    shoot_newton_fd,
    shoot_newton_variational,
    shoot_secant,
)


def solve_reference_bvp(
    bvp: NonlinearBVP,
    n_mesh: int = 101,
    tol: float = 1e-10,
    max_nodes: int = 10000,
    initial_y: np.ndarray | None = None,
):
    """Solve a BVP independently with scipy.integrate.solve_bvp for validation."""
    a, b = bvp.domain
    x_init = np.linspace(a, b, n_mesh)
    y_init = (
        bvp.default_guess(x_init).T
        if initial_y is None
        else np.asarray(initial_y, dtype=float)
    )

    def fun(x_arr: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(y_arr)
        for i in range(x_arr.size):
            out[:, i] = bvp.rhs(float(x_arr[i]), y_arr[:, i])
        return out

    def bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return bvp.bc_residual(ya, yb)

    return solve_bvp(fun, bc, x_init, y_init, tol=tol, max_nodes=max_nodes)


def compare_against_reference(
    bvp: NonlinearBVP,
    result: ShootingResult,
    branch: str = "lower",
    ref_sol=None,
) -> dict[str, float]:
    """Compare a shooting solution against analytical solution (if known) and solve_bvp."""
    if not result.converged:
        return {}

    metrics: dict[str, float] = {}

    exact = bvp.analytical_solution(result.x, branch=branch)
    if exact is not None:
        err_state = np.abs(result.y[:, 0] - exact[:, 0])
        err_slope = np.abs(result.y[:, 1] - exact[:, 1])
        metrics["exact_max_error_y"] = float(np.max(err_state))
        metrics["exact_l2_error_y"] = float(
            np.sqrt(np.mean(err_state**2))
        )
        metrics["exact_max_error_dy"] = float(np.max(err_slope))

    if ref_sol is None:
        ref_sol = solve_reference_bvp(
            bvp,
            n_mesh=max(101, result.x.size),
            initial_y=result.y.T if result.converged else None,
        )
    if ref_sol.success:
        y_ref = ref_sol.sol(result.x).T
        diff = np.abs(result.y - y_ref)
        metrics["solve_bvp_max_error"] = float(np.max(diff[:, 0]))
        metrics["solve_bvp_full_state_max_error"] = float(np.max(diff))
        metrics["solve_bvp_nodes"] = float(ref_sol.x.size)

    return metrics


def compute_empirical_convergence_orders(history: list[dict]) -> list[float | None]:
    """Estimate empirical root-finding convergence orders ``p_k`` from residual history."""
    orders: list[float | None] = [None] * len(history)
    residuals = [entry["residual_norm"] for entry in history]
    for k in range(2, len(residuals)):
        r_prev2, r_prev1, r_curr = residuals[k - 2], residuals[k - 1], residuals[k]
        if (
            min(r_prev2, r_prev1, r_curr) > 1e-15
            and r_prev1 < r_prev2
            and r_curr < r_prev1
        ):
            denom = np.log(r_prev1 / r_prev2)
            if abs(denom) > 1e-12:
                orders[k] = float(np.log(r_curr / r_prev1) / denom)
    return orders


def sample_shooting_residual_curve(
    bvp: NonlinearBVP,
    s_values: np.ndarray,
    integrator: str = "rk4",
    n_steps: int = 200,
    blowup_bound: float = 1e6,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate scalar shooting residual Phi(s) across a grid of initial guesses."""
    if bvp.shoot_dim != 1:
        raise ValueError("Shooting curve sampling requires shoot_dim == 1.")
    phi_vals = np.full(s_values.size, np.nan, dtype=float)
    valid_mask = np.zeros(s_values.size, dtype=bool)
    for i, s_val in enumerate(s_values):
        res = integrate_ivp(
            rhs=bvp.rhs,
            x_span=bvp.domain,
            y0=bvp.initial_state(np.array([s_val], dtype=float)),
            integrator=integrator,
            n_steps=n_steps,
            blowup_bound=blowup_bound,
        )
        if res.success:
            phi = bvp.terminal_residual(res.y[-1], np.array([s_val], dtype=float))
            if np.isfinite(phi[0]):
                phi_vals[i] = float(phi[0])
                valid_mask[i] = True
    return phi_vals, valid_mask


def run_rk4_grid_convergence(
    lam: float = 2.0,
    n_steps_list: tuple[int, ...] = (16, 32, 64, 128, 256, 512),
) -> list[dict]:
    """Verify 4th-order O(h^4) RK4 spatial convergence on the analytical Bratu problem."""
    bvp = make_bratu_bvp(lam=lam)
    rows: list[dict] = []
    prev_err: float | None = None

    for n_steps in n_steps_list:
        h = 1.0 / n_steps
        sol = shoot_newton_variational(
            bvp, s0=1.0, integrator="rk4", n_steps=n_steps, tol=1e-13
        )
        exact = bvp.analytical_solution(sol.x, branch="lower")
        assert exact is not None
        max_err = float(np.max(np.abs(sol.y[:, 0] - exact[:, 0])))
        slope_err = float(abs(sol.y[0, 1] - exact[0, 1]))
        order = (
            float(np.log2(prev_err / max_err))
            if (prev_err is not None and max_err > 1e-15)
            else None
        )
        rows.append(
            {
                "n_steps": n_steps,
                "h": h,
                "initial_slope": float(sol.y[0, 1]),
                "slope_error": slope_err,
                "max_state_error": max_err,
                "empirical_order": order,
                "iterations": sol.iterations,
            }
        )
        prev_err = max_err
    return rows


def run_method_comparison(
    bvp: NonlinearBVP,
    s0: float,
    s1: float,
    n_steps: int = 200,
    n_subintervals: int = 20,
    branch: str = "lower",
) -> list[dict]:
    """Compare Secant, FD-Newton, Variational Newton, and Multiple Shooting on one BVP."""
    ref_sol = solve_reference_bvp(bvp, n_mesh=max(101, n_steps + 1))

    solvers = [
        shoot_secant(bvp, s0=s0, s1=s1, integrator="rk4", n_steps=n_steps),
        shoot_newton_fd(bvp, s0=s0, integrator="rk4", n_steps=n_steps),
        shoot_newton_variational(bvp, s0=s0, integrator="rk4", n_steps=n_steps),
        solve_multiple_shooting(
            bvp,
            n_subintervals=n_subintervals,
            steps_per_subinterval=max(10, n_steps // n_subintervals),
            integrator="rk4",
            jacobian_mode="variational",
        ),
    ]

    summary: list[dict] = []
    for res in solvers:
        comp = compare_against_reference(bvp, res, branch=branch, ref_sol=ref_sol)
        orders = compute_empirical_convergence_orders(res.history)
        valid_orders = [p for p in orders if p is not None]
        metrics = bvp.physical_metrics(res.x, res.y) if res.converged else {}
        summary.append(
            {
                "method": res.method,
                "converged": res.converged,
                "iterations": res.iterations,
                "ode_evals": res.ode_evals,
                "residual_norm": res.residual_norm,
                "initial_unknown": float(res.y[0, -1]) if res.converged else float("nan"),
                "last_convergence_order": valid_orders[-1] if valid_orders else None,
                "message": res.message,
                "comparison": comp,
                "metrics": metrics,
                "result": res,
            }
        )
    return summary


def run_bratu_bifurcation_study(
    lambdas: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.3, 3.5),
    n_steps: int = 250,
) -> dict[str, list[dict]]:
    """Trace both lower and upper Bratu solution branches via shooting continuation."""
    lower_rows: list[dict] = []
    upper_rows: list[dict] = []

    s_lower_guess = 0.2
    for lam in lambdas:
        bvp = make_bratu_bvp(lam=lam)
        sol = shoot_newton_variational(
            bvp, s0=s_lower_guess, integrator="rk4", n_steps=n_steps, tol=1e-11
        )
        exact = bvp.analytical_solution(sol.x, branch="lower")
        err = float(np.max(np.abs(sol.y[:, 0] - exact[:, 0]))) if exact is not None else float("nan")
        if sol.converged:
            s_lower_guess = float(sol.s[0])
        lower_rows.append(
            {
                "lambda": lam,
                "branch": "lower",
                "converged": sol.converged,
                "initial_slope": float(sol.y[0, 1]),
                "y_max": float(np.max(sol.y[:, 0])),
                "iterations": sol.iterations,
                "exact_max_error": err,
                "x": sol.x,
                "y": sol.y,
            }
        )

    # Trace upper branch downward from lambda=3.5 where both roots sit close to y'(0) ~ 4.8.
    s_upper_guess = 5.4
    for lam in reversed(lambdas):
        bvp = make_bratu_bvp(lam=lam)
        # Note: for small lambda on the upper branch, Multiple Shooting is far more stable
        # than Single Shooting because y_max grows large! Try variational single shooting first
        # and fall back to Multiple Shooting initialized with exact-like trial if needed.
        sol = shoot_newton_variational(
            bvp, s0=s_upper_guess, integrator="rk4", n_steps=n_steps, tol=1e-11
        )
        # Guard against single shooting jumping to the lower branch.
        exact_up = bvp.analytical_solution(np.linspace(0.0, 1.0, n_steps + 1), branch="upper")
        assert exact_up is not None
        if not sol.converged or abs(float(sol.y[0, 1]) - float(exact_up[0, 1])) > 1e-2:
            # Construct coarse parabolic guess with elevated midpoint amplitude.
            t_nodes = np.linspace(0.0, 1.0, 21)
            amp = max(2.0, float(np.max(exact_up[:, 0])) * 0.9)
            guess = np.column_stack(
                [4.0 * amp * t_nodes * (1.0 - t_nodes), 4.0 * amp * (1.0 - 2.0 * t_nodes)]
            )
            sol = solve_multiple_shooting(
                bvp,
                n_subintervals=20,
                steps_per_subinterval=15,
                initial_guess=guess,
                tol=1e-11,
            )
        exact = bvp.analytical_solution(sol.x, branch="upper")
        assert exact is not None
        err = float(np.max(np.abs(sol.y[:, 0] - exact[:, 0])))
        if sol.converged:
            s_upper_guess = float(sol.y[0, 1])
        upper_rows.append(
            {
                "lambda": lam,
                "branch": "upper",
                "converged": sol.converged,
                "initial_slope": float(sol.y[0, 1]),
                "y_max": float(np.max(sol.y[:, 0])),
                "iterations": sol.iterations,
                "exact_max_error": err,
                "method": sol.method,
                "x": sol.x,
                "y": sol.y,
            }
        )
    upper_rows.reverse()

    # Verify supercritical lambda > lambda_c (thermal runaway -> no real steady solution).
    bvp_super = make_bratu_bvp(lam=3.6)
    sol_super = shoot_newton_variational(
        bvp_super, s0=5.0, integrator="rk4", n_steps=n_steps, max_iter=25
    )

    return {
        "lower": lower_rows,
        "upper": upper_rows,
        "supercritical_attempt": [
            {
                "lambda": 3.6,
                "converged": sol_super.converged,
                "residual_norm": sol_super.residual_norm,
                "iterations": sol_super.iterations,
                "message": sol_super.message,
            }
        ],
    }


def run_radiative_fin_sweep(
    nr_values: tuple[float, ...] = (0.0, 0.25, 0.5, 0.8, 1.5, 2.5, 4.0),
    nc: float = 1.5,
    theta_a: float = 0.3,
    theta_s: float = 0.3,
    n_steps: int = 200,
) -> list[dict]:
    """Sweep radiation-conduction number Nr for the convective-radiative fin."""
    rows: list[dict] = []
    s_guess = -0.8
    for nr in nr_values:
        bvp = make_radiative_fin_bvp(nc=nc, nr=nr, theta_a=theta_a, theta_s=theta_s)
        sol = shoot_newton_variational(
            bvp, s0=s_guess, integrator="rk4", n_steps=n_steps, tol=1e-11
        )
        if sol.converged:
            s_guess = float(sol.s[0])
        metrics = bvp.physical_metrics(sol.x, sol.y)
        ref = compare_against_reference(bvp, sol)
        rows.append(
            {
                "Nr": nr,
                "Nc": nc,
                "converged": sol.converged,
                "iterations": sol.iterations,
                "ode_evals": sol.ode_evals,
                **metrics,
                "solve_bvp_max_error": ref.get("solve_bvp_max_error", float("nan")),
                "x": sol.x,
                "y": sol.y,
            }
        )
    return rows


def run_falkner_skan_sweep(
    betas: tuple[float, ...] = (-0.18, -0.10, 0.0, 0.3, 0.5, 1.0),
    eta_inf: float = 8.0,
    n_steps: int = 400,
) -> dict[str, list[dict]]:
    """Sweep pressure-gradient parameter beta and domain truncation eta_inf."""
    beta_rows: list[dict] = []

    def _solve_and_record(beta_val: float, s_init: float) -> float:
        bvp = make_falkner_skan_bvp(beta=beta_val, eta_inf=eta_inf)
        sol = shoot_newton_variational(
            bvp, s0=s_init, integrator="rk4", n_steps=n_steps, tol=1e-11
        )
        metrics = bvp.physical_metrics(sol.x, sol.y) if sol.converged else {}
        ref = compare_against_reference(bvp, sol)
        beta_rows.append(
            {
                "beta": beta_val,
                "eta_inf": eta_inf,
                "converged": sol.converged,
                "iterations": sol.iterations,
                "ode_evals": sol.ode_evals,
                **metrics,
                "solve_bvp_max_error": ref.get("solve_bvp_max_error", float("nan")),
                "x": sol.x,
                "y": sol.y,
            }
        )
        return float(sol.s[0]) if sol.converged else s_init

    # Bidirectional continuation starting from Blasius (beta = 0.0),
    # stepping by <= 0.15 so Single Shooting remains in the physical branch basin.
    requested = set(betas)
    pos_schedule = sorted(
        requested | {0.15, 0.4, 0.6, 0.7, 0.8, 0.9}
        if any(b > 0.5 for b in requested)
        else requested
    )
    pos_betas = [b for b in pos_schedule if b >= 0.0]
    neg_betas = sorted([b for b in requested if b < 0.0], reverse=True)

    s_blasius = 0.47
    s_pos = s_blasius
    for beta in pos_betas:
        bvp = make_falkner_skan_bvp(beta=beta, eta_inf=eta_inf)
        sol = shoot_newton_variational(
            bvp, s0=s_pos, integrator="rk4", n_steps=n_steps, tol=1e-11
        )
        if sol.converged:
            s_pos = float(sol.s[0])
        if beta in requested:
            metrics = bvp.physical_metrics(sol.x, sol.y) if sol.converged else {}
            ref = compare_against_reference(bvp, sol)
            beta_rows.append(
                {
                    "beta": beta,
                    "eta_inf": eta_inf,
                    "converged": sol.converged,
                    "iterations": sol.iterations,
                    "ode_evals": sol.ode_evals,
                    **metrics,
                    "solve_bvp_max_error": ref.get("solve_bvp_max_error", float("nan")),
                    "x": sol.x,
                    "y": sol.y,
                }
            )

    s_neg = s_blasius
    for beta in neg_betas:
        s_neg = _solve_and_record(beta, s_neg)

    beta_rows.sort(key=lambda r: r["beta"])

    # Truncation study for Blasius (beta = 0.0).
    trunc_rows: list[dict] = []
    for eta_max in (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0):
        bvp = make_falkner_skan_bvp(beta=0.0, eta_inf=eta_max)
        steps = int(50 * eta_max)
        sol = shoot_newton_variational(
            bvp, s0=0.47, integrator="rk4", n_steps=steps, tol=1e-11
        )
        metrics = bvp.physical_metrics(sol.x, sol.y)
        trunc_rows.append(
            {
                "eta_inf": eta_max,
                "n_steps": steps,
                "converged": sol.converged,
                "iterations": sol.iterations,
                "wall_shear_f2_0": metrics["wall_shear_f2_0"],
                "blasius_scaled_f2_0": metrics["blasius_scaled_f2_0"],
                "asymptotic_f2_end": metrics["asymptotic_f2_end"],
            }
        )

    return {"beta_sweep": beta_rows, "truncation_study": trunc_rows}


def run_troesch_comparison(
    mu_values: tuple[float, ...] = (1.0, 3.0, 5.0, 7.0, 10.0),
    n_subintervals: int = 20,
    steps_per_subinterval: int = 20,
) -> list[dict]:
    """Compare Single Shooting vs Uniform Multiple Shooting vs Clustered-Mesh Continuation."""
    clustered_nodes = np.unique(
        np.concatenate([np.linspace(0.0, 0.85, 11), np.linspace(0.85, 1.0, 31)])
    )
    # Continuation path includes intermediate steps to bridge stiff boundary-layer transitions.
    continuation_schedule = sorted(set(mu_values) | {8.5, 9.3})
    cont_guess = np.zeros((clustered_nodes.size, 2), dtype=float)
    cont_results: dict[float, ShootingResult] = {}

    for mu_c in continuation_schedule:
        bvp_c = make_troesch_bvp(mu=mu_c)
        sol_c = solve_multiple_shooting(
            bvp_c,
            steps_per_subinterval=40,
            integrator="rk4",
            initial_guess=cont_guess,
            node_times=clustered_nodes,
            jacobian_mode="variational",
            tol=1e-10,
            max_iter=40,
            damped=True,
        )
        if sol_c.converged:
            cont_guess = sol_c.extra["node_states"]
        cont_results[mu_c] = sol_c

    rows: list[dict] = []
    for mu in mu_values:
        bvp = make_troesch_bvp(mu=mu)
        single_undamped = shoot_newton_variational(
            bvp, s0=0.5, integrator="rk4", n_steps=400, damped=False, max_iter=30
        )
        single_damped = shoot_newton_variational(
            bvp, s0=0.5, integrator="rk4", n_steps=400, damped=True, max_iter=30
        )
        multi_uniform = solve_multiple_shooting(
            bvp,
            n_subintervals=n_subintervals,
            steps_per_subinterval=steps_per_subinterval,
            integrator="rk4",
            jacobian_mode="variational",
            tol=1e-10,
            max_iter=50,
            damped=True,
        )
        multi_cont = cont_results[mu]
        best_multi = multi_uniform if (multi_uniform.converged and mu <= 7.0) else multi_cont
        comp = compare_against_reference(bvp, best_multi) if best_multi.converged else {}
        metrics = bvp.physical_metrics(best_multi.x, best_multi.y) if best_multi.converged else {}
        rows.append(
            {
                "mu": mu,
                "single_undamped_converged": single_undamped.converged,
                "single_damped_converged": single_damped.converged,
                "single_damped_iters": single_damped.iterations,
                "single_damped_message": single_damped.message,
                "multi_uniform_converged": multi_uniform.converged,
                "multi_uniform_iters": multi_uniform.iterations,
                "multi_uniform_residual": multi_uniform.residual_norm,
                "multi_clustered_cont_converged": multi_cont.converged,
                "multi_clustered_cont_iters": multi_cont.iterations,
                "multi_clustered_cont_residual": multi_cont.residual_norm,
                "solve_bvp_max_error": comp.get("solve_bvp_max_error", float("nan")),
                **metrics,
                "multi_result": best_multi,
            }
        )
    return rows
