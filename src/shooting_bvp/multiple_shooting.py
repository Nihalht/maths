"""Multiple shooting solver with block-sparse sensitivity Jacobian and damping."""

from __future__ import annotations

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from .integrators import IntegrationResult, integrate_ivp
from .problems import NonlinearBVP
from .solvers import ShootingResult


def _integrate_subintervals(
    bvp: NonlinearBVP,
    t_nodes: np.ndarray,
    s_nodes: np.ndarray,
    integrator: str,
    steps_per_subinterval: int,
    blowup_bound: float,
    need_jac: bool,
    jacobian_mode: str,
    fd_eps: float,
) -> tuple[bool, np.ndarray | None, lil_matrix | None, list[IntegrationResult], int, str]:
    """Evaluate multiple-shooting defects and optional sparse Jacobian across subintervals."""
    m = len(t_nodes) - 1
    d = bvp.state_dim
    total_evals = 0
    sub_results: list[IntegrationResult] = []
    f_vec = np.empty((m + 1) * d, dtype=float)
    jac = lil_matrix(((m + 1) * d, (m + 1) * d), dtype=float) if need_jac else None
    eye_d = np.eye(d, dtype=float)

    for k in range(m):
        span = (float(t_nodes[k]), float(t_nodes[k + 1]))
        yk_init = s_nodes[k]

        if need_jac and jacobian_mode == "variational":
            aug0 = np.concatenate([yk_init, eye_d.ravel()])

            def aug_rhs(x: float, aug: np.ndarray) -> np.ndarray:
                y_c = aug[:d]
                z_c = aug[d:].reshape((d, d))
                dy = bvp.rhs(x, y_c)
                dz = bvp.state_jacobian(x, y_c) @ z_c
                return np.concatenate([dy, dz.ravel()])

            res_k = integrate_ivp(
                rhs=aug_rhs,
                x_span=span,
                y0=aug0,
                integrator=integrator,
                n_steps=steps_per_subinterval,
                blowup_bound=blowup_bound,
            )
            total_evals += res_k.n_evals
            if not res_k.success:
                return False, None, None, sub_results, total_evals, (
                    f"Subinterval {k} [{span[0]:.4g}, {span[1]:.4g}] failed: {res_k.message}"
                )

            y_traj = res_k.y[:, :d]
            yk_mat = res_k.y[-1, d:].reshape((d, d))
            sub_res = IntegrationResult(
                x=res_k.x,
                y=y_traj,
                n_evals=res_k.n_evals,
                success=True,
                message=res_k.message,
            )
        else:
            sub_res = integrate_ivp(
                rhs=bvp.rhs,
                x_span=span,
                y0=yk_init,
                integrator=integrator,
                n_steps=steps_per_subinterval,
                blowup_bound=blowup_bound,
            )
            total_evals += sub_res.n_evals
            if not sub_res.success:
                return False, None, None, sub_results, total_evals, (
                    f"Subinterval {k} [{span[0]:.4g}, {span[1]:.4g}] failed: {sub_res.message}"
                )

            if need_jac:
                yk_mat = np.empty((d, d), dtype=float)
                y_end_base = sub_res.y[-1]
                for j in range(d):
                    step_j = fd_eps * max(1.0, abs(float(yk_init[j])))
                    pert = yk_init.copy()
                    pert[j] += step_j
                    res_p = integrate_ivp(
                        rhs=bvp.rhs,
                        x_span=span,
                        y0=pert,
                        integrator=integrator,
                        n_steps=steps_per_subinterval,
                        blowup_bound=blowup_bound,
                    )
                    total_evals += res_p.n_evals
                    if not res_p.success:
                        return False, None, None, sub_results, total_evals, (
                            f"FD perturbation failed on subinterval {k}, coord {j}: {res_p.message}"
                        )
                    yk_mat[:, j] = (res_p.y[-1] - y_end_base) / step_j

        sub_results.append(sub_res)
        f_vec[k * d : (k + 1) * d] = sub_res.y[-1] - s_nodes[k + 1]

        if jac is not None:
            r0, r1 = k * d, (k + 1) * d
            c0, c1 = k * d, (k + 1) * d
            c2 = (k + 2) * d
            jac[r0:r1, c0:c1] = yk_mat
            jac[r0:r1, c1:c2] = -eye_d

    bc_res = bvp.bc_residual(s_nodes[0], s_nodes[m])
    if not np.all(np.isfinite(bc_res)):
        return False, None, None, sub_results, total_evals, "Non-finite boundary residual."
    f_vec[m * d : (m + 1) * d] = bc_res

    if jac is not None:
        ga, gb = bvp.bc_jacobians(s_nodes[0], s_nodes[m])
        r0, r1 = m * d, (m + 1) * d
        jac[r0:r1, 0:d] = ga
        jac[r0:r1, m * d : (m + 1) * d] = gb

    if not np.all(np.isfinite(f_vec)):
        return False, None, None, sub_results, total_evals, "Non-finite defect vector."

    return True, f_vec, jac, sub_results, total_evals, "OK"


def _stitch_trajectory(sub_results: list[IntegrationResult]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate subinterval trajectories without duplicating shared interior nodes."""
    x_parts = [res.x[:-1] for res in sub_results[:-1]] + [sub_results[-1].x]
    y_parts = [res.y[:-1] for res in sub_results[:-1]] + [sub_results[-1].y]
    return np.concatenate(x_parts), np.vstack(y_parts)


def solve_multiple_shooting(
    bvp: NonlinearBVP,
    n_subintervals: int = 20,
    steps_per_subinterval: int = 20,
    integrator: str = "rk4",
    initial_guess: np.ndarray | None = None,
    node_times: np.ndarray | None = None,
    jacobian_mode: str = "variational",
    tol: float = 1e-10,
    max_iter: int = 40,
    fd_eps: float = 1e-7,
    damped: bool = True,
    max_backtracks: int = 15,
    blowup_bound: float = 1e12,
) -> ShootingResult:
    """Solve a nonlinear BVP via Multiple Shooting on ``M`` subintervals.

    Partitions ``domain = (a, b)`` into ``M = n_subintervals`` segments (or uses
    custom sorted ``node_times``) and solves for nodal states ``S_0, ..., S_M in R^d``
    enforcing continuity at interior nodes and full boundary conditions at ``a`` and ``b``.
    """
    if jacobian_mode not in ("variational", "fd"):
        raise ValueError(f"Unknown jacobian_mode '{jacobian_mode}'")

    d = bvp.state_dim
    a, b = bvp.domain
    if node_times is not None:
        t_nodes = np.asarray(node_times, dtype=float).copy()
        if t_nodes.ndim != 1 or t_nodes.size < 2:
            raise ValueError("node_times must be a 1D array with at least 2 points.")
        if not np.all(np.diff(t_nodes) > 0.0):
            raise ValueError("node_times must be strictly increasing.")
        if abs(t_nodes[0] - a) > 1e-12 or abs(t_nodes[-1] - b) > 1e-12:
            raise ValueError(f"node_times endpoints must match domain {(a, b)}.")
        m = t_nodes.size - 1
    else:
        if n_subintervals < 1:
            raise ValueError(f"n_subintervals must be >= 1, got {n_subintervals}")
        m = n_subintervals
        t_nodes = np.linspace(a, b, m + 1)

    if initial_guess is None:
        s_nodes = np.asarray(bvp.default_guess(t_nodes), dtype=float).copy()
    else:
        s_nodes = np.asarray(initial_guess, dtype=float).copy()
    if s_nodes.shape != (m + 1, d):
        raise ValueError(
            f"Expected initial_guess shape {(m + 1, d)}, got {s_nodes.shape}"
        )

    total_evals = 0
    history: list[dict] = []

    ok, f_vec, jac, sub_res, evals, msg = _integrate_subintervals(
        bvp=bvp,
        t_nodes=t_nodes,
        s_nodes=s_nodes,
        integrator=integrator,
        steps_per_subinterval=steps_per_subinterval,
        blowup_bound=blowup_bound,
        need_jac=True,
        jacobian_mode=jacobian_mode,
        fd_eps=fd_eps,
    )
    total_evals += evals
    if not ok or f_vec is None or jac is None:
        return ShootingResult(
            method=f"Multiple Shooting (M={m}, {jacobian_mode})",
            integrator=integrator,
            converged=False,
            x=t_nodes,
            y=s_nodes,
            s=s_nodes.ravel(),
            residual_norm=float("inf"),
            iterations=0,
            ode_evals=total_evals,
            history=history,
            message=f"Initial multiple-shooting evaluation failed: {msg}",
        )

    cont_norm = float(np.linalg.norm(f_vec[: m * d], ord=2))
    bc_norm = float(np.linalg.norm(f_vec[m * d :], ord=2))
    res_norm = float(np.linalg.norm(f_vec, ord=2))
    history.append(
        {
            "iter": 0,
            "residual_norm": res_norm,
            "continuity_defect_norm": cont_norm,
            "bc_defect_norm": bc_norm,
            "step_norm": 0.0,
            "damping_alpha": 1.0,
            "ode_evals": total_evals,
        }
    )

    if res_norm <= tol:
        x_full, y_full = _stitch_trajectory(sub_res)
        return ShootingResult(
            method=f"Multiple Shooting (M={m}, {jacobian_mode})",
            integrator=integrator,
            converged=True,
            x=x_full,
            y=y_full,
            s=s_nodes.ravel(),
            residual_norm=res_norm,
            iterations=0,
            ode_evals=total_evals,
            history=history,
            message="Initial guess already satisfies tolerance.",
            extra={
                "n_subintervals": m,
                "node_times": t_nodes,
                "node_states": s_nodes.copy(),
            },
        )

    for it in range(1, max_iter + 1):
        try:
            delta_flat = spsolve(jac.tocsr(), -f_vec)
        except Exception as exc:  # pragma: no cover - defensive linear algebra guard
            x_full, y_full = _stitch_trajectory(sub_res)
            return ShootingResult(
                method=f"Multiple Shooting (M={m}, {jacobian_mode})",
                integrator=integrator,
                converged=False,
                x=x_full,
                y=y_full,
                s=s_nodes.ravel(),
                residual_norm=res_norm,
                iterations=it - 1,
                ode_evals=total_evals,
                history=history,
                message=f"Sparse solve failed: {exc}",
            )

        if not np.all(np.isfinite(delta_flat)):
            x_full, y_full = _stitch_trajectory(sub_res)
            return ShootingResult(
                method=f"Multiple Shooting (M={m}, {jacobian_mode})",
                integrator=integrator,
                converged=False,
                x=x_full,
                y=y_full,
                s=s_nodes.ravel(),
                residual_norm=res_norm,
                iterations=it - 1,
                ode_evals=total_evals,
                history=history,
                message="Singular block Jacobian produced non-finite Newton step.",
            )

        delta_nodes = delta_flat.reshape((m + 1, d))
        alpha = 1.0
        accepted = False
        best_nodes = s_nodes
        best_f = f_vec
        best_sub = sub_res
        n_tries = (max_backtracks + 1) if damped else 1

        for _ in range(n_tries):
            trial_nodes = s_nodes + alpha * delta_nodes
            ok_t, f_t, _, sub_t, evals_t, _ = _integrate_subintervals(
                bvp=bvp,
                t_nodes=t_nodes,
                s_nodes=trial_nodes,
                integrator=integrator,
                steps_per_subinterval=steps_per_subinterval,
                blowup_bound=blowup_bound,
                need_jac=False,
                jacobian_mode=jacobian_mode,
                fd_eps=fd_eps,
            )
            total_evals += evals_t
            if ok_t and f_t is not None:
                norm_t = float(np.linalg.norm(f_t, ord=2))
                if (
                    (not damped)
                    or (norm_t <= (1.0 - 1e-4 * alpha) * res_norm)
                    or (norm_t <= tol)
                ):
                    best_nodes = trial_nodes
                    best_f = f_t
                    best_sub = sub_t
                    accepted = True
                    break
            alpha *= 0.5

        if not accepted:
            x_full, y_full = _stitch_trajectory(sub_res)
            return ShootingResult(
                method=f"Multiple Shooting (M={m}, {jacobian_mode})",
                integrator=integrator,
                converged=False,
                x=x_full,
                y=y_full,
                s=s_nodes.ravel(),
                residual_norm=res_norm,
                iterations=it - 1,
                ode_evals=total_evals,
                history=history,
                message="Multiple shooting line search failed.",
            )

        s_nodes = best_nodes
        step_norm = float(np.linalg.norm(alpha * delta_flat, ord=2))
        best_norm = float(np.linalg.norm(best_f, ord=2))
        cont_norm = float(np.linalg.norm(best_f[: m * d], ord=2))
        bc_norm = float(np.linalg.norm(best_f[m * d :], ord=2))

        if best_norm <= tol:
            history.append(
                {
                    "iter": it,
                    "residual_norm": best_norm,
                    "continuity_defect_norm": cont_norm,
                    "bc_defect_norm": bc_norm,
                    "step_norm": step_norm,
                    "damping_alpha": alpha,
                    "ode_evals": total_evals,
                }
            )
            x_full, y_full = _stitch_trajectory(best_sub)
            return ShootingResult(
                method=f"Multiple Shooting (M={m}, {jacobian_mode})",
                integrator=integrator,
                converged=True,
                x=x_full,
                y=y_full,
                s=s_nodes.ravel(),
                residual_norm=best_norm,
                iterations=it,
                ode_evals=total_evals,
                history=history,
                message="Converged within tolerance.",
                extra={
                    "n_subintervals": m,
                    "node_times": t_nodes,
                    "node_states": s_nodes.copy(),
                },
            )

        ok, f_vec, jac, sub_res, evals, msg = _integrate_subintervals(
            bvp=bvp,
            t_nodes=t_nodes,
            s_nodes=s_nodes,
            integrator=integrator,
            steps_per_subinterval=steps_per_subinterval,
            blowup_bound=blowup_bound,
            need_jac=True,
            jacobian_mode=jacobian_mode,
            fd_eps=fd_eps,
        )
        total_evals += evals
        if not ok or f_vec is None or jac is None:
            return ShootingResult(
                method=f"Multiple Shooting (M={m}, {jacobian_mode})",
                integrator=integrator,
                converged=False,
                x=t_nodes,
                y=s_nodes,
                s=s_nodes.ravel(),
                residual_norm=float("inf"),
                iterations=it,
                ode_evals=total_evals,
                history=history,
                message=f"Jacobian evaluation failed at iteration {it}: {msg}",
            )

        res_norm = float(np.linalg.norm(f_vec, ord=2))
        cont_norm = float(np.linalg.norm(f_vec[: m * d], ord=2))
        bc_norm = float(np.linalg.norm(f_vec[m * d :], ord=2))
        history.append(
            {
                "iter": it,
                "residual_norm": res_norm,
                "continuity_defect_norm": cont_norm,
                "bc_defect_norm": bc_norm,
                "step_norm": step_norm,
                "damping_alpha": alpha,
                "ode_evals": total_evals,
            }
        )
        if res_norm <= tol:
            x_full, y_full = _stitch_trajectory(sub_res)
            return ShootingResult(
                method=f"Multiple Shooting (M={m}, {jacobian_mode})",
                integrator=integrator,
                converged=True,
                x=x_full,
                y=y_full,
                s=s_nodes.ravel(),
                residual_norm=res_norm,
                iterations=it,
                ode_evals=total_evals,
                history=history,
                message="Converged within tolerance.",
                extra={
                    "n_subintervals": m,
                    "node_times": t_nodes,
                    "node_states": s_nodes.copy(),
                },
            )

    x_full, y_full = _stitch_trajectory(sub_res)
    return ShootingResult(
        method=f"Multiple Shooting (M={m}, {jacobian_mode})",
        integrator=integrator,
        converged=False,
        x=x_full,
        y=y_full,
        s=s_nodes.ravel(),
        residual_norm=res_norm,
        iterations=max_iter,
        ode_evals=total_evals,
        history=history,
        message=f"Did not converge within {max_iter} iterations.",
        extra={
            "n_subintervals": m,
            "node_times": t_nodes,
            "node_states": s_nodes.copy(),
        },
    )
