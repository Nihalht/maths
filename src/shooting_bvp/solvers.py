"""Single shooting solvers (Secant, FD-Newton, Variational Newton) for nonlinear BVPs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from .integrators import IntegrationResult, integrate_ivp
from .problems import NonlinearBVP


@dataclass
class ShootingResult:
    """Unified output container for single and multiple shooting solvers."""

    method: str
    integrator: str
    converged: bool
    x: np.ndarray
    y: np.ndarray
    s: np.ndarray
    residual_norm: float
    iterations: int
    ode_evals: int
    history: list[dict] = field(default_factory=list)
    message: str = "OK"
    extra: dict = field(default_factory=dict)


def _as_param_vector(s: float | Sequence[float] | np.ndarray, dim: int) -> np.ndarray:
    arr = np.atleast_1d(np.asarray(s, dtype=float)).ravel()
    if arr.size != dim:
        raise ValueError(f"Expected shooting parameter of size {dim}, got {arr.size}")
    return arr.copy()


def _integrate_state(
    bvp: NonlinearBVP,
    s: np.ndarray,
    integrator: str,
    n_steps: int,
    blowup_bound: float,
) -> tuple[IntegrationResult, np.ndarray | None]:
    """Integrate the BVP state IVP from ``s`` and return trajectory and terminal residual."""
    y0 = bvp.initial_state(s)
    res = integrate_ivp(
        rhs=bvp.rhs,
        x_span=bvp.domain,
        y0=y0,
        integrator=integrator,
        n_steps=n_steps,
        blowup_bound=blowup_bound,
    )
    if not res.success:
        return res, None
    phi = bvp.terminal_residual(res.y[-1], s)
    if not np.all(np.isfinite(phi)):
        res.success = False
        res.message = "Terminal residual became non-finite."
        return res, None
    return res, phi


def _integrate_variational(
    bvp: NonlinearBVP,
    s: np.ndarray,
    integrator: str,
    n_steps: int,
    blowup_bound: float,
) -> tuple[IntegrationResult, np.ndarray | None, np.ndarray | None]:
    """Simultaneously integrate the state ``y`` and sensitivity matrix ``Z = dy/ds``."""
    d = bvp.state_dim
    k = bvp.shoot_dim
    y0 = bvp.initial_state(s)
    z0 = bvp.initial_state_sensitivity(s)
    aug0 = np.concatenate([y0, z0.ravel()])

    def aug_rhs(x: float, aug: np.ndarray) -> np.ndarray:
        y_curr = aug[:d]
        z_curr = aug[d:].reshape((d, k))
        dy = bvp.rhs(x, y_curr)
        jy = bvp.state_jacobian(x, y_curr)
        dz = jy @ z_curr
        return np.concatenate([dy, dz.ravel()])

    res = integrate_ivp(
        rhs=aug_rhs,
        x_span=bvp.domain,
        y0=aug0,
        integrator=integrator,
        n_steps=n_steps,
        blowup_bound=blowup_bound,
    )
    y_traj = res.y[:, :d]
    res_state = IntegrationResult(
        x=res.x,
        y=y_traj,
        n_evals=res.n_evals,
        success=res.success,
        message=res.message,
    )
    if not res.success:
        return res_state, None, None

    z_end = res.y[-1, d:].reshape((d, k))
    y_end = y_traj[-1]
    phi = bvp.terminal_residual(y_end, s)
    jac_phi = bvp.terminal_jacobian(y_end, s) @ z_end
    if not (np.all(np.isfinite(phi)) and np.all(np.isfinite(jac_phi))):
        res_state.success = False
        res_state.message = "Non-finite residual or sensitivity Jacobian."
        return res_state, None, None
    return res_state, phi, jac_phi


def shoot_secant(
    bvp: NonlinearBVP,
    s0: float | Sequence[float],
    s1: float | Sequence[float],
    integrator: str = "rk4",
    n_steps: int = 200,
    tol: float = 1e-10,
    max_iter: int = 50,
    damped: bool = True,
    max_backtracks: int = 12,
    blowup_bound: float = 1e12,
) -> ShootingResult:
    """Single shooting with the Secant method for 1-parameter nonlinear BVPs."""
    if bvp.shoot_dim != 1:
        raise ValueError(
            f"Secant shooting requires shoot_dim == 1, got {bvp.shoot_dim}"
        )

    p0 = _as_param_vector(s0, 1)
    p1 = _as_param_vector(s1, 1)
    total_evals = 0
    history: list[dict] = []

    res0, phi0_vec = _integrate_state(bvp, p0, integrator, n_steps, blowup_bound)
    total_evals += res0.n_evals
    if not res0.success or phi0_vec is None:
        return ShootingResult(
            method="Single Shooting (Secant)",
            integrator=integrator,
            converged=False,
            x=res0.x,
            y=res0.y,
            s=p0,
            residual_norm=float("inf"),
            iterations=0,
            ode_evals=total_evals,
            history=history,
            message=f"Initial guess s0={p0[0]:.6g} failed: {res0.message}",
        )

    phi0 = float(phi0_vec[0])
    history.append(
        {
            "iter": 0,
            "s": p0.tolist(),
            "residual": phi0_vec.tolist(),
            "residual_norm": abs(phi0),
            "step_norm": 0.0,
            "damping_alpha": 1.0,
            "jacobian": None,
            "ode_evals": total_evals,
        }
    )
    if abs(phi0) <= tol:
        return ShootingResult(
            method="Single Shooting (Secant)",
            integrator=integrator,
            converged=True,
            x=res0.x,
            y=res0.y,
            s=p0,
            residual_norm=abs(phi0),
            iterations=0,
            ode_evals=total_evals,
            history=history,
            message="Initial guess s0 already satisfies tolerance.",
        )

    res1, phi1_vec = _integrate_state(bvp, p1, integrator, n_steps, blowup_bound)
    total_evals += res1.n_evals
    if not res1.success or phi1_vec is None:
        return ShootingResult(
            method="Single Shooting (Secant)",
            integrator=integrator,
            converged=False,
            x=res1.x,
            y=res1.y,
            s=p1,
            residual_norm=float("inf"),
            iterations=1,
            ode_evals=total_evals,
            history=history,
            message=f"Initial guess s1={p1[0]:.6g} failed: {res1.message}",
        )

    phi1 = float(phi1_vec[0])
    history.append(
        {
            "iter": 1,
            "s": p1.tolist(),
            "residual": phi1_vec.tolist(),
            "residual_norm": abs(phi1),
            "step_norm": float(abs(p1[0] - p0[0])),
            "damping_alpha": 1.0,
            "jacobian": (
                [[(phi1 - phi0) / (p1[0] - p0[0])]] if abs(p1[0] - p0[0]) > 0 else None
            ),
            "ode_evals": total_evals,
        }
    )

    if abs(phi1) <= tol:
        return ShootingResult(
            method="Single Shooting (Secant)",
            integrator=integrator,
            converged=True,
            x=res1.x,
            y=res1.y,
            s=p1,
            residual_norm=abs(phi1),
            iterations=1,
            ode_evals=total_evals,
            history=history,
            message="Converged at second guess s1.",
        )

    curr_res = res1
    for it in range(2, max_iter + 1):
        ds = float(p1[0] - p0[0])
        dphi = phi1 - phi0
        if abs(dphi) < 1e-15 or abs(ds) < 1e-16:
            return ShootingResult(
                method="Single Shooting (Secant)",
                integrator=integrator,
                converged=False,
                x=curr_res.x,
                y=curr_res.y,
                s=p1,
                residual_norm=abs(phi1),
                iterations=it - 1,
                ode_evals=total_evals,
                history=history,
                message="Secant slope vanished (stagnation).",
            )

        secant_slope = dphi / ds
        step = -phi1 / secant_slope

        alpha = 1.0
        accepted = False
        cand_res = curr_res
        cand_phi_vec = np.array([phi1])
        cand_p = p1

        n_tries = (max_backtracks + 1) if damped else 1
        for _ in range(n_tries):
            trial_p = p1 + alpha * step
            trial_res, trial_phi_vec = _integrate_state(
                bvp, trial_p, integrator, n_steps, blowup_bound
            )
            total_evals += trial_res.n_evals
            if trial_res.success and trial_phi_vec is not None:
                cand_res = trial_res
                cand_phi_vec = trial_phi_vec
                cand_p = trial_p
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            return ShootingResult(
                method="Single Shooting (Secant)",
                integrator=integrator,
                converged=False,
                x=curr_res.x,
                y=curr_res.y,
                s=p1,
                residual_norm=abs(phi1),
                iterations=it - 1,
                ode_evals=total_evals,
                history=history,
                message="Secant step blew up ODE even after damping.",
            )

        p0, phi0 = p1, phi1
        p1, phi1 = cand_p, float(cand_phi_vec[0])
        curr_res = cand_res
        history.append(
            {
                "iter": it,
                "s": p1.tolist(),
                "residual": cand_phi_vec.tolist(),
                "residual_norm": abs(phi1),
                "step_norm": float(abs(alpha * step)),
                "damping_alpha": alpha,
                "jacobian": [[secant_slope]],
                "ode_evals": total_evals,
            }
        )

        if abs(phi1) <= tol:
            return ShootingResult(
                method="Single Shooting (Secant)",
                integrator=integrator,
                converged=True,
                x=curr_res.x,
                y=curr_res.y,
                s=p1,
                residual_norm=abs(phi1),
                iterations=it,
                ode_evals=total_evals,
                history=history,
                message="Converged within tolerance.",
            )

    return ShootingResult(
        method="Single Shooting (Secant)",
        integrator=integrator,
        converged=False,
        x=curr_res.x,
        y=curr_res.y,
        s=p1,
        residual_norm=abs(phi1),
        iterations=max_iter,
        ode_evals=total_evals,
        history=history,
        message=f"Did not converge within {max_iter} iterations.",
    )


def _run_newton_shooting(
    method_name: str,
    bvp: NonlinearBVP,
    s0: float | Sequence[float] | np.ndarray,
    eval_jac_fn: Callable[[np.ndarray], tuple[IntegrationResult, np.ndarray | None, np.ndarray | None, int]],
    integrator: str,
    n_steps: int,
    tol: float,
    max_iter: int,
    damped: bool,
    max_backtracks: int,
    blowup_bound: float,
) -> ShootingResult:
    """Shared damped Newton-Raphson driver for single shooting solvers."""
    s = _as_param_vector(s0, bvp.shoot_dim)
    total_evals = 0
    history: list[dict] = []

    res, phi, jac, evals = eval_jac_fn(s)
    total_evals += evals
    if not res.success or phi is None or jac is None:
        return ShootingResult(
            method=method_name,
            integrator=integrator,
            converged=False,
            x=res.x,
            y=res.y,
            s=s,
            residual_norm=float("inf"),
            iterations=0,
            ode_evals=total_evals,
            history=history,
            message=f"Initial integration failed at s={s.tolist()}: {res.message}",
        )

    res_norm = float(np.linalg.norm(phi, ord=2))
    history.append(
        {
            "iter": 0,
            "s": s.tolist(),
            "residual": phi.tolist(),
            "residual_norm": res_norm,
            "step_norm": 0.0,
            "damping_alpha": 1.0,
            "jacobian": jac.tolist(),
            "ode_evals": total_evals,
        }
    )

    if res_norm <= tol:
        return ShootingResult(
            method=method_name,
            integrator=integrator,
            converged=True,
            x=res.x,
            y=res.y,
            s=s,
            residual_norm=res_norm,
            iterations=0,
            ode_evals=total_evals,
            history=history,
            message="Initial guess already satisfies tolerance.",
        )

    for it in range(1, max_iter + 1):
        try:
            delta = -np.linalg.solve(jac, phi)
        except np.linalg.LinAlgError:
            return ShootingResult(
                method=method_name,
                integrator=integrator,
                converged=False,
                x=res.x,
                y=res.y,
                s=s,
                residual_norm=res_norm,
                iterations=it - 1,
                ode_evals=total_evals,
                history=history,
                message="Singular shooting Jacobian encountered.",
            )

        alpha = 1.0
        accepted = False
        next_s = s
        best_res = res
        best_phi = phi
        n_tries = (max_backtracks + 1) if damped else 1

        for _ in range(n_tries):
            trial_s = s + alpha * delta
            trial_res, trial_phi = _integrate_state(
                bvp, trial_s, integrator, n_steps, blowup_bound
            )
            total_evals += trial_res.n_evals
            if trial_res.success and trial_phi is not None:
                trial_norm = float(np.linalg.norm(trial_phi, ord=2))
                if (
                    (not damped)
                    or (trial_norm <= (1.0 - 1e-4 * alpha) * res_norm)
                    or (trial_norm <= tol)
                ):
                    next_s = trial_s
                    best_res = trial_res
                    best_phi = trial_phi
                    accepted = True
                    break
            alpha *= 0.5

        if not accepted:
            return ShootingResult(
                method=method_name,
                integrator=integrator,
                converged=False,
                x=res.x,
                y=res.y,
                s=s,
                residual_norm=res_norm,
                iterations=it - 1,
                ode_evals=total_evals,
                history=history,
                message="Line search failed to find an admissible non-blowing step.",
            )

        s = next_s
        step_norm = float(np.linalg.norm(alpha * delta, ord=2))
        best_norm = float(np.linalg.norm(best_phi, ord=2))
        if best_norm <= tol:
            history.append(
                {
                    "iter": it,
                    "s": s.tolist(),
                    "residual": best_phi.tolist(),
                    "residual_norm": best_norm,
                    "step_norm": step_norm,
                    "damping_alpha": alpha,
                    "jacobian": None,
                    "ode_evals": total_evals,
                }
            )
            return ShootingResult(
                method=method_name,
                integrator=integrator,
                converged=True,
                x=best_res.x,
                y=best_res.y,
                s=s,
                residual_norm=best_norm,
                iterations=it,
                ode_evals=total_evals,
                history=history,
                message="Converged within tolerance.",
            )

        res, phi, jac, evals = eval_jac_fn(s)
        total_evals += evals
        if not res.success or phi is None or jac is None:
            return ShootingResult(
                method=method_name,
                integrator=integrator,
                converged=False,
                x=res.x,
                y=res.y,
                s=s,
                residual_norm=float("inf"),
                iterations=it,
                ode_evals=total_evals,
                history=history,
                message=f"Variational/FD Jacobian evaluation failed: {res.message}",
            )

        res_norm = float(np.linalg.norm(phi, ord=2))
        history.append(
            {
                "iter": it,
                "s": s.tolist(),
                "residual": phi.tolist(),
                "residual_norm": res_norm,
                "step_norm": step_norm,
                "damping_alpha": alpha,
                "jacobian": jac.tolist(),
                "ode_evals": total_evals,
            }
        )
        if res_norm <= tol:
            return ShootingResult(
                method=method_name,
                integrator=integrator,
                converged=True,
                x=res.x,
                y=res.y,
                s=s,
                residual_norm=res_norm,
                iterations=it,
                ode_evals=total_evals,
                history=history,
                message="Converged within tolerance.",
            )

    return ShootingResult(
        method=method_name,
        integrator=integrator,
        converged=False,
        x=res.x,
        y=res.y,
        s=s,
        residual_norm=res_norm,
        iterations=max_iter,
        ode_evals=total_evals,
        history=history,
        message=f"Did not converge within {max_iter} iterations.",
    )


def shoot_newton_fd(
    bvp: NonlinearBVP,
    s0: float | Sequence[float] | np.ndarray,
    integrator: str = "rk4",
    n_steps: int = 200,
    tol: float = 1e-10,
    max_iter: int = 40,
    fd_eps: float = 1e-7,
    damped: bool = True,
    max_backtracks: int = 12,
    blowup_bound: float = 1e12,
) -> ShootingResult:
    """Single shooting with finite-difference Newton-Raphson."""

    def eval_fd(s: np.ndarray) -> tuple[IntegrationResult, np.ndarray | None, np.ndarray | None, int]:
        res_base, phi_base = _integrate_state(bvp, s, integrator, n_steps, blowup_bound)
        evals = res_base.n_evals
        if not res_base.success or phi_base is None:
            return res_base, None, None, evals

        k = bvp.shoot_dim
        jac = np.empty((k, k), dtype=float)
        for j in range(k):
            step_j = fd_eps * max(1.0, abs(float(s[j])))
            s_pert = s.copy()
            s_pert[j] += step_j
            res_p, phi_p = _integrate_state(bvp, s_pert, integrator, n_steps, blowup_bound)
            evals += res_p.n_evals
            if not res_p.success or phi_p is None:
                res_base.success = False
                res_base.message = f"FD perturbation along coordinate {j} blew up."
                return res_base, None, None, evals
            jac[:, j] = (phi_p - phi_base) / step_j

        return res_base, phi_base, jac, evals

    return _run_newton_shooting(
        method_name="Single Shooting (FD-Newton)",
        bvp=bvp,
        s0=s0,
        eval_jac_fn=eval_fd,
        integrator=integrator,
        n_steps=n_steps,
        tol=tol,
        max_iter=max_iter,
        damped=damped,
        max_backtracks=max_backtracks,
        blowup_bound=blowup_bound,
    )


def shoot_newton_variational(
    bvp: NonlinearBVP,
    s0: float | Sequence[float] | np.ndarray,
    integrator: str = "rk4",
    n_steps: int = 200,
    tol: float = 1e-10,
    max_iter: int = 40,
    damped: bool = True,
    max_backtracks: int = 12,
    blowup_bound: float = 1e12,
) -> ShootingResult:
    """Single shooting with exact variational (sensitivity ODE) Newton-Raphson."""

    def eval_var(s: np.ndarray) -> tuple[IntegrationResult, np.ndarray | None, np.ndarray | None, int]:
        res, phi, jac = _integrate_variational(bvp, s, integrator, n_steps, blowup_bound)
        return res, phi, jac, res.n_evals

    return _run_newton_shooting(
        method_name="Single Shooting (Variational Newton)",
        bvp=bvp,
        s0=s0,
        eval_jac_fn=eval_var,
        integrator=integrator,
        n_steps=n_steps,
        tol=tol,
        max_iter=max_iter,
        damped=damped,
        max_backtracks=max_backtracks,
        blowup_bound=blowup_bound,
    )
