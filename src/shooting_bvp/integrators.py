"""ODE integrators for shooting methods on nonlinear boundary value problems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp


RHSFunc = Callable[[float, np.ndarray], np.ndarray]


@dataclass
class IntegrationResult:
    """Result container returned by ODE initial-value integrators."""

    x: np.ndarray
    y: np.ndarray
    n_evals: int
    success: bool
    message: str = "OK"


def _is_valid_state(arr: np.ndarray, blowup_bound: float) -> bool:
    """Return True if all entries are finite and bounded in infinity-norm."""
    return bool(np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= blowup_bound)


def rk4_integrate(
    rhs: RHSFunc,
    x_span: tuple[float, float],
    y0: np.ndarray,
    n_steps: int = 200,
    blowup_bound: float = 1e12,
) -> IntegrationResult:
    """Integrate an IVP using fixed-step Classical 4th-Order Runge-Kutta (RK4).

    Parameters
    ----------
    rhs:
        Right-hand side callable ``f(x, y) -> dy/dx``.
    x_span:
        Integration interval ``(x_start, x_end)``.
    y0:
        Initial state vector at ``x_start``.
    n_steps:
        Number of uniform RK4 steps across ``x_span``.
    blowup_bound:
        Maximum allowed ``||y||_inf`` before flagging finite-time blowup.
    """
    if n_steps <= 0:
        raise ValueError(f"n_steps must be positive, got {n_steps}")

    x0, x1 = float(x_span[0]), float(x_span[1])
    y_init = np.asarray(y0, dtype=float).copy()
    dim = y_init.size

    x_grid = np.linspace(x0, x1, n_steps + 1)
    y_traj = np.empty((n_steps + 1, dim), dtype=float)
    y_traj[0] = y_init

    if not _is_valid_state(y_init, blowup_bound):
        return IntegrationResult(
            x=x_grid[:1],
            y=y_traj[:1],
            n_evals=0,
            success=False,
            message="Initial state is non-finite or exceeds blowup_bound.",
        )

    h = (x1 - x0) / n_steps
    n_evals = 0
    y_curr = y_init

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for i in range(n_steps):
            xi = x_grid[i]

            k1 = np.asarray(rhs(xi, y_curr), dtype=float)
            n_evals += 1
            if not _is_valid_state(k1, blowup_bound):
                return IntegrationResult(
                    x=x_grid[: i + 1],
                    y=y_traj[: i + 1],
                    n_evals=n_evals,
                    success=False,
                    message=f"Trajectory blew up at x={xi:.6g} (stage k1).",
                )

            y_s2 = y_curr + 0.5 * h * k1
            if not _is_valid_state(y_s2, blowup_bound):
                return IntegrationResult(
                    x=x_grid[: i + 1],
                    y=y_traj[: i + 1],
                    n_evals=n_evals,
                    success=False,
                    message=f"Trajectory exceeded blowup_bound at x={xi:.6g} (pre-k2).",
                )

            k2 = np.asarray(rhs(xi + 0.5 * h, y_s2), dtype=float)
            n_evals += 1
            if not _is_valid_state(k2, blowup_bound):
                return IntegrationResult(
                    x=x_grid[: i + 1],
                    y=y_traj[: i + 1],
                    n_evals=n_evals,
                    success=False,
                    message=f"Trajectory blew up at x={xi:.6g} (stage k2).",
                )

            y_s3 = y_curr + 0.5 * h * k2
            if not _is_valid_state(y_s3, blowup_bound):
                return IntegrationResult(
                    x=x_grid[: i + 1],
                    y=y_traj[: i + 1],
                    n_evals=n_evals,
                    success=False,
                    message=f"Trajectory exceeded blowup_bound at x={xi:.6g} (pre-k3).",
                )

            k3 = np.asarray(rhs(xi + 0.5 * h, y_s3), dtype=float)
            n_evals += 1
            if not _is_valid_state(k3, blowup_bound):
                return IntegrationResult(
                    x=x_grid[: i + 1],
                    y=y_traj[: i + 1],
                    n_evals=n_evals,
                    success=False,
                    message=f"Trajectory blew up at x={xi:.6g} (stage k3).",
                )

            y_s4 = y_curr + h * k3
            if not _is_valid_state(y_s4, blowup_bound):
                return IntegrationResult(
                    x=x_grid[: i + 1],
                    y=y_traj[: i + 1],
                    n_evals=n_evals,
                    success=False,
                    message=f"Trajectory exceeded blowup_bound at x={xi:.6g} (pre-k4).",
                )

            k4 = np.asarray(rhs(xi + h, y_s4), dtype=float)
            n_evals += 1
            if not _is_valid_state(k4, blowup_bound):
                return IntegrationResult(
                    x=x_grid[: i + 1],
                    y=y_traj[: i + 1],
                    n_evals=n_evals,
                    success=False,
                    message=f"Trajectory blew up at x={xi:.6g} (stage k4).",
                )

            y_next = y_curr + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not _is_valid_state(y_next, blowup_bound):
                return IntegrationResult(
                    x=x_grid[: i + 1],
                    y=y_traj[: i + 1],
                    n_evals=n_evals,
                    success=False,
                    message=f"Trajectory blew up at x={x_grid[i + 1]:.6g}.",
                )

            y_traj[i + 1] = y_next
            y_curr = y_next

    return IntegrationResult(
        x=x_grid,
        y=y_traj,
        n_evals=n_evals,
        success=True,
        message="OK",
    )


def rk45_integrate(
    rhs: RHSFunc,
    x_span: tuple[float, float],
    y0: np.ndarray,
    n_steps: int = 200,
    rtol: float = 1e-11,
    atol: float = 1e-13,
    blowup_bound: float = 1e12,
) -> IntegrationResult:
    """Integrate an IVP with adaptive Dormand-Prince RK45 and blowup detection."""
    x0, x1 = float(x_span[0]), float(x_span[1])
    y_init = np.asarray(y0, dtype=float).copy()
    x_eval = np.linspace(x0, x1, n_steps + 1)

    if not _is_valid_state(y_init, blowup_bound):
        return IntegrationResult(
            x=x_eval[:1],
            y=y_init.reshape(1, -1),
            n_evals=0,
            success=False,
            message="Initial state is non-finite or exceeds blowup_bound.",
        )

    def blowup_event(_x: float, y_state: np.ndarray) -> float:
        if not np.all(np.isfinite(y_state)):
            return -1.0
        return float(blowup_bound - np.max(np.abs(y_state)))

    blowup_event.terminal = True
    blowup_event.direction = -1

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        sol = solve_ivp(
            rhs,
            (x0, x1),
            y_init,
            method="RK45",
            t_eval=x_eval,
            rtol=rtol,
            atol=atol,
            events=blowup_event,
        )

    if not sol.success or sol.status != 0 or sol.y.shape[1] != x_eval.size:
        return IntegrationResult(
            x=sol.t,
            y=sol.y.T if sol.y.size else y_init.reshape(1, -1),
            n_evals=int(sol.nfev),
            success=False,
            message=sol.message if sol.status == 0 else f"Blowup/early termination: {sol.message}",
        )

    y_out = sol.y.T
    if not _is_valid_state(y_out, blowup_bound):
        return IntegrationResult(
            x=sol.t,
            y=y_out,
            n_evals=int(sol.nfev),
            success=False,
            message="Adaptive RK45 trajectory exceeded blowup_bound.",
        )

    return IntegrationResult(
        x=sol.t,
        y=y_out,
        n_evals=int(sol.nfev),
        success=True,
        message="OK",
    )


def integrate_ivp(
    rhs: RHSFunc,
    x_span: tuple[float, float],
    y0: np.ndarray,
    integrator: str = "rk4",
    n_steps: int = 200,
    blowup_bound: float = 1e12,
    rtol: float = 1e-11,
    atol: float = 1e-13,
) -> IntegrationResult:
    """Dispatch IVP integration to either fixed-step RK4 or adaptive RK45."""
    method = integrator.lower()
    if method == "rk4":
        return rk4_integrate(
            rhs=rhs,
            x_span=x_span,
            y0=y0,
            n_steps=n_steps,
            blowup_bound=blowup_bound,
        )
    if method == "rk45":
        return rk45_integrate(
            rhs=rhs,
            x_span=x_span,
            y0=y0,
            n_steps=n_steps,
            rtol=rtol,
            atol=atol,
            blowup_bound=blowup_bound,
        )
    raise ValueError(f"Unknown integrator '{integrator}'. Expected 'rk4' or 'rk45'.")
