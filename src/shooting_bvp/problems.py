"""Canonical nonlinear engineering boundary value problems (BVPs)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import brentq


BRATU_LAMBDA_CRIT = 3.513830719125162


@dataclass
class NonlinearBVP:
    """Unified specification for a nonlinear boundary value problem.

    Represents a first-order ODE system ``dy/dx = rhs(x, y)`` on ``domain = (a, b)``
    with state dimension ``d = state_dim`` and separated/general boundary conditions.
    """

    name: str
    title: str
    domain: tuple[float, float]
    state_dim: int
    shoot_dim: int
    state_labels: tuple[str, ...]
    parameters: dict[str, float]
    rhs: Callable[[float, np.ndarray], np.ndarray]
    state_jacobian: Callable[[float, np.ndarray], np.ndarray]
    initial_state: Callable[[np.ndarray], np.ndarray]
    initial_state_sensitivity: Callable[[np.ndarray], np.ndarray]
    terminal_residual: Callable[[np.ndarray, np.ndarray | None], np.ndarray]
    terminal_jacobian: Callable[[np.ndarray, np.ndarray | None], np.ndarray]
    bc_residual: Callable[[np.ndarray, np.ndarray], np.ndarray]
    bc_jacobians: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    default_single_guess: np.ndarray
    default_guess: Callable[[np.ndarray], np.ndarray]
    metrics_fn: Callable[[np.ndarray, np.ndarray], dict[str, float]] = field(
        default=lambda _x, _y: {}
    )
    exact_fn: Callable[[np.ndarray, str], np.ndarray | None] | None = None

    def physical_metrics(self, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        """Compute domain-specific engineering quantities from a trajectory."""
        return self.metrics_fn(x, y)

    def analytical_solution(
        self, x: np.ndarray, branch: str = "lower"
    ) -> np.ndarray | None:
        """Return exact analytical solution ``(len(x), d)`` if available."""
        if self.exact_fn is None:
            return None
        return self.exact_fn(x, branch)


def bratu_theta(lam: float, branch: str = "lower") -> float:
    """Solve ``theta = sqrt(2 * lam) * cosh(theta / 4)`` for the 1D Bratu problem."""
    if lam < 0.0:
        raise ValueError(f"Bratu parameter lambda must be non-negative, got {lam}")
    if lam == 0.0:
        return 0.0

    # Critical theta_c satisfies (theta_c / 4) * tanh(theta_c / 4) = 1.
    zc = brentq(lambda z: z * np.tanh(z) - 1.0, 0.5, 2.0, xtol=1e-15)
    theta_c = 4.0 * zc
    lam_c = 0.5 * (theta_c / np.cosh(zc)) ** 2
    if lam > lam_c + 1e-12:
        raise ValueError(
            f"No real solution exists for lambda={lam:.6f} > lambda_c={lam_c:.6f}"
        )
    if abs(lam - lam_c) <= 1e-12:
        return float(theta_c)

    target = np.sqrt(2.0 * lam)
    f = lambda th: th - target * np.cosh(0.25 * th)

    if branch == "lower":
        return float(brentq(f, 0.0, theta_c, xtol=1e-15))
    if branch == "upper":
        hi = theta_c * 1.5
        while f(hi) > 0.0 and hi < 200.0:
            hi *= 1.5
        return float(brentq(f, theta_c, hi, xtol=1e-15))
    raise ValueError(f"Unknown Bratu branch '{branch}'. Expected 'lower' or 'upper'.")


def make_bratu_bvp(lam: float = 2.0) -> NonlinearBVP:
    """Problem 1: 1D Bratu / Frank-Kamenetskii thermal ignition problem.

    Governing equation on [0, 1]:
        y''(x) + lam * exp(y(x)) = 0,   y(0) = 0,   y(1) = 0.
    """

    def rhs(_x: float, y: np.ndarray) -> np.ndarray:
        return np.array([y[1], -lam * np.exp(y[0])], dtype=float)

    def state_jacobian(_x: float, y: np.ndarray) -> np.ndarray:
        return np.array([[0.0, 1.0], [-lam * np.exp(y[0]), 0.0]], dtype=float)

    def initial_state(s: np.ndarray) -> np.ndarray:
        return np.array([0.0, float(s[0])], dtype=float)

    def initial_state_sensitivity(_s: np.ndarray) -> np.ndarray:
        return np.array([[0.0], [1.0]], dtype=float)

    def terminal_residual(yb: np.ndarray, _s: np.ndarray | None = None) -> np.ndarray:
        return np.array([yb[0]], dtype=float)

    def terminal_jacobian(_yb: np.ndarray, _s: np.ndarray | None = None) -> np.ndarray:
        return np.array([[1.0, 0.0]], dtype=float)

    def bc_residual(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.array([ya[0], yb[0]], dtype=float)

    def bc_jacobians(
        _ya: np.ndarray, _yb: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        ga = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=float)
        gb = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float)
        return ga, gb

    def default_guess(x: np.ndarray) -> np.ndarray:
        # Smooth parabolic trial satisfying y(0)=y(1)=0.
        y0 = 0.5 * x * (1.0 - x)
        y1 = 0.5 * (1.0 - 2.0 * x)
        return np.column_stack([y0, y1])

    def exact_fn(x: np.ndarray, branch: str = "lower") -> np.ndarray | None:
        if lam < 0.0 or lam > BRATU_LAMBDA_CRIT:
            return None
        if lam == 0.0:
            return np.zeros((x.size, 2), dtype=float)
        th = bratu_theta(lam, branch=branch)
        u = 0.5 * (x - 0.5) * th
        y0 = -2.0 * np.log(np.cosh(u) / np.cosh(0.25 * th))
        y1 = -th * np.tanh(u)
        return np.column_stack([y0, y1])

    def metrics_fn(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        mid_idx = int(np.argmin(np.abs(x - 0.5)))
        return {
            "y_max": float(np.max(y[:, 0])),
            "y_midpoint": float(y[mid_idx, 0]),
            "initial_slope": float(y[0, 1]),
            "terminal_slope": float(y[-1, 1]),
        }

    return NonlinearBVP(
        name="bratu",
        title="1D Bratu Thermal Ignition Problem",
        domain=(0.0, 1.0),
        state_dim=2,
        shoot_dim=1,
        state_labels=("y(x) [Dimensionless Temp]", "y'(x) [Temp Gradient]"),
        parameters={"lambda": float(lam)},
        rhs=rhs,
        state_jacobian=state_jacobian,
        initial_state=initial_state,
        initial_state_sensitivity=initial_state_sensitivity,
        terminal_residual=terminal_residual,
        terminal_jacobian=terminal_jacobian,
        bc_residual=bc_residual,
        bc_jacobians=bc_jacobians,
        default_single_guess=np.array([1.0], dtype=float),
        default_guess=default_guess,
        metrics_fn=metrics_fn,
        exact_fn=exact_fn,
    )


def make_radiative_fin_bvp(
    nc: float = 1.5,
    nr: float = 0.8,
    theta_a: float = 0.3,
    theta_s: float = 0.3,
) -> NonlinearBVP:
    """Problem 2: Convective-radiative straight fin with adiabatic tip.

    Governing equation on X in [0, 1]:
        theta'' - Nc^2 * (theta - theta_a) - Nr * (theta^4 - theta_s^4) = 0
        theta(0) = 1.0,   theta'(1) = 0.0.
    """
    nc2 = float(nc) ** 2
    nr_f = float(nr)
    ta = float(theta_a)
    ts = float(theta_s)

    def rhs(_x: float, y: np.ndarray) -> np.ndarray:
        theta, dtheta = y[0], y[1]
        ddtheta = nc2 * (theta - ta) + nr_f * (theta**4 - ts**4)
        return np.array([dtheta, ddtheta], dtype=float)

    def state_jacobian(_x: float, y: np.ndarray) -> np.ndarray:
        theta = y[0]
        return np.array(
            [[0.0, 1.0], [nc2 + 4.0 * nr_f * (theta**3), 0.0]],
            dtype=float,
        )

    def initial_state(s: np.ndarray) -> np.ndarray:
        return np.array([1.0, float(s[0])], dtype=float)

    def initial_state_sensitivity(_s: np.ndarray) -> np.ndarray:
        return np.array([[0.0], [1.0]], dtype=float)

    def terminal_residual(yb: np.ndarray, _s: np.ndarray | None = None) -> np.ndarray:
        return np.array([yb[1]], dtype=float)

    def terminal_jacobian(_yb: np.ndarray, _s: np.ndarray | None = None) -> np.ndarray:
        return np.array([[0.0, 1.0]], dtype=float)

    def bc_residual(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.array([ya[0] - 1.0, yb[1]], dtype=float)

    def bc_jacobians(
        _ya: np.ndarray, _yb: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        ga = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=float)
        gb = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=float)
        return ga, gb

    def default_guess(x: np.ndarray) -> np.ndarray:
        theta = 1.0 - 0.3 * (2.0 * x - x**2)
        dtheta = -0.6 * (1.0 - x)
        return np.column_stack([theta, dtheta])

    def metrics_fn(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        theta = y[:, 0]
        base_flux = float(-y[0, 1])
        local_loss = nc2 * (theta - ta) + nr_f * (theta**4 - ts**4)
        integrated_flux = float(trapezoid(local_loss, x))
        ideal_flux = nc2 * (1.0 - ta) + nr_f * (1.0 - ts**4)
        efficiency = base_flux / ideal_flux if ideal_flux > 0.0 else float("nan")
        return {
            "tip_temperature": float(theta[-1]),
            "base_heat_flux": base_flux,
            "integrated_heat_flux": integrated_flux,
            "energy_balance_error": abs(base_flux - integrated_flux),
            "fin_efficiency": float(efficiency),
        }

    return NonlinearBVP(
        name="radiative_fin",
        title="Convective-Radiative Straight Fin Heat Transfer",
        domain=(0.0, 1.0),
        state_dim=2,
        shoot_dim=1,
        state_labels=("theta(X) [T/Tb]", "theta'(X) [Temp Gradient]"),
        parameters={"Nc": float(nc), "Nr": nr_f, "theta_a": ta, "theta_s": ts},
        rhs=rhs,
        state_jacobian=state_jacobian,
        initial_state=initial_state,
        initial_state_sensitivity=initial_state_sensitivity,
        terminal_residual=terminal_residual,
        terminal_jacobian=terminal_jacobian,
        bc_residual=bc_residual,
        bc_jacobians=bc_jacobians,
        default_single_guess=np.array([-0.5], dtype=float),
        default_guess=default_guess,
        metrics_fn=metrics_fn,
    )


def make_falkner_skan_bvp(beta: float = 0.0, eta_inf: float = 8.0) -> NonlinearBVP:
    """Problem 3: Falkner-Skan laminar boundary layer equation.

    Governing equation on eta in [0, eta_inf]:
        f''' + f * f'' + beta * (1 - (f')^2) = 0
        f(0) = 0,   f'(0) = 0,   f'(eta_inf) = 1.
    """
    beta_f = float(beta)
    eta_max = float(eta_inf)

    def rhs(_x: float, y: np.ndarray) -> np.ndarray:
        f0, f1, f2 = y[0], y[1], y[2]
        f3 = -f0 * f2 - beta_f * (1.0 - f1 * f1)
        return np.array([f1, f2, f3], dtype=float)

    def state_jacobian(_x: float, y: np.ndarray) -> np.ndarray:
        f0, f1, f2 = y[0], y[1], y[2]
        return np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [-f2, 2.0 * beta_f * f1, -f0],
            ],
            dtype=float,
        )

    def initial_state(s: np.ndarray) -> np.ndarray:
        return np.array([0.0, 0.0, float(s[0])], dtype=float)

    def initial_state_sensitivity(_s: np.ndarray) -> np.ndarray:
        return np.array([[0.0], [0.0], [1.0]], dtype=float)

    def terminal_residual(yb: np.ndarray, _s: np.ndarray | None = None) -> np.ndarray:
        return np.array([yb[1] - 1.0], dtype=float)

    def terminal_jacobian(_yb: np.ndarray, _s: np.ndarray | None = None) -> np.ndarray:
        return np.array([[0.0, 1.0, 0.0]], dtype=float)

    def bc_residual(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.array([ya[0], ya[1], yb[1] - 1.0], dtype=float)

    def bc_jacobians(
        _ya: np.ndarray, _yb: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        ga = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
            dtype=float,
        )
        gb = np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=float,
        )
        return ga, gb

    def default_guess(x: np.ndarray) -> np.ndarray:
        # Smooth asymptotic profile f'(eta) = tanh(eta / 2).
        k = 0.5
        f1 = np.tanh(k * x)
        f0 = np.log(np.cosh(k * x)) / k
        f2 = k / (np.cosh(k * x) ** 2)
        return np.column_stack([f0, f1, f2])

    def metrics_fn(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        f1 = y[:, 1]
        disp = float(trapezoid(1.0 - f1, x))
        mom = float(trapezoid(f1 * (1.0 - f1), x))
        shape = disp / mom if mom > 1e-12 else float("nan")
        return {
            "wall_shear_f2_0": float(y[0, 2]),
            "blasius_scaled_f2_0": float(y[0, 2] / np.sqrt(2.0)),
            "displacement_thickness": disp,
            "momentum_thickness": mom,
            "shape_factor": float(shape),
            "asymptotic_f1_end": float(y[-1, 1]),
            "asymptotic_f2_end": float(y[-1, 2]),
        }

    return NonlinearBVP(
        name="falkner_skan",
        title="Falkner-Skan Boundary Layer Flow",
        domain=(0.0, eta_max),
        state_dim=3,
        shoot_dim=1,
        state_labels=("f(eta) [Stream Func]", "f'(eta) [u/U_inf]", "f''(eta) [Shear]"),
        parameters={"beta": beta_f, "eta_inf": eta_max},
        rhs=rhs,
        state_jacobian=state_jacobian,
        initial_state=initial_state,
        initial_state_sensitivity=initial_state_sensitivity,
        terminal_residual=terminal_residual,
        terminal_jacobian=terminal_jacobian,
        bc_residual=bc_residual,
        bc_jacobians=bc_jacobians,
        default_single_guess=np.array([0.5], dtype=float),
        default_guess=default_guess,
        metrics_fn=metrics_fn,
    )


def make_troesch_bvp(mu: float = 5.0) -> NonlinearBVP:
    """Problem 4: Troesch's stiff plasma-confinement BVP.

    Governing equation on x in [0, 1]:
        y''(x) = mu * sinh(mu * y(x)),   y(0) = 0,   y(1) = 1.
    """
    mu_f = float(mu)

    def rhs(_x: float, y: np.ndarray) -> np.ndarray:
        return np.array([y[1], mu_f * np.sinh(mu_f * y[0])], dtype=float)

    def state_jacobian(_x: float, y: np.ndarray) -> np.ndarray:
        return np.array(
            [[0.0, 1.0], [(mu_f**2) * np.cosh(mu_f * y[0]), 0.0]],
            dtype=float,
        )

    def initial_state(s: np.ndarray) -> np.ndarray:
        return np.array([0.0, float(s[0])], dtype=float)

    def initial_state_sensitivity(_s: np.ndarray) -> np.ndarray:
        return np.array([[0.0], [1.0]], dtype=float)

    def terminal_residual(yb: np.ndarray, _s: np.ndarray | None = None) -> np.ndarray:
        return np.array([yb[0] - 1.0], dtype=float)

    def terminal_jacobian(_yb: np.ndarray, _s: np.ndarray | None = None) -> np.ndarray:
        return np.array([[1.0, 0.0]], dtype=float)

    def bc_residual(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.array([ya[0], yb[0] - 1.0], dtype=float)

    def bc_jacobians(
        _ya: np.ndarray, _yb: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        ga = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=float)
        gb = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float)
        return ga, gb

    def default_guess(x: np.ndarray) -> np.ndarray:
        # Zero initial profile ensures finite linearized step at any stiffness mu.
        return np.zeros((x.size, 2), dtype=float)

    def metrics_fn(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        mid_idx = int(np.argmin(np.abs(x - 0.5)))
        yp0 = float(y[0, 1])
        yp1 = float(y[-1, 1])
        expected_yp1 = float(np.sqrt(2.0 * (np.cosh(mu_f) - 1.0) + yp0**2))
        return {
            "initial_slope": yp0,
            "terminal_slope": yp1,
            "expected_terminal_slope": expected_yp1,
            "energy_invariant_error": abs(yp1 - expected_yp1),
            "midpoint_value": float(y[mid_idx, 0]),
            "max_value": float(np.max(y[:, 0])),
        }

    return NonlinearBVP(
        name="troesch",
        title="Troesch's Plasma Confinement BVP",
        domain=(0.0, 1.0),
        state_dim=2,
        shoot_dim=1,
        state_labels=("y(x) [Normalized Pinch]", "y'(x) [Gradient]"),
        parameters={"mu": mu_f},
        rhs=rhs,
        state_jacobian=state_jacobian,
        initial_state=initial_state,
        initial_state_sensitivity=initial_state_sensitivity,
        terminal_residual=terminal_residual,
        terminal_jacobian=terminal_jacobian,
        bc_residual=bc_residual,
        bc_jacobians=bc_jacobians,
        default_single_guess=np.array([0.5], dtype=float),
        default_guess=default_guess,
        metrics_fn=metrics_fn,
    )
