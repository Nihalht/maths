"""Tests for single shooting solvers (Secant, FD-Newton, Variational Newton)."""

import numpy as np
import pytest

from shooting_bvp.problems import NonlinearBVP, make_bratu_bvp
from shooting_bvp.solvers import (
    shoot_newton_fd,
    shoot_newton_variational,
    shoot_secant,
)


def _make_2param_nonlinear_beam_bvp() -> NonlinearBVP:
    """Synthetic 4th-order nonlinear beam y'''' + y^3 = 1, y(0)=y'(0)=0, y(1)=y'(1)=0."""

    def rhs(_x: float, y: np.ndarray) -> np.ndarray:
        return np.array([y[1], y[2], y[3], 1.0 - y[0] ** 3], dtype=float)

    def state_jacobian(_x: float, y: np.ndarray) -> np.ndarray:
        return np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [-3.0 * y[0] ** 2, 0.0, 0.0, 0.0],
            ],
            dtype=float,
        )

    def initial_state(s: np.ndarray) -> np.ndarray:
        return np.array([0.0, 0.0, float(s[0]), float(s[1])], dtype=float)

    def initial_state_sensitivity(_s: np.ndarray) -> np.ndarray:
        return np.array(
            [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            dtype=float,
        )

    def terminal_residual(yb: np.ndarray, _s: np.ndarray | None = None) -> np.ndarray:
        return np.array([yb[0], yb[1]], dtype=float)

    def terminal_jacobian(_yb: np.ndarray, _s: np.ndarray | None = None) -> np.ndarray:
        return np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=float)

    def bc_residual(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.array([ya[0], ya[1], yb[0], yb[1]], dtype=float)

    def bc_jacobians(_ya: np.ndarray, _yb: np.ndarray):
        ga = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=float,
        )
        gb = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=float,
        )
        return ga, gb

    return NonlinearBVP(
        name="beam_4th",
        title="Nonlinear 4th-Order Beam",
        domain=(0.0, 1.0),
        state_dim=4,
        shoot_dim=2,
        state_labels=("y", "y'", "y''", "y'''"),
        parameters={},
        rhs=rhs,
        state_jacobian=state_jacobian,
        initial_state=initial_state,
        initial_state_sensitivity=initial_state_sensitivity,
        terminal_residual=terminal_residual,
        terminal_jacobian=terminal_jacobian,
        bc_residual=bc_residual,
        bc_jacobians=bc_jacobians,
        default_single_guess=np.array([0.1, -0.5]),
        default_guess=lambda x: np.zeros((x.size, 4)),
    )


def test_single_shooting_methods_agree_on_bratu():
    bvp = make_bratu_bvp(lam=2.0)
    res_sec = shoot_secant(bvp, s0=0.5, s1=1.5, n_steps=200, tol=1e-10)
    res_fd = shoot_newton_fd(bvp, s0=0.5, n_steps=200, tol=1e-10)
    res_var = shoot_newton_variational(bvp, s0=0.5, n_steps=200, tol=1e-10)

    assert res_sec.converged and res_fd.converged and res_var.converged
    assert res_var.iterations <= res_sec.iterations
    assert res_var.ode_evals < res_fd.ode_evals

    exact = bvp.analytical_solution(res_var.x, branch="lower")
    assert exact is not None
    assert np.max(np.abs(res_var.y[:, 0] - exact[:, 0])) < 1e-9
    assert abs(res_sec.s[0] - res_var.s[0]) < 1e-9
    assert abs(res_fd.s[0] - res_var.s[0]) < 1e-10


def test_two_parameter_vector_shooting():
    bvp = _make_2param_nonlinear_beam_bvp()
    res_fd = shoot_newton_fd(bvp, s0=[0.1, -0.5], n_steps=100, tol=1e-10)
    res_var = shoot_newton_variational(bvp, s0=[0.1, -0.5], n_steps=100, tol=1e-10)

    assert res_fd.converged and res_var.converged
    assert np.allclose(res_fd.s, res_var.s, atol=1e-9)
    assert abs(res_var.y[-1, 0]) < 1e-10
    assert abs(res_var.y[-1, 1]) < 1e-10


def test_secant_rejects_multidimensional_bvp():
    bvp = _make_2param_nonlinear_beam_bvp()
    with pytest.raises(ValueError):
        shoot_secant(bvp, s0=0.1, s1=0.2)

