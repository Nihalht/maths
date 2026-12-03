"""Tests for fixed-step RK4 and adaptive RK45 ODE integrators."""

import numpy as np
import pytest

from shooting_bvp.integrators import integrate_ivp, rk45_integrate, rk4_integrate


def test_rk4_fourth_order_convergence():
    """Verify O(h^4) convergence on nonlinear IVP y' = -y^2, y(0) = 1 -> 1/(1+x)."""
    rhs = lambda _x, y: np.array([-(y[0] ** 2)], dtype=float)
    y0 = np.array([1.0])
    errors = []
    for n_steps in (10, 20, 40, 80):
        res = rk4_integrate(rhs, (0.0, 2.0), y0, n_steps=n_steps)
        assert res.success
        exact = 1.0 / (1.0 + res.x)
        errors.append(float(np.max(np.abs(res.y[:, 0] - exact))))

    orders = [np.log2(errors[i] / errors[i + 1]) for i in range(len(errors) - 1)]
    for order in orders:
        assert 3.85 < order < 4.15


def test_rk45_accuracy_and_dispatch():
    """Verify adaptive RK45 matches exact nonlinear ODE solution and dispatcher works."""
    rhs = lambda _x, y: np.array([y[1], -np.sin(y[0])], dtype=float)
    y0 = np.array([0.5, 0.0])
    res_rk4 = integrate_ivp(rhs, (0.0, 3.0), y0, integrator="rk4", n_steps=300)
    res_rk45 = integrate_ivp(rhs, (0.0, 3.0), y0, integrator="rk45", n_steps=300)
    assert res_rk4.success and res_rk45.success
    assert np.max(np.abs(res_rk4.y - res_rk45.y)) < 1e-7


@pytest.mark.parametrize("integrator", ["rk4", "rk45"])
def test_blowup_detection_is_graceful(integrator):
    """Finite-time blowup y' = y^2, y(0) = 1 on [0, 1.5] must return success=False."""
    rhs = lambda _x, y: np.array([y[0] ** 2], dtype=float)
    res = integrate_ivp(rhs, (0.0, 1.5), np.array([1.0]), integrator=integrator, n_steps=100, blowup_bound=1e6)
    assert not res.success


def test_invalid_integrator_args():
    rhs = lambda _x, y: y
    with pytest.raises(ValueError):
        rk4_integrate(rhs, (0.0, 1.0), np.array([1.0]), n_steps=0)
    with pytest.raises(ValueError):
        integrate_ivp(rhs, (0.0, 1.0), np.array([1.0]), integrator="euler")
    res_bad = rk45_integrate(rhs, (0.0, 1.0), np.array([np.nan]))
    assert not res_bad.success

