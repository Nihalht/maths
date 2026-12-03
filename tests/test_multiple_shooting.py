"""Tests for multiple shooting solver and stiff Troesch stabilization."""

import numpy as np
import pytest

from shooting_bvp.multiple_shooting import solve_multiple_shooting
from shooting_bvp.problems import make_bratu_bvp, make_radiative_fin_bvp, make_troesch_bvp
from shooting_bvp.solvers import shoot_newton_variational


@pytest.mark.parametrize("jacobian_mode", ["variational", "fd"])
def test_multiple_shooting_modes_on_radiative_fin(jacobian_mode):
    bvp = make_radiative_fin_bvp(nc=1.5, nr=0.8, theta_a=0.3, theta_s=0.3)
    single = shoot_newton_variational(bvp, s0=-0.5, n_steps=200, tol=1e-11)
    multi = solve_multiple_shooting(
        bvp,
        n_subintervals=10,
        steps_per_subinterval=20,
        jacobian_mode=jacobian_mode,
        tol=1e-11,
    )
    assert single.converged and multi.converged
    assert multi.x.size == 201
    assert np.max(np.abs(single.y - multi.y)) < 1e-9


def test_multiple_shooting_succeeds_where_single_shooting_blows_up_troesch():
    """For stiff Troesch (mu=5, 7), naive single shooting blows up while multiple shooting converges."""
    for mu in (5.0, 7.0):
        bvp = make_troesch_bvp(mu=mu)
        single = shoot_newton_variational(bvp, s0=0.5, n_steps=400, tol=1e-10)
        assert not single.converged

        multi = solve_multiple_shooting(
            bvp,
            n_subintervals=20,
            steps_per_subinterval=20,
            jacobian_mode="variational",
            tol=1e-10,
            max_iter=50,
        )
        assert multi.converged
        assert multi.residual_norm < 1e-10
        assert abs(multi.y[0, 0]) < 1e-10
        assert abs(multi.y[-1, 0] - 1.0) < 1e-10
        metrics = bvp.physical_metrics(multi.x, multi.y)
        rel_invariant_err = metrics["energy_invariant_error"] / metrics["expected_terminal_slope"]
        assert rel_invariant_err < 5e-4

        multi_rk45 = solve_multiple_shooting(
            bvp,
            n_subintervals=20,
            steps_per_subinterval=20,
            integrator="rk45",
            jacobian_mode="variational",
            tol=1e-9,
            max_iter=50,
        )
        assert multi_rk45.converged
        metrics_45 = bvp.physical_metrics(multi_rk45.x, multi_rk45.y)
        assert metrics_45["energy_invariant_error"] < 1e-7


def test_multiple_shooting_custom_nodes_and_validation():
    bvp = make_bratu_bvp(lam=2.0)
    custom_nodes = np.array([0.0, 0.2, 0.5, 0.85, 1.0])
    ms = solve_multiple_shooting(
        bvp,
        steps_per_subinterval=50,
        node_times=custom_nodes,
        tol=1e-11,
    )
    assert ms.converged
    exact = bvp.analytical_solution(ms.x, branch="lower")
    assert exact is not None
    assert np.max(np.abs(ms.y[:, 0] - exact[:, 0])) < 1e-9

    with pytest.raises(ValueError):
        solve_multiple_shooting(bvp, node_times=np.array([0.0, 0.5, 0.9]))
    with pytest.raises(ValueError):
        solve_multiple_shooting(bvp, node_times=np.array([0.0, 0.6, 0.4, 1.0]))
    with pytest.raises(ValueError):
        solve_multiple_shooting(bvp, jacobian_mode="unknown")
