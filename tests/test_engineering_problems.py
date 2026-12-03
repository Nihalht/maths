"""Tests validating all four engineering nonlinear BVPs against exact/reference solutions."""

import numpy as np
import pytest

from shooting_bvp.analysis import compare_against_reference
from shooting_bvp.problems import (
    BRATU_LAMBDA_CRIT,
    bratu_theta,
    make_bratu_bvp,
    make_falkner_skan_bvp,
    make_radiative_fin_bvp,
    make_troesch_bvp,
)
from shooting_bvp.solvers import shoot_newton_variational


def test_bratu_dual_branches_and_critical_limit():
    bvp = make_bratu_bvp(lam=2.0)
    low = shoot_newton_variational(bvp, s0=1.0, n_steps=250, tol=1e-12)
    high = shoot_newton_variational(bvp, s0=9.0, n_steps=250, tol=1e-12)
    assert low.converged and high.converged
    assert high.s[0] > low.s[0] + 5.0

    err_low = compare_against_reference(bvp, low, branch="lower")
    err_high = compare_against_reference(bvp, high, branch="upper")
    assert err_low["exact_max_error_y"] < 1e-10
    assert err_high["exact_max_error_y"] < 1e-7
    assert err_low["solve_bvp_max_error"] < 1e-9

    with pytest.raises(ValueError):
        bratu_theta(BRATU_LAMBDA_CRIT + 0.1)


def test_radiative_fin_linear_limit_and_energy_conservation():
    # Purely convective limit Nr=0 has analytical hyperbolic solution.
    nc, ta = 1.5, 0.3
    fin_lin = make_radiative_fin_bvp(nc=nc, nr=0.0, theta_a=ta, theta_s=ta)
    sol_lin = shoot_newton_variational(fin_lin, s0=-0.5, n_steps=200, tol=1e-12)
    assert sol_lin.converged
    x = sol_lin.x
    theta_exact = ta + (1.0 - ta) * np.cosh(nc * (1.0 - x)) / np.cosh(nc)
    assert np.max(np.abs(sol_lin.y[:, 0] - theta_exact)) < 1e-9

    # Nonlinear convective-radiative case Nr=0.8.
    fin_rad = make_radiative_fin_bvp(nc=1.5, nr=0.8, theta_a=0.3, theta_s=0.3)
    sol_rad = shoot_newton_variational(fin_rad, s0=-1.0, n_steps=200, tol=1e-12)
    assert sol_rad.converged
    metrics = fin_rad.physical_metrics(sol_rad.x, sol_rad.y)
    assert abs(sol_rad.y[-1, 1]) < 1e-11
    assert metrics["energy_balance_error"] < 5e-5
    assert 0.0 < metrics["fin_efficiency"] < 1.0
    comp = compare_against_reference(fin_rad, sol_rad)
    assert comp["solve_bvp_max_error"] < 1e-9


def test_falkner_skan_blasius_and_hiemenz_benchmarks():
    # Blasius flat plate (beta=0): F''(0) = f''(0)/sqrt(2) = 0.332057336...
    blasius = make_falkner_skan_bvp(beta=0.0, eta_inf=8.0)
    sol_b = shoot_newton_variational(blasius, s0=0.47, n_steps=400, tol=1e-12)
    assert sol_b.converged
    metrics_b = blasius.physical_metrics(sol_b.x, sol_b.y)
    assert abs(metrics_b["blasius_scaled_f2_0"] - 0.33205734) < 1e-6
    assert abs(metrics_b["shape_factor"] - 2.591) < 0.005

    # Hiemenz 2D stagnation flow (beta=1.0): f''(0) = 1.2325876568...
    hiemenz = make_falkner_skan_bvp(beta=1.0, eta_inf=8.0)
    sol_h = shoot_newton_variational(hiemenz, s0=1.2, n_steps=400, tol=1e-12)
    assert sol_h.converged
    metrics_h = hiemenz.physical_metrics(sol_h.x, sol_h.y)
    assert abs(metrics_h["wall_shear_f2_0"] - 1.23258766) < 1e-6
    comp = compare_against_reference(hiemenz, sol_h)
    assert comp["solve_bvp_max_error"] < 1e-8


def test_troesch_moderate_stiffness_matches_solve_bvp():
    tr = make_troesch_bvp(mu=3.0)
    sol = shoot_newton_variational(tr, s0=0.25, n_steps=300, tol=1e-12)
    assert sol.converged
    comp = compare_against_reference(tr, sol)
    assert comp["solve_bvp_max_error"] < 1e-8
    metrics = tr.physical_metrics(sol.x, sol.y)
    assert metrics["energy_invariant_error"] < 1e-7

