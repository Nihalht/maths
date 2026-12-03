"""Shooting Method-Based Numerical Analysis of Nonlinear BVPs in Engineering."""

from .integrators import IntegrationResult, integrate_ivp, rk45_integrate, rk4_integrate
from .multiple_shooting import solve_multiple_shooting
from .problems import (
    BRATU_LAMBDA_CRIT,
    NonlinearBVP,
    bratu_theta,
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

__all__ = [
    "BRATU_LAMBDA_CRIT",
    "IntegrationResult",
    "NonlinearBVP",
    "ShootingResult",
    "bratu_theta",
    "integrate_ivp",
    "make_bratu_bvp",
    "make_falkner_skan_bvp",
    "make_radiative_fin_bvp",
    "make_troesch_bvp",
    "rk45_integrate",
    "rk4_integrate",
    "shoot_newton_fd",
    "shoot_newton_variational",
    "shoot_secant",
    "solve_multiple_shooting",
]

