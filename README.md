# Shooting Method-Based Numerical Analysis of Nonlinear Boundary Value Problems in Engineering

A complete, modular Python numerical-analysis framework implementing **Single Shooting** (Secant, Finite-Difference Newton, and Exact Variational Sensitivity Newton with Armijo backtracking) and **Multiple Shooting** (block-sparse sensitivity Jacobian, custom boundary-layer meshes, and parameter continuation) for nonlinear engineering Boundary Value Problems (BVPs).

## Project Structure

```text
maths-shooting-pr/
├── README.md                              # Project overview, setup, and usage
├── EXPLANATION_AND_GUIDE.md               # Deep mathematical guide, parameters, presentation guide & full outputs
├── pyproject.toml                         # Package and pytest configuration
├── requirements.txt                       # Python dependencies
├── src/shooting_bvp/
│   ├── __init__.py                        # Public package exports
│   ├── integrators.py                     # Fixed-step RK4 and adaptive RK45 with blowup detection
│   ├── solvers.py                         # Single shooting: Secant, FD-Newton, Variational Newton
│   ├── multiple_shooting.py               # Multiple shooting with sparse block Jacobian and damping
│   ├── problems.py                        # Four canonical nonlinear engineering BVP models
│   ├── analysis.py                        # Grid convergence, continuation, benchmarks, solve_bvp cross-validation
│   └── plotting.py                        # Publication-quality engineering & convergence visualizations
├── scripts/
│   └── run_all_experiments.py             # End-to-end runner generating tables, figures, JSON, and report
├── tests/
│   ├── test_integrators.py                # RK4 O(h^4) order, RK45 accuracy, blowup handling
│   ├── test_solvers.py                    # Single shooting agreement & 2-parameter vector shooting
│   ├── test_multiple_shooting.py          # Multiple shooting modes, custom nodes, Troesch stabilization
│   └── test_engineering_problems.py       # Validation against exact analytical & scipy.solve_bvp references
└── outputs/
    ├── summary_report.txt                 # Complete tabulated output report
    ├── results.json                       # Machine-readable benchmark outputs
    ├── tables/                            # CSV files for all experiments
    └── figures/                           # Six high-resolution PNG analysis plots
```

## Implemented Engineering Nonlinear BVPs

1. **1D Bratu / Frank–Kamenetskii Thermal Ignition Problem** (`y'' + lambda * exp(y) = 0`) — Chemical & combustion engineering; features an exact closed-form analytical solution, dual solution branches (lower stable / upper unstable), and fold bifurcation at `lambda_c ≈ 3.513830719`.
2. **Convective–Radiative Straight Fin Heat Transfer** (`theta'' - Nc^2 (theta - theta_a) - Nr (theta^4 - theta_s^4) = 0`) — Mechanical/thermal engineering; features quartic radiative nonlinearity, mixed Dirichlet–Neumann boundary conditions, and energy conservation / fin efficiency metrics.
3. **Falkner–Skan Laminar Boundary Layer Flow** (`f''' + f f'' + beta (1 - (f')^2) = 0`) — Fluid/aerospace engineering; 3rd-order nonlinear BVP on a truncated semi-infinite domain `[0, eta_inf]` covering adverse pressure gradients, Blasius flat-plate flow (`beta = 0`), wedge flows, and Hiemenz stagnation flow (`beta = 1`).
4. **Troesch's Plasma Confinement Problem** (`y'' = mu * sinh(mu * y)`) — Plasma physics & electrochemistry; iconic stiff/exponentially sensitive BVP demonstrating **Single Shooting finite-time blowup** versus **Multiple Shooting stabilization**.

## Quick Start

### 1. Install Dependencies

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install -e . --no-build-isolation
```

### 2. Run All Numerical Experiments & Generate Figures/Tables

```bash
python3 scripts/run_all_experiments.py
```

This generates:
- `outputs/summary_report.txt` — complete summary of all numerical experiments
- `outputs/results.json` — machine-readable results
- `outputs/tables/*.csv` — CSV tables for grid convergence, iteration logs, bifurcation, parameter sweeps, and Troesch stiffness benchmarks
- `outputs/figures/*.png` — 6 visualization figures

### 3. Run the Automated Test Suite

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -v -c pyproject.toml tests
```

*(Note: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` prevents conflicts if unrelated global pytest entry-point plugins are installed in the Python environment.)*

## Full Documentation

See **[EXPLANATION_AND_GUIDE.md](EXPLANATION_AND_GUIDE.md)** for:
- Complete mathematical derivation of the Shooting Method (Single & Multiple Shooting, RK4, Variational Sensitivity Equations)
- Comprehensive reference of **all numerical and physical parameters** and their effects
- **"How Can I Explain This?"** guide (intuitive analogy, 30-second & 3-minute explanations, whiteboard walkthrough, and viva/interview Q&A)
- **Detailed output tables, iteration logs, error verification, and embedded visualizations**

