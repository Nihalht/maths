# Shooting Method-Based Numerical Analysis of Nonlinear Boundary Value Problems in Engineering

A complete technical reference, mathematical derivation, parameter guide, presentation playbook, and verified experimental output report for this project.

---

## Table of Contents

1. [Introduction: What Is a Nonlinear BVP and Why Do We Need Shooting?](#1-introduction-what-is-a-nonlinear-bvp-and-why-do-we-need-shooting)
2. [How the Shooting Method Works (Step-by-Step)](#2-how-the-shooting-method-works-step-by-step)
   - [2.1 Converting an $n$-th Order ODE to a 1st-Order IVP System](#21-converting-an-n-th-order-ode-to-a-1st-order-ivp-system)
   - [2.2 Defining the Shooting Residual Function $\Phi(s)$](#22-defining-the-shooting-residual-function-phis)
   - [2.3 Numerical ODE Integration (RK4 and Adaptive RK45)](#23-numerical-ode-integration-rk4-and-adaptive-rk45)
   - [2.4 Root-Finding Strategies: Secant, FD-Newton, and Variational Newton](#24-root-finding-strategies-secant-fd-newton-and-variational-newton)
   - [2.5 Damped Line Search (Armijo Backtracking)](#25-damped-line-search-armijo-backtracking)
   - [2.6 Why Single Shooting Fails on Stiff Problems & How Multiple Shooting Fixes It](#26-why-single-shooting-fails-on-stiff-problems--how-multiple-shooting-fixes-it)
3. [What Are the Parameters? (Complete Reference)](#3-what-are-the-parameters-complete-reference)
   - [3.1 Numerical & Algorithmic Parameters](#31-numerical--algorithmic-parameters)
   - [3.2 Engineering & Physical Model Parameters](#32-engineering--physical-model-parameters)
4. [The Four Engineering Nonlinear BVP Models](#4-the-four-engineering-nonlinear-bvp-models)
   - [4.1 Problem 1: 1D Bratu / Frank–Kamenetskii Thermal Ignition](#41-problem-1-1d-bratu--frankkamenetskii-thermal-ignition)
   - [4.2 Problem 2: Convective–Radiative Straight Fin Heat Transfer](#42-problem-2-convectiveradiative-straight-fin-heat-transfer)
   - [4.3 Problem 3: Falkner–Skan Laminar Boundary Layer Flow](#43-problem-3-falknerskan-laminar-boundary-layer-flow)
   - [4.4 Problem 4: Troesch's Stiff Plasma Confinement Problem](#44-problem-4-troeschs-stiff-plasma-confinement-problem)
5. [How Can I Explain This? (Presentation, Viva & Interview Guide)](#5-how-can-i-explain-this-presentation-viva--interview-guide)
   - [5.1 The 30-Second Intuition (The Artillery Analogy)](#51-the-30-second-intuition-the-artillery-analogy)
   - [5.2 The 3-Minute Structured Walkthrough](#52-the-3-minute-structured-walkthrough)
   - [5.3 The 5 Key Equations to Put on a Whiteboard or Slide](#53-the-5-key-equations-to-put-on-a-whiteboard-or-slide)
   - [5.4 Top 10 Viva / Technical Q&A](#54-top-10-viva--technical-qa)
6. [Detailed Experimental Output & Verification Results](#6-detailed-experimental-output--verification-results)
   - [6.1 RK4 Spatial Convergence Verification ($O(h^4)$)](#61-rk4-spatial-convergence-verification-oh4)
   - [6.2 Solver Comparison Across All Engineering BVPs](#62-solver-comparison-across-all-engineering-bvps)
   - [6.3 Iteration-by-Iteration Convergence Log (Bratu $\lambda = 2.0$)](#63-iteration-by-iteration-convergence-log-bratu-lambda--20)
   - [6.4 Bratu Dual-Branch Bifurcation & Critical Thermal Runaway](#64-bratu-dual-branch-bifurcation--critical-thermal-runaway)
   - [6.5 Convective–Radiative Fin Parametric Study](#65-convectiveradiative-fin-parametric-study)
   - [6.6 Falkner–Skan Boundary Layer Regimes & Domain Truncation](#66-falknerskan-boundary-layer-regimes--domain-truncation)
   - [6.7 Troesch Stiffness Benchmark: Single Shooting vs. Multiple Shooting](#67-troesch-stiffness-benchmark-single-shooting-vs-multiple-shooting)

---

## 1. Introduction: What Is a Nonlinear BVP and Why Do We Need Shooting?

In engineering modeling, steady-state conservation laws—heat conduction with thermal radiation, exothermic chemical reaction in a catalyst slab, laminar fluid boundary layers, or plasma pinch equilibrium—typically produce **second- or higher-order nonlinear ordinary differential equations (ODEs)** with conditions specified at **two or more distinct spatial locations** $x = a$ and $x = b$:

$$\mathbf{y}'(x) = \mathbf{f}(x, \mathbf{y}(x)), \qquad x \in [a, b], \qquad \mathbf{g}(\mathbf{y}(a), \mathbf{y}(b)) = \mathbf{0}.$$

Compare an **Initial Value Problem (IVP)** with a **Boundary Value Problem (BVP)**:
- In an **IVP**, *all* components of $\mathbf{y}(a)$ are known at the starting point $x = a$ (for example, both position $y(0)$ and initial slope $y'(0)$). Standard marching integrators such as **Runge–Kutta (RK4/RK45)** can step directly from $a$ to $b$.
- In a **BVP**, the conditions are split across endpoints (for example, $y(0) = 0$ and $y(1) = 0$, or $f(0) = f'(0) = 0$ and $f'(\eta_\infty) = 1$). Because the missing initial conditions (such as the initial slope $y'(0)$ or wall shear $f''(0)$) are **unknown**, you cannot march forward directly.
- Furthermore, because the ODE is **nonlinear** (terms like $e^y$, $\theta^4$, $f f''$, or $\sinh(\mu y)$), linear superposition does *not* hold—meaning you cannot simply take a linear combination of two trial trajectories as in linear shooting, and multiple solutions (or no solutions at all!) can exist.

**The Shooting Method** bridges IVPs and nonlinear root-finding:
1. **Guess** the missing initial condition(s) $\mathbf{s}$ at $x = a$.
2. **Integrate** the resulting IVP numerically from $a$ to $b$.
3. **Measure** how badly the trajectory misses the target boundary condition at $x = b$: $\boldsymbol{\Phi}(\mathbf{s}) = \mathbf{0}$.
4. **Update** $\mathbf{s}$ iteratively using a root-finder (Secant, Finite-Difference Newton, or Variational Newton) until $\|\boldsymbol{\Phi}(\mathbf{s})\| \le \text{tol}$.

---

## 2. How the Shooting Method Works (Step-by-Step)

### 2.1 Converting an $n$-th Order ODE to a 1st-Order IVP System

Every higher-order ODE is rewritten as a coupled first-order system $\mathbf{y}' = \mathbf{f}(x, \mathbf{y}) \in \mathbb{R}^d$ by defining state variables for derivatives:
- **2nd-order ODE** $y'' = \psi(x, y, y')$: set $y_0 = y$, $y_1 = y'$, giving:
  $$\frac{d}{dx}\begin{bmatrix} y_0 \\ y_1 \end{bmatrix} = \begin{bmatrix} y_1 \\ \psi(x, y_0, y_1) \end{bmatrix}, \qquad d = 2.$$
- **3rd-order ODE** $f''' = \psi(\eta, f, f', f'')$ (Falkner–Skan): set $y_0 = f$, $y_1 = f'$, $y_2 = f''$, giving:
  $$\frac{d}{d\eta}\begin{bmatrix} y_0 \\ y_1 \\ y_2 \end{bmatrix} = \begin{bmatrix} y_1 \\ y_2 \\ \psi(\eta, y_0, y_1, y_2) \end{bmatrix}, \qquad d = 3.$$

### 2.2 Defining the Shooting Residual Function $\Phi(s)$

Given known left boundary conditions and $k$ missing initial degrees of freedom $\mathbf{s} \in \mathbb{R}^k$ (implemented by `bvp.initial_state(s)` in [problems.py](file:///Users/nihalht/Downloads/maths-shooting-pr/src/shooting_bvp/problems.py)):
1. Let $\mathbf{y}(x; \mathbf{s})$ denote the IVP solution starting from $\mathbf{y}(a; \mathbf{s}) = \mathbf{y}_0(\mathbf{s})$.
2. Evaluate the discrepancy at $x = b$ (`bvp.terminal_residual(yb, s)`):
   $$\boldsymbol{\Phi}(\mathbf{s}) = \mathbf{h}(\mathbf{y}(b; \mathbf{s})) = \mathbf{0} \in \mathbb{R}^k.$$
   For example:
   - Bratu: $\mathbf{y}_0(s) = [0, s]^T$, residual $\Phi(s) = y_0(1; s)$.
   - Radiative Fin: $\mathbf{y}_0(s) = [1, s]^T$, residual $\Phi(s) = y_1(1; s) = \theta'(1; s)$.
   - Falkner–Skan: $\mathbf{y}_0(s) = [0, 0, s]^T$, residual $\Phi(s) = y_1(\eta_\infty; s) - 1 = f'(\eta_\infty; s) - 1$.
   - Troesch: $\mathbf{y}_0(s) = [0, s]^T$, residual $\Phi(s) = y_0(1; s) - 1$.

Solving the nonlinear BVP is now mathematically equivalent to finding a root $\mathbf{s}^*$ of the nonlinear algebraic equation $\boldsymbol{\Phi}(\mathbf{s}) = \mathbf{0}$.

### 2.3 Numerical ODE Integration (RK4 and Adaptive RK45)

Implemented in [integrators.py](file:///Users/nihalht/Downloads/maths-shooting-pr/src/shooting_bvp/integrators.py):

- **Classical 4th-Order Runge–Kutta (`rk4_integrate`)**: With uniform step $h = (b - a) / N$, each step advances $\mathbf{y}_{i+1}$ from $\mathbf{y}_i$ via four RHS evaluations:
  $$\begin{aligned}
  \mathbf{k}_1 &= \mathbf{f}(x_i, \mathbf{y}_i), \\
  \mathbf{k}_2 &= \mathbf{f}\!\left(x_i + \tfrac{h}{2}, \, \mathbf{y}_i + \tfrac{h}{2}\mathbf{k}_1\right), \\
  \mathbf{k}_3 &= \mathbf{f}\!\left(x_i + \tfrac{h}{2}, \, \mathbf{y}_i + \tfrac{h}{2}\mathbf{k}_2\right), \\
  \mathbf{k}_4 &= \mathbf{f}(x_i + h, \, \mathbf{y}_i + h\mathbf{k}_3), \\
  \mathbf{y}_{i+1} &= \mathbf{y}_i + \frac{h}{6}(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4).
  \end{aligned}$$
  Because RK4 has local truncation error $O(h^5)$ and global error $O(h^4)$, halving $h$ shrinks the global solution error by a factor of $2^4 = 16$. Importantly, fixed-step RK4 evaluates on a deterministic grid, keeping $\boldsymbol{\Phi}(\mathbf{s})$ completely smooth down to IEEE 754 floating-point precision ($\sim 10^{-15}$).
- **Adaptive Dormand–Prince RK45 (`rk45_integrate`)**: Wraps `scipy.integrate.solve_ivp(..., method="RK45")` with error tolerances `rtol` and `atol`. Useful for stiff or sharply localized boundary layers, noting that adaptive step-selection introduces minor trajectory jitter of order $\text{rtol} \cdot \|\mathbf{y}\|_\infty$.
- **Finite-Time Blowup Guarding**: Nonlinear ODEs such as $y'' + \lambda e^y = 0$ or $y'' = \mu\sinh(\mu y)$ can diverge to $\pm\infty$ in finite distance for poor guesses $s$. Both integrators monitor every stage and flag `success=False` whenever values become non-finite or exceed `blowup_bound` (default `1e12`), preventing solver crashes and enabling line-search recovery.

### 2.4 Root-Finding Strategies: Secant, FD-Newton, and Variational Newton

Implemented in [solvers.py](file:///Users/nihalht/Downloads/maths-shooting-pr/src/shooting_bvp/solvers.py):

1. **Secant Method (`shoot_secant`, $k = 1$)**:
   Requires two initial guesses $s_0, s_1$ and approximates the derivative using the previous chord:
   $$s_{m+1} = s_m - \Phi(s_m)\frac{s_m - s_{m-1}}{\Phi(s_m) - \Phi(s_{m-1})}.$$
   - *Pros*: Derivative-free; only 1 IVP solve per iteration.
   - *Cons*: Superlinear convergence of order $p = \frac{1+\sqrt{5}}{2} \approx 1.618$; restricted to 1D shooting ($k=1$); no local slope control on sensitive problems (e.g., fails when $s_1$ enters a blowup zone).

2. **Finite-Difference Newton–Raphson (`shoot_newton_fd`, general $k \ge 1$)**:
   Approximates the $k \times k$ shooting Jacobian column-by-column using forward perturbations $\delta_j = \epsilon_{\text{FD}}\max(1, |s_j|)$:
   $$\left[\mathbf{J}_\Phi(\mathbf{s})\right]_{:, j} \approx \frac{\boldsymbol{\Phi}(\mathbf{s} + \delta_j \mathbf{e}_j) - \boldsymbol{\Phi}(\mathbf{s})}{\delta_j}, \qquad \mathbf{s}_{m+1} = \mathbf{s}_m - \alpha \, \mathbf{J}_\Phi(\mathbf{s}_m)^{-1} \boldsymbol{\Phi}(\mathbf{s}_m).$$
   - *Pros*: Quadratic convergence ($p \approx 2$); works for arbitrary $k \ge 1$ without requiring analytical partial derivatives.
   - *Cons*: Costs $1 + k$ full IVP solves per Newton iteration; sensitive to $\epsilon_{\text{FD}}$ (too large gives truncation error; too small causes round-off cancellation on sensitive ODEs).

3. **Exact Variational / Sensitivity-Equation Newton–Raphson (`shoot_newton_variational`, general $k \ge 1$)**:
   Differentiate the IVP $\frac{d\mathbf{y}}{dx} = \mathbf{f}(x, \mathbf{y})$ directly with respect to the shooting vector $\mathbf{s}$. Defining the sensitivity matrix $\mathbf{Z}(x) = \frac{\partial \mathbf{y}(x; \mathbf{s})}{\partial \mathbf{s}} \in \mathbb{R}^{d \times k}$ and exchanging differentiation order yields a linear matrix ODE called the **variational system**:
   $$\frac{d\mathbf{Z}}{dx} = \mathbf{J}_y(x, \mathbf{y}(x))\,\mathbf{Z}(x), \qquad \mathbf{Z}(a) = \frac{\partial \mathbf{y}_0(\mathbf{s})}{\partial \mathbf{s}}, \qquad \text{where } \mathbf{J}_y = \frac{\partial \mathbf{f}}{\partial \mathbf{y}}.$$
   By integrating the augmented $(d + d \cdot k)$-dimensional state $[\mathbf{y}, \text{vec}(\mathbf{Z})]$ *once* from $a$ to $b$, we obtain the **exact** shooting Jacobian via the chain rule:
   $$\mathbf{J}_\Phi(\mathbf{s}) = \frac{\partial \boldsymbol{\Phi}}{\partial \mathbf{y}(b)} \, \mathbf{Z}(b).$$
   - *Pros*: Quadratic convergence ($p = 2$), zero finite-difference perturbation error, and fewer RHS evaluations than FD-Newton whenever evaluating $\mathbf{J}_y \mathbf{Z}$ costs less than re-integrating $k$ perturbed trajectories (plus exact Jacobian even near sharp layers).

### 2.5 Damped Line Search (Armijo Backtracking)

In nonlinear BVPs, a full Newton step ($\alpha = 1$) from a distant initial guess can overshoot into a finite-time blowup region or diverge. Our Newton driver `_run_newton_shooting` tests trial steps $\mathbf{s}_{\text{trial}} = \mathbf{s} + \alpha \Delta\mathbf{s}$ with $\alpha \in \{1, \tfrac{1}{2}, \tfrac{1}{4}, \dots\}$ until:
1. The ODE integration succeeds without blowup, **and**
2. Either $\|\boldsymbol{\Phi}(\mathbf{s}_{\text{trial}})\|_2 \le (1 - 10^{-4}\alpha)\|\boldsymbol{\Phi}(\mathbf{s})\|_2$ (sufficient decrease) or $\|\boldsymbol{\Phi}(\mathbf{s}_{\text{trial}})\|_2 \le \text{tol}$.

Near the root, $\alpha = 1$ is accepted immediately on the first try, preserving full quadratic $O(\|\mathbf{e}_m\|^2)$ Newton speed.

### 2.6 Why Single Shooting Fails on Stiff Problems & How Multiple Shooting Fixes It

In Single Shooting, a tiny perturbation $\delta s$ in the initial slope grows exponentially across $[a, b]$ at a rate governed by the largest local Jacobian eigenvalue $\lambda_{\max} = \max \text{Re}(\sigma(\mathbf{J}_y))$:
$$\|\delta \mathbf{y}(b)\| \sim e^{\lambda_{\max}(b - a)} \|\delta \mathbf{s}\|.$$

For **Troesch's problem** $y'' = \mu\sinh(\mu y)$, $\mathbf{J}_y = \begin{bmatrix} 0 & 1 \\ \mu^2\cosh(\mu y) & 0 \end{bmatrix}$ has eigenvalue $\lambda_{\max} = \mu\sqrt{\cosh(\mu y)}$. At $\mu = 10$ near $y = 1$, $\lambda_{\max} \approx 1050$, so integrating across $[0, 1]$ amplifies initial-slope perturbations by $\sim e^{O(\mu)} \gg 10^{16}$ (beyond float64 precision) and triggers finite-time poles almost immediately for any guess not already correct to $4+$ digits!

**Multiple Shooting** ([multiple_shooting.py](file:///Users/nihalht/Downloads/maths-shooting-pr/src/shooting_bvp/multiple_shooting.py)) eliminates long-range exponential instability by partitioning $[a, b]$ into $M$ shorter subintervals:
$$a = t_0 < t_1 < \dots < t_M = b.$$
Instead of one unknown at $a$, we introduce nodal state vectors $\mathbf{S}_0, \mathbf{S}_1, \dots, \mathbf{S}_M \in \mathbb{R}^d$ at every grid node and integrate $M$ *independent, short* IVPs over $[t_k, t_{k+1}]$. We enforce two conditions simultaneously:
1. **Interior continuity defects** ($M d$ equations): $\mathbf{y}_k(t_{k+1}; \mathbf{S}_k) - \mathbf{S}_{k+1} = \mathbf{0}$ for $k = 0, \dots, M-1$.
2. **Global boundary conditions** ($d$ equations): $\mathbf{g}(\mathbf{S}_0, \mathbf{S}_M) = \mathbf{0}$.

This yields a structured $(M+1)d \times (M+1)d$ sparse block-bidiagonal linear system at each Newton step:
$$\begin{bmatrix}
\mathbf{Y}_0 & -\mathbf{I}_d & & & \\
& \mathbf{Y}_1 & -\mathbf{I}_d & & \\
& & \ddots & \ddots & \\
& & & \mathbf{Y}_{M-1} & -\mathbf{I}_d \\
\mathbf{G}_a & \mathbf{0} & \dots & \mathbf{0} & \mathbf{G}_b
\end{bmatrix}
\begin{bmatrix} \Delta\mathbf{S}_0 \\ \Delta\mathbf{S}_1 \\ \vdots \\ \Delta\mathbf{S}_{M-1} \\ \Delta\mathbf{S}_M \end{bmatrix}
= -\mathbf{F}(\mathbf{S}),$$
where $\mathbf{Y}_k = \frac{\partial \mathbf{y}_k(t_{k+1}; \mathbf{S}_k)}{\partial \mathbf{S}_k} \in \mathbb{R}^{d \times d}$ only integrates sensitivity over the short width $\Delta t_k = t_{k+1} - t_k$, slashing condition growth from $e^{\lambda_{\max}(b-a)}$ down to $e^{\lambda_{\max}\Delta t_k}$! Combining Multiple Shooting with **boundary-layer node clustering** (`node_times`) and **parameter continuation** solves even extreme cases like Troesch $\mu = 10.0$ cleanly.

---

## 3. What Are the Parameters? (Complete Reference)

### 3.1 Numerical & Algorithmic Parameters

| Parameter | Code Name | Default / Typical Value | Role & Mathematical Meaning | Effect of Changing It |
| :--- | :--- | :--- | :--- | :--- |
| **Initial guess(es)** | `s0`, `s1` | Problem-dependent | Trial initial shooting parameter(s), e.g., $y'(0)$ or $f''(0)$. (`s1` is second guess for Secant.) | Determines convergence basin, iteration count, and *which solution branch* is found when multiple roots exist (e.g., Bratu lower vs. upper branch). Too poor a guess can cause finite-time ODE blowup. |
| **ODE Integrator** | `integrator` | `"rk4"` (or `"rk45"`) | Numerical IVP solver (`rk4_integrate` fixed-step or `rk45_integrate` adaptive Dormand–Prince). | `"rk4"` gives deterministic grid points, exact $O(h^4)$ convergence, and smooth residuals to $10^{-15}$. `"rk45"` adapts step size automatically near sharp layers, though adaptive step-jitter limits residual floors to $\sim \text{rtol} \cdot \|\mathbf{y}\|_\infty$. |
| **Step count / step size** | `n_steps`, $h$ | `200`–`400` ($h = \frac{b-a}{N}$) | Number of uniform RK4 steps over `[a, b]`. | Increasing `n_steps` reduces global spatial error as $O(h^4)$ (factor of $16\times$ per doubling), at linear $O(N)$ runtime cost. |
| **Subinterval count** | `n_subintervals` ($M$) | `10`–`40` | Number of shooting segments in Multiple Shooting (`node_times` splits `[a, b]` into $M$ subintervals). | Larger $M$ shrinks subinterval length $\Delta t = (b-a)/M$, exponentially suppressing error growth $e^{\lambda_{\max}\Delta t}$ on stiff BVPs, while expanding the sparse Newton system to $(M+1)d$ unknowns. |
| **Subinterval steps** | `steps_per_subinterval` | `20`–`40` | RK4 steps inside each Multiple Shooting subinterval $[t_k, t_{k+1}]$. | Controls local spatial integration accuracy within each segment (total grid points $= M \cdot \text{steps\_per\_subinterval} + 1$). |
| **Node distribution** | `node_times` | `None` (uniform) | Optional custom 1D array of strictly increasing shooting nodes $t_0 < \dots < t_M$. | Clustering nodes inside steep boundary layers (e.g., $x \in [0.85, 1.0]$ for Troesch) dramatically lowers conditioning without wasting subintervals in flat regions. |
| **Initial profile guess** | `initial_guess` | `bvp.default_guess(t_nodes)` | Matrix of shape `(M+1, d)` providing starting states $\mathbf{S}_k^{(0)}$ at all Multiple Shooting nodes. | Keeps intermediate trajectories bounded inside nonlinear basins; e.g., `zeros` starts Troesch cleanly on its exact Helmholtz linearization without subinterval blowup. |
| **Jacobian mode** | `jacobian_mode` | `"variational"` (or `"fd"`) | How sensitivity matrices $\mathbf{J}_\Phi$ or $\mathbf{Y}_k$ are computed. | `"variational"` integrates exact sensitivity ODEs (no perturbation error, fewer evaluations). `"fd"` perturbs each coordinate by `fd_eps` (requires no analytical $\mathbf{J}_y$). |
| **FD perturbation** | `fd_eps` ($\epsilon_{\text{FD}}$) | `1e-7` | Relative finite-difference step $\delta_j = \epsilon_{\text{FD}}\max(1,|s_j|)$ for FD-Newton. | Balances truncation error $O(\epsilon_{\text{FD}})$ against floating-point cancellation $O(\epsilon_{\text{mach}}/\epsilon_{\text{FD}})$; $\approx \sqrt{\epsilon_{\text{mach}}} \sim 10^{-7}$ is near-optimal for float64. |
| **Residual tolerance** | `tol` | `1e-10` | Stopping threshold $\|\boldsymbol{\Phi}\|_2 \le \text{tol}$ (or $\|\mathbf{F}(\mathbf{S})\|_2 \le \text{tol}$). | Tighter `tol` enforces better boundary matching, though it cannot improve spatial ODE discretization error $O(h^4)$ without also increasing `n_steps`. |
| **Max iterations** | `max_iter` | `40`–`50` | Maximum allowed root-finding Newton/Secant steps. | Prevents infinite loops on non-existent solutions (e.g., supercritical Bratu $\lambda > \lambda_c$) or stalled runs. |
| **Damping & backtracks** | `damped`, `max_backtracks` | `True`, `12`–`15` | Enables Armijo backtracking $\alpha = 1, \tfrac{1}{2}, \dots, 2^{-\text{max\_backtracks}}$. | Prevents Newton steps from jumping into finite-time ODE blowup; `damped=False` forces pure $\alpha=1$ steps. |
| **Blowup threshold** | `blowup_bound` | `1e12` | Infinity-norm ceiling $\|\mathbf{y}\|_\infty \le \text{blowup\_bound}$ during IVP marching. | Stops diverging trajectories immediately and cleanly signals line-search backtracking before numerical overflow corrupts state. |
| **Adaptive tolerances** | `rtol`, `atol` | `1e-11`, `1e-13` | Relative and absolute error tolerances for `rk45_integrate`. | Tighter values allow tighter Newton `tol` in `rk45` mode at the cost of more adaptive steps. |
| **Far-field truncation** | `eta_inf` ($\eta_\infty$) | `8.0` | Finite upper boundary replacing $\eta \to \infty$ in boundary-layer problems. | Too small ($\eta_\infty \le 4$) distorts wall shear $f''(0)$; too large ($\eta_\infty \ge 15$) increases single-shooting sensitivity. For Blasius, $\eta_\infty = 8$ gives $> 10$-digit convergence. |

### 3.2 Engineering & Physical Model Parameters

| Problem | Parameter | Symbol | Default | Physical Meaning & Engineering Significance |
| :--- | :--- | :---: | :---: | :--- |
| **Bratu Thermal Ignition** | Frank–Kamenetskii parameter | $\lambda$ | `2.0` | Ratio of exothermic heat-generation rate to conductive heat removal. Two steady branches exist for $0 < \lambda < \lambda_c \approx 3.513830719$; for $\lambda > \lambda_c$, thermal explosion (runaway) occurs and **no steady solution exists**. |
| **Radiative–Convective Fin** | Convective fin parameter | $N_c$ | `1.5` | $N_c^2 = \frac{h P L^2}{k A_c}$: dimensionless strength of surface convection relative to axial conduction along the fin. Larger $N_c$ lowers tip temperature and fin efficiency $\eta_f$ while increasing base heat removal. |
| **Radiative–Convective Fin** | Radiation–conduction number | $N_r$ | `0.8` | $N_r = \frac{\varepsilon \sigma P L^2 T_b^3}{k A_c}$: strength of $T^4$ thermal radiation relative to conduction. At $N_r = 0$, the equation reduces to the classical linear hyperbolic fin. |
| **Radiative–Convective Fin** | Dimensionless ambient & sink temps | $\theta_a, \theta_s$ | `0.3, 0.3` | Ratios $T_a / T_b$ (fluid temperature) and $T_s / T_b$ (radiative surroundings temperature) normalized by base temperature $T_b$. |
| **Falkner–Skan Boundary Layer** | Hartree pressure-gradient parameter | $\beta$ | `0.0` | Related to wedge angle $\pi\beta$ and external power-law velocity $U_e(x) \propto x^m$ via $\beta = \frac{2m}{m+1}$. $\beta > 0$: accelerating/favorable flow ($\beta = 1.0$ = 2D Hiemenz stagnation); $\beta = 0$: Blasius flat plate; $\beta < 0$: decelerating/adverse flow approaching boundary-layer separation at $\beta_c \approx -0.198838$. |
| **Troesch Plasma Problem** | Pinch / stiffness parameter | $\mu$ | `5.0` | Dimensionless plasma confinement strength. Controls thickness $O(1/\mu)$ of the sharp boundary layer at $x=1$ and drives exponential shooting sensitivity $\sim e^{\mu}$ (extreme stiffness by $\mu = 10$). |

---

## 4. The Four Engineering Nonlinear BVP Models

### 4.1 Problem 1: 1D Bratu / Frank–Kamenetskii Thermal Ignition

- **Domain & ODE**:
  $$y''(x) + \lambda e^{y(x)} = 0, \qquad x \in [0, 1], \qquad y(0) = 0, \quad y(1) = 0.$$
- **1st-Order State & Variational Jacobian** ($d = 2, k = 1$):
  $$\mathbf{y} = \begin{bmatrix} y \\ y' \end{bmatrix}, \qquad \mathbf{f}(x, \mathbf{y}) = \begin{bmatrix} y_1 \\ -\lambda e^{y_0} \end{bmatrix}, \qquad \mathbf{J}_y = \begin{bmatrix} 0 & 1 \\ -\lambda e^{y_0} & 0 \end{bmatrix}, \qquad \mathbf{y}_0(s) = \begin{bmatrix} 0 \\ s \end{bmatrix}.$$
- **Exact Analytical Solution (Used as Ground Truth)**:
  $$y(x) = -2 \ln\!\left(\frac{\cosh((x - \tfrac{1}{2})\theta/2)}{\cosh(\theta/4)}\right), \qquad \text{where } \theta = \sqrt{2\lambda}\cosh\!\left(\frac{\theta}{4}\right).$$
  The fold bifurcation occurs when $\frac{\theta_c}{4}\tanh(\frac{\theta_c}{4}) = 1$, giving $\theta_c \approx 4.798714561$ and $\lambda_c \approx 3.513830719125162$. For $0 < \lambda < \lambda_c$, solving $\theta = \sqrt{2\lambda}\cosh(\theta/4)$ produces two roots: a **lower (physically stable)** branch and an **upper (physically unstable)** branch.

### 4.2 Problem 2: Convective–Radiative Straight Fin Heat Transfer

- **Domain & ODE** ($X = x/L \in [0, 1]$, $\theta = T/T_b$):
  $$\theta''(X) - N_c^2(\theta - \theta_a) - N_r(\theta^4 - \theta_s^4) = 0, \qquad \theta(0) = 1, \quad \theta'(1) = 0.$$
- **1st-Order State & Variational Jacobian** ($d = 2, k = 1$):
  $$\mathbf{f}(X, \mathbf{y}) = \begin{bmatrix} y_1 \\ N_c^2(y_0 - \theta_a) + N_r(y_0^4 - \theta_s^4) \end{bmatrix}, \qquad \mathbf{J}_y = \begin{bmatrix} 0 & 1 \\ N_c^2 + 4 N_r y_0^3 & 0 \end{bmatrix}, \qquad \Phi(s) = y_1(1; s).$$
- **Engineering Metrics & Conservation Check**:
  - Tip temperature: $\theta(1)$
  - Dimensionless base heat flux: $q^* = -\theta'(0)$
  - Energy balance check: $-\theta'(0)$ must equal $\int_0^1 [N_c^2(\theta - \theta_a) + N_r(\theta^4 - \theta_s^4)]\, dX$
  - Fin efficiency: $\eta_f = \frac{-\theta'(0)}{N_c^2(1 - \theta_a) + N_r(1 - \theta_s^4)}$

### 4.3 Problem 3: Falkner–Skan Laminar Boundary Layer Flow

- **Domain & 3rd-Order ODE** ($\eta \in [0, \eta_\infty]$):
  $$f'''(\eta) + f(\eta)f''(\eta) + \beta\left(1 - [f'(\eta)]^2\right) = 0, \qquad f(0) = 0, \quad f'(0) = 0, \quad f'(\eta_\infty) = 1.$$
  *(Note on Blasius scaling at $\beta = 0$: This equation uses the Hartree similarity scaling $f''' + f f'' = 0$, giving $f''(0) \approx 0.469600$, which relates to Blasius's classical $F''' + \tfrac{1}{2} F F'' = 0$ via $F''(0) = f''(0)/\sqrt{2} \approx 0.33205734$.)*
- **1st-Order State & Variational Jacobian** ($d = 3, k = 1$):
  $$\mathbf{f}(\eta, \mathbf{y}) = \begin{bmatrix} y_1 \\ y_2 \\ -y_0 y_2 - \beta(1 - y_1^2) \end{bmatrix}, \qquad \mathbf{J}_y = \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ -y_2 & 2\beta y_1 & -y_0 \end{bmatrix}, \qquad \mathbf{y}_0(s) = \begin{bmatrix} 0 \\ 0 \\ s \end{bmatrix}.$$
- **Aerodynamic Metrics**:
  - Wall shear stress parameter: $f''(0)$
  - Displacement thickness: $\delta^* = \int_0^{\eta_\infty} (1 - f'(\eta))\, d\eta$
  - Momentum thickness: $\theta_m = \int_0^{\eta_\infty} f'(\eta)(1 - f'(\eta))\, d\eta$
  - Shape factor: $H = \delta^* / \theta_m$ (independent of $\sqrt{2}$ scaling; $\approx 2.591$ for Blasius)

### 4.4 Problem 4: Troesch's Stiff Plasma Confinement Problem

- **Domain & ODE**:
  $$y''(x) = \mu\sinh(\mu y(x)), \qquad x \in [0, 1], \qquad y(0) = 0, \quad y(1) = 1.$$
- **1st-Order State & Variational Jacobian** ($d = 2, k = 1$):
  $$\mathbf{f}(x, \mathbf{y}) = \begin{bmatrix} y_1 \\ \mu\sinh(\mu y_0) \end{bmatrix}, \qquad \mathbf{J}_y = \begin{bmatrix} 0 & 1 \\ \mu^2\cosh(\mu y_0) & 0 \end{bmatrix}.$$
- **Exact First-Integral Energy Invariant (Verification Check)**:
  Multiplying $y'' = \mu\sinh(\mu y)$ by $y'$ and integrating from $0$ to $1$ yields the exact invariant:
  $$y'(1) = \sqrt{2(\cosh(\mu) - 1) + [y'(0)]^2}.$$
  At $\mu = 10$, this requires $y'(1) \approx 148.406421$ from a tiny initial slope $y'(0) \approx 0.000358338$, creating extreme sensitivity that breaks Single Shooting and showcases Multiple Shooting + clustered nodes.

---

## 5. How Can I Explain This? (Presentation, Viva & Interview Guide)

Whether you are presenting this in a viva, seminar, project defense, or technical interview, use the layered structure below.

### 5.1 The 30-Second Intuition (The Artillery Analogy)

> "Imagine trying to hit a target 1 km away with a cannon. You know where the cannon sits ($y(a)$) and where the target sits ($y(b)$), and physics (gravity, air drag—the nonlinear ODE) dictates the trajectory once launched. What you *don't* know is the exact **launch angle** ($s = y'(a)$). So you pick an initial angle $s_0$, fire a test shot (integrate the IVP from $a$ to $b$), see how many meters short or long you landed (the terminal residual $\Phi(s)$), and adjust your angle systematically using Newton's method or the Secant method until the trajectory hits the target within tolerance. That is literally why it is called the **Shooting Method**."

### 5.2 The 3-Minute Structured Walkthrough

1. **The Problem (30 sec)**: Real engineering systems—exothermic chemical reactors, radiating cooling fins, aerodynamic boundary layers, and plasma pinch tubes—give nonlinear boundary value problems where conditions are split at two ends ($x=a$ and $x=b$), so standard time/space marching (RK4) cannot start immediately.
2. **Core Mechanism (60 sec)**: Convert the $n$-th order ODE to a first-order system, turn the missing left condition into a search parameter $s$, and define the boundary miss $\Phi(s)$. Compare three ways to update $s$: **Secant** (derivative-free, order $\approx 1.618$), **Finite-Difference Newton** (order $2$, requires $k+1$ trajectories per step), and **Variational Sensitivity Newton** (order $2$, integrates an exact linear sensitivity equation $\mathbf{Z}' = \mathbf{J}_y \mathbf{Z}$ alongside the state to get the exact Jacobian in one shot).
3. **Validation & Engineering Insight (45 sec)**: Show how RK4 matches the exact analytical $O(h^4)$ slope on Bratu's problem down to $6 \times 10^{-13}$ error, captures *both* lower and upper bifurcation branches up to $\lambda_c \approx 3.5138$, enforces energy conservation on a radiating fin, and recovers classic Blasius ($0.332057$) and Hiemenz ($1.232588$) wall-shear benchmarks.
4. **The Stiffness Challenge & Multiple Shooting (45 sec)**: Explain *why* Single Shooting breaks down on stiff BVPs like Troesch's problem ($\mu \ge 5$): small slope perturbations blow up exponentially as $e^{\mu}$ before reaching $x=1$. **Multiple Shooting** splits $[a, b]$ into $M$ subintervals, solves all subintervals concurrently while enforcing continuity at interior nodes, and succeeds cleanly even at $\mu = 10$ where Single Shooting blows up at $x = 0.28$.

### 5.3 The 5 Key Equations to Put on a Whiteboard or Slide

1. **BVP $\to$ IVP + Residual**:
   $$\mathbf{y}' = \mathbf{f}(x, \mathbf{y}), \quad \mathbf{y}(a) = \mathbf{y}_0(\mathbf{s}), \qquad \text{solve } \boldsymbol{\Phi}(\mathbf{s}) = \mathbf{h}(\mathbf{y}(b; \mathbf{s})) = \mathbf{0}.$$
2. **Damped Newton Update**:
   $$\mathbf{s}_{m+1} = \mathbf{s}_m - \alpha \, \mathbf{J}_\Phi(\mathbf{s}_m)^{-1} \boldsymbol{\Phi}(\mathbf{s}_m).$$
3. **Variational Sensitivity ODE (Exact Jacobian)**:
   $$\mathbf{Z}' = \mathbf{J}_y(x, \mathbf{y})\,\mathbf{Z}, \qquad \mathbf{Z}(a) = \frac{\partial \mathbf{y}_0}{\partial \mathbf{s}}, \qquad \mathbf{J}_\Phi = \frac{\partial \boldsymbol{\Phi}}{\partial \mathbf{y}(b)}\mathbf{Z}(b).$$
4. **Multiple Shooting Defect Vector**:
   $$\mathbf{F}_k(\mathbf{S}) = \mathbf{y}_k(t_{k+1}; \mathbf{S}_k) - \mathbf{S}_{k+1} = \mathbf{0} \; (k = 0 \dots M-1), \qquad \mathbf{F}_M(\mathbf{S}) = \mathbf{g}(\mathbf{S}_0, \mathbf{S}_M) = \mathbf{0}.$$
5. **RK4 Spatial Scaling**:
   $$\|y_h - y_{\text{exact}}\|_\infty = O(h^4) \quad \text{(halving } h \text{ reduces error by } 16\times\text{)}.$$

### 5.4 Top 10 Viva / Technical Q&A

1. **Q: Why can't we solve a BVP by just running RK4 once?**
   *A:* RK4 requires all initial conditions at $x=a$. A BVP gives part of the conditions at $x=a$ and part at $x=b$, leaving the starting slope(s) unknown.
2. **Q: Why can't we use Linear Shooting (superposition of two solutions) here?**
   *A:* In a *nonlinear* BVP (terms like $e^y$, $\theta^4$, $ff''$, $\sinh(\mu y)$), a linear combination of two solutions does not satisfy the ODE. We must use nonlinear root-finding (Secant or Newton).
3. **Q: Why is Variational Newton better than Finite-Difference Newton?**
   *A:* FD-Newton perturbs $s$ by $\epsilon_{\text{FD}}$, introducing truncation vs. round-off error trade-offs and requiring $1 + k$ full ODE runs per step. Variational Newton integrates $\mathbf{Z}' = \mathbf{J}_y \mathbf{Z}$ directly, yielding the exact sensitivity matrix with zero perturbation tuning.
4. **Q: Why does Secant have order $\approx 1.618$ while Newton has order $\approx 2.0$?**
   *A:* Newton uses the exact instantaneous tangent slope $\Phi'(s_m)$, squaring errors each step ($e_{m+1} \propto e_m^2$). Secant approximates the derivative using the previous secant chord ($\Phi(s_m)$ and $\Phi(s_{m-1})$), yielding golden-ratio superlinear convergence $p = (1+\sqrt{5})/2 \approx 1.618$.
5. **Q: What happens in Bratu's problem when you change $s_0$, or push $\lambda > 3.51383$?**
   *A:* The shooting residual curve $\Phi(s)$ crosses zero twice for $0 < \lambda < \lambda_c$—starting near $s_0 = 0.5$ finds the lower branch ($y'(0) = 1.2482$ at $\lambda=2$), while starting near $s_0 = 9.0$ finds the upper branch ($y'(0) = 8.2688$). Above $\lambda_c \approx 3.51383$, $\Phi(s)$ never reaches zero: physically, heat generation outpaces conduction (thermal explosion) and no steady solution exists.
6. **Q: Why did Single Shooting blow up on Troesch ($\mu = 5, 10$) even though the true solution stays in $[0, 1]$?**
   *A:* Because $y'' = \mu\sinh(\mu y)$ amplifies tiny slope errors exponentially as $e^{\mu x}$ and admits finite-time poles when $y'(0)$ slightly exceeds the true value ($0.04575$ at $\mu=5$; $0.000358$ at $\mu=10$).
7. **Q: How does Multiple Shooting solve Troesch when Single Shooting fails?**
   *A:* By chopping $[0, 1]$ into $M$ short subintervals, error amplification over each segment drops from $e^{\mu}$ to $e^{\mu/M}$, keeping trajectories bounded while Newton simultaneously eliminates interior jumps and boundary defects.
8. **Q: Why did Multiple Shooting need clustered nodes and continuation at $\mu = 10$?**
   *A:* At $\mu = 10$ near $x=1$, the local Jacobian eigenvalue is $\lambda_{\max} \approx 1050$, so even a uniform $M=20$ subinterval ($\Delta x = 0.05$) has $e^{1050 \times 0.05} \approx 10^{22}$ growth. Clustering subintervals inside $[0.85, 1.0]$ and marching $\mu$ via continuation keeps $\lambda_{\max}\Delta x$ well-conditioned.
9. **Q: How do you handle $x \to \infty$ in the Falkner–Skan fluid boundary layer?**
   *A:* Truncate $[0, \infty)$ to $[0, \eta_\infty]$ and verify $\eta_\infty$-independence. As shown in Table 6B, $f''(0)/\sqrt{2}$ stabilizes to $0.332057$ by $\eta_\infty = 8.0$ (with $f''(8) = 3.37 \times 10^{-11}$).
10. **Q: How do you prove your numerical solutions are actually correct?**
    *A:* Four independent checks: (i) exact analytical error $O(h^4)$ on Bratu, (ii) independent collocation solver cross-check via `scipy.integrate.solve_bvp`, (iii) physical conservation laws (radiative fin energy balance and Troesch's exact first-integral invariant), and (iv) published benchmarks (Blasius $0.332057$, Hiemenz $1.232588$, Bratu $\lambda_c = 3.513831$).

---

## 6. Detailed Experimental Output & Verification Results

All outputs below were generated directly by `python3 scripts/run_all_experiments.py` and persisted under `outputs/`.

### 6.1 RK4 Spatial Convergence Verification ($O(h^4)$)

Evaluated on **Bratu ($\lambda = 2.0$, lower branch)** using Variational Newton shooting (`tol = 1e-13`) against the exact analytical solution ($y'(0)_{\text{exact}} = 1.248217597...$):

| Steps ($N$) | Step Size ($h = 1/N$) | Computed Slope $y'(0)$ | Slope Error | Max State Error $\|y_h - y_{\text{exact}}\|_\infty$ | Empirical Order ($\log_2(e_h / e_{h/2})$) | Newton Iters |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 16 | 0.062500 | 1.248217 | $9.42 \times 10^{-7}$ | $6.25 \times 10^{-7}$ | — | 4 |
| 32 | 0.031250 | 1.248217 | $6.24 \times 10^{-8}$ | $3.91 \times 10^{-8}$ | **3.9976** | 4 |
| 64 | 0.015625 | 1.248218 | $4.01 \times 10^{-9}$ | $2.45 \times 10^{-9}$ | **3.9994** | 4 |
| 128 | 0.007812 | 1.248218 | $2.54 \times 10^{-10}$ | $1.53 \times 10^{-10}$ | **3.9999** | 4 |
| 256 | 0.003906 | 1.248218 | $1.60 \times 10^{-11}$ | $9.55 \times 10^{-12}$ | **4.0000** | 4 |
| 512 | 0.001953 | 1.248218 | $1.00 \times 10^{-12}$ | $5.98 \times 10^{-13}$ | **3.9985** | 4 |

Every grid doubling cuts the error cleanly by $\approx 16\times$ (empirical order $\approx 4.000$), reaching $5.98 \times 10^{-13}$ accuracy at $N = 512$.

![Convergence Analysis](outputs/figures/06_convergence_analysis.png)

### 6.2 Solver Comparison Across All Engineering BVPs

| Problem | Method | Converged | Iters | ODE Evals | Final Residual | Found Initial Unknown | Order $p$ | Max Diff vs `solve_bvp` | Exact Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bratu ($\lambda=2.0$)** | Single Shooting (Secant) | Yes | 5 | 4,800 | $5.49 \times 10^{-11}$ | 1.248218 | 1.572 | $5.49 \times 10^{-11}$ | $5.49 \times 10^{-11}$ |
| ($s_0=0.5, s_1=1.5$) | Single Shooting (FD-Newton) | Yes | 4 | 9,600 | $8.43 \times 10^{-16}$ | 1.248218 | 1.994 | $2.56 \times 10^{-11}$ | $2.56 \times 10^{-11}$ |
| | Single Shooting (Variational) | Yes | 4 | 6,400 | $4.70 \times 10^{-16}$ | 1.248218 | 1.994 | $2.56 \times 10^{-11}$ | $2.56 \times 10^{-11}$ |
| | Multiple Shooting ($M=20$) | Yes | 3 | 4,800 | $5.09 \times 10^{-12}$ | 1.248218 | 2.002 | $3.01 \times 10^{-11}$ | $3.01 \times 10^{-11}$ |
| **Radiative Fin** | Single Shooting (Secant) | Yes | 6 | 5,600 | $3.96 \times 10^{-12}$ | -1.113284 | 1.568 | $2.49 \times 10^{-11}$ | — |
| ($N_c=1.5, N_r=0.8$) | Single Shooting (FD-Newton) | Yes | 5 | 12,000 | $4.86 \times 10^{-13}$ | -1.113284 | 1.981 | $2.33 \times 10^{-11}$ | — |
| | Single Shooting (Variational) | Yes | 5 | 8,000 | $4.23 \times 10^{-13}$ | -1.113284 | 1.999 | $2.33 \times 10^{-11}$ | — |
| | Multiple Shooting ($M=20$) | Yes | 3 | 4,800 | $5.48 \times 10^{-11}$ | -1.113284 | 1.994 | $8.76 \times 10^{-11}$ | — |
| **Falkner–Skan Blasius** | Single Shooting (Secant) | Yes | 6 | 11,200 | $2.66 \times 10^{-15}$ | 0.469600 | 1.728 | $6.30 \times 10^{-10}$ | — |
| ($\beta=0, \eta_\infty=8$) | Single Shooting (FD-Newton) | Yes | 4 | 19,200 | $8.88 \times 10^{-16}$ | 0.469600 | 2.001 | $6.30 \times 10^{-10}$ | — |
| | Single Shooting (Variational) | Yes | 4 | 12,800 | $6.66 \times 10^{-16}$ | 0.469600 | 2.001 | $6.30 \times 10^{-10}$ | — |
| | Multiple Shooting ($M=20$) | Yes | 3 | 9,600 | $4.40 \times 10^{-13}$ | 0.469600 | 2.060 | $6.31 \times 10^{-10}$ | — |
| **Troesch ($\mu=3.0$)** | Single Shooting (Secant) | **No** | 1 | 2,323 | $\infty$ (blew up at $x=0.933$) | — | — | — | — |
| ($s_0=0.1, s_1=0.5$) | Single Shooting (FD-Newton) | Yes | 5 | 18,000 | $6.66 \times 10^{-16}$ | 0.255604 | 1.999 | $8.55 \times 10^{-10}$ | — |
| | Single Shooting (Variational) | Yes | 5 | 12,000 | $6.66 \times 10^{-16}$ | 0.255604 | 2.000 | $8.55 \times 10^{-10}$ | — |
| | Multiple Shooting ($M=20$) | Yes | 6 | 16,800 | $1.65 \times 10^{-15}$ | 0.255604 | 1.287 | $8.55 \times 10^{-10}$ | — |
| **Troesch Stiff ($\mu=5.0$)** | Single Shooting (Secant) | **No** | 0 | 1,406 | $\infty$ (blew up at $x=0.878$) | — | — | — | — |
| ($s_0=0.1, s_1=0.5$) | Single Shooting (FD-Newton) | **No** | 0 | 1,406 | $\infty$ (blew up at $x=0.878$) | — | — | — | — |
| | Single Shooting (Variational) | **No** | 0 | 1,404 | $\infty$ (blew up at $x=0.875$) | — | — | — | — |
| | **Multiple Shooting ($M=20$)** | **Yes** | **10** | **48,000** | **$4.29 \times 10^{-15}$** | **0.045750** | — | **$7.10 \times 10^{-8}$** | — |

Key observations:
- **Variational Newton** consistently cuts ODE evaluations by **33%** relative to FD-Newton on 1-parameter problems (e.g., 6,400 vs. 9,600 on Bratu; 12,800 vs. 19,200 on Falkner–Skan) while achieving machine-precision residuals ($10^{-16}$).
- On **Troesch ($\mu = 5.0$)**, every single-shooting variant fails immediately on the initial guess due to finite-time blowup near $x = 0.875$, whereas Multiple Shooting converges cleanly to $4.29 \times 10^{-15}$.

### 6.3 Iteration-by-Iteration Convergence Log (Bratu $\lambda = 2.0$)

Starting from $s_0 = 0.5$ (and $s_1 = 1.5$ for Secant):

| Method | Iter $k$ | Guess $s_k$ | Residual $\|\Phi_k\|$ | Step $\|\Delta s\|$ | Evals | Empirical Order $p_k$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Secant** | 0 | 0.500000 | $4.99 \times 10^{-1}$ | 0.00 | 800 | — |
| | 1 | 1.500000 | $1.51 \times 10^{-1}$ | 1.00 | 1,600 | — |
| | 2 | 1.267629 | $1.20 \times 10^{-2}$ | $2.32 \times 10^{-1}$ | 2,400 | 2.121 |
| | 3 | 1.247626 | $3.66 \times 10^{-4}$ | $2.00 \times 10^{-2}$ | 3,200 | 1.376 |
| | 4 | 1.248219 | $8.13 \times 10^{-7}$ | $5.93 \times 10^{-4}$ | 4,000 | 1.751 |
| | 5 | 1.248218 | $5.49 \times 10^{-11}$ | $1.32 \times 10^{-6}$ | 4,800 | **1.572** |
| **Variational Newton** | 0 | 0.500000 | $4.99 \times 10^{-1}$ | 0.00 | 800 | — |
| | 1 | 1.201072 | $2.93 \times 10^{-2}$ | $7.01 \times 10^{-1}$ | 2,400 | — |
| | 2 | 1.247969 | $1.54 \times 10^{-4}$ | $4.69 \times 10^{-2}$ | 4,000 | 1.852 |
| | 3 | 1.248218 | $4.35 \times 10^{-9}$ | $2.48 \times 10^{-4}$ | 5,600 | **1.994** |
| | 4 | 1.248218 | $4.70 \times 10^{-16}$ | $7.04 \times 10^{-9}$ | 6,400 | — |
| **Multiple Shooting ($M=20$)** | 0 | — | $2.63 \times 10^{-1}$ | 0.00 | 800 | — |
| | 1 | — | $6.60 \times 10^{-3}$ | 2.24 | 2,400 | — |
| | 2 | — | $6.08 \times 10^{-6}$ | $6.17 \times 10^{-2}$ | 4,000 | 1.896 |
| | 3 | — | $5.09 \times 10^{-12}$ | $5.62 \times 10^{-5}$ | 4,800 | **2.002** |

![Shooting Concept on Bratu](outputs/figures/01_shooting_concept_bratu.png)

### 6.4 Bratu Dual-Branch Bifurcation & Critical Thermal Runaway

Critical limit: $\lambda_c = 3.513830719$.

| $\lambda$ | Lower $y'(0)$ | Lower $y_{\max}$ | Lower Exact Err | Upper $y'(0)$ | Upper $y_{\max}$ | Upper Exact Err |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.5 | 0.261277 | 0.066037 | $7.14 \times 10^{-14}$ | 12.999834 | 5.135773 | $1.48 \times 10^{-8}$ |
| 1.0 | 0.549353 | 0.140539 | $7.22 \times 10^{-13}$ | 10.846899 | 4.091467 | $7.61 \times 10^{-9}$ |
| 1.5 | 0.873235 | 0.226482 | $3.69 \times 10^{-12}$ | 9.423851 | 3.421098 | $4.78 \times 10^{-9}$ |
| 2.0 | 1.248218 | 0.328952 | $1.05 \times 10^{-11}$ | 8.268763 | 2.895531 | $3.29 \times 10^{-9}$ |
| 2.5 | 1.704359 | 0.458037 | $3.22 \times 10^{-11}$ | 7.209285 | 2.433153 | $2.43 \times 10^{-9}$ |
| 3.0 | 2.319602 | 0.640147 | $1.12 \times 10^{-10}$ | 6.103381 | 1.975267 | $1.99 \times 10^{-9}$ |
| 3.3 | 2.885619 | 0.816089 | $3.34 \times 10^{-10}$ | 5.282038 | 1.653887 | $1.99 \times 10^{-9}$ |
| 3.5 | 3.703967 | 1.085159 | $2.71 \times 10^{-9}$ | 4.306551 | 1.294585 | $4.24 \times 10^{-9}$ |

- **Supercritical check ($\lambda = 3.6 > \lambda_c$)**: Solver correctly fails to converge (`residual_norm = 0.0486`, `"Line search failed to find an admissible non-blowing step."`), confirming thermal runaway where no steady solution exists.

![Bratu Bifurcation](outputs/figures/02_bratu_bifurcation.png)

### 6.5 Convective–Radiative Fin Parametric Study

Fixed parameters: $N_c = 1.5$, $\theta_a = \theta_s = 0.3$, $N = 200$ RK4 steps.

| $N_r$ | Iters | Tip Temp $\theta(1)$ | Base Heat Flux $-\theta'(0)$ | Integrated Loss | Energy Balance Err | Fin Efficiency $\eta_f$ | `solve_bvp` Max Diff |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.00 | 1 | 0.597567 | 0.950406 | 0.950410 | $4.0 \times 10^{-6}$ | 0.603432 | $1.07 \times 10^{-11}$ |
| 0.25 | 3 | 0.586375 | 1.004674 | 1.004680 | $7.0 \times 10^{-6}$ | 0.551118 | $1.42 \times 10^{-11}$ |
| 0.50 | 3 | 0.576418 | 1.055664 | 1.055673 | $9.0 \times 10^{-6}$ | 0.509749 | $1.79 \times 10^{-11}$ |
| 0.80 | 3 | 0.565767 | 1.113284 | 1.113296 | $1.3 \times 10^{-5}$ | 0.470033 | $2.35 \times 10^{-11}$ |
| 1.50 | 4 | 0.544983 | 1.235945 | 1.235967 | $2.1 \times 10^{-5}$ | 0.403528 | $4.05 \times 10^{-11}$ |
| 2.50 | 5 | 0.521915 | 1.390542 | 1.390578 | $3.5 \times 10^{-5}$ | 0.342942 | $7.56 \times 10^{-11}$ |
| 4.00 | 5 | 0.496062 | 1.592260 | 1.592321 | $6.1 \times 10^{-5}$ | 0.287277 | $1.50 \times 10^{-10}$ |

Physical takeaway: Increasing radiative strength $N_r$ from $0$ to $4.0$ cools the fin tip ($\theta(1): 0.598 \to 0.496$), boosts total heat transfer ($q^*: 0.950 \to 1.592$), and lowers fin efficiency ($\eta_f: 60.3\% \to 28.7\%$) because a cooler fin radiates less per unit surface area than an isothermal base. Notice $N_r = 0$ converges in 1 Newton step because the ODE is linear.

![Radiative Fin](outputs/figures/03_radiative_fin_profiles.png)

### 6.6 Falkner–Skan Boundary Layer Regimes & Domain Truncation

**Pressure-gradient sweep** ($\eta_\infty = 8.0$, $N = 400$ RK4 steps):

| $\beta$ | Flow Regime | $f''(0)$ | Blasius $f''(0)/\sqrt{2}$ | $\delta^*$ | $\theta_m$ | Shape Factor $H$ | $f''(\eta_\infty)$ | `solve_bvp` Max Diff |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| -0.18 | Adverse (near separation) | 0.128636 | 0.090960 | 1.871580 | 0.567703 | 3.296760 | $4.58 \times 10^{-9}$ | $8.27 \times 10^{-10}$ |
| -0.10 | Mildly adverse | 0.319270 | 0.225758 | 1.442707 | 0.515033 | 2.801193 | $2.23 \times 10^{-10}$ | $5.56 \times 10^{-10}$ |
| 0.00 | Blasius flat plate | **0.469600** | **0.332057** | 1.216796 | 0.469584 | **2.591220** | $3.37 \times 10^{-11}$ | $6.30 \times 10^{-10}$ |
| 0.30 | Favorable wedge | 0.774755 | 0.547834 | 0.911020 | 0.385710 | 2.361930 | $1.36 \times 10^{-12}$ | $9.61 \times 10^{-10}$ |
| 0.50 | Axisymmetric/wedge | 0.927680 | 0.655969 | 0.804580 | 0.350240 | 2.297226 | $3.22 \times 10^{-13}$ | $1.21 \times 10^{-9}$ |
| 1.00 | Hiemenz 2D stagnation | **1.232588** | 0.871571 | 0.647942 | 0.292303 | 2.216682 | $2.65 \times 10^{-14}$ | $1.95 \times 10^{-9}$ |

**Blasius ($\beta = 0$) domain-truncation independence check**:

| $\eta_\infty$ | $N$ | $f''(0)$ | Blasius $F''(0) = f''(0)/\sqrt{2}$ | $f''(\eta_\infty)$ |
| :---: | :---: | :---: | :---: | :---: |
| 3.0 | 150 | 0.490140 | 0.346582 | $6.53 \times 10^{-2}$ |
| 4.0 | 200 | 0.471154 | 0.333156 | $6.81 \times 10^{-3}$ |
| 5.0 | 250 | 0.469645 | 0.332089 | $2.58 \times 10^{-4}$ |
| 6.0 | 300 | 0.469600 | 0.332058 | $3.56 \times 10^{-6}$ |
| 8.0 | 400 | **0.469600** | **0.332057** | $3.37 \times 10^{-11}$ |
| 10.0 | 500 | 0.469600 | 0.332057 | $5.85 \times 10^{-18}$ |
| 12.0 | 600 | 0.469600 | 0.332057 | $1.86 \times 10^{-26}$ |

![Falkner-Skan Profiles](outputs/figures/04_falkner_skan_boundary_layer.png)

### 6.7 Troesch Stiffness Benchmark: Single Shooting vs. Multiple Shooting

Comparison starting from naive guesses ($s_0 = 0.5$ for Single Shooting; zero profile for Multiple Shooting):

| $\mu$ | Single Shooting ($s_0 = 0.5$) | Uniform MS ($M=20$) | Clustered Continuation MS ($M=40$) | $y'(0)$ | $y'(1)$ | Exact Invariant $\sqrt{2(\cosh\mu-1)+y'(0)^2}$ | Invariant Error |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1.0 | Yes (3 iters) | Yes (3 iters, $2.65\times 10^{-15}$) | Yes (3 iters, $5.11\times 10^{-15}$) | 0.845203 | 1.341838 | 1.341838 | $4.72 \times 10^{-13}$ |
| 3.0 | **No** (blew up at $x=0.9325$) | Yes (6 iters, $2.09\times 10^{-15}$) | Yes (4 iters, $2.21\times 10^{-11}$) | 0.255604 | 4.266223 | 4.266223 | $8.77 \times 10^{-9}$ |
| 5.0 | **No** (blew up at $x=0.56$) | Yes (10 iters, $4.29\times 10^{-15}$) | Yes (5 iters, $2.04\times 10^{-14}$) | 0.045750 | 12.100506 | 12.100495 | $1.05 \times 10^{-5}$ |
| 7.0 | **No** (blew up at $x=0.40$) | Yes (37 iters, $1.45\times 10^{-14}$) | Yes (5 iters, $4.79\times 10^{-13}$) | 0.006868 | 33.090538 | 33.085255 | $5.28 \times 10^{-3}$ |
| 10.0 | **No** (blew up at $x=0.28$) | **No** (stalled at 0.680) | **Yes** (**5 iters**, **$4.00\times 10^{-13}$**) | **0.000358** | **148.406702** | **148.406421** | **$2.81 \times 10^{-4}$** |

Notice how at $\mu = 10.0$, even `scipy.integrate.solve_bvp` struggles when cold-started, whereas **Clustered-Mesh Continuation Multiple Shooting** resolves the $O(1/\mu)$ boundary layer in **5 Newton iterations**, achieving a residual of $4.00 \times 10^{-13}$ and matching the exact analytical energy invariant $148.406421$ to a relative error of $1.89 \times 10^{-6}$!

![Troesch Single vs Multiple Shooting](outputs/figures/05_troesch_single_vs_multiple_shooting.png)

