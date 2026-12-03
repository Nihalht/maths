#!/usr/bin/env python3
"""Run all shooting method numerical experiments, tables, plots, and validation checks."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from shooting_bvp.analysis import (
    compute_empirical_convergence_orders,
    run_bratu_bifurcation_study,
    run_falkner_skan_sweep,
    run_method_comparison,
    run_radiative_fin_sweep,
    run_rk4_grid_convergence,
    run_troesch_comparison,
)
from shooting_bvp.plotting import (
    plot_bratu_bifurcation,
    plot_convergence_analysis,
    plot_falkner_skan,
    plot_radiative_fin,
    plot_shooting_concept_bratu,
    plot_troesch_comparison,
)
from shooting_bvp.problems import (
    BRATU_LAMBDA_CRIT,
    make_bratu_bvp,
    make_falkner_skan_bvp,
    make_radiative_fin_bvp,
    make_troesch_bvp,
)


def _strip_arrays(rows: list[dict], drop_keys: tuple[str, ...] = ("x", "y", "result", "multi_result")) -> list[dict]:
    cleaned = []
    for row in rows:
        cleaned.append({k: v for k, v in row.items() if k not in drop_keys})
    return cleaned


def main() -> None:
    out_dir = PROJECT_ROOT / "outputs"
    fig_dir = out_dir / "figures"
    tbl_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    report_lines: list[str] = []

    def log(text: str = "") -> None:
        print(text)
        report_lines.append(text)

    log("=" * 84)
    log("SHOOTING METHOD-BASED NUMERICAL ANALYSIS OF NONLINEAR BVPs IN ENGINEERING")
    log("=" * 84)

    # 1. RK4 Spatial Grid Convergence (Bratu analytical benchmark)
    rk4_rows = run_rk4_grid_convergence(lam=2.0, n_steps_list=(16, 32, 64, 128, 256, 512))
    df_rk4 = pd.DataFrame(rk4_rows)
    df_rk4.to_csv(tbl_dir / "rk4_grid_convergence.csv", index=False)
    log("\n[1] RK4 SPATIAL GRID CONVERGENCE (Bratu lambda=2.0 vs Exact Analytical Solution)")
    log(df_rk4.to_string(index=False))

    # 2. Method Comparison across 4 Canonical Problems
    benchmarks = [
        ("Bratu (lambda=2.0)", make_bratu_bvp(lam=2.0), 0.5, 1.5, 200, 20),
        ("Radiative Fin (Nc=1.5, Nr=0.8)", make_radiative_fin_bvp(nc=1.5, nr=0.8, theta_a=0.3, theta_s=0.3), -0.5, -1.0, 200, 20),
        ("Falkner-Skan Blasius (beta=0.0, eta_inf=8)", make_falkner_skan_bvp(beta=0.0, eta_inf=8.0), 0.3, 0.7, 400, 20),
        ("Troesch (mu=3.0)", make_troesch_bvp(mu=3.0), 0.1, 0.5, 300, 20),
        ("Troesch Stiff (mu=5.0)", make_troesch_bvp(mu=5.0), 0.1, 0.5, 400, 20),
    ]

    all_method_rows: list[dict] = []
    bratu_methods_full: list[dict] = []
    iter_log_rows: list[dict] = []

    log("\n[2] SOLVER COMPARISON ACROSS NONLINEAR ENGINEERING BVPs")
    for label, bvp, s0, s1, n_steps, n_sub in benchmarks:
        comp_rows = run_method_comparison(
            bvp, s0=s0, s1=s1, n_steps=n_steps, n_subintervals=n_sub
        )
        if label.startswith("Bratu"):
            bratu_methods_full = comp_rows
            for r in comp_rows:
                orders = compute_empirical_convergence_orders(r["result"].history)
                for h_entry, order in zip(r["result"].history, orders):
                    iter_log_rows.append(
                        {
                            "method": r["method"],
                            "iter": h_entry["iter"],
                            "residual_norm": h_entry["residual_norm"],
                            "step_norm": h_entry["step_norm"],
                            "damping_alpha": h_entry["damping_alpha"],
                            "ode_evals": h_entry["ode_evals"],
                            "empirical_order": order,
                            "s": h_entry["s"][0] if "s" in h_entry else r["result"].y[0, 1],
                        }
                    )

        sub_rows = []
        for r in comp_rows:
            row_flat = {
                "problem": label,
                "method": r["method"],
                "converged": r["converged"],
                "iterations": r["iterations"],
                "ode_evals": r["ode_evals"],
                "residual_norm": r["residual_norm"],
                "initial_unknown": r["initial_unknown"],
                "conv_order": r["last_convergence_order"],
                "solve_bvp_err": r["comparison"].get("solve_bvp_max_error"),
                "exact_err": r["comparison"].get("exact_max_error_y"),
                "status_msg": r["message"],
            }
            all_method_rows.append(row_flat)
            sub_rows.append(row_flat)

        log(f"\n--- {label} ---")
        log(pd.DataFrame(sub_rows).drop(columns=["problem"]).to_string(index=False))

    pd.DataFrame(all_method_rows).to_csv(tbl_dir / "method_comparison.csv", index=False)
    df_iter = pd.DataFrame(iter_log_rows)
    df_iter.to_csv(tbl_dir / "iteration_log_bratu.csv", index=False)
    log("\n[3] ITERATION-BY-ITERATION LOG (Bratu lambda=2.0)")
    log(df_iter.to_string(index=False))

    # 3. Bratu Bifurcation & Dual Branches
    bif_data = run_bratu_bifurcation_study()
    bif_table = _strip_arrays(bif_data["lower"]) + _strip_arrays(bif_data["upper"])
    df_bif = pd.DataFrame(bif_table)
    df_bif.to_csv(tbl_dir / "bratu_bifurcation.csv", index=False)
    log(f"\n[4] BRATU DUAL-BRANCH BIFURCATION STUDY (lambda_c = {BRATU_LAMBDA_CRIT:.9f})")
    log(df_bif.to_string(index=False))
    log(f"Supercritical test (lambda=3.6 > lambda_c): {bif_data['supercritical_attempt'][0]}")

    # 4. Radiative-Convective Fin Sweep
    fin_rows = run_radiative_fin_sweep()
    df_fin = pd.DataFrame(_strip_arrays(fin_rows))
    df_fin.to_csv(tbl_dir / "radiative_fin_sweep.csv", index=False)
    log("\n[5] CONVECTIVE-RADIATIVE FIN PARAMETRIC SWEEP (Nc=1.5, theta_a=theta_s=0.3)")
    log(df_fin.to_string(index=False))

    # 5. Falkner-Skan Sweep & Truncation Study
    fs_data = run_falkner_skan_sweep()
    df_fs_beta = pd.DataFrame(_strip_arrays(fs_data["beta_sweep"]))
    df_fs_trunc = pd.DataFrame(fs_data["truncation_study"])
    df_fs_beta.to_csv(tbl_dir / "falkner_skan_beta_sweep.csv", index=False)
    df_fs_trunc.to_csv(tbl_dir / "falkner_skan_truncation.csv", index=False)
    log("\n[6A] FALKNER-SKAN PRESSURE GRADIENT SWEEP (eta_inf=8.0)")
    log(df_fs_beta.to_string(index=False))
    log("\n[6B] BLASIUS DOMAIN TRUNCATION STUDY (beta=0.0)")
    log(df_fs_trunc.to_string(index=False))

    # 6. Troesch Stiffness Comparison (Single vs Multiple Shooting)
    troesch_rows = run_troesch_comparison()
    df_troesch = pd.DataFrame(_strip_arrays(troesch_rows))
    df_troesch.to_csv(tbl_dir / "troesch_comparison.csv", index=False)
    log("\n[7] TROESCH STIFFNESS BENCHMARK: SINGLE SHOOTING vs MULTIPLE SHOOTING (M=20)")
    log(df_troesch.to_string(index=False))

    # 7. Generate Plots
    plot_shooting_concept_bratu(fig_dir / "01_shooting_concept_bratu.png")
    plot_bratu_bifurcation(bif_data, fig_dir / "02_bratu_bifurcation.png")
    plot_radiative_fin(fin_rows, fig_dir / "03_radiative_fin_profiles.png")
    plot_falkner_skan(fs_data, fig_dir / "04_falkner_skan_boundary_layer.png")
    plot_troesch_comparison(troesch_rows, fig_dir / "05_troesch_single_vs_multiple_shooting.png")
    plot_convergence_analysis(bratu_methods_full, rk4_rows, fig_dir / "06_convergence_analysis.png")

    # 8. Persist JSON results and summary report
    json_payload = {
        "bratu_lambda_crit": BRATU_LAMBDA_CRIT,
        "rk4_grid_convergence": rk4_rows,
        "method_comparison": all_method_rows,
        "iteration_log_bratu": iter_log_rows,
        "bratu_bifurcation": bif_table,
        "bratu_supercritical": bif_data["supercritical_attempt"],
        "radiative_fin_sweep": _strip_arrays(fin_rows),
        "falkner_skan_beta_sweep": _strip_arrays(fs_data["beta_sweep"]),
        "falkner_skan_truncation": fs_data["truncation_study"],
        "troesch_comparison": _strip_arrays(troesch_rows),
    }
    (out_dir / "results.json").write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    (out_dir / "summary_report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    log("\nSaved figures, CSV tables, results.json, and summary_report.txt under outputs/.")


if __name__ == "__main__":
    main()
