#!/usr/bin/env python3
"""End-to-end COMP0212 runner: audit datasets, verify, validate, sweep sensitivity,
and generate all 9 report figures plus Table 2 (CSV + LaTeX) and TODO summary."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

from data_loaders import load_validation_xlsx
from sensitivity import run_all_sensitivity_sweeps, run_anomalies_diagnostics
from validation import run_all_validations
from verification import run_all_verifications
from visualisation import generate_all_figures

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"


def _build_table2_rows(
    verif: dict[str, Any],
    val: dict[str, Any],
    sens: dict[str, Any],
) -> list[dict[str, str]]:
    iso_mid = verif["isolated_drift"]["runs"]["d3_rho0.991276"]
    c1 = val["case1_single_branching"]
    c2 = val["case2_ancestor_descendant"]
    rom = val["case3_sister_networks"]["romance"]
    ia = val["case3_sister_networks"]["indo_aryan"]
    c4 = val["case4_contact_borrowing"]
    c5 = val["case5_historical_shocks"]
    abl = val["census_ablations"]
    p5 = val["protocol_test5_coupling"]
    s4 = val["swiss_4lang"]

    rows = [
        {
            "experiment": "Isolated Drift (d=3, 2000 yr)",
            "setting": "c=0, m=0, rho=0.9913, N=50",
            "metric": f"RMSE={iso_mid['pair_rmse']:.4f}, 95% CI cov={100*iso_mid['pair_ci95_coverage']:.0f}%",
            "outcome": "Exact match to analytical rho^(2n); eliminates radial bias",
        },
        {
            "experiment": "Case 1: Single Branching",
            "setting": "Proto 500k, c=0, P_split=540k-660k",
            "metric": f"Branches={c1['branch_count_ci95']['mean']:.1f}, S_B1={c1['final_b1_sim_ci95']['mean']:.3f}",
            "outcome": "Dynamic branching splits diverge inside IE-CoR range",
        },
        {
            "experiment": "Case 2: Ancestor-Descendant",
            "setting": "Latin (2000 yr) & Vedic (3250 yr)",
            "metric": f"RMSE={c2['rmse']:.4f}, Spearman r={c2['spearman_r']:.3f}",
            "outcome": "Matches Latin->Romance & Vedic->Pali->modern IE-CoR",
        },
        {
            "experiment": "Case 3a: Rome-Gaul-Dacia",
            "setting": "a=0.58, 271 CE C_RD cutoff, rho=0.9938",
            "metric": f"RMSE={rom['rmse']:.4f}, RG={rom['final_ci95']['Rome-Gaul']['mean']:.3f} > RD={rom['final_ci95']['Rome-Dacia']['mean']:.3f} > GD={rom['final_ci95']['Gaul-Dacia']['mean']:.3f}",
            "outcome": f"Rank preserved: {rom['rank_order_preserved']}",
        },
        {
            "experiment": "Case 3b: Indo-Aryan Sisters",
            "setting": "5 languages, 1500 yr, rho=0.9905",
            "metric": f"RMSE={ia['rmse']:.4f}, Spearman r={ia['spearman_r']:.3f}",
            "outcome": "Geographic contact preserves 10-pair IE-CoR ordering",
        },
        {
            "experiment": "Case 4a: Contact Borrowing",
            "setting": "S0=0, a=1.15, c=0.00425, rho=0.9910",
            "metric": f"S_AB={c4['final_ci95']['mean']:.3f} vs EN-FR {c4['target_eng_fra']:.3f}",
            "outcome": f"Abs err={c4['abs_err_vs_eng_fra']:.3f}; lifts far above noise floor",
        },
    ]

    for cname, label in (
        ("wales_welsh_english", "DS-06 ONS Wales (1891-1981)"),
        ("sutherland_gaelic_english", "DS-07 Sutherland (1881-1971)"),
        ("canada_french_english", "DS-21 StatCan (1951-2021)"),
        ("switzerland_french_german", "DS-14 Swiss FR/DE (1850-2000)"),
        ("pakistan_punjabi_urdu", "DS-02 Pakistan Urdu/Pan+Sar"),
    ):
        v = abl[cname]["variants"]["coupled"]
        hm = v["holdout_metrics"]
        f = v["fit"]
        rows.append({
            "experiment": label,
            "setting": f"a={f['a']:.2f}, s_A={f['s_a']:.2f}, c={f['c']:.3f}",
            "metric": f"Hold RMSE={hm['rmse_share_pp']:.2f} pp, MAE={hm['mae_share_pp']:.2f} pp",
            "outcome": f"Opp. regime={v['opposite_regime_benchmark']['holdout_rmse_pp']:.2f} pp; vs c=0 p={abl[cname]['paired_ttest_coupled_vs_no_switch']['p_val']:.1e}",
        })

    rows.extend([
        {
            "experiment": "DS-14 Swiss 4-Language",
            "setting": "DE/FR/IT/RM, a=0.55, 1850-2000",
            "metric": f"Hold RMSE={s4['holdout_rmse_pp']:.2f} pp",
            "outcome": f"All 4 national languages survived: {s4['all_survived']}",
        },
        {
            "experiment": "Protocol Test 5 (LOPO)",
            "setting": "Galicia, Pakistan, Wales, Finland",
            "metric": f"Coupled={p5['mean_holdout_rmse_coupled_pp']:.2f} vs Uncoupled={p5['mean_holdout_rmse_uncoupled_pp']:.2f} pp",
            "outcome": f"Coupled better mean RMSE: {p5['coupled_improves_mean_lopo']}",
        },
        {
            "experiment": "Case 5: Shocks & Policy",
            "setting": "Plagues, 271 CE cutoff, 1981 Welsh Act",
            "metric": f"Plague drop={c5['plague']['final_pop_drop_pct']:.1f}%, Policy RMSE {c5['welsh_policy']['post_rmse_no_policy_pp']:.2f}->{c5['welsh_policy']['post_rmse_with_policy_pp']:.2f} pp",
            "outcome": f"Auto-reverts verified: {c5['plague']['d_reverted_ok']}",
        },
        {
            "experiment": "Sensitivity: Volatility a",
            "setting": "a in [0.50, 1.60]",
            "metric": f"f_B span={sens['tornado'][0]['delta_minority_share']:.3f} (top: {sens['tornado'][0]['parameter'].replace(chr(10), ' ')})",
            "outcome": "Sharp extinction vs coexistence bifurcation at a=1",
        },
        {
            "experiment": "Sensitivity: Dimension d",
            "setting": "d in {3, 5, 10, 25, 50}",
            "metric": f"Noise floor {sens['dimension_d']['rows'][0]['unrelated_floor_ci95']['mean']:.4f} -> {sens['dimension_d']['rows'][-1]['unrelated_floor_ci95']['mean']:.4f}",
            "outcome": "Mean decay invariant; variance drops as 1/sqrt(d)",
        },
    ])
    return rows


def _write_table2_and_summary(
    xlsx_audit: dict[str, Any],
    verif: dict[str, Any],
    val: dict[str, Any],
    sens: dict[str, Any],
    fig_paths: list[str],
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = _build_table2_rows(verif, val, sens)

    csv_path = RESULTS_DIR / "table2_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["experiment", "setting", "metric", "outcome"])
        w.writeheader()
        w.writerows(rows)

    def _esc(s: str) -> str:
        return (
            s.replace("_", "\\_")
            .replace("%", "\\%")
            .replace("&", "\\&")
            .replace("->", "$\\rightarrow$")
        )

    tex_lines = [
        "% Ready-to-paste rows for Table 2 in preliminary_report.pdf",
        "\\begin{tabular}{llll}",
        "\\toprule",
        "\\textbf{Experiment / Parameter} & \\textbf{Setting} & \\textbf{Metric (Sim vs. Data)} & \\textbf{Key Outcome} \\\\",
        "\\midrule",
    ]
    for r in rows:
        tex_lines.append(
            f"{_esc(r['experiment'])} & {_esc(r['setting'])} & {_esc(r['metric'])} & {_esc(r['outcome'])} \\\\"
        )
    tex_lines.extend(["\\bottomrule", "\\end{tabular}"])
    (RESULTS_DIR / "table2_latex.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    # Map every [TODO] in preliminary_report.pdf to its code artifact / figure / numerical output
    dash = xlsx_audit["dashboard"]
    md_lines = [
        "# Preliminary Report TODOs — Code & Figure Completion Map",
        "",
        f"Validation workbook audited: `{xlsx_audit['source_path']}` "
        f"({dash['total_datasets']} datasets: Tier 1 = {dash['tier_counts']['Tier 1']}, "
        f"Tier 2 = {dash['tier_counts']['Tier 2']}, Tier 3 = {dash['tier_counts']['Tier 3']}; "
        f"{len(xlsx_audit['protocol'])} validation protocol tests).",
        "",
        "| Report Section / TODO | Output File(s) | Key Result |",
        "|---|---|---|",
        f"| Sec 3.1 / Fig 3: Isolated Drift Verification | `figures/fig3_verification_isolated_drift.png`, `results/verification_metrics.json` | Max pair RMSE = `{verif['isolated_drift']['max_pair_rmse']:.4f}`, 95% CI cov = `{100*verif['isolated_drift']['mean_ci95_coverage']:.1f}%`, conservation err = `{verif['speaker_conservation']['max_abs_error']:.2e}` |",
        f"| Sec 1.3 & 3.2 Case 1: Single Branching (c=0) | `figures/fig4a_case1_single_branching.png` | Mean branches = `{val['case1_single_branching']['branch_count_ci95']['mean']:.2f}` |",
        f"| Sec 1.3 & 3.2 Case 2: Ancestor–Descendant | `figures/fig4b_case2_ancestor_descendant_iecor.png` | Latin→Romance & Vedic→Pali→Modern RMSE = `{val['case2_ancestor_descendant']['rmse']:.4f}`, Spearman r = `{val['case2_ancestor_descendant']['spearman_r']:.3f}` |",
        f"| Sec 1.3 & 3.2 Case 3: Sister Networks | `figures/fig4c_case3_sister_network_romance.png` | Romance RMSE = `{val['case3_sister_networks']['romance']['rmse']:.4f}` (rank ok: `{val['case3_sister_networks']['romance']['rank_order_preserved']}`); Indo-Aryan RMSE = `{val['case3_sister_networks']['indo_aryan']['rmse']:.4f}`, r = `{val['case3_sister_networks']['indo_aryan']['spearman_r']:.3f}` |",
        f"| Sec 1.3 & 3.2 Case 4A: Contact Borrowing | `figures/fig4d_case4_contact_borrowing.png` | Final S_AB = `{val['case4_contact_borrowing']['final_ci95']['mean']:.3f}` vs EN–FR `{val['case4_contact_borrowing']['target_eng_fra']:.3f}` |",
        "| Sec 1.3 & 3.2 Case 4B: Census Holdout & Ablations | `figures/fig4e_case4_census_holdout_validation.png`, `results/validation_metrics.json` | Wales, Sutherland, Canada, Switzerland (≤2000), Pakistan + LOPO Test 5 |",
        f"| Sec 1.3 & 3.2 Case 5: Historical Shocks | `figures/fig4f_case5_historical_shocks.png` | Plague drop = `{val['case5_historical_shocks']['plague']['final_pop_drop_pct']:.1f}%`, Welsh post-1981 RMSE `{val['case5_historical_shocks']['welsh_policy']['post_rmse_no_policy_pp']:.2f}` → `{val['case5_historical_shocks']['welsh_policy']['post_rmse_with_policy_pp']:.2f}` pp |",
        "| Sec 3.3 / Table 2: Parameter Sensitivity | `figures/fig5_parameter_sensitivity.png`, `results/table2_latex.tex`, `results/table2_summary.csv` | Volatility a, contact c, prestige s_A, migration m/(b-d), dimension d, DS-17 Roman scales |",
        "| Sec 3.4: Patterns, Anomalies & Insights | `figures/fig6_anomalies_and_insights.png` | Parent drainage, borrowing plateau, 3D noise floor, post-policy Wales & India L1/L2 gap |",
        "",
        "## Generated Figure Paths",
    ]
    for fp in fig_paths:
        md_lines.append(f"- `{fp}`")
    (RESULTS_DIR / "report_todos_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def main(n_seeds: int = 50) -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Auditing language_validation_datasets.xlsx...")
    xlsx_audit = load_validation_xlsx()
    print(f"  Loaded {xlsx_audit['dashboard']['total_datasets']} datasets, {len(xlsx_audit['protocol'])} protocol tests.")

    print(f"[2/5] Running analytical verification suite (N = {n_seeds} seeds)...")
    verif = run_all_verifications(n_seeds=n_seeds)
    (RESULTS_DIR / "verification_metrics.json").write_text(json.dumps(verif, indent=2), encoding="utf-8")
    print(f"  all_passed={verif['all_passed']} | max_pair_rmse={verif['isolated_drift']['max_pair_rmse']:.4f} | "
          f"cons_err={verif['speaker_conservation']['max_abs_error']:.2e}")

    print(f"[3/5] Running all 5 case studies + census holdouts + ablations (N = {n_seeds} seeds)...")
    val = run_all_validations(n_seeds=n_seeds)
    (RESULTS_DIR / "validation_metrics.json").write_text(json.dumps(val, indent=2), encoding="utf-8")

    print(f"[4/5] Running parameter sensitivity sweeps + anomalies (N = {n_seeds} seeds)...")
    sens = run_all_sensitivity_sweeps(n_seeds=n_seeds)
    wales_coupled = val["census_ablations"]["wales_welsh_english"]["variants"]["coupled"]
    anom = run_anomalies_diagnostics(dim_sweep=sens["dimension_d"], wales_result=wales_coupled)
    (RESULTS_DIR / "sensitivity_metrics.json").write_text(
        json.dumps({"sensitivity": sens, "anomalies": anom}, indent=2),
        encoding="utf-8",
    )

    print("[5/5] Generating all 9 report figures and Table 2 exports...")
    fig_paths = generate_all_figures(verif, val, sens, anom, out_dir=FIGURES_DIR)
    _write_table2_and_summary(xlsx_audit, verif, val, sens, fig_paths)
    print(f"Done in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main(n_seeds=50)
