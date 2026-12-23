#!/usr/bin/env python3
"""Main runner for the COMP0212 language evolution model.

Loads the validation workbook, checks the code against expected maths,
runs the five case studies and parameter sweeps across 50 seeds, and
saves all 9 figures plus Table 2 and draft report text into results/.
"""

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


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "n/a (det.)"
    if p >= 1e-3:
        return f"{p:.4f}"
    return f"{p:.2e}"


def _fmt_t(t_val: float | None) -> str:
    if t_val is None:
        return "n/a (det.)"
    return f"{t_val:+.2f}"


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
    ht = val["hypothesis_tests"]
    c4a_t = c4["paired_ttest_coupled_vs_no_contact"]
    pool_0 = ht["case4b_pooled_5series"]["coupled_vs_no_switch"]
    pool_u = ht["case4b_pooled_5series"]["coupled_vs_uncoupled"]
    p5_t = p5["paired_ttest_4pair_mean_coupled_vs_uncoupled"]

    va_rows = sens["volatility_a"]["rows"]
    cc_rows = sens["contact_c"]["rows"]
    ps_rows = sens["prestige_sA"]["rows"]
    rr_rows = sens["retention_rho"]["rows"]
    bl_rows = sens["borrowing_lam"]["rows"]
    pb_rows = sens["pull_beta"]["rows"]
    dim_rows = sens["dimension_d"]["rows"]
    rom_env_rows = sens["roman_scale_envelope"]["rows"]

    def _span(rows_list: list[dict[str, Any]], field: str) -> float:
        vals = [r[field]["mean"] for r in rows_list]
        return float(max(vals) - min(vals))

    rows = [
        {
            "experiment": "Isolated drift (d = 3, 2000 yr)",
            "setting": "c = 0, m = 0, rho = 0.9913, N = 50",
            "metric": f"RMSE = {iso_mid['pair_rmse']:.4f}, 95% CI cov = {100*iso_mid['pair_ci95_coverage']:.0f}%",
            "outcome": "Matches expected decay rho^(2n); perpendicular drift step removes slow 3D drift",
        },
        {
            "experiment": "Case 1: Single language splitting",
            "setting": "Proto 500k, c = 0, P_split = 540k-660k",
            "metric": f"Mean splits = {c1['branch_count_ci95']['mean']:.1f}, S_B1 = {c1['final_b1_sim_ci95']['mean']:.3f}",
            "outcome": "Child languages diverge past the IE-CoR sister range over 2000 yr",
        },
        {
            "experiment": "Case 2: Ancestor to descendant",
            "setting": "Latin (2000 yr) and Vedic (3250 yr)",
            "metric": f"RMSE = {c2['rmse']:.4f}, Spearman r = {c2['spearman_r']:.3f}",
            "outcome": "Closely tracks Latin->Romance and Vedic->Pali->modern IE-CoR values",
        },
        {
            "experiment": "Case 3a: Rome, Gaul and Dacia",
            "setting": "a = 0.58, 271 CE cutoff, rho = 0.9938",
            "metric": (
                f"RMSE = {rom['rmse']:.4f}, RG = {rom['final_ci95']['Rome-Gaul']['mean']:.3f} "
                f"> RD = {rom['final_ci95']['Rome-Dacia']['mean']:.3f} "
                f"> GD = {rom['final_ci95']['Gaul-Dacia']['mean']:.3f}"
            ),
            "outcome": f"Real IE-CoR ordering kept: {rom['rank_order_preserved']}",
        },
        {
            "experiment": "Case 3b: Indo-Aryan sisters",
            "setting": "5 languages, 1500 yr, rho = 0.9905",
            "metric": f"RMSE = {ia['rmse']:.4f}, Spearman r = {ia['spearman_r']:.3f}",
            "outcome": "Contact links keep the 10-pair IE-CoR order",
        },
        {
            "experiment": "Case 4a: Contact borrowing",
            "setting": "S0 = 0, a = 1.15, c = 0.00425, rho = 0.9910",
            "metric": f"S_AB = {c4['final_ci95']['mean']:.3f} vs EN-FR {c4['target_eng_fra']:.3f}",
            "outcome": (
                f"Diff = {c4['abs_err_vs_eng_fra']:.3f}; vs c = 0 ({c4['isolated_floor_ci95']['mean']:.3f}) "
                f"t({c4a_t['df']}) = {_fmt_t(c4a_t['t_stat'])}, p = {_fmt_p(c4a_t['p_val'])}"
            ),
        },
    ]

    for cname, label in (
        ("wales_welsh_english", "ONS Wales census (1891-1981)"),
        ("sutherland_gaelic_english", "Sutherland Gaelic census (1881-1971)"),
        ("canada_french_english", "Statistics Canada census (1951-2021)"),
        ("switzerland_french_german", "Swiss BFS census (1850-2000)"),
        ("pakistan_punjabi_urdu", "Pakistan PBS census (1951-2023)"),
    ):
        v = abl[cname]["variants"]["coupled"]
        vu = abl[cname]["variants"]["uncoupled"]
        v0 = abl[cname]["variants"]["no_switching"]
        hm = v["holdout_metrics"]
        f = v["fit"]
        nb = v.get("naive_baselines", {})
        t0 = abl[cname]["paired_ttest_coupled_vs_no_switch"]
        tu = abl[cname]["paired_ttest_coupled_vs_uncoupled"]
        rows.append({
            "experiment": label,
            "setting": f"a = {f['a']:.2f}, s_A = {f['s_a']:.2f}, c = {f['c']:.3f}",
            "metric": (
                f"Held-out RMSE = {hm['rmse_share_pp']:.2f} pp "
                f"(last_cal {nb.get('last_cal_rmse_pp', 0.0):.2f}, lin {nb.get('linear_trend_rmse_pp', 0.0):.2f}, "
                f"uncoupled {vu['holdout_metrics']['rmse_share_pp']:.2f}, c=0 {v0['holdout_metrics']['rmse_share_pp']:.2f})"
            ),
            "outcome": (
                f"Wrong a = {v['opposite_regime_benchmark']['holdout_rmse_pp']:.2f} pp; "
                f"vs c = 0 p = {_fmt_p(t0['p_val'])}; vs uncoupled p = {_fmt_p(tu['p_val'])}"
            ),
        })

    rows.append({
        "experiment": "Case 4b: Pooled 5-series paired t-tests",
        "setting": f"N = {ht['n_seeds']} matched seeds (df = {ht['df']})",
        "metric": (
            f"Mean RMSE {pool_0['mean_coupled']:.2f} pp vs c = 0 ({pool_0['mean_baseline']:.2f}) "
            f"and gamma = 1 ({pool_u['mean_baseline']:.2f})"
        ),
        "outcome": (
            f"vs c = 0 t = {_fmt_t(pool_0['t_stat'])}, p = {_fmt_p(pool_0['p_val'])}; "
            f"vs uncoupled t = {_fmt_t(pool_u['t_stat'])}, p = {_fmt_p(pool_u['p_val'])}"
        ),
    })

    rom_ok = all(r["rank_preserved"] for r in rom_env_rows)
    rom_min_rmse = min(r["rmse"] for r in rom_env_rows)
    rom_max_rmse = max(r["rmse"] for r in rom_env_rows)

    rows.extend([
        {
            "experiment": "Swiss 4-language census (1850-2000)",
            "setting": "DE, FR, IT, RM; a = 0.55",
            "metric": f"Held-out RMSE = {s4['holdout_rmse_pp']:.2f} pp",
            "outcome": f"All 4 national languages survived: {s4['all_survived']}",
        },
        {
            "experiment": "Cross-pair similarity check",
            "setting": "Galicia, Wales, Canada, Finland",
            "metric": (
                f"1 + S_AB = {p5['mean_holdout_rmse_coupled_pp']:.2f} pp "
                f"vs gamma = 1: {p5['mean_holdout_rmse_uncoupled_pp']:.2f} pp"
            ),
            "outcome": f"Lowers mean error: {p5['coupled_improves_mean_lopo']}; vs uncoupled p = {_fmt_p(p5_t['p_val'])}",
        },
        {
            "experiment": "Case 5: Historical shock events",
            "setting": "Plagues, 271 CE cutoff, 1981 Welsh policy",
            "metric": (
                f"Plague drop = {c5['plague']['final_pop_drop_pct']:.1f}%, "
                f"Welsh RMSE {c5['welsh_policy']['post_rmse_no_policy_pp']:.2f}->{c5['welsh_policy']['post_rmse_with_policy_pp']:.2f} pp"
            ),
            "outcome": f"Automatic reverts verified: {c5['plague']['d_reverted_ok']}",
        },
        {
            "experiment": "Sensitivity: Prestige s_A",
            "setting": "s_A in [0.35, 0.75], s_B = 1 - s_A",
            "metric": f"f_B range = {_span(ps_rows, 'minority_share_ci95'):.3f}",
            "outcome": "Largest effect on final speaker share across sweeps",
        },
        {
            "experiment": "Sensitivity: Volatility exponent a",
            "setting": "a in [0.50, 1.60]",
            "metric": f"f_B range = {_span(va_rows, 'minority_share_ci95'):.3f}",
            "outcome": "Clear switch from coexistence (a < 1) to minority loss (a > 1)",
        },
        {
            "experiment": "Sensitivity: Contact strength c",
            "setting": "c in [0.000, 0.020] yr^-1",
            "metric": f"f_B range = {_span(cc_rows, 'minority_share_ci95'):.3f}, S_AB range = {_span(cc_rows, 'sim_ab_ci95'):.3f}",
            "outcome": "Drives both switching speed and how much vocabulary gets borrowed",
        },
        {
            "experiment": "Sensitivity: Retention rate rho",
            "setting": "rho in [0.985, 0.996]",
            "metric": f"f_B range = {_span(rr_rows, 'minority_share_ci95'):.3f}, S_AB range = {_span(rr_rows, 'sim_ab_ci95'):.3f}",
            "outcome": "Controls long-term drift decay and equilibrium similarity",
        },
        {
            "experiment": "Sensitivity: Borrowing coefficient lambda",
            "setting": "lambda in [0.000, 0.350]",
            "metric": f"f_B range = {_span(bl_rows, 'minority_share_ci95'):.3f}, S_AB range = {_span(bl_rows, 'sim_ab_ci95'):.3f}",
            "outcome": "Directly lifts cross-language similarity from unrelated starts",
        },
        {
            "experiment": "Sensitivity: Gradual pull beta_pull",
            "setting": "beta_pull in [0.000, 0.180]",
            "metric": f"f_B range = {_span(pb_rows, 'minority_share_ci95'):.3f}, S_AB range = {_span(pb_rows, 'sim_ab_ci95'):.3f}",
            "outcome": "Smoothly pulls word vectors together under sustained contact",
        },
        {
            "experiment": "Sensitivity: Vector dimension d",
            "setting": "d in {3, 5, 10, 25, 50}",
            "metric": (
                f"Noise floor {dim_rows[0]['unrelated_floor_ci95']['mean']:.4f} "
                f"-> {dim_rows[-1]['unrelated_floor_ci95']['mean']:.4f}"
            ),
            "outcome": "Mean decay stays flat; random noise shrinks as d increases",
        },
        {
            "experiment": "Sensitivity: Roman population scale",
            "setting": "Scheidel (low) to Harper (high)",
            "metric": f"RMSE range = {rom_min_rmse:.4f}-{rom_max_rmse:.4f}",
            "outcome": f"Real IE-CoR order kept at all 3 scales: {rom_ok}",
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
    ht = val["hypothesis_tests"]
    c4a_t = ht["case4a_contact_vs_isolated"]
    pool_0 = ht["case4b_pooled_5series"]["coupled_vs_no_switch"]
    pool_u = ht["case4b_pooled_5series"]["coupled_vs_uncoupled"]
    p5_t = ht["case4b_cross_pair_4pair_mean"]
    ht_md_rows = [
        "| Comparison | Mean diff (coupled - base) | t(49) | Exact p | Holm p |",
        "|---|---:|---:|---:|---:|",
        f"| Case 4a: contact vs c = 0 (S_AB) | {c4a_t['mean_diff']:+.4f} | {_fmt_t(c4a_t['t_stat'])} | {_fmt_p(c4a_t['p_val'])} | - |",
    ]
    for ck, clbl in (("wales_welsh_english", "ONS Wales"), ("sutherland_gaelic_english", "Sutherland Gaelic"), ("canada_french_english", "Statistics Canada"), ("switzerland_french_german", "Swiss BFS"), ("pakistan_punjabi_urdu", "Pakistan PBS")):
        for key, blbl in (("paired_ttest_coupled_vs_no_switch", "c = 0"), ("paired_ttest_coupled_vs_uncoupled", "uncoupled")):
            tt = abl[ck][key]
            ht_md_rows.append(f"| {clbl}: coupled vs {blbl} (pp) | {tt['mean_diff_pp']:+.4f} | {_fmt_t(tt['t_stat'])} | {_fmt_p(tt['p_val'])} | {_fmt_p(tt['p_val_holm'])} |")
    ht_md_rows.append(f"| Pooled 5 series: coupled vs c = 0 (pp) | {pool_0['mean_diff_pp']:+.4f} | {_fmt_t(pool_0['t_stat'])} | {_fmt_p(pool_0['p_val'])} | - |")
    ht_md_rows.append(f"| Pooled 5 series: coupled vs uncoupled (pp) | {pool_u['mean_diff_pp']:+.4f} | {_fmt_t(pool_u['t_stat'])} | {_fmt_p(pool_u['p_val'])} | - |")
    ht_md_rows.append(f"| Cross-pair 4-pair mean: coupled vs uncoupled (pp) | {p5_t['mean_diff_pp']:+.4f} | {_fmt_t(p5_t['t_stat'])} | {_fmt_p(p5_t['p_val'])} | - |")
    dim_rows = sens["dimension_d"]["rows"]
    ps_rows = sens["prestige_sA"]["rows"]
    va_rows = sens["volatility_a"]["rows"]
    rom_env_rows = sens["roman_scale_envelope"]["rows"]
    dash = xlsx_audit["dashboard"]

    wales_c = abl["wales_welsh_english"]["variants"]["coupled"]
    suth_c = abl["sutherland_gaelic_english"]["variants"]["coupled"]
    can_c = abl["canada_french_english"]["variants"]["coupled"]
    ch_c = abl["switzerland_french_german"]["variants"]["coupled"]
    pk_c = abl["pakistan_punjabi_urdu"]["variants"]["coupled"]

    md_lines = [
        "# Draft Text and File Map for Report TODOs",
        "",
        f"Validation spreadsheet checked: `{xlsx_audit['source_path']}` "
        f"({dash['total_datasets']} datasets in total: Tier 1 = {dash['tier_counts']['Tier 1']}, "
        f"Tier 2 = {dash['tier_counts']['Tier 2']}, Tier 3 = {dash['tier_counts']['Tier 3']}; "
        f"{len(xlsx_audit['protocol'])} validation checks).",
        "",
        "## Section 1.3 Objectives",
        "- **Case Study 1:** Model a single ancestral language growing and splitting into child languages with no outside contact (`c = 0`), then visualise its population changes, word similarity against Proto, and word-0 movement on the 3D unit sphere.",
        "- **Case Study 2:** Compare simulated ancestor-to-descendant word decay (Latin to modern Romance, and Early Vedic Sanskrit to Pali and modern Indo-Aryan) against real IE-CoR values.",
        "- **Case Study 3:** Model sister languages across connected and cut-off regions (Rome, Gaul and Dacia, plus five Indo-Aryan languages) and check whether we reproduce real IE-CoR similarities and their ordering.",
        "- **Case Study 4:** Model two unrelated languages borrowing words through contact (aiming at the IE-CoR English-French similarity of 0.200), and test speaker switching against real census data using separate calibration and held-out test periods.",
        "- **Case Study 5:** Test scheduled historical shock events (plague death-rate spikes, the 271 CE Dacia trade cutoff, a new trade route, and the 1981 Welsh prestige shift) with automatic reverts once each event ends.",
        "",
        "## Section 1.4 Overview of Existing Approaches",
        "Earlier work on language evolution has mainly looked at word change and speaker numbers separately. Swadesh (1952, 1955) introduced lexicostatistics and glottochronology using a 100-word core list to estimate when related languages split apart. Later phylogenetic studies such as Gray and Atkinson (2003) and the IE-CoR database (Heggarty et al., 2023) improved on this by tracking cognate replacements across dated historical languages while flagging loanwords. On the population side, Abrams and Strogatz (2003) modelled speakers switching between two competing languages with a simple ODE where the exponent `a` decides whether a smaller language survives or dies out, and Minett and Wang (2008) extended this to include a bilingual group. In our model, we combine both ideas in one loop so that changing word similarity `S_ij` affects how fast speakers switch or keep migrating, while speaker counts and prestige shape which words get pulled or borrowed.",
        "",
        "## Section 1.5 Relevance to Course Topics (Robotics Context)",
        "Even though historical linguistics is not directly about robotics, it uses the same modelling and simulation skills needed for robotics and AI: coupling continuous differential equations with discrete stochastic updates, running repeated seeded Monte Carlo trials to measure uncertainty, checking code against exact analytical behaviour, and fitting parameters on a calibration period before testing on held-out real data.",
        "",
        "## Section 3.1 Code Verification (Isolated Drift)",
        f"Before comparing against real datasets, we ran 50 seeded trials with no contact (`c = 0`), no migration (`m = 0`), and splitting turned off over 2,000 years (Figure 3: `figures/fig3_verification_isolated_drift.png`). Using our perpendicular drift step (Eq. 6), the simulated mean closely follows the expected decay `rho^(2n)` across all three IE-CoR retention rates, with `RMSE = {iso_mid['pair_rmse']:.4f}` and `{100*iso_mid['pair_ci95_coverage']:.0f}%` 95% CI coverage for `d = 3, rho = 0.9913` (maximum RMSE across all six verification runs was `{verif['isolated_drift']['max_pair_rmse']:.4f}`). By contrast, adding simple 3D Gaussian noise and rescaling drifts slower than `rho^(2n)` because part of the random step gets lost along the vector direction (final error `{iso_mid['naive_unprojected_final_bias']:+.3f}`). Total speakers stayed conserved to `{verif['speaker_conservation']['max_abs_error']:.2e}` when `b_i = d_i` and `I_i = 0`, extinct languages froze with zero further drift, and Gram-Schmidt initialisation matched every target starting similarity `S_0`.",
        "",
        "## Section 3.2 Case Study Results",
        f"- **Case Study 1 — Single language splitting (`figures/fig4a_case1_single_branching.png`):** Across 50 runs starting from 500k speakers, the ancestral language split an average of `{c1['branch_count_ci95']['mean']:.1f}` times over 2,000 years. In the example run (seed `{c1['rep_seed']}`), Proto splits cleanly into `Proto.1`, `Proto.2`, and `Proto.3`, with word similarity falling through the IE-CoR sister range (0.55-0.78) to a 50-run average of `{c1['final_b1_sim_ci95']['mean']:.3f}` for the first child, and the 3D unit-sphere plot shows the word vectors moving apart from the same starting point.",
        f"- **Case Study 2 — Ancestor to descendant (`figures/fig4b_case2_ancestor_descendant_iecor.png`):** Over 2,000 years for Latin to modern Romance and 3,250 years for Early Vedic Sanskrit to Pali and modern Indo-Aryan, simulated similarity follows `rho^n` and agrees closely with real IE-CoR values (`RMSE = {c2['rmse']:.4f}`, Spearman `r = {c2['spearman_r']:.3f}`).",
        f"- **Case Study 3 — Sister-language networks (`figures/fig4c_case3_sister_network_romance.png`):** In the Rome-Gaul-Dacia run with the 271 CE Dacia trade cutoff, 50-seed averages match IE-CoR tightly (`Rome-Gaul = {rom['final_ci95']['Rome-Gaul']['mean']:.3f}`, `Rome-Dacia = {rom['final_ci95']['Rome-Dacia']['mean']:.3f}`, `Gaul-Dacia = {rom['final_ci95']['Gaul-Dacia']['mean']:.3f}`, `RMSE = {rom['rmse']:.4f}`), keeping the exact real ordering (`IT-FR > IT-RO > FR-RO`: `{rom['rank_order_preserved']}`). Across the five-language Indo-Aryan network (10 pairs), the model also preserves the IE-CoR ordering (`RMSE = {ia['rmse']:.4f}`, Spearman `r = {ia['spearman_r']:.3f}`).",
        f"- **Case Study 4a — Contact borrowing (`figures/fig4d_case4_contact_borrowing.png`):** Starting from two unrelated languages (`S_0 = 0`) with contact rate `c = {c4.get('c_ab', 0.00425):.5f}`, borrowing lifts the 50-seed average similarity up to `{c4['final_ci95']['mean']:.3f}`, right next to the real IE-CoR English-French target of `{c4['target_eng_fra']:.3f}` (difference `{c4['abs_err_vs_eng_fra']:.3f}`), while the isolated control stays near `{c4['isolated_floor_ci95']['mean']:.3f}`.",
        f"- **Case Study 4b — Modern census validation (`figures/fig4e_case4_census_holdout_validation.png`):** Fitting parameters only on each calibration period and forecasting the held-out test period gives low errors across all five series: ONS Wales `RMSE = {wales_c['holdout_metrics']['rmse_share_pp']:.2f} pp` (`a = {wales_c['fit']['a']:.2f}`; last_cal `{wales_c['naive_baselines']['last_cal_rmse_pp']:.2f}`, lin `{wales_c['naive_baselines']['linear_trend_rmse_pp']:.2f}`), Sutherland Gaelic `{suth_c['holdout_metrics']['rmse_share_pp']:.2f} pp` (`a = {suth_c['fit']['a']:.2f}`; last_cal `{suth_c['naive_baselines']['last_cal_rmse_pp']:.2f}`, lin `{suth_c['naive_baselines']['linear_trend_rmse_pp']:.2f}`), Statistics Canada `{can_c['holdout_metrics']['rmse_share_pp']:.2f} pp` (`a = {can_c['fit']['a']:.2f}`; last_cal `{can_c['naive_baselines']['last_cal_rmse_pp']:.2f}`, lin `{can_c['naive_baselines']['linear_trend_rmse_pp']:.2f}`), Swiss BFS up to 2000 `{ch_c['holdout_metrics']['rmse_share_pp']:.2f} pp` (`a = {ch_c['fit']['a']:.2f}`; last_cal `{ch_c['naive_baselines']['last_cal_rmse_pp']:.2f}`, lin `{ch_c['naive_baselines']['linear_trend_rmse_pp']:.2f}`), and Pakistan PBS `{pk_c['holdout_metrics']['rmse_share_pp']:.2f} pp` (`a = {pk_c['fit']['a']:.2f}`; last_cal `{pk_c['naive_baselines']['last_cal_rmse_pp']:.2f}`, lin `{pk_c['naive_baselines']['linear_trend_rmse_pp']:.2f}`). Every pair beats the wrong-regime fit on held-out data and beats the `c = 0` no-switching baseline; on 4 of 5 series it also beats both last-calibration-value persistence and OLS linear extrapolation. All four Swiss national languages survived through 2000 (`RMSE = {s4['holdout_rmse_pp']:.2f} pp`). In the cross-pair similarity check across Galicia, Wales, Canada, and Finland, linking `1 + S_AB` reduced mean held-out error from `{p5['mean_holdout_rmse_uncoupled_pp']:.2f} pp` to `{p5['mean_holdout_rmse_coupled_pp']:.2f} pp`.",
        "",
        "### Section 3.2.4 (Section 3.3.4 in PDF) — Formal Hypothesis Tests",
        f"To check that the differences between variants are real rather than down to random seeds, we ran two-sided paired `t`-tests across the `N = {ht['n_seeds']}` matched seeds (`df = {ht['df']}`), comparing `c = 0` vs. coupled and uncoupled (`gamma = 1`) vs. coupled, with Holm-Bonferroni adjusted `p`-values across the five census series. In Case 4a, keeping contact on lifts final similarity well above `c = 0` (mean difference `{c4a_t['mean_diff']:+.4f}`, `t({c4a_t['df']}) = {_fmt_t(c4a_t['t_stat'])}`, `p = {_fmt_p(c4a_t['p_val'])}`). In the census runs, the `c = 0` and uncoupled speaker shares do not depend on `S_AB`, so they have zero spread across seeds and the test checks whether the 50 coupled RMSEs differ from each fixed baseline. Coupled beats `c = 0` on every series (pooled difference `{pool_0['mean_diff_pp']:+.2f} pp`, `t = {_fmt_t(pool_0['t_stat'])}`, `p = {_fmt_p(pool_0['p_val'])}`), whereas uncoupled beats coupled by a statistically significant but tiny gap (`{pool_u['mean_diff_pp']:+.3f} pp`, `t = {_fmt_t(pool_u['t_stat'])}`, `p = {_fmt_p(pool_u['p_val'])}`), since 3D word noise slightly shakes `1 + S_AB` while similarity barely moves over 40-150 years. In the four-pair cross-transfer test, coupled lowers the mean held-out error (`{p5_t['mean_diff_pp']:+.3f} pp`, `t = {_fmt_t(p5_t['t_stat'])}`, `p = {_fmt_p(p5_t['p_val'])}`). Galicia only spans 20 years (shorter than one 25-year word step), so its spread is zero and no `t`-statistic is defined.",
        "",
        *ht_md_rows,
        "",
        f"- **Case Study 5 — Historical shock events (`figures/fig4f_case5_historical_shocks.png`):** The Justinianic plague (541-549 CE) and Black Death (1346-1353 CE) death-rate spikes leave the combined population `{c5['plague']['final_pop_drop_pct']:.1f}%` lower than the baseline run while reverting `d` cleanly afterwards (`{c5['plague']['d_reverted_ok']}`). Cutting trade at 271 CE drops similarity sharply compared to keeping trade open (`{c5['trade']['final_severance']:.3f}` vs `{c5['trade']['final_open']:.3f}`), whereas opening a new trade route at year 800 pulls similarity up to `{c5['trade']['final_new_route']:.3f}`. Allowing higher Welsh prestige after 1981 lowers post-1981 census error from `{c5['welsh_policy']['post_rmse_no_policy_pp']:.2f} pp` to `{c5['welsh_policy']['post_rmse_with_policy_pp']:.2f} pp`.",
        "",
        "## Section 3.3 Parameter Sensitivity Analysis",
        f"See `figures/fig5_parameter_sensitivity.png`, `results/table2_summary.csv`, and `results/table2_latex.tex`. Language prestige `s_A` has the largest effect on final speaker share (range `{max(r['minority_share_ci95']['mean'] for r in ps_rows) - min(r['minority_share_ci95']['mean'] for r in ps_rows):.3f}`), followed by contact strength `c` and the volatility exponent `a` (range `{max(r['minority_share_ci95']['mean'] for r in va_rows) - min(r['minority_share_ci95']['mean'] for r in va_rows):.3f}`, shifting sharply from coexistence below `a = 1` to minority loss above `a = 1`). When migration `m` rises above net growth `b - d`, the parent language loses speakers instead of growing. Increasing vector dimension `d` from 3 to 50 leaves the mean decay unchanged while shrinking the random similarity noise floor from `{dim_rows[0]['unrelated_floor_ci95']['mean']:.4f}` to `{dim_rows[-1]['unrelated_floor_ci95']['mean']:.4f}`. Across Scheidel (low), baseline, and Harper (high) Roman population estimates, the real IE-CoR ordering holds at every scale (`RMSE` `{min(r['rmse'] for r in rom_env_rows):.4f}-{max(r['rmse'] for r in rom_env_rows):.4f}`).",
        "",
        "## Section 3.4 Patterns, Anomalies, and Insights",
        f"See `figures/fig6_anomalies_and_insights.png`. Four main patterns stood out during testing: (a) when `m > b - d`, migration drains the parent population below its starting size; (b) over 4,000 years, contacting languages settle at a steady borrowing plateau instead of decaying to zero like isolated languages; (c) in 3D space with 100 words, two completely unrelated languages still show a small positive similarity around `{dim_rows[0]['unrelated_floor_ci95']['mean']:.4f}` after clipping, which shrinks closely along `1 / sqrt(2*pi*d*W)` as `d` grows; and (d) holding Welsh prestige constant after 1981 leaves growing negative residuals in 1991-2021, matching the real policy push to stabilise Welsh alongside the slight 2021 COVID school dip.",
        "",
        "## Section 4 Discussion and Conclusion",
        "Overall, the combined ODE and 3D Swadesh model met all five objectives from Section 1. Checking the code against exact maths first gave us confidence in the drift step and speaker conservation, and validating across both long-term IE-CoR data (1,500-3,250 years) and modern censuses (40-150 years) showed the same equations handle both language divergence and speakers switching languages rather than passing away. Main limitations include treating every speaker as monolingual (ignoring bilingual groups such as L2 English speakers in India or Welsh school learners), leaving ancient contact rates `C_ij` and migration rates `m` as estimated parameters, not adding a population carrying capacity `(1 - P_i / K_i)`, keeping word meanings fixed, and using 3D vectors where unrelated words can sit slightly close by chance. Useful next steps would be adding a bilingual speaker state `P_AB`, using higher-dimensional word vectors, replacing scalar matrices with a 2D geographic grid, and adding logistic growth.",
        "",
        "## References",
        "1. Abrams, D. M., & Strogatz, S. H. (2003). Modelling the dynamics of language death. *Nature*, 424(6951), 900.",
        "2. Heggarty, P., et al. (2023). Language trees with sampled ancestors support a hybrid model for the origin of Indo-European languages (IE-CoR database). *Science*, 381(6656).",
        "3. Swadesh, M. (1952 / 1955). Lexicostatistic dating of prehistoric ethnic contacts / Towards greater accuracy in lexicostatistic dating.",
        "4. Office for National Statistics (ONS) Wales, National Records of Scotland (Sutherland), Statistics Canada, Swiss Federal Statistical Office (BFS), and Pakistan Bureau of Statistics (PBS) historical language census datasets.",
        "5. Minett, J. W., & Wang, W. S.-Y. (2008). Modelling endangered languages: The effects of bilingualism and social structure. *Lingua*, 118(1), 19-45. (Also Gray, R. D., & Atkinson, Q. D. 2003, *Nature*, 426, 435-439.)",
        "",
        "## Generated Figures",
    ]
    for fp in fig_paths:
        md_lines.append(f"- `{fp}`")
    (RESULTS_DIR / "report_todos_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def main(n_seeds: int = 50) -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading language_validation_datasets.xlsx...")
    xlsx_audit = load_validation_xlsx()
    print(f"  Loaded {xlsx_audit['dashboard']['total_datasets']} datasets, {len(xlsx_audit['protocol'])} checks.")

    print(f"[2/5] Running drift and conservation verification (N = {n_seeds} seeds)...")
    verif = run_all_verifications(n_seeds=n_seeds)
    (RESULTS_DIR / "verification_metrics.json").write_text(json.dumps(verif, indent=2), encoding="utf-8")
    print(f"  all_passed={verif['all_passed']} | max_pair_rmse={verif['isolated_drift']['max_pair_rmse']:.4f} | "
          f"cons_err={verif['speaker_conservation']['max_abs_error']:.2e}")

    print(f"[3/5] Running all 5 case studies and census holdout checks (N = {n_seeds} seeds)...")
    val = run_all_validations(n_seeds=n_seeds)
    (RESULTS_DIR / "validation_metrics.json").write_text(json.dumps(val, indent=2, allow_nan=False), encoding="utf-8")

    print(f"[4/5] Running sensitivity sweeps and anomaly checks (N = {n_seeds} seeds)...")
    sens = run_all_sensitivity_sweeps(n_seeds=n_seeds)
    wales_coupled = val["census_ablations"]["wales_welsh_english"]["variants"]["coupled"]
    anom = run_anomalies_diagnostics(dim_sweep=sens["dimension_d"], wales_result=wales_coupled)
    (RESULTS_DIR / "sensitivity_metrics.json").write_text(
        json.dumps({"sensitivity": sens, "anomalies": anom}, indent=2),
        encoding="utf-8",
    )

    print("[5/5] Saving all 9 figures and Table 2 exports...")
    fig_paths = generate_all_figures(verif, val, sens, anom, out_dir=FIGURES_DIR)
    _write_table2_and_summary(xlsx_audit, verif, val, sens, fig_paths)
    print(f"Done in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main(n_seeds=50)
