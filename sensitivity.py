"""Parameter sensitivity sweeps and Section 3.4 anomaly diagnostics.

Runs N-seed Monte Carlo sweeps across:
  1. Volatility exponent a (bifurcation around a = 1)
  2. Contact strength c (speaker shift + borrowing plateau)
  3. Prestige asymmetry s_A (with s_B = 1 - s_A)
  4. Migration stability ratio m / (b - d) (parent drainage for m > b - d)
  5. Vector dimensionality d in {3, 5, 10, 25, 50} (decay invariance + noise floor)
  6. DS-17 Roman paleodemographic scale envelopes (Scheidel vs. Mid vs. Harper)
and produces normalized Tornado dominance metrics plus all 4 anomaly panels.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from data_loaders import get_iecor_similarity, load_historical_priors, load_iecor_data
from events import ScheduledEvent
from simulation import LanguageSimulation, compute_ci95


def _sweep_volatility_a(n_seeds: int) -> dict[str, Any]:
    a_vals = [0.50, 0.75, 0.90, 1.00, 1.15, 1.35, 1.60]
    rows = []
    for a in a_vals:
        fb_end = []
        s_end = []
        ext_count = 0
        for s in range(n_seeds):
            sim = LanguageSimulation(
                names=["Majority", "Minority"],
                pops=[600_000.0, 400_000.0],
                birth_rates=[0.035, 0.035],
                death_rates=[0.035, 0.035],
                statuses=[0.60, 0.40],
                C_matrix=[[0.0, 0.008], [0.008, 0.0]],
                initial_similarity=0.20,
                rho=0.991276,
                a=a,
                lam=0.04,
                beta_pull=0.02,
                P_split=1e18,
                seed=s,
            ).run(total_years=1500.0, dt=25.0)
            tot = max(float(np.sum(sim.p)), 1e-12)
            fb = float(sim.p[1] / tot)
            fb_end.append(fb)
            s_end.append(float(sim.sim_history[-1][0, 1]))
            if sim.extinct[1] or fb < 0.01:
                ext_count += 1
        rows.append({
            "a": float(a),
            "minority_share_ci95": compute_ci95(fb_end),
            "sim_ab_ci95": compute_ci95(s_end),
            "extinction_prob": float(ext_count / n_seeds),
        })
    return {"values": a_vals, "rows": rows}


def _sweep_contact_c(n_seeds: int) -> dict[str, Any]:
    c_vals = [0.0, 0.001, 0.003, 0.006, 0.012, 0.020]
    rows = []
    for c in c_vals:
        fb_end = []
        s_end = []
        for s in range(n_seeds):
            sim = LanguageSimulation(
                names=["LangA", "LangB"],
                pops=[1_000_000.0, 900_000.0],
                birth_rates=[0.035, 0.035],
                death_rates=[0.035, 0.035],
                statuses=[0.62, 0.38],
                C_matrix=[[0.0, c], [c, 0.0]],
                shared_root=False,
                initial_similarity=0.0,
                rho=0.991027,
                a=1.10,
                lam=0.055,
                beta_pull=0.028,
                P_split=1e18,
                seed=s,
            ).run(total_years=2000.0, dt=25.0)
            tot = max(float(np.sum(sim.p)), 1e-12)
            fb_end.append(float(sim.p[1] / tot))
            s_end.append(float(sim.sim_history[-1][0, 1]))
        rows.append({
            "c": float(c),
            "minority_share_ci95": compute_ci95(fb_end),
            "sim_ab_ci95": compute_ci95(s_end),
        })
    return {"values": c_vals, "rows": rows}


def _sweep_retention_rho(n_seeds: int) -> dict[str, Any]:
    rho_vals = [0.985, 0.988, 0.9905, 0.9913, 0.9938, 0.996]
    rows = []
    for rho in rho_vals:
        fb_end = []
        s_end = []
        for s in range(n_seeds):
            sim = LanguageSimulation(
                names=["LangA", "LangB"],
                pops=[1_000_000.0, 900_000.0],
                birth_rates=[0.035, 0.035],
                death_rates=[0.035, 0.035],
                statuses=[0.62, 0.38],
                C_matrix=[[0.0, 0.00425], [0.00425, 0.0]],
                shared_root=True,
                rho=rho,
                a=1.10,
                lam=0.055,
                beta_pull=0.028,
                P_split=1e18,
                seed=s,
            ).run(total_years=2000.0, dt=25.0)
            tot = max(float(np.sum(sim.p)), 1e-12)
            fb_end.append(float(sim.p[1] / tot))
            s_end.append(float(sim.sim_history[-1][0, 1]))
        rows.append({
            "rho": float(rho),
            "minority_share_ci95": compute_ci95(fb_end),
            "sim_ab_ci95": compute_ci95(s_end),
        })
    return {"values": rho_vals, "rows": rows}


def _sweep_borrowing_lam(n_seeds: int) -> dict[str, Any]:
    lam_vals = [0.0, 0.015, 0.055, 0.120, 0.220, 0.350]
    rows = []
    for lam in lam_vals:
        fb_end = []
        s_end = []
        for s in range(n_seeds):
            sim = LanguageSimulation(
                names=["LangA", "LangB"],
                pops=[1_000_000.0, 900_000.0],
                birth_rates=[0.035, 0.035],
                death_rates=[0.035, 0.035],
                statuses=[0.62, 0.38],
                C_matrix=[[0.0, 0.00425], [0.00425, 0.0]],
                shared_root=False,
                initial_similarity=0.0,
                rho=0.991027,
                a=1.10,
                lam=lam,
                beta_pull=0.028,
                P_split=1e18,
                seed=s,
            ).run(total_years=2000.0, dt=25.0)
            tot = max(float(np.sum(sim.p)), 1e-12)
            fb_end.append(float(sim.p[1] / tot))
            s_end.append(float(sim.sim_history[-1][0, 1]))
        rows.append({
            "lam": float(lam),
            "minority_share_ci95": compute_ci95(fb_end),
            "sim_ab_ci95": compute_ci95(s_end),
        })
    return {"values": lam_vals, "rows": rows}


def _sweep_pull_beta(n_seeds: int) -> dict[str, Any]:
    beta_vals = [0.0, 0.010, 0.028, 0.060, 0.110, 0.180]
    rows = []
    for beta in beta_vals:
        fb_end = []
        s_end = []
        for s in range(n_seeds):
            sim = LanguageSimulation(
                names=["LangA", "LangB"],
                pops=[1_000_000.0, 900_000.0],
                birth_rates=[0.035, 0.035],
                death_rates=[0.035, 0.035],
                statuses=[0.62, 0.38],
                C_matrix=[[0.0, 0.00425], [0.00425, 0.0]],
                shared_root=False,
                initial_similarity=0.0,
                rho=0.991027,
                a=1.10,
                lam=0.055,
                beta_pull=beta,
                P_split=1e18,
                seed=s,
            ).run(total_years=2000.0, dt=25.0)
            tot = max(float(np.sum(sim.p)), 1e-12)
            fb_end.append(float(sim.p[1] / tot))
            s_end.append(float(sim.sim_history[-1][0, 1]))
        rows.append({
            "beta_pull": float(beta),
            "minority_share_ci95": compute_ci95(fb_end),
            "sim_ab_ci95": compute_ci95(s_end),
        })
    return {"values": beta_vals, "rows": rows}


def _sweep_prestige_sA(n_seeds: int) -> dict[str, Any]:
    s_vals = [0.35, 0.45, 0.50, 0.55, 0.65, 0.75]
    rows = []
    for sa in s_vals:
        fb_end = []
        s_end = []
        for s in range(n_seeds):
            sim = LanguageSimulation(
                names=["LangA", "LangB"],
                pops=[1_000_000.0, 900_000.0],
                birth_rates=[0.035, 0.035],
                death_rates=[0.035, 0.035],
                statuses=[sa, 1.0 - sa],
                C_matrix=[[0.0, 0.006], [0.006, 0.0]],
                initial_similarity=0.20,
                rho=0.991027,
                a=1.15,
                lam=0.04,
                beta_pull=0.02,
                P_split=1e18,
                seed=s,
            ).run(total_years=1500.0, dt=25.0)
            tot = max(float(np.sum(sim.p)), 1e-12)
            fb_end.append(float(sim.p[1] / tot))
            s_end.append(float(sim.sim_history[-1][0, 1]))
        rows.append({
            "s_A": float(sa),
            "minority_share_ci95": compute_ci95(fb_end),
            "sim_ab_ci95": compute_ci95(s_end),
        })
    return {"values": s_vals, "rows": rows}


def _sweep_migration_ratio(n_seeds: int) -> dict[str, Any]:
    net_g = 0.0006
    ratios = [0.0, 0.25, 0.50, 0.85, 1.00, 1.30, 1.80]
    rows = []
    for r in ratios:
        m = r * net_g
        p_ratios = []
        c_ratios = []
        for s in range(min(n_seeds, 20)):
            sim = LanguageSimulation(
                names=["Parent", "Child"],
                pops=[1000.0, 300.0],
                birth_rates=[0.035 + net_g, 0.035 + net_g],
                death_rates=[0.035, 0.035],
                statuses=[0.5, 0.5],
                C_matrix=[[0.0, 0.0], [0.0, 0.0]],
                M_matrix=[[0.0, m], [0.0, 0.0]],
                shared_root=True,
                rho=0.993762,
                P_split=1e18,
                seed=s,
            ).run(total_years=2000.0, dt=25.0)
            p_ratios.append(float(sim.p[0] / 1000.0))
            c_ratios.append(float(sim.p[1] / 300.0))
        rows.append({
            "ratio_m_over_bd": float(r),
            "m": float(m),
            "parent_ratio_ci95": compute_ci95(p_ratios),
            "child_ratio_ci95": compute_ci95(c_ratios),
            "drains_parent": bool(np.mean(p_ratios) < 1.0),
        })
    return {"net_growth_bd": net_g, "values": ratios, "rows": rows}


def _sweep_dimension_d(n_seeds: int) -> dict[str, Any]:
    dims = [3, 5, 10, 25, 50]
    rho = 0.991276
    theo_2000 = rho ** 160.0
    rows = []
    for d in dims:
        iso_end = []
        unrel_floor = []
        for s in range(n_seeds):
            sim_iso = LanguageSimulation(
                names=["A", "B"],
                pops=[1000.0, 1000.0],
                birth_rates=[0.035, 0.035],
                death_rates=[0.035, 0.035],
                statuses=[0.5, 0.5],
                C_matrix=[[0.0, 0.0], [0.0, 0.0]],
                shared_root=True,
                num_words=100,
                dim=d,
                rho=rho,
                P_split=1e18,
                seed=s,
            ).run(total_years=2000.0, dt=25.0)
            iso_end.append(float(sim_iso.sim_history[-1][0, 1]))

            sim_unrel = LanguageSimulation(
                names=["U1", "U2"],
                pops=[1000.0, 1000.0],
                birth_rates=[0.035, 0.035],
                death_rates=[0.035, 0.035],
                statuses=[0.5, 0.5],
                C_matrix=[[0.0, 0.0], [0.0, 0.0]],
                shared_root=False,
                num_words=100,
                dim=d,
                rho=rho,
                P_split=1e18,
                seed=1000 + s,
            )
            unrel_floor.append(float(sim_unrel.similarity_matrix(clip=True)[0, 1]))

        analytical_floor = 1.0 / math.sqrt(2.0 * math.pi * d * 100.0)
        rows.append({
            "dim": int(d),
            "iso_2000yr_ci95": compute_ci95(iso_end),
            "theo_rho_160": float(theo_2000),
            "unrelated_floor_ci95": compute_ci95(unrel_floor),
            "analytical_clipped_floor": float(analytical_floor),
        })
    return {"values": dims, "rho": rho, "rows": rows}


def _sweep_roman_scale_envelope(n_seeds: int) -> dict[str, Any]:
    priors = load_historical_priors()
    iecor = load_iecor_data()
    rho_rom = iecor["ancestral_rates"]["Romance"]["rho_25yr"]
    envs = priors["roman_regional_envelopes"]
    t_rg = get_iecor_similarity("Italian", "French", non_loan=True)
    t_rd = get_iecor_similarity("Italian", "Romanian", non_loan=True)
    t_gd = get_iecor_similarity("French", "Romanian", non_loan=True)

    regimes = [
        ("Low-Count\n(Scheidel)", envs["low_count_scheidel"]),
        ("Mid-Provincial\n(Baseline)", envs["mid_provincial_baseline"]),
        ("High-Count\n(Harper)", envs["high_count_harper"]),
    ]
    rows = []
    for label, pop_map in regimes:
        pops = [pop_map["Rome"], pop_map["Gaul"], pop_map["Dacia"]]
        rg, rd, gd = [], [], []
        for s in range(n_seeds):
            evs = [
                ScheduledEvent("Aurelian", start_year=171.0, target_param="C", target=("Rome", "Dacia"), mode="set", value=0.0023)
            ]
            sim = LanguageSimulation(
                names=["Rome", "Gaul", "Dacia"],
                pops=pops,
                birth_rates=[0.03524, 0.03520, 0.03518],
                death_rates=[0.0350, 0.0350, 0.0350],
                statuses=[0.65, 0.54, 0.44],
                C_matrix=[
                    [0.0, 0.0063, 0.0046],
                    [0.0063, 0.0, 0.0008],
                    [0.0046, 0.0008, 0.0],
                ],
                shared_root=True,
                rho=rho_rom,
                a=0.58,
                lam=0.220,
                beta_pull=0.110,
                P_split=1e18,
                events=evs,
                seed=s,
            ).run(total_years=2000.0, dt=25.0)
            S = sim.sim_history[-1]
            rg.append(float(S[0, 1]))
            rd.append(float(S[0, 2]))
            gd.append(float(S[1, 2]))
        c_rg, c_rd, c_gd = compute_ci95(rg), compute_ci95(rd), compute_ci95(gd)
        rmse = float(math.sqrt(((c_rg["mean"] - t_rg) ** 2 + (c_rd["mean"] - t_rd) ** 2 + (c_gd["mean"] - t_gd) ** 2) / 3.0))
        rows.append({
            "label": label,
            "initial_pops": pops,
            "Rome-Gaul": c_rg,
            "Rome-Dacia": c_rd,
            "Gaul-Dacia": c_gd,
            "rmse": rmse,
            "rank_preserved": bool(c_rg["mean"] > c_rd["mean"] > c_gd["mean"]),
        })
    return {"targets": {"Rome-Gaul": t_rg, "Rome-Dacia": t_rd, "Gaul-Dacia": t_gd}, "rows": rows}


def run_all_sensitivity_sweeps(n_seeds: int = 50) -> dict[str, Any]:
    """Execute all 9 sensitivity sweeps and rank parameter dominance via Tornado swing."""
    va = _sweep_volatility_a(n_seeds)
    cc = _sweep_contact_c(n_seeds)
    ps = _sweep_prestige_sA(n_seeds)
    rr = _sweep_retention_rho(n_seeds)
    bl = _sweep_borrowing_lam(n_seeds)
    pb = _sweep_pull_beta(n_seeds)
    mr = _sweep_migration_ratio(n_seeds)
    dd = _sweep_dimension_d(n_seeds)
    re = _sweep_roman_scale_envelope(n_seeds)

    def _swing(rows: list[dict[str, Any]], key: str) -> float:
        vals = [r[key]["mean"] for r in rows]
        return float(max(vals) - min(vals))

    # Tornado dominance table (normalized span in share f_B and similarity S_AB)
    tornado = [
        {"parameter": "Exponent (a)", "delta_minority_share": _swing(va["rows"], "minority_share_ci95"), "delta_sim_ab": _swing(va["rows"], "sim_ab_ci95")},
        {"parameter": "Prestige (s_A)", "delta_minority_share": _swing(ps["rows"], "minority_share_ci95"), "delta_sim_ab": _swing(ps["rows"], "sim_ab_ci95")},
        {"parameter": "Contact (c)", "delta_minority_share": _swing(cc["rows"], "minority_share_ci95"), "delta_sim_ab": _swing(cc["rows"], "sim_ab_ci95")},
        {"parameter": "Retention (rho)", "delta_minority_share": _swing(rr["rows"], "minority_share_ci95"), "delta_sim_ab": _swing(rr["rows"], "sim_ab_ci95")},
        {"parameter": "Borrowing (lam)", "delta_minority_share": _swing(bl["rows"], "minority_share_ci95"), "delta_sim_ab": _swing(bl["rows"], "sim_ab_ci95")},
        {"parameter": "Gradual pull (beta)", "delta_minority_share": _swing(pb["rows"], "minority_share_ci95"), "delta_sim_ab": _swing(pb["rows"], "sim_ab_ci95")},
        {"parameter": "Dimension (d)", "delta_minority_share": 0.0, "delta_sim_ab": _swing(dd["rows"], "iso_2000yr_ci95")},
        {
            "parameter": "Roman pop. scale",
            "delta_minority_share": 0.0,
            "delta_sim_ab": float(max(r["Rome-Dacia"]["mean"] for r in re["rows"]) - min(r["Rome-Dacia"]["mean"] for r in re["rows"])),
        },
    ]
    tornado.sort(key=lambda x: x["delta_minority_share"] + x["delta_sim_ab"], reverse=True)

    return {
        "n_seeds": int(n_seeds),
        "volatility_a": va,
        "contact_c": cc,
        "prestige_sA": ps,
        "retention_rho": rr,
        "borrowing_lam": bl,
        "pull_beta": pb,
        "migration_ratio": mr,
        "dimension_d": dd,
        "roman_scale_envelope": re,
        "tornado": tornado,
    }


def run_anomalies_diagnostics(
    dim_sweep: dict[str, Any] | None = None,
    wales_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate clean diagnostics for all 4 Section 3.4 anomalies."""
    priors = load_historical_priors()
    if dim_sweep is None:
        dim_sweep = _sweep_dimension_d(n_seeds=50)

    # Anomaly 1: Parent-population drainage trajectories for m/(b-d) = 0.4, 0.85, 1.3, 1.8
    net_g = 0.0006
    drain_ratios = [0.40, 0.85, 1.30, 1.80]
    drain_trajs = {}
    drain_years = None
    for r in drain_ratios:
        sim = LanguageSimulation(
            names=["Parent", "Child"],
            pops=[1000.0, 300.0],
            birth_rates=[0.035 + net_g, 0.035 + net_g],
            death_rates=[0.035, 0.035],
            statuses=[0.5, 0.5],
            C_matrix=[[0.0, 0.0], [0.0, 0.0]],
            M_matrix=[[0.0, r * net_g], [0.0, 0.0]],
            shared_root=True,
            rho=0.993762,
            P_split=1e18,
            seed=7,
        ).run(total_years=2000.0, dt=25.0)
        drain_years = sim.times
        drain_trajs[f"{r:.2f}"] = [float(p[0]) for p in sim.pop_history]

    # Anomaly 2: Borrowing equilibrium plateau vs. isolated decay to zero (4,000 yrs)
    plat_curves = {}
    plat_years = None
    for c_val, lbl in ((0.0, "Isolated (c=0)"), (0.004, "Moderate (c=0.004)"), (0.010, "Strong (c=0.010)")):
        acc = np.zeros(161, dtype=float)
        for s in range(25):
            sim = LanguageSimulation(
                names=["A", "B"],
                pops=[1_000_000.0, 1_000_000.0],
                birth_rates=[0.035, 0.035],
                death_rates=[0.035, 0.035],
                statuses=[0.5, 0.5],
                C_matrix=[[0.0, c_val], [c_val, 0.0]],
                shared_root=True,
                rho=0.991276,
                a=0.70,
                lam=0.14,
                beta_pull=0.07,
                P_split=1e18,
                seed=s,
            ).run(total_years=4000.0, dt=25.0)
            plat_years = sim.times
            acc += np.array([float(S[0, 1]) for S in sim.sim_history])
        plat_curves[lbl] = (acc / 25.0).tolist()

    # Anomaly 3: Clipped finite-sample cosine noise floor vs d
    noise_floor = {
        "dims": [r["dim"] for r in dim_sweep["rows"]],
        "empirical_mean": [r["unrelated_floor_ci95"]["mean"] for r in dim_sweep["rows"]],
        "empirical_ci95_low": [r["unrelated_floor_ci95"]["ci95_low"] for r in dim_sweep["rows"]],
        "empirical_ci95_high": [r["unrelated_floor_ci95"]["ci95_high"] for r in dim_sweep["rows"]],
        "analytical_floor": [r["analytical_clipped_floor"] for r in dim_sweep["rows"]],
    }

    # Anomaly 4: Post-policy Wales residuals + India C-17 L1/L2 gap
    wales_anom = None
    if wales_result is not None:
        years = wales_result["years"]
        res_pp = [100.0 * (m - o) for m, o in zip(wales_result["mean_sim_share_a"], wales_result["obs_share_a"])]
        wales_anom = {
            "years": years,
            "splits": wales_result["splits"],
            "flags": wales_result["flags"],
            "residuals_pp_no_policy": res_pp,
        }

    return {
        "parent_drainage": {"years": drain_years, "net_growth": net_g, "trajectories": drain_trajs},
        "borrowing_plateau": {"years": plat_years, "curves": plat_curves},
        "noise_floor_vs_d": noise_floor,
        "wales_post_policy_residuals": wales_anom,
        "india_bilingualism_gap": priors["india_bilingualism_gap"],
    }
