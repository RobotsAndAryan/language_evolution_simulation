"""Analytical verification suite for the hybrid language evolution simulator.

Covers Section 3.1 and Validation Protocol Test 1:
  1. Isolated drift Monte Carlo (N >= 50 seeds, c = 0, m = 0) vs. exact rho^(2n)
     pairwise decay and rho^n ancestor-descendant decay, plus comparison against
     naive unprojected 3D Gaussian rescaling to show radial-loss bias removal.
  2. Exact speaker conservation when b_i == d_i and I_i == 0 (including branching).
  3. Exact Gram-Schmidt S_0 initialisation across real IE-CoR census starting values.
  4. Extinction detection and permanent word-vector freezing when P_i < 1.
  5. Deterministic seed reproducibility and EventScheduler auto-revert restoration.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from events import ScheduledEvent
from simulation import (
    LanguageSimulation,
    build_correlated_words,
    compute_ci95,
)


def _naive_unprojected_drift_ensemble(
    rho: float,
    dim: int,
    n_steps: int,
    n_seeds: int,
    num_words: int = 100,
) -> np.ndarray:
    """Replicate naive v' = (rho*v + sqrt(1-rho^2)*eps)/||...|| without tangent projection."""
    sims = np.zeros((n_seeds, n_steps + 1), dtype=float)
    sims[:, 0] = 1.0
    sqrt_factor = math.sqrt(max(0.0, 1.0 - rho * rho))
    noise_sd = 1.0 / math.sqrt(dim)

    for s_idx in range(n_seeds):
        rng = np.random.default_rng(1000 + s_idx)
        root = rng.normal(0.0, 1.0, size=(num_words, dim))
        root /= np.linalg.norm(root, axis=-1, keepdims=True)
        vA = root.copy()
        vB = root.copy()
        for step in range(1, n_steps + 1):
            for v in (vA, vB):
                eps = rng.normal(0.0, noise_sd, size=v.shape)
                nv = rho * v + sqrt_factor * eps
                v[:] = nv / np.linalg.norm(nv, axis=-1, keepdims=True)
            sims[s_idx, step] = float(np.clip(np.mean(np.sum(vA * vB, axis=-1)), 0.0, 1.0))
    return sims


def verify_isolated_drift(
    n_seeds: int = 50,
    total_years: float = 2000.0,
    dt: float = 25.0,
    rhos: Sequence[float] = (0.993762, 0.991276, 0.990527),
    dims: Sequence[int] = (3, 10),
) -> dict[str, Any]:
    """Run N-seed isolated drift verification across IE-CoR retention rates and dimensions."""
    n_steps = int(round(total_years / dt))
    years = [step * dt for step in range(n_steps + 1)]
    step_idx = np.arange(n_steps + 1, dtype=float)

    results: dict[str, Any] = {
        "n_seeds": int(n_seeds),
        "total_years": float(total_years),
        "dt": float(dt),
        "years": years,
        "runs": {},
    }

    for dim in dims:
        for rho in rhos:
            key = f"d{dim}_rho{rho:.6f}"
            pair_mat = np.zeros((n_seeds, n_steps + 1), dtype=float)
            anc_mat = np.zeros((n_seeds, n_steps + 1), dtype=float)
            for s in range(n_seeds):
                sim = LanguageSimulation(
                    names=["IsoA", "IsoB"],
                    pops=[1000.0, 1000.0],
                    birth_rates=[0.035, 0.035],
                    death_rates=[0.035, 0.035],
                    statuses=[0.5, 0.5],
                    C_matrix=[[0.0, 0.0], [0.0, 0.0]],
                    shared_root=True,
                    num_words=100,
                    dim=dim,
                    rho=rho,
                    P_split=1e18,
                    max_langs=2,
                    seed=s,
                )
                sim.run(total_years=total_years, dt=dt)
                pair_mat[s, :] = [float(S[0, 1]) for S in sim.sim_history]
                anc_mat[s, :] = [float(np.mean(a)) for a in sim.ancestor_sim_history]

            theo_pair = rho ** (2.0 * step_idx)
            theo_anc = rho ** step_idx

            pair_stats = [compute_ci95(pair_mat[:, k]) for k in range(n_steps + 1)]
            anc_stats = [compute_ci95(anc_mat[:, k]) for k in range(n_steps + 1)]

            pair_mean = np.array([st["mean"] for st in pair_stats])
            pair_lo = np.array([st["ci95_low"] for st in pair_stats])
            pair_hi = np.array([st["ci95_high"] for st in pair_stats])
            anc_mean = np.array([st["mean"] for st in anc_stats])
            anc_lo = np.array([st["ci95_low"] for st in anc_stats])
            anc_hi = np.array([st["ci95_high"] for st in anc_stats])

            pair_err = pair_mean - theo_pair
            anc_err = anc_mean - theo_anc
            # Exclude t=0 where CI width is 0 trivially, check coverage over steps 1..n_steps
            pair_cov = float(np.mean((theo_pair[1:] >= pair_lo[1:]) & (theo_pair[1:] <= pair_hi[1:])))
            anc_cov = float(np.mean((theo_anc[1:] >= anc_lo[1:]) & (theo_anc[1:] <= anc_hi[1:])))

            entry: dict[str, Any] = {
                "dim": int(dim),
                "rho": float(rho),
                "pair_mean": pair_mean.tolist(),
                "pair_ci95_low": pair_lo.tolist(),
                "pair_ci95_high": pair_hi.tolist(),
                "pair_theo_rho_2n": theo_pair.tolist(),
                "pair_rmse": float(np.sqrt(np.mean(pair_err ** 2))),
                "pair_mae": float(np.mean(np.abs(pair_err))),
                "pair_max_abs_err": float(np.max(np.abs(pair_err))),
                "pair_ci95_coverage": pair_cov,
                "anc_mean": anc_mean.tolist(),
                "anc_ci95_low": anc_lo.tolist(),
                "anc_ci95_high": anc_hi.tolist(),
                "anc_theo_rho_n": theo_anc.tolist(),
                "anc_rmse": float(np.sqrt(np.mean(anc_err ** 2))),
                "anc_mae": float(np.mean(np.abs(anc_err))),
                "anc_ci95_coverage": anc_cov,
            }

            if dim == 3 and abs(rho - 0.991276) < 1e-4:
                naive_mat = _naive_unprojected_drift_ensemble(rho, dim=3, n_steps=n_steps, n_seeds=n_seeds)
                naive_stats = [compute_ci95(naive_mat[:, k]) for k in range(n_steps + 1)]
                naive_mean = np.array([st["mean"] for st in naive_stats])
                entry["naive_unprojected_mean"] = naive_mean.tolist()
                entry["naive_unprojected_ci95_low"] = [st["ci95_low"] for st in naive_stats]
                entry["naive_unprojected_ci95_high"] = [st["ci95_high"] for st in naive_stats]
                entry["naive_unprojected_rmse"] = float(np.sqrt(np.mean((naive_mean - theo_pair) ** 2)))
                entry["naive_unprojected_final_bias"] = float(naive_mean[-1] - theo_pair[-1])

            results["runs"][key] = entry

    all_rmses = [v["pair_rmse"] for v in results["runs"].values()]
    all_covs = [v["pair_ci95_coverage"] for v in results["runs"].values()]
    results["max_pair_rmse"] = float(max(all_rmses))
    results["mean_ci95_coverage"] = float(np.mean(all_covs))
    results["passed"] = bool(results["max_pair_rmse"] < 0.025)
    return results


def verify_speaker_conservation(total_years: float = 1000.0, dt: float = 25.0) -> dict[str, Any]:
    """Verify sum(P_i) is conserved when b_i == d_i and I_i == 0, including branching."""
    sim = LanguageSimulation(
        names=["A", "B", "C"],
        pops=[1200.0, 950.0, 750.0],
        birth_rates=[0.035, 0.035, 0.035],
        death_rates=[0.035, 0.035, 0.035],
        statuses=[0.65, 0.50, 0.35],
        C_matrix=[
            [0.0, 0.008, 0.002],
            [0.008, 0.0, 0.003],
            [0.002, 0.003, 0.0],
        ],
        M_matrix=[
            [0.0, 0.0004, 0.0],
            [0.0, 0.0, 0.0002],
            [0.0, 0.0, 0.0],
        ],
        shared_root=True,
        a=1.15,
        rho=0.991276,
        P_split=1350.0,
        phi_split=0.35,
        branch_c=0.001,
        max_langs=6,
        seed=123,
    )
    init_total = float(np.sum(sim.p))
    sim.run(total_years=total_years, dt=dt)
    totals = [float(np.sum(p)) for p in sim.pop_history]
    max_abs_err = max(abs(tot - init_total) for tot in totals)
    rel_err = max_abs_err / init_total
    return {
        "initial_total": init_total,
        "final_total": totals[-1],
        "n_langs_final": len(sim.names),
        "n_branches": len(sim.branch_events),
        "max_abs_error": float(max_abs_err),
        "max_rel_error": float(rel_err),
        "passed": bool(max_abs_err < 1e-6),
    }


def verify_gram_schmidt_s0(
    targets: Sequence[float] = (0.0, 0.152941, 0.200000, 0.529412, 0.782353, 0.800000, 1.0),
) -> dict[str, Any]:
    """Verify Gram-Schmidt initialisation matches S_0 exactly across IE-CoR census targets."""
    rng = np.random.default_rng(77)
    checks = []
    max_err = 0.0
    for s0 in targets:
        L = build_correlated_words(rng, n=2, num_words=100, dim=3, initial_similarity=s0)
        raw_mean = float(np.mean(np.sum(L[0] * L[1], axis=-1)))
        err = abs(raw_mean - s0)
        max_err = max(max_err, err)
        checks.append({"target_s0": float(s0), "actual_mean_dot": raw_mean, "abs_err": float(err)})
    return {
        "checks": checks,
        "max_abs_err": float(max_err),
        "passed": bool(max_err < 1e-12),
    }


def verify_extinction_freezing() -> dict[str, Any]:
    """Verify an endangered language crosses P_i < 1, is flagged extinct, and stops drifting."""
    sim = LanguageSimulation(
        names=["Majority", "Endangered"],
        pops=[5000.0, 5.0],
        birth_rates=[0.035, 0.035],
        death_rates=[0.035, 0.035],
        statuses=[0.85, 0.15],
        C_matrix=[[0.0, 0.05], [0.05, 0.0]],
        shared_root=False,
        a=1.5,
        rho=0.985,
        P_split=1e18,
        extinction_threshold=1.0,
        seed=9,
    )
    sim.run(total_years=1000.0, dt=25.0)
    if not bool(sim.extinct[1]):
        return {"passed": False, "reason": "Endangered language did not go extinct within 1000 yrs."}

    ext_year = sim.extinction_events[0][0]
    ext_step = int(round(ext_year / 25.0))
    frozen_L = sim.L[1].copy()
    frozen_p = float(sim.p[1])
    # Run 20 more generations (500 yrs) and assert exact zero change in L[1] and p[1]
    sim.run(total_years=500.0, dt=25.0)
    frob_diff = float(np.linalg.norm(sim.L[1] - frozen_L))
    pop_diff = float(abs(sim.p[1] - frozen_p))
    return {
        "extinction_year": float(ext_year),
        "extinction_step": ext_step,
        "frozen_pop": frozen_p,
        "post_ext_vec_frob_diff": frob_diff,
        "post_ext_pop_diff": pop_diff,
        "passed": bool(frob_diff == 0.0 and pop_diff == 0.0),
    }


def verify_seed_reproducibility_and_events() -> dict[str, Any]:
    """Verify deterministic seed replay and exact EventScheduler auto-revert restoration."""
    def _make_sim() -> LanguageSimulation:
        events = [
            ScheduledEvent("Plague", start_year=100.0, end_year=125.0, target_param="d", target=None, mode="set", value=0.050),
            ScheduledEvent("TradeCut", start_year=150.0, end_year=200.0, target_param="C", target=("A", "B"), mode="set", value=0.0),
        ]
        return LanguageSimulation(
            names=["A", "B"],
            pops=[1000.0, 900.0],
            birth_rates=[0.0355, 0.0353],
            death_rates=[0.0350, 0.0350],
            statuses=[0.6, 0.4],
            C_matrix=[[0.0, 0.008], [0.008, 0.0]],
            shared_root=True,
            rho=0.991276,
            P_split=1e18,
            events=events,
            seed=2026,
        )

    s1 = _make_sim().run(total_years=300.0, dt=25.0)
    s2 = _make_sim().run(total_years=300.0, dt=25.0)

    pop_diff = float(np.max(np.abs(s1.p - s2.p)))
    vec_diff = float(np.max(np.abs(s1.L - s2.L)))
    d_reverted = bool(np.allclose(s1.d, [0.0350, 0.0350]))
    c_reverted = bool(abs(s1.C[0, 1] - 0.008) < 1e-12 and abs(s1.C[1, 0] - 0.008) < 1e-12)
    n_log = len(s1.event_log)
    return {
        "pop_replay_diff": pop_diff,
        "vec_replay_diff": vec_diff,
        "death_rate_reverted": d_reverted,
        "contact_matrix_reverted": c_reverted,
        "event_log_entries": n_log,
        "passed": bool(pop_diff == 0.0 and vec_diff == 0.0 and d_reverted and c_reverted and n_log == 4),
    }


def run_all_verifications(n_seeds: int = 50) -> dict[str, Any]:
    """Execute the full verification suite and return a structured summary dict."""
    iso = verify_isolated_drift(n_seeds=n_seeds)
    cons = verify_speaker_conservation()
    gs = verify_gram_schmidt_s0()
    ext = verify_extinction_freezing()
    repro = verify_seed_reproducibility_and_events()
    all_passed = all(x["passed"] for x in (iso, cons, gs, ext, repro))
    return {
        "all_passed": bool(all_passed),
        "isolated_drift": iso,
        "speaker_conservation": cons,
        "gram_schmidt_s0": gs,
        "extinction_freezing": ext,
        "reproducibility_and_events": repro,
    }


if __name__ == "__main__":
    summary = run_all_verifications(n_seeds=50)
    print("Verification all_passed:", summary["all_passed"])
    print("  isolated_drift max_pair_rmse:", f"{summary['isolated_drift']['max_pair_rmse']:.5f}")
    print("  isolated_drift mean_ci95_coverage:", f"{summary['isolated_drift']['mean_ci95_coverage']:.3f}")
    print("  speaker_conservation max_abs_err:", f"{summary['speaker_conservation']['max_abs_error']:.3e}")
    print("  gram_schmidt max_abs_err:", f"{summary['gram_schmidt_s0']['max_abs_err']:.3e}")
    print("  extinction_freezing:", summary["extinction_freezing"])
    print("  reproducibility_and_events:", summary["reproducibility_and_events"])
