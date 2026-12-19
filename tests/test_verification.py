"""Automated pytest verification suite (run via `pytest -v`)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np

from data_loaders import (
    get_iecor_similarity,
    load_census_series,
    load_historical_priors,
    load_swiss_4lang,
    load_validation_xlsx,
)
from events import ScheduledEvent
from simulation import LanguageSimulation, solve_sigma_t
from verification import (
    verify_extinction_freezing,
    verify_gram_schmidt_s0,
    verify_isolated_drift,
    verify_seed_reproducibility_and_events,
    verify_speaker_conservation,
)


def test_validation_xlsx_loader() -> None:
    wb = load_validation_xlsx()
    assert wb["dashboard"]["total_datasets"] == 30
    assert wb["dashboard"]["tier_counts"]["Tier 1"] == 22
    assert wb["dashboard"]["tier_counts"]["Tier 2"] == 5
    assert wb["dashboard"]["tier_counts"]["Tier 3"] == 3
    assert sum(wb["dashboard"]["region_counts"].values()) == 30
    assert len(wb["protocol"]) == 6
    assert "DS-06" in wb["catalog_by_id"]
    assert "DS-27" in wb["catalog_by_id"]


def test_iecor_and_census_loaders() -> None:
    assert abs(get_iecor_similarity("Latin", "Italian", non_loan=True) - 108 / 170) < 1e-5
    assert abs(get_iecor_similarity("Italian", "French", non_loan=True) - 132 / 170) < 1e-5
    assert abs(get_iecor_similarity("Sanskrit", "Pali", non_loan=True) - 122 / 167) < 1e-5
    assert abs(get_iecor_similarity("Welsh", "English", non_loan=True) - 26 / 170) < 1e-5
    assert abs(get_iecor_similarity("Punjabi", "Urdu", non_loan=True) - 133 / 170) < 1e-5

    wales = load_census_series("wales_welsh_english")
    assert len(wales) == 13
    assert [r["year"] for r in wales if r["split"] == "cal"][-1] == 1951.0
    assert [r["year"] for r in wales if r["split"] == "holdout"] == [1961.0, 1971.0, 1981.0]

    swiss4 = load_swiss_4lang()
    assert swiss4[-1]["year"] == 2000.0
    priors = load_historical_priors()
    assert priors["wrigley_schofield_vital_rates"]["baseline_death_rate_per_yr"] == 0.035


def test_sigma_t_solver_accuracy() -> None:
    rng = np.random.default_rng(1234)
    for dim in (3, 10):
        rho = 0.991276
        sig = solve_sigma_t(rho, dim)
        X = rng.chisquare(df=dim - 1, size=200_000)
        mc_rho = float(np.mean((1.0 + sig * sig * X) ** -0.5))
        assert abs(mc_rho - rho) < 2e-4


def test_isolated_drift_50seeds() -> None:
    res = verify_isolated_drift(
        n_seeds=50,
        total_years=2000.0,
        dt=25.0,
        rhos=(0.993762, 0.991276),
        dims=(3, 10),
    )
    assert res["passed"], f"Drift RMSE exceeded tolerance: {res['max_pair_rmse']}"
    # Check 3D naive unprojected drift has strictly worse RMSE than tangent-space drift
    key = "d3_rho0.991276"
    assert res["runs"][key]["pair_rmse"] < res["runs"][key]["naive_unprojected_rmse"] * 0.25


def test_speaker_conservation() -> None:
    res = verify_speaker_conservation()
    assert res["passed"], res
    assert res["n_branches"] >= 1


def test_gram_schmidt_s0() -> None:
    res = verify_gram_schmidt_s0()
    assert res["passed"], res


def test_extinction_freezing() -> None:
    res = verify_extinction_freezing()
    assert res["passed"], res


def test_seed_reproducibility_and_events() -> None:
    res = verify_seed_reproducibility_and_events()
    assert res["passed"], res


def test_event_revert_after_branching() -> None:
    events = [
        ScheduledEvent("PlagueDuringBranch", start_year=50.0, end_year=150.0, target_param="d", target="Proto", mode="set", value=0.040),
    ]
    sim = LanguageSimulation(
        names=["Proto"],
        pops=[1000.0],
        birth_rates=[0.045],
        death_rates=[0.035],
        statuses=[0.6],
        C_matrix=[[0.0]],
        P_split=1100.0,
        phi_split=0.30,
        max_langs=4,
        events=events,
        seed=5,
    )
    sim.run(total_years=200.0, dt=25.0)
    assert len(sim.branch_events) >= 1
    assert abs(sim.d[0] - 0.035) < 1e-12
