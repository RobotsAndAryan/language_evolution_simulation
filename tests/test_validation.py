"""Regression tests for empirical dataset auditing and census validation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_loaders import load_validation_xlsx
from validation import (
    calibrate_census_case,
    run_ablation_suite,
    run_case4_contact_borrowing,
    run_protocol_test5_coupling,
)


def test_validation_xlsx_audit() -> None:
    audit = load_validation_xlsx()
    dash = audit["dashboard"]
    assert dash["total_datasets"] == 30
    assert dash["tier_counts"]["Tier 1"] == 22
    assert dash["tier_counts"]["Tier 2"] == 5
    assert dash["tier_counts"]["Tier 3"] == 3
    assert len(audit["protocol"]) == 6


def test_sutherland_extinction_holdout() -> None:
    res = calibrate_census_case("sutherland_gaelic_english", coupling_mode="coupled", n_seeds=8)
    assert res["fit"]["a"] > 1.0
    assert res["holdout_metrics"]["rmse_share_pp"] < 3.5
    assert res["holdout_metrics"]["rmse_share_pp"] < res["opposite_regime_benchmark"]["holdout_rmse_pp"]
    assert "naive_baselines" in res
    assert res["holdout_metrics"]["rmse_share_pp"] < res["naive_baselines"]["last_cal_rmse_pp"]
    assert res["holdout_metrics"]["rmse_share_pp"] < res["naive_baselines"]["linear_trend_rmse_pp"]


def test_canada_coexistence_holdout() -> None:
    res = calibrate_census_case("canada_french_english", coupling_mode="coupled", n_seeds=8)
    assert res["fit"]["a"] < 1.0
    assert res["holdout_metrics"]["rmse_share_pp"] < 2.0
    assert res["holdout_metrics"]["rmse_share_pp"] < res["opposite_regime_benchmark"]["holdout_rmse_pp"]
    assert "naive_baselines" in res
    assert res["holdout_metrics"]["rmse_share_pp"] < res["naive_baselines"]["last_cal_rmse_pp"]
    assert res["holdout_metrics"]["rmse_share_pp"] < res["naive_baselines"]["linear_trend_rmse_pp"]


def test_protocol_test5_lopo_coupling() -> None:
    p5 = run_protocol_test5_coupling(n_seeds=8)
    assert p5["coupled_improves_mean_lopo"] is True


def test_paired_ttest_ablation_and_borrowing() -> None:
    abl = run_ablation_suite(
        cases=("wales_welsh_english", "canada_french_english"), n_seeds=6
    )
    assert set(abl.keys()) == {"wales_welsh_english", "canada_french_english"}
    for entry in abl.values():
        t0 = entry["paired_ttest_coupled_vs_no_switch"]
        tu = entry["paired_ttest_coupled_vs_uncoupled"]
        assert t0["df"] == 5 and tu["df"] == 5
        assert 0.0 < t0["p_val"] <= 1.0 and 0.0 < t0["p_val_holm"] <= 1.0
        assert 0.0 < tu["p_val"] <= 1.0 and 0.0 < tu["p_val_holm"] <= 1.0
        assert t0["mean_diff_pp"] < 0.0 and t0["p_val"] < 0.01

    c4a = run_case4_contact_borrowing(n_seeds=6)
    tc = c4a["paired_ttest_coupled_vs_no_contact"]
    assert tc["df"] == 5
    assert tc["mean_diff"] > 0.1 and tc["t_stat"] > 0.0 and tc["p_val"] < 0.05

    p5 = run_protocol_test5_coupling(n_seeds=6)
    tp5 = p5["paired_ttest_4pair_mean_coupled_vs_uncoupled"]
    assert tp5["df"] == 5
    assert tp5["mean_diff_pp"] < 0.0 and tp5["p_val"] < 0.01
    t_gal = p5["panels"]["galicia_galician_spanish"]["paired_ttest_coupled_vs_uncoupled"]
    assert t_gal["deterministic_zero_variance"] is True
    assert t_gal["t_stat"] is None and t_gal["p_val"] is None
