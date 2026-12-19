"""Regression tests for empirical dataset auditing and census validation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_loaders import load_validation_xlsx
from validation import calibrate_census_case, run_protocol_test5_coupling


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


def test_canada_coexistence_holdout() -> None:
    res = calibrate_census_case("canada_french_english", coupling_mode="coupled", n_seeds=8)
    assert res["fit"]["a"] < 1.0
    assert res["holdout_metrics"]["rmse_share_pp"] < 2.0
    assert res["holdout_metrics"]["rmse_share_pp"] < res["opposite_regime_benchmark"]["holdout_rmse_pp"]


def test_protocol_test5_lopo_coupling() -> None:
    p5 = run_protocol_test5_coupling(n_seeds=8)
    assert p5["coupled_improves_mean_lopo"] is True
