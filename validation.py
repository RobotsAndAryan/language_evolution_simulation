"""Empirical validation suite: all 5 Case Studies and 6 Protocol Tests.

Integrates:
  - IE-CoR v1.2 CLDF pairwise similarities & branch retention rates (DS-27)
  - Modern national censuses with strict chronological calibration/holdout splits:
      * DS-06 ONS Wales (1891-1951 cal -> 1961-1981 holdout -> 1991-2021 policy)
      * DS-07 NRS Sutherland Gaelic (1881-1921 cal -> 1931-1971 holdout)
      * DS-21 Statistics Canada EN/FR (1951-1991 cal -> 1996-2021 holdout)
      * DS-14 Swiss BFS FR/DE (1850-1960 cal -> 1970-2000 holdout, pre-2010 break)
      * DS-02 Pakistan PBS Urdu/Punjabi+Saraiki (1951-1998 cal -> 2017-2023 holdout)
      * DS-11 Galicia & DS-18 Finland (Protocol Test 5 similarity coupling)
  - Historical demographic priors (DS-10 Wrigley & Schofield, DS-17 Roman, DS-20 HMD)
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy import optimize, stats

from data_loaders import (
    get_iecor_similarity,
    load_census_series,
    load_historical_priors,
    load_iecor_data,
    load_swiss_4lang,
)
from events import ScheduledEvent
from simulation import LanguageSimulation, compute_ci95

# Fixed reference death rate used during modern census fits where only net (b - d) is observed
_MODERN_BASE_D = 0.012


def _make_piecewise_growth_events(
    rows: list[dict[str, Any]],
    lang_names: Sequence[str],
    base_d: float = _MODERN_BASE_D,
) -> list[ScheduledEvent]:
    """Schedule exact inter-censal natural growth b_k = d + (1/dt)*ln(P_tot(k+1)/P_tot(k))."""
    events: list[ScheduledEvent] = []
    for k in range(len(rows) - 1):
        t0 = rows[k]["year"]
        t1 = rows[k + 1]["year"]
        dt = t1 - t0
        p0 = rows[k]["pair_total"]
        p1 = rows[k + 1]["pair_total"]
        g = math.log(max(p1, 1.0) / max(p0, 1.0)) / max(dt, 1e-6)
        b_k = max(0.0, base_d + g)
        end_yr = t1 if k < len(rows) - 2 else None
        events.append(
            ScheduledEvent(
                name=f"growth_{int(t0)}_{int(t1)}",
                start_year=t0,
                end_year=end_yr,
                target_param="b",
                target=list(lang_names),
                mode="set",
                value=b_k,
            )
        )
    return events


def _deterministic_share_trajectory(
    rows: list[dict[str, Any]],
    c: float,
    s_a: float,
    a: float,
    s0: float,
    rho: float,
    coupling_mode: str,
    s_a_post: float | None = None,
    policy_year: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast exact RK4 integration of the deterministic share ODE matching E[S(t)] = S_0 * rho^(2*(t-t0)/25).

    Since both languages share the piecewise inter-censal growth rate g_k = b_k - d,
    g_k cancels out of df_A/dt identically while P_tot(t_k) tracks exact census totals.
    """
    n_r = len(rows)
    years = np.array([r["year"] for r in rows], dtype=float)
    t0 = years[0]
    f_cur = float(rows[0]["share_a"])
    out_f = np.zeros(n_r, dtype=float)
    out_p = np.zeros((n_r, 2), dtype=float)
    out_f[0] = f_cur
    out_p[0] = (rows[0]["count_a"], rows[0]["count_b"])

    log_decay = 2.0 * math.log(max(rho, 1e-12)) / 25.0
    is_coupled = (coupling_mode == "coupled")
    active_sw = (coupling_mode != "no_switching" and c > 0.0)

    for k in range(n_r - 1):
        ta, tb = float(years[k]), float(years[k + 1])
        dt_span = tb - ta
        cur_sa = s_a
        if s_a_post is not None and policy_year is not None and ta >= policy_year - 1e-9:
            cur_sa = s_a_post
        cur_sb = 1.0 - cur_sa

        if active_sw and dt_span > 0.0:
            n_sub = max(8, int(math.ceil(dt_span / 1.0)))
            h = dt_span / n_sub
            for step in range(n_sub):
                t_s = ta + step * h
                t_m = t_s + 0.5 * h
                t_e = t_s + h

                def _df(t_val: float, f_val: float) -> float:
                    fc = 0.0 if f_val <= 0.0 else (1.0 if f_val >= 1.0 else f_val)
                    if fc <= 0.0 or fc >= 1.0:
                        return 0.0
                    gamma = (1.0 + s0 * math.exp(log_decay * (t_val - t0))) if is_coupled else 1.0
                    return c * gamma * (cur_sa * (1.0 - fc) * (fc ** a) - cur_sb * fc * ((1.0 - fc) ** a))

                k1 = _df(t_s, f_cur)
                k2 = _df(t_m, f_cur + 0.5 * h * k1)
                k3 = _df(t_m, f_cur + 0.5 * h * k2)
                k4 = _df(t_e, f_cur + h * k3)
                f_cur += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                if f_cur < 0.0:
                    f_cur = 0.0
                elif f_cur > 1.0:
                    f_cur = 1.0

        tot_next = float(rows[k + 1]["pair_total"])
        out_f[k + 1] = f_cur
        out_p[k + 1] = (f_cur * tot_next, (1.0 - f_cur) * tot_next)

    return out_f, out_p


def _regime_bounds_and_prior(
    regime: str,
    s0: float,
    coupling_mode: str,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Protocol-aligned parameter bounds and mild MAP anchor for (c, s_a, a)."""
    if regime == "extinction_a_gt_1":
        lo = [0.001, 0.12, 1.05]
        hi = [0.055, 0.45, 1.80]
        prior = (0.030, 0.22, 1.31)
    elif regime == "coexistence_a_lt_1":
        lo = [0.001, 0.12, 0.30]
        hi = [0.055, 0.45, 0.95]
        prior = (0.020, 0.35, 0.65)
    elif regime == "prestige_shift":
        lo = [0.001, 0.54, 0.35]
        hi = [0.055, 0.88, 1.60]
        prior = (0.015, 0.64, 0.85)
    else:
        lo = [0.001, 0.12, 0.30]
        hi = [0.055, 0.88, 1.80]
        prior = (0.020, 0.40, 1.00)

    c_lo = float(lo[0])
    c_hi = float(hi[0])
    c_prior = float(prior[0])
    if coupling_mode == "uncoupled":
        c_hi = min(0.11, c_hi * (1.0 + s0))
        c_prior = min(c_hi * 0.85, c_prior * (1.0 + s0))

    return (
        np.array([c_lo, lo[1], lo[2]], dtype=float),
        np.array([c_hi, hi[1], hi[2]], dtype=float),
        (c_prior, float(prior[1]), float(prior[2])),
    )


def _fit_census_params(
    cal_rows: list[dict[str, Any]],
    s0: float,
    rho: float,
    coupling_mode: str,
    regime_override: str | None = None,
) -> dict[str, Any]:
    """Bounded multi-start MAP nonlinear least squares on calibration split with Jacobian 95% CIs."""
    obs_share = np.array([r["share_a"] for r in cal_rows], dtype=float)
    n_fit = max(1, len(cal_rows) - 1)

    if coupling_mode == "no_switching":
        sim_s, _ = _deterministic_share_trajectory(cal_rows, 0.0, 0.5, 1.0, s0, rho, "no_switching")
        res = sim_s[1:] - obs_share[1:]
        rss = float(np.sum(res ** 2))
        aic = float(n_fit * math.log(max(rss / n_fit, 1e-18)))
        return {
            "c": 0.0,
            "s_a": 0.5,
            "s_b": 0.5,
            "a": 1.0,
            "k_params": 0,
            "n_fit": n_fit,
            "rss_cal": rss,
            "aic": aic,
            "param_ci95": {"c": [0.0, 0.0], "s_a": [0.5, 0.5], "a": [1.0, 1.0]},
            "param_se": {"c": 0.0, "s_a": 0.0, "a": 0.0},
            "saturated": False,
        }

    regime = regime_override if regime_override is not None else cal_rows[0]["regime"]
    bounds_lo, bounds_hi, prior = _regime_bounds_and_prior(regime, s0=s0, coupling_mode=coupling_mode)
    c_prior, sa_prior, a_prior = prior

    a_span = bounds_hi[2] - bounds_lo[2]
    sa_span = bounds_hi[1] - bounds_lo[1]
    raw_starts = [
        (c_prior, sa_prior, a_prior),
        (c_prior * 0.65, sa_prior - 0.20 * sa_span, bounds_lo[2] + 0.20 * a_span),
        (c_prior * 1.35, sa_prior + 0.20 * sa_span, bounds_lo[2] + 0.80 * a_span),
        (0.5 * (bounds_lo[0] + bounds_hi[0]), 0.5 * (bounds_lo[1] + bounds_hi[1]), 0.5 * (bounds_lo[2] + bounds_hi[2])),
    ]
    starts = [np.clip(st, bounds_lo, bounds_hi) for st in raw_starts]

    def _residuals(theta: np.ndarray) -> np.ndarray:
        c, s_a, a = float(theta[0]), float(theta[1]), float(theta[2])
        sim_s, _ = _deterministic_share_trajectory(cal_rows, c, s_a, a, s0, rho, coupling_mode)
        r_data = sim_s[1:] - obs_share[1:]
        # Mild MAP ridge breaks flat collinearity along c * (s_a, a) on short census windows
        r_reg = np.array([
            3e-3 * math.log(c / c_prior),
            6e-3 * (s_a - sa_prior),
            6e-3 * (a - a_prior),
        ], dtype=float)
        return np.concatenate([r_data, r_reg])

    best = None
    for st in starts:
        opt = optimize.least_squares(
            _residuals,
            x0=st,
            bounds=(bounds_lo, bounds_hi),
            x_scale=np.array([0.02, 0.2, 0.5]),
            method="trf",
            ftol=1e-11,
            xtol=1e-11,
            max_nfev=400,
        )
        if best is None or opt.cost < best.cost:
            best = opt

    assert best is not None
    c_hat, sa_hat, a_hat = (float(best.x[0]), float(best.x[1]), float(best.x[2]))
    r_data = best.fun[:n_fit]
    rss = float(np.sum(r_data ** 2))
    k_params = 3
    dof = max(1, n_fit - 1)
    saturated = (n_fit - k_params) <= 0
    sigma2 = rss / dof

    J = best.jac
    jtj = J.T @ J
    cov = sigma2 * np.linalg.pinv(jtj)
    ses = np.sqrt(np.maximum(np.diag(cov), 0.0))
    t_crit = float(stats.t.ppf(0.975, df=dof))

    aic = float(n_fit * math.log(max(rss / n_fit, 1e-18)) + 2 * k_params)
    return {
        "c": c_hat,
        "s_a": sa_hat,
        "s_b": 1.0 - sa_hat,
        "a": a_hat,
        "k_params": k_params,
        "n_fit": n_fit,
        "rss_cal": rss,
        "aic": aic,
        "param_se": {"c": float(ses[0]), "s_a": float(ses[1]), "a": float(ses[2])},
        "param_ci95": {
            "c": [float(max(0.0, c_hat - t_crit * ses[0])), float(c_hat + t_crit * ses[0])],
            "s_a": [float(max(0.0, sa_hat - t_crit * ses[1])), float(min(1.0, sa_hat + t_crit * ses[1]))],
            "a": [float(max(0.0, a_hat - t_crit * ses[2])), float(a_hat + t_crit * ses[2])],
        },
        "saturated": bool(saturated),
    }


def _evaluate_split_metrics(
    rows: list[dict[str, Any]],
    all_years: list[float],
    share_mat: np.ndarray,
    pop_a_mat: np.ndarray,
) -> dict[str, Any]:
    if not rows:
        return {}
    yr_to_col = {y: i for i, y in enumerate(all_years)}
    idxs = [yr_to_col[r["year"]] for r in rows]

    obs_s = np.array([r["share_a"] for r in rows], dtype=float)
    obs_p = np.array([r["count_a"] for r in rows], dtype=float)

    sim_s_sub = share_mat[:, idxs]
    sim_p_sub = pop_a_mat[:, idxs]
    mean_s = np.mean(sim_s_sub, axis=0)
    mean_p = np.mean(sim_p_sub, axis=0)

    err_s = mean_s - obs_s
    err_p = mean_p - obs_p
    per_seed_rmses_pp = 100.0 * np.sqrt(np.mean((sim_s_sub - obs_s[None, :]) ** 2, axis=1))

    n_seeds = sim_s_sub.shape[0]
    t_crit = float(stats.t.ppf(0.975, df=max(1, n_seeds - 1)))
    sd_s = np.std(sim_s_sub, axis=0, ddof=1) if n_seeds > 1 else np.zeros_like(mean_s)
    se_s = sd_s / math.sqrt(n_seeds)
    # Prediction interval (mean ± t*sd) captures stochastic dispersion; CI (mean ± t*se) bounds mean
    pi_lo = mean_s - t_crit * sd_s
    pi_hi = mean_s + t_crit * sd_s
    ci_lo = mean_s - t_crit * se_s
    ci_hi = mean_s + t_crit * se_s

    return {
        "years": [float(r["year"]) for r in rows],
        "obs_share_a": obs_s.tolist(),
        "mean_sim_share_a": mean_s.tolist(),
        "residuals_pp": (100.0 * err_s).tolist(),
        "rmse_share_pp": float(100.0 * math.sqrt(np.mean(err_s ** 2))),
        "mae_share_pp": float(100.0 * np.mean(np.abs(err_s))),
        "rmse_speakers": float(math.sqrt(np.mean(err_p ** 2))),
        "mae_speakers": float(np.mean(np.abs(err_p))),
        "ci95_low": ci_lo.tolist(),
        "ci95_high": ci_hi.tolist(),
        "pi95_low": pi_lo.tolist(),
        "pi95_high": pi_hi.tolist(),
        "pi95_coverage": float(np.mean((obs_s >= pi_lo) & (obs_s <= pi_hi))),
        "per_seed_rmse_pp": per_seed_rmses_pp.tolist(),
    }


def _compute_naive_forecast_baselines(
    cal_rows: list[dict[str, Any]],
    holdout_rows: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute simple non-ODE holdout forecast baselines (in percentage points)."""
    t_cal = np.array([r["year"] for r in cal_rows], dtype=float)
    y_cal = np.array([r["share_a"] for r in cal_rows], dtype=float)
    t_h = np.array([r["year"] for r in holdout_rows], dtype=float)
    y_h = np.array([r["share_a"] for r in holdout_rows], dtype=float)

    rmse_first = float(100.0 * math.sqrt(np.mean((y_cal[0] - y_h) ** 2)))
    rmse_last = float(100.0 * math.sqrt(np.mean((y_cal[-1] - y_h) ** 2)))
    slope, intercept = np.polyfit(t_cal, y_cal, 1)
    y_lin = np.clip(slope * t_h + intercept, 0.0, 1.0)
    rmse_lin = float(100.0 * math.sqrt(np.mean((y_lin - y_h) ** 2)))

    return {
        "first_cal_rmse_pp": rmse_first,
        "last_cal_rmse_pp": rmse_last,
        "linear_trend_rmse_pp": rmse_lin,
    }


def _paired_ttest_summary(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    diff_key: str = "mean_diff",
) -> dict[str, Any]:
    """Two-sided paired t-test comparing ``x`` (coupled) vs. ``y`` (baseline) across matched seeds.

    Guards against zero-variance catastrophic cancellation before calling
    ``scipy.stats.ttest_rel`` and emits strict JSON-safe scalars (no NaN/Inf).
    """
    arr_x = np.asarray(x, dtype=float)
    arr_y = np.asarray(y, dtype=float)
    if arr_x.shape != arr_y.shape or arr_x.ndim != 1:
        raise ValueError(
            f"Paired t-test requires equal-length 1D arrays, got {arr_x.shape} and {arr_y.shape}."
        )
    n = int(arr_x.size)
    df = max(1, n - 1)
    d = arr_x - arr_y
    mean_x = float(np.mean(arr_x))
    mean_y = float(np.mean(arr_y))
    mean_diff = float(np.mean(d))
    sd_diff = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se_diff = sd_diff / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=df)) if n > 1 else 0.0
    ci95_diff = [float(mean_diff - t_crit * se_diff), float(mean_diff + t_crit * se_diff)]
    baseline_det = bool(n <= 1 or float(np.std(arr_y, ddof=1)) <= 1e-12)

    if n <= 1 or sd_diff <= 1e-12 * max(1.0, abs(mean_diff)):
        det_zero_var = True
        t_val: float | None = None
        p_val: float | None = None
        cohens_dz: float | None = None
        sig_005 = False
    else:
        t_raw, p_raw = stats.ttest_rel(arr_x, arr_y)
        det_zero_var = False
        t_val = float(t_raw)
        p_val = float(p_raw)
        cohens_dz = float(mean_diff / sd_diff)
        sig_005 = bool(p_val < 0.05)

    return {
        diff_key: mean_diff,
        "sd_diff": sd_diff,
        "ci95_diff": ci95_diff,
        "mean_coupled": mean_x,
        "mean_baseline": mean_y,
        "n_seeds": n,
        "df": df,
        "t_stat": t_val,
        "p_val": p_val,
        "cohens_dz": cohens_dz,
        "significant_005": sig_005,
        "baseline_deterministic": baseline_det,
        "deterministic_zero_variance": det_zero_var,
    }


def _holm_adjust(p_vals: Sequence[float | None]) -> list[float | None]:
    """Holm-Bonferroni step-down adjusted p-values preserving input order."""
    indexed = [(i, float(p)) for i, p in enumerate(p_vals) if p is not None]
    out: list[float | None] = [None] * len(p_vals)
    if not indexed:
        return out
    indexed.sort(key=lambda pair: pair[1])
    m = len(indexed)
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, max(0.0, (m - rank) * p))
        running_max = max(running_max, adj)
        out[orig_idx] = float(running_max)
    return out


def _run_census_mc(
    rows: list[dict[str, Any]],
    c: float,
    s_a: float,
    a: float,
    s0: float,
    rho: float,
    coupling_mode: str,
    n_seeds: int = 50,
    extra_events: Sequence[ScheduledEvent] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    years = [r["year"] for r in rows]
    lang_a, lang_b = rows[0]["lang_a"], rows[0]["lang_b"]
    n_y = len(years)
    share_mat = np.zeros((n_seeds, n_y), dtype=float)
    pop_a_mat = np.zeros((n_seeds, n_y), dtype=float)
    sim_ab_mat = np.zeros((n_seeds, n_y), dtype=float)

    base_events = _make_piecewise_growth_events(rows, [lang_a, lang_b], base_d=_MODERN_BASE_D)
    all_events = list(base_events) + list(extra_events)

    for s_idx in range(n_seeds):
        sim = LanguageSimulation(
            names=[lang_a, lang_b],
            pops=[rows[0]["count_a"], rows[0]["count_b"]],
            birth_rates=[_MODERN_BASE_D, _MODERN_BASE_D],
            death_rates=[_MODERN_BASE_D, _MODERN_BASE_D],
            statuses=[s_a, 1.0 - s_a],
            C_matrix=[[0.0, c], [c, 0.0]],
            shared_root=False,
            initial_similarity=s0,
            num_words=100,
            dim=3,
            rho=rho,
            a=a,
            lam=0.015,
            beta_pull=0.010,
            P_split=1e18,
            max_langs=2,
            coupling_mode=coupling_mode,
            t_start=years[0],
            events=all_events,
            seed=s_idx,
        )
        sim.run(t_end=years[-1], dt=25.0, eval_years=years)
        for yi, yr in enumerate(years):
            snap = sim.eval_snapshots[yr]
            pa, pb = float(snap["pops"][0]), float(snap["pops"][1])
            tot = max(pa + pb, 1e-12)
            share_mat[s_idx, yi] = pa / tot
            pop_a_mat[s_idx, yi] = pa
            sim_ab_mat[s_idx, yi] = float(snap["similarity"][0, 1])

    return share_mat, pop_a_mat, sim_ab_mat


def calibrate_census_case(
    case_name: str,
    coupling_mode: str = "coupled",
    n_seeds: int = 50,
    rho: float = 0.991276,
) -> dict[str, Any]:
    """Fit (c, s_a, a) strictly on calibration split and score N-seed holdout forecasts."""
    rows = load_census_series(case_name)
    cal_rows = [r for r in rows if r["split"] == "cal"]
    holdout_rows = [r for r in rows if r["split"] == "holdout"]
    post_rows = [r for r in rows if r["split"] == "post_policy"]
    s0 = rows[0]["s0_iecor"]
    years = [r["year"] for r in rows]

    fit = _fit_census_params(cal_rows, s0=s0, rho=rho, coupling_mode=coupling_mode)
    share_mat, pop_a_mat, sim_ab_mat = _run_census_mc(
        rows,
        c=fit["c"],
        s_a=fit["s_a"],
        a=fit["a"],
        s0=s0,
        rho=rho,
        coupling_mode=coupling_mode,
        n_seeds=n_seeds,
    )

    out: dict[str, Any] = {
        "case_name": case_name,
        "dataset_id": rows[0]["dataset_id"],
        "lang_a": rows[0]["lang_a"],
        "lang_b": rows[0]["lang_b"],
        "s0_iecor": s0,
        "regime": rows[0]["regime"],
        "coupling_mode": coupling_mode,
        "n_seeds": int(n_seeds),
        "years": years,
        "obs_share_a": [r["share_a"] for r in rows],
        "obs_count_a": [r["count_a"] for r in rows],
        "splits": [r["split"] for r in rows],
        "flags": [r["flag"] for r in rows],
        "mean_sim_share_a": np.mean(share_mat, axis=0).tolist(),
        "sd_sim_share_a": np.std(share_mat, axis=0, ddof=1).tolist(),
        "ci95_low": [compute_ci95(share_mat[:, k])["ci95_low"] for k in range(len(years))],
        "ci95_high": [compute_ci95(share_mat[:, k])["ci95_high"] for k in range(len(years))],
        "pi95_low": (
            np.mean(share_mat, axis=0)
            - float(stats.t.ppf(0.975, df=max(1, n_seeds - 1))) * np.std(share_mat, axis=0, ddof=1)
        ).tolist(),
        "pi95_high": (
            np.mean(share_mat, axis=0)
            + float(stats.t.ppf(0.975, df=max(1, n_seeds - 1))) * np.std(share_mat, axis=0, ddof=1)
        ).tolist(),
        "mean_lexical_sim_ab": np.mean(sim_ab_mat, axis=0).tolist(),
        "fit": fit,
        "cal_metrics": _evaluate_split_metrics(cal_rows, years, share_mat, pop_a_mat),
        "holdout_metrics": _evaluate_split_metrics(holdout_rows, years, share_mat, pop_a_mat),
        "post_policy_metrics": _evaluate_split_metrics(post_rows, years, share_mat, pop_a_mat) if post_rows else None,
    }
    if holdout_rows:
        out["naive_baselines"] = _compute_naive_forecast_baselines(cal_rows, holdout_rows)

    if coupling_mode == "coupled":
        regime = rows[0]["regime"]
        lo, hi, prior = _regime_bounds_and_prior(regime, s0=s0, coupling_mode="coupled")
        obs_cal = np.array([r["share_a"] for r in cal_rows], dtype=float)
        h_idxs = [i for i, r in enumerate(rows) if r["split"] == "holdout"]
        obs_hold = np.array([rows[i]["share_a"] for i in h_idxs], dtype=float)

        def _a1_res(theta: np.ndarray) -> np.ndarray:
            sim_s, _ = _deterministic_share_trajectory(
                cal_rows, float(theta[0]), float(theta[1]), 1.0, s0, rho, "coupled"
            )
            return sim_s[1:] - obs_cal[1:]

        opt_a1 = optimize.least_squares(
            _a1_res,
            x0=np.array([prior[0], prior[1]], dtype=float),
            bounds=([lo[0], lo[1]], [hi[0], hi[1]]),
        )
        c1, sa1 = float(opt_a1.x[0]), float(opt_a1.x[1])
        rss_a1 = float(np.sum(opt_a1.fun ** 2))
        n_fit = max(1, len(cal_rows) - 1)
        aic_a1 = float(n_fit * math.log(max(rss_a1 / n_fit, 1e-18)) + 4.0)
        sim_a1, _ = _deterministic_share_trajectory(rows, c1, sa1, 1.0, s0, rho, "coupled")
        rmse_a1 = float(100.0 * math.sqrt(np.mean((sim_a1[h_idxs] - obs_hold) ** 2))) if h_idxs else 0.0
        out["linear_a1_benchmark"] = {
            "c": c1,
            "s_a": sa1,
            "a": 1.0,
            "aic": aic_a1,
            "delta_aic_model_minus_a1": float(fit["aic"] - aic_a1),
            "holdout_rmse_pp": rmse_a1,
        }

        opp_regime = "coexistence_a_lt_1" if regime in ("extinction_a_gt_1", "prestige_shift") else "extinction_a_gt_1"
        opp_fit = _fit_census_params(cal_rows, s0=s0, rho=rho, coupling_mode="coupled", regime_override=opp_regime)
        sim_opp, _ = _deterministic_share_trajectory(
            rows, opp_fit["c"], opp_fit["s_a"], opp_fit["a"], s0, rho, "coupled"
        )
        rmse_opp = float(100.0 * math.sqrt(np.mean((sim_opp[h_idxs] - obs_hold) ** 2))) if h_idxs else 0.0
        out["opposite_regime_benchmark"] = {
            "regime": opp_regime,
            "c": opp_fit["c"],
            "s_a": opp_fit["s_a"],
            "a": opp_fit["a"],
            "holdout_rmse_pp": rmse_opp,
        }

    # Wales post-1981 Welsh Language Act prestige-shift counterfactual
    if case_name == "wales_welsh_english" and coupling_mode == "coupled" and post_rows:
        post_window = [r for r in rows if r["year"] >= 1981.0]
        obs_post = np.array([r["share_a"] for r in post_window], dtype=float)

        def _post_res(x: np.ndarray) -> np.ndarray:
            sa_p = float(x[0])
            sim_s, _ = _deterministic_share_trajectory(
                post_window, fit["c"], fit["s_a"], fit["a"], s0, rho, "coupled",
                s_a_post=sa_p, policy_year=1981.0,
            )
            return sim_s[1:] - obs_post[1:]

        opt_p = optimize.least_squares(_post_res, x0=[0.50], bounds=([0.05], [0.95]))
        sa_post_hat = float(opt_p.x[0])
        policy_events = [
            ScheduledEvent("WelshAct_W", start_year=1981.0, target_param="s", target="Welsh", mode="set", value=sa_post_hat),
            ScheduledEvent("WelshAct_E", start_year=1981.0, target_param="s", target="English", mode="set", value=1.0 - sa_post_hat),
        ]
        s_pol, p_pol, _ = _run_census_mc(
            rows,
            c=fit["c"],
            s_a=fit["s_a"],
            a=fit["a"],
            s0=s0,
            rho=rho,
            coupling_mode="coupled",
            n_seeds=n_seeds,
            extra_events=policy_events,
        )
        out["post_policy_fit"] = {
            "policy_year": 1981.0,
            "s_a_pre": fit["s_a"],
            "s_a_post": sa_post_hat,
            "delta_s_a": sa_post_hat - fit["s_a"],
            "mean_sim_share_a": np.mean(s_pol, axis=0).tolist(),
            "post_metrics": _evaluate_split_metrics(post_rows, years, s_pol, p_pol),
        }

    return out


def run_ablation_suite(
    cases: Sequence[str] = (
        "wales_welsh_english",
        "sutherland_gaelic_english",
        "canada_french_english",
        "switzerland_french_german",
        "pakistan_punjabi_urdu",
    ),
    n_seeds: int = 50,
) -> dict[str, Any]:
    """Run coupled, uncoupled, and no-switching variants with identical seeds + paired t-tests."""
    by_case: dict[str, Any] = {}
    for cname in cases:
        variants = {}
        for mode in ("no_switching", "uncoupled", "coupled"):
            variants[mode] = calibrate_census_case(cname, coupling_mode=mode, n_seeds=n_seeds)

        rm_c = np.array(variants["coupled"]["holdout_metrics"]["per_seed_rmse_pp"])
        rm_u = np.array(variants["uncoupled"]["holdout_metrics"]["per_seed_rmse_pp"])
        rm_0 = np.array(variants["no_switching"]["holdout_metrics"]["per_seed_rmse_pp"])

        by_case[cname] = {
            "variants": variants,
            "paired_ttest_coupled_vs_no_switch": _paired_ttest_summary(
                rm_c, rm_0, diff_key="mean_diff_pp"
            ),
            "paired_ttest_coupled_vs_uncoupled": _paired_ttest_summary(
                rm_c, rm_u, diff_key="mean_diff_pp"
            ),
            "delta_aic_coupled_minus_uncoupled": float(
                variants["coupled"]["fit"]["aic"] - variants["uncoupled"]["fit"]["aic"]
            ),
            "delta_aic_coupled_minus_no_switch": float(
                variants["coupled"]["fit"]["aic"] - variants["no_switching"]["fit"]["aic"]
            ),
        }

    # Holm-Bonferroni correction within each hypothesis family across the series
    case_keys = list(by_case.keys())
    adj_no_sw = _holm_adjust(
        [by_case[k]["paired_ttest_coupled_vs_no_switch"]["p_val"] for k in case_keys]
    )
    adj_unc = _holm_adjust(
        [by_case[k]["paired_ttest_coupled_vs_uncoupled"]["p_val"] for k in case_keys]
    )
    for k, p0_adj, pu_adj in zip(case_keys, adj_no_sw, adj_unc):
        by_case[k]["paired_ttest_coupled_vs_no_switch"]["p_val_holm"] = p0_adj
        by_case[k]["paired_ttest_coupled_vs_uncoupled"]["p_val_holm"] = pu_adj

    return by_case


def run_protocol_test5_coupling(n_seeds: int = 50) -> dict[str, Any]:
    """Protocol Test 5: Zero-shot Leave-One-Pair-Out cross-pair transfer test of (1 + S_AB).

    Fits a single shared ``(c_global, s_global, a_global)`` on 3 training pairs and
    evaluates zero-shot out-of-pair prediction on the held-out pair across high-S0
    (Galicia), moderate-S0 (Canada, Wales), and zero-S0 (Finland) European pairs.
    """
    panel_names = [
        "galicia_galician_spanish",
        "wales_welsh_english",
        "canada_french_english",
        "finland_swedish_finnish",
    ]
    panel_rows = {name: load_census_series(name) for name in panel_names}
    rho = 0.991276
    bounds = [(0.001, 0.06), (0.12, 0.46), (0.40, 1.40)]
    starts = [(0.02, 0.30, 0.80), (0.03, 0.25, 1.15)]

    lopo_results: dict[str, Any] = {}
    per_seed_c_list: list[np.ndarray] = []
    per_seed_u_list: list[np.ndarray] = []
    for hold_name in panel_names:
        train_names = [n for n in panel_names if n != hold_name]
        entry: dict[str, Any] = {"s0_iecor": panel_rows[hold_name][0]["s0_iecor"]}
        for mode in ("uncoupled", "coupled"):
            def _train_obj(theta: np.ndarray) -> float:
                c_val, s_val, a_val = float(theta[0]), float(theta[1]), float(theta[2])
                tot = 0.0
                for tn in train_names:
                    cal = [r for r in panel_rows[tn] if r["split"] == "cal"]
                    obs = np.array([r["share_a"] for r in cal], dtype=float)
                    sim_s, _ = _deterministic_share_trajectory(cal, c_val, s_val, a_val, cal[0]["s0_iecor"], rho, mode)
                    tot += float(np.mean((sim_s[1:] - obs[1:]) ** 2))
                return tot / len(train_names)

            best = None
            for st in starts:
                res_opt = optimize.minimize(_train_obj, x0=list(st), bounds=bounds, method="L-BFGS-B")
                if best is None or res_opt.fun < best.fun:
                    best = res_opt
            assert best is not None
            cg, sg, ag = float(best.x[0]), float(best.x[1]), float(best.x[2])

            all_h = panel_rows[hold_name]
            obs_all = np.array([r["share_a"] for r in all_h], dtype=float)
            sim_s, _ = _deterministic_share_trajectory(all_h, cg, sg, ag, all_h[0]["s0_iecor"], rho, mode)
            h_idxs = [i for i, r in enumerate(all_h) if r["split"] == "holdout"]
            obs_h = obs_all[h_idxs]
            mse_h = float(np.mean((sim_s[h_idxs] - obs_h) ** 2))
            rmse_pp = float(100.0 * math.sqrt(mse_h))
            full_rmse_pp = float(100.0 * math.sqrt(float(np.mean((sim_s[1:] - obs_all[1:]) ** 2))))
            n_h = max(1, len(h_idxs))
            aic_h = float(n_h * math.log(max(mse_h, 1e-18)) + 6.0)

            share_mat, _, _ = _run_census_mc(
                all_h, cg, sg, ag, all_h[0]["s0_iecor"], rho, mode, n_seeds=n_seeds
            )
            sim_h = share_mat[:, h_idxs]
            per_seed_rmse = 100.0 * np.sqrt(np.mean((sim_h - obs_h[None, :]) ** 2, axis=1))

            entry[mode] = {
                "c_global": cg,
                "s_a": sg,
                "a": ag,
                "holdout_rmse_pp": rmse_pp,
                "full_series_rmse_pp": full_rmse_pp,
                "holdout_aic": aic_h,
                "train_mse": float(best.fun),
                "mc_mean_holdout_rmse_pp": float(np.mean(per_seed_rmse)),
                "per_seed_holdout_rmse_pp": per_seed_rmse.tolist(),
            }
        rm_c = np.asarray(entry["coupled"]["per_seed_holdout_rmse_pp"], dtype=float)
        rm_u = np.asarray(entry["uncoupled"]["per_seed_holdout_rmse_pp"], dtype=float)
        per_seed_c_list.append(rm_c)
        per_seed_u_list.append(rm_u)
        entry["paired_ttest_coupled_vs_uncoupled"] = _paired_ttest_summary(
            rm_c, rm_u, diff_key="mean_diff_pp"
        )
        entry["delta_rmse_pp_coupled_minus_uncoupled"] = (
            entry["coupled"]["holdout_rmse_pp"] - entry["uncoupled"]["holdout_rmse_pp"]
        )
        entry["delta_aic_coupled_minus_uncoupled"] = (
            entry["coupled"]["holdout_aic"] - entry["uncoupled"]["holdout_aic"]
        )
        lopo_results[hold_name] = entry

    mean_c_seed = np.mean(np.stack(per_seed_c_list, axis=0), axis=0)
    mean_u_seed = np.mean(np.stack(per_seed_u_list, axis=0), axis=0)
    mean_coupled = float(np.mean([v["coupled"]["holdout_rmse_pp"] for v in lopo_results.values()]))
    mean_uncoupled = float(np.mean([v["uncoupled"]["holdout_rmse_pp"] for v in lopo_results.values()]))
    return {
        "n_seeds": int(n_seeds),
        "panels": lopo_results,
        "mean_holdout_rmse_coupled_pp": mean_coupled,
        "mean_holdout_rmse_uncoupled_pp": mean_uncoupled,
        "mc_mean_holdout_rmse_coupled_pp": float(np.mean(mean_c_seed)),
        "mc_mean_holdout_rmse_uncoupled_pp": float(np.mean(mean_u_seed)),
        "paired_ttest_4pair_mean_coupled_vs_uncoupled": _paired_ttest_summary(
            mean_c_seed, mean_u_seed, diff_key="mean_diff_pp"
        ),
        "coupled_improves_mean_lopo": bool(mean_coupled <= mean_uncoupled),
    }


def run_swiss_4lang_check() -> dict[str, Any]:
    """Verify 4-language Swiss coexistence stability (1850-2000, strictly pre-2010 break)."""
    rows = load_swiss_4lang()
    years = [r["year"] for r in rows]
    names = ["German", "French", "Italian", "Romansh"]
    init_pops = [rows[0]["german_count"], rows[0]["french_count"], rows[0]["italian_count"], rows[0]["romansh_count"]]
    events = []
    for k in range(len(rows) - 1):
        t0, t1 = rows[k]["year"], rows[k + 1]["year"]
        g = math.log(rows[k + 1]["total_pop"] / rows[k]["total_pop"]) / (t1 - t0)
        events.append(
            ScheduledEvent(
                f"ch_g_{int(t0)}",
                start_year=t0,
                end_year=(t1 if k < len(rows) - 2 else None),
                target_param="b",
                target=names,
                mode="set",
                value=max(0.0, _MODERN_BASE_D + g),
            )
        )
    S0 = np.array([
        [1.0, 0.2471, 0.2412, 0.2000],
        [0.2471, 1.0, 0.7765, 0.5500],
        [0.2412, 0.7765, 1.0, 0.6000],
        [0.2000, 0.5500, 0.6000, 1.0],
    ])
    sim = LanguageSimulation(
        names=names,
        pops=init_pops,
        birth_rates=[_MODERN_BASE_D] * 4,
        death_rates=[_MODERN_BASE_D] * 4,
        statuses=[0.52, 0.50, 0.46, 0.42],
        C_matrix=[
            [0.0, 0.0020, 0.0012, 0.0005],
            [0.0020, 0.0, 0.0010, 0.0003],
            [0.0012, 0.0010, 0.0, 0.0004],
            [0.0005, 0.0003, 0.0004, 0.0],
        ],
        initial_similarity_matrix=S0,
        a=0.55,
        rho=0.993762,
        t_start=years[0],
        events=events,
        seed=42,
    )
    sim.run(t_end=years[-1], dt=25.0, eval_years=years)
    sim_shares = []
    obs_shares = []
    for r in rows:
        snap = sim.eval_snapshots[r["year"]]
        tot = float(np.sum(snap["pops"]))
        sim_shares.append([float(p / tot) for p in snap["pops"]])
        obs_shares.append([r["german_pct"] / 100.0, r["french_pct"] / 100.0, r["italian_pct"] / 100.0, r["romansh_pct"] / 100.0])
    arr_sim = np.array(sim_shares)
    arr_obs = np.array(obs_shares)
    hold_idxs = [i for i, r in enumerate(rows) if r["split"] == "holdout"]
    return {
        "years": years,
        "names": names,
        "obs_shares": arr_obs.tolist(),
        "sim_shares": arr_sim.tolist(),
        "holdout_rmse_pp": float(100.0 * math.sqrt(np.mean((arr_sim[hold_idxs] - arr_obs[hold_idxs]) ** 2))),
        "all_survived": bool(np.all(~sim.extinct)),
    }


def run_case1_single_branching(n_seeds: int = 50) -> dict[str, Any]:
    """Case Study 1: Single ancestral language branching dynamically (c = 0)."""
    iecor = load_iecor_data()
    rho_all = iecor["ancestral_rates"]["Overall IE-CoR"]["rho_25yr"]

    def _build(seed: int) -> LanguageSimulation:
        return LanguageSimulation(
            names=["Proto"],
            pops=[500_000.0],
            birth_rates=[0.03558],
            death_rates=[0.0350],
            statuses=[0.60],
            C_matrix=[[0.0]],
            shared_root=False,
            num_words=100,
            dim=3,
            rho=rho_all,
            lam=0.030,
            beta_pull=0.015,
            P_split=(540_000.0, 660_000.0),
            phi_split=(0.22, 0.36),
            branch_m_range=(0.00002, 0.00005),
            branch_c=0.0,
            sister_c=0.0003,
            max_langs=4,
            seed=seed,
        )

    branch_counts = []
    b1_sims = []
    rep_sim = _build(75).run(total_years=2000.0, dt=25.0)
    b1_trajs = np.full((n_seeds, 81), np.nan, dtype=float)
    b2_trajs = np.full((n_seeds, 81), np.nan, dtype=float)

    for s in range(n_seeds):
        sim = _build(s).run(total_years=2000.0, dt=25.0)
        branch_counts.append(len(sim.branch_events))
        if len(sim.names) >= 2:
            b1_sims.append(float(sim.sim_history[-1][0, 1]))
            for k, sh in enumerate(sim.sim_history):
                if sh.shape[0] >= 2:
                    b1_trajs[s, k] = float(sh[0, 1])
                if sh.shape[0] >= 3:
                    b2_trajs[s, k] = float(sh[0, 2])

    b1_mean = [float(np.nanmean(b1_trajs[:, k])) if np.any(~np.isnan(b1_trajs[:, k])) else None for k in range(81)]
    b1_sd = [float(np.nanstd(b1_trajs[:, k], ddof=1)) if np.sum(~np.isnan(b1_trajs[:, k])) > 1 else 0.0 for k in range(81)]
    return {
        "n_seeds": int(n_seeds),
        "rho": float(rho_all),
        "branch_count_ci95": compute_ci95(branch_counts),
        "final_b1_sim_ci95": compute_ci95(b1_sims),
        "b1_traj_mean": b1_mean,
        "b1_traj_sd": b1_sd,
        "rep_seed": 75,
        "rep_times": rep_sim.times,
        "rep_names": rep_sim.names,
        "rep_pop_history": [p.tolist() for p in rep_sim.pop_history],
        "rep_sim_history": [S.tolist() for S in rep_sim.sim_history],
        "rep_word0_history": [w.tolist() for w in rep_sim.word0_history],
        "rep_branch_events": [list(e) for e in rep_sim.branch_events],
        "rep_final_sim_matrix": rep_sim.sim_history[-1].tolist(),
    }


def run_case2_ancestor_descendant(n_seeds: int = 50) -> dict[str, Any]:
    """Case Study 2: Latin->Romance (2000 yr) and Early Vedic->Pali->Indo-Aryan (3250 yr)."""
    iecor = load_iecor_data()
    rho_rom = iecor["ancestral_rates"]["Romance"]["rho_25yr"]
    rho_ind = iecor["ancestral_rates"]["Indo-Aryan"]["rho_25yr"]

    # (a) Latin -> Modern Romance (2000 yrs = 80 steps)
    lat_targets = {
        "Italian": get_iecor_similarity("Latin", "Italian", non_loan=True),
        "Spanish": get_iecor_similarity("Latin", "Spanish", non_loan=True),
        "Portuguese": get_iecor_similarity("Latin", "Portuguese", non_loan=True),
        "French": get_iecor_similarity("Latin", "French", non_loan=True),
        "Romanian": get_iecor_similarity("Latin", "Romanian", non_loan=True),
    }
    rom_names = list(lat_targets.keys())
    rom_anc = np.zeros((n_seeds, 81, len(rom_names)), dtype=float)
    for s in range(n_seeds):
        sim = LanguageSimulation(
            names=rom_names,
            pops=[2.2e6, 2.0e6, 1.0e6, 1.9e6, 1.4e6],
            birth_rates=[0.0352] * 5,
            death_rates=[0.0350] * 5,
            statuses=[0.60, 0.58, 0.52, 0.55, 0.45],
            C_matrix=np.zeros((5, 5)),
            shared_root=True,
            rho=rho_rom,
            P_split=1e18,
            max_langs=5,
            seed=s,
        ).run(total_years=2000.0, dt=25.0)
        for k, a_vec in enumerate(sim.ancestor_sim_history):
            rom_anc[s, k, :] = a_vec

    # (b) Early Vedic Sanskrit -> Pali (yr 1000) -> Modern Indo-Aryan (yr 3250 = 130 steps)
    vedic_targets = {
        "Pali": (1000.0, get_iecor_similarity("Sanskrit", "Pali", non_loan=True)),
        "Marathi": (3250.0, get_iecor_similarity("Sanskrit", "Marathi", non_loan=True)),
        "Punjabi": (3250.0, get_iecor_similarity("Sanskrit", "Punjabi", non_loan=True)),
        "Hindi": (3250.0, get_iecor_similarity("Sanskrit", "Hindi", non_loan=True)),
        "Bengali": (3250.0, get_iecor_similarity("Sanskrit", "Bengali", non_loan=True)),
        "Urdu": (3250.0, get_iecor_similarity("Sanskrit", "Urdu", non_loan=True)),
    }
    ind_names = list(vedic_targets.keys())
    ind_anc = np.zeros((n_seeds, 131, len(ind_names)), dtype=float)
    for s in range(n_seeds):
        sim = LanguageSimulation(
            names=ind_names,
            pops=[1e6] * len(ind_names),
            birth_rates=[0.0352] * len(ind_names),
            death_rates=[0.0350] * len(ind_names),
            statuses=[0.5] * len(ind_names),
            C_matrix=np.zeros((len(ind_names), len(ind_names))),
            shared_root=True,
            rho=rho_ind,
            P_split=1e18,
            max_langs=len(ind_names),
            seed=500 + s,
        ).run(total_years=3250.0, dt=25.0)
        for k, a_vec in enumerate(sim.ancestor_sim_history):
            ind_anc[s, k, :] = a_vec

    # Collect parity table (Simulated 50-seed mean vs. IE-CoR empirical)
    parity_rows = []
    for i, nm in enumerate(rom_names):
        st = compute_ci95(rom_anc[:, -1, i])
        parity_rows.append({
            "pair": f"Latin->{nm}",
            "branch": "Romance",
            "elapsed_yrs": 2000.0,
            "iecor_target": float(lat_targets[nm]),
            "sim_mean": st["mean"],
            "sim_ci95_low": st["ci95_low"],
            "sim_ci95_high": st["ci95_high"],
        })
    for i, nm in enumerate(ind_names):
        yr_t, tgt = vedic_targets[nm]
        step_k = int(round(yr_t / 25.0))
        st = compute_ci95(ind_anc[:, step_k, i])
        parity_rows.append({
            "pair": f"Vedic->{nm}",
            "branch": "Indo-Aryan",
            "elapsed_yrs": float(yr_t),
            "iecor_target": float(tgt),
            "sim_mean": st["mean"],
            "sim_ci95_low": st["ci95_low"],
            "sim_ci95_high": st["ci95_high"],
        })

    sim_vec = np.array([r["sim_mean"] for r in parity_rows])
    obs_vec = np.array([r["iecor_target"] for r in parity_rows])
    rho_s, p_s = stats.spearmanr(sim_vec, obs_vec)
    rmse = float(math.sqrt(np.mean((sim_vec - obs_vec) ** 2)))
    mae = float(np.mean(np.abs(sim_vec - obs_vec)))

    rom_mean_curve = np.mean(rom_anc[:, :, 0], axis=0)
    rom_lo_curve = [compute_ci95(rom_anc[:, k, 0])["ci95_low"] for k in range(81)]
    rom_hi_curve = [compute_ci95(rom_anc[:, k, 0])["ci95_high"] for k in range(81)]
    ind_mean_curve = np.mean(ind_anc[:, :, 3], axis=0)  # Hindi
    ind_lo_curve = [compute_ci95(ind_anc[:, k, 3])["ci95_low"] for k in range(131)]
    ind_hi_curve = [compute_ci95(ind_anc[:, k, 3])["ci95_high"] for k in range(131)]

    return {
        "n_seeds": int(n_seeds),
        "romance_rho": float(rho_rom),
        "indo_aryan_rho": float(rho_ind),
        "romance_years": [25.0 * k for k in range(81)],
        "romance_mean_curve": rom_mean_curve.tolist(),
        "romance_ci95_low": rom_lo_curve,
        "romance_ci95_high": rom_hi_curve,
        "romance_theo_rho_n": [float(rho_rom ** k) for k in range(81)],
        "indo_aryan_years": [25.0 * k for k in range(131)],
        "indo_aryan_mean_curve": ind_mean_curve.tolist(),
        "indo_aryan_ci95_low": ind_lo_curve,
        "indo_aryan_ci95_high": ind_hi_curve,
        "indo_aryan_theo_rho_n": [float(rho_ind ** k) for k in range(131)],
        "parity_rows": parity_rows,
        "rmse": rmse,
        "mae": mae,
        "spearman_r": float(rho_s) if np.isfinite(rho_s) else 0.0,
        "spearman_p": float(p_s) if np.isfinite(p_s) else 1.0,
    }


def run_case3_sister_networks(n_seeds: int = 50) -> dict[str, Any]:
    """Case Study 3: Rome-Gaul-Dacia (2000 yr) + 5-language Indo-Aryan sister network."""
    iecor = load_iecor_data()
    rho_rom = iecor["ancestral_rates"]["Romance"]["rho_25yr"]
    rho_ind = iecor["ancestral_rates"]["Indo-Aryan"]["rho_25yr"]

    # Targets from IE-CoR v1.2
    t_rg = get_iecor_similarity("Italian", "French", non_loan=True)   # 0.7765
    t_rd = get_iecor_similarity("Italian", "Romanian", non_loan=True) # 0.6353
    t_gd = get_iecor_similarity("French", "Romanian", non_loan=True)  # 0.5824

    # Calibrated under exact orthogonal tangent drift sigma_t + 271 CE Aurelian severance
    def _build_rom(seed: int, with_aurelian: bool = True) -> LanguageSimulation:
        evs = []
        if with_aurelian:
            evs.append(
                ScheduledEvent(
                    "Aurelian Dacia Cutoff",
                    start_year=171.0,  # 271 CE when simulation starts at 100 CE
                    end_year=None,
                    target_param="C",
                    target=("Rome", "Dacia"),
                    mode="set",
                    value=0.0023,  # sharp drop from Mediterranean trade link 0.0046
                )
            )
        return LanguageSimulation(
            names=["Rome", "Gaul", "Dacia"],
            pops=[2_200_000.0, 1_900_000.0, 1_400_000.0],
            birth_rates=[0.03524, 0.03520, 0.03518],
            death_rates=[0.0350, 0.0350, 0.0350],
            statuses=[0.65, 0.54, 0.44],
            C_matrix=[
                [0.0,    0.0063, 0.0046],
                [0.0063, 0.0,    0.0008],
                [0.0046, 0.0008, 0.0],
            ],
            shared_root=True,
            num_words=100,
            dim=3,
            rho=rho_rom,
            a=0.58,
            lam=0.220,
            beta_pull=0.110,
            P_split=(3_550_000.0, 4_050_000.0),
            phi_split=(0.20, 0.30),
            branch_m_range=(0.00002, 0.00005),
            branch_c=0.0005,
            sister_c=0.0003,
            max_langs=4,
            events=evs,
            seed=seed,
        )

    rg_mat = np.zeros((n_seeds, 81), dtype=float)
    rd_mat = np.zeros((n_seeds, 81), dtype=float)
    gd_mat = np.zeros((n_seeds, 81), dtype=float)
    for s in range(n_seeds):
        sim = _build_rom(s).run(total_years=2000.0, dt=25.0)
        for k, S in enumerate(sim.sim_history):
            rg_mat[s, k] = float(S[0, 1])
            rd_mat[s, k] = float(S[0, 2])
            gd_mat[s, k] = float(S[1, 2])

    rep_rom = _build_rom(69).run(total_years=2000.0, dt=25.0)
    rg_f, rd_f, gd_f = compute_ci95(rg_mat[:, -1]), compute_ci95(rd_mat[:, -1]), compute_ci95(gd_mat[:, -1])
    rom_sim_vec = np.array([rg_f["mean"], rd_f["mean"], gd_f["mean"]])
    rom_obs_vec = np.array([t_rg, t_rd, t_gd])
    rom_rmse = float(math.sqrt(np.mean((rom_sim_vec - rom_obs_vec) ** 2)))
    rom_rho_s, _ = stats.spearmanr(rom_sim_vec, rom_obs_vec)

    # (b) 5-language Indo-Aryan sister network (1,500 yrs post-Apabhramsa/Prakrit split)
    ia_names = ["Hindi", "Urdu", "Punjabi", "Bengali", "Marathi"]
    ia_C = np.array([
        [0.0,    0.0150, 0.0085, 0.0022, 0.0018],  # Hindi hub
        [0.0150, 0.0,    0.0080, 0.0012, 0.0010],  # Urdu closely linked to Hindi/Punjabi
        [0.0085, 0.0080, 0.0,    0.0014, 0.0012],  # Punjabi
        [0.0022, 0.0012, 0.0014, 0.0,    0.0005],  # Bengali
        [0.0018, 0.0010, 0.0012, 0.0005, 0.0],     # Marathi
    ])
    ia_S_acc = np.zeros((5, 5), dtype=float)
    for s in range(n_seeds):
        sim_ia = LanguageSimulation(
            names=ia_names,
            pops=[1.8e6, 0.9e6, 1.1e6, 1.2e6, 1.0e6],
            birth_rates=[0.0352] * 5,
            death_rates=[0.0350] * 5,
            statuses=[0.60, 0.56, 0.50, 0.48, 0.46],
            C_matrix=ia_C,
            shared_root=True,
            num_words=100,
            dim=3,
            rho=rho_ind,
            a=0.55,
            lam=0.220,
            beta_pull=0.110,
            P_split=1e18,
            max_langs=5,
            seed=200 + s,
        ).run(total_years=1500.0, dt=25.0)
        ia_S_acc += sim_ia.sim_history[-1]
    ia_S_mean = ia_S_acc / n_seeds

    ia_pairs = []
    for i in range(5):
        for j in range(i + 1, 5):
            emp = get_iecor_similarity(ia_names[i], ia_names[j], non_loan=True)
            ia_pairs.append({
                "pair": f"{ia_names[i]}-{ia_names[j]}",
                "sim_mean": float(ia_S_mean[i, j]),
                "iecor_target": float(emp),
            })
    ia_sim_v = np.array([p["sim_mean"] for p in ia_pairs])
    ia_obs_v = np.array([p["iecor_target"] for p in ia_pairs])
    ia_rmse = float(math.sqrt(np.mean((ia_sim_v - ia_obs_v) ** 2)))
    ia_rho_s, ia_p_s = stats.spearmanr(ia_sim_v, ia_obs_v)

    return {
        "n_seeds": int(n_seeds),
        "romance": {
            "years": [25.0 * k for k in range(81)],
            "aurelian_year_sim": 171.0,
            "targets": {"Rome-Gaul": t_rg, "Rome-Dacia": t_rd, "Gaul-Dacia": t_gd},
            "final_ci95": {"Rome-Gaul": rg_f, "Rome-Dacia": rd_f, "Gaul-Dacia": gd_f},
            "traj_mean": {
                "Rome-Gaul": np.mean(rg_mat, axis=0).tolist(),
                "Rome-Dacia": np.mean(rd_mat, axis=0).tolist(),
                "Gaul-Dacia": np.mean(gd_mat, axis=0).tolist(),
            },
            "traj_ci95_low": {
                "Rome-Gaul": [compute_ci95(rg_mat[:, k])["ci95_low"] for k in range(81)],
                "Rome-Dacia": [compute_ci95(rd_mat[:, k])["ci95_low"] for k in range(81)],
                "Gaul-Dacia": [compute_ci95(gd_mat[:, k])["ci95_low"] for k in range(81)],
            },
            "traj_ci95_high": {
                "Rome-Gaul": [compute_ci95(rg_mat[:, k])["ci95_high"] for k in range(81)],
                "Rome-Dacia": [compute_ci95(rd_mat[:, k])["ci95_high"] for k in range(81)],
                "Gaul-Dacia": [compute_ci95(gd_mat[:, k])["ci95_high"] for k in range(81)],
            },
            "rmse": rom_rmse,
            "spearman_r": float(rom_rho_s) if np.isfinite(rom_rho_s) else 0.0,
            "rank_order_preserved": bool(rg_f["mean"] > rd_f["mean"] > gd_f["mean"]),
            "rep_names": rep_rom.names,
            "rep_pop_history": [p.tolist() for p in rep_rom.pop_history],
            "rep_branch_events": [list(e) for e in rep_rom.branch_events],
            "rep_final_sim_matrix": rep_rom.sim_history[-1].tolist(),
        },
        "indo_aryan": {
            "names": ia_names,
            "mean_final_sim_matrix": ia_S_mean.tolist(),
            "pairs": ia_pairs,
            "rmse": ia_rmse,
            "spearman_r": float(ia_rho_s) if np.isfinite(ia_rho_s) else 0.0,
            "spearman_p": float(ia_p_s) if np.isfinite(ia_p_s) else 1.0,
        },
    }


def run_case4_contact_borrowing(n_seeds: int = 50) -> dict[str, Any]:
    """Case Study 4A: 2 unrelated contacting languages borrowing toward English-French (0.200)."""
    iecor = load_iecor_data()
    rho_eng = iecor["ancestral_rates"]["English"]["rho_25yr"]
    target_ef = get_iecor_similarity("English", "French", non_loan=True)

    def _build(seed: int, c_ab: float = 0.00425) -> LanguageSimulation:
        return LanguageSimulation(
            names=["LangA", "LangB"],
            pops=[1_000_000.0, 900_000.0],
            birth_rates=[0.03534, 0.03531],
            death_rates=[0.0350, 0.0350],
            statuses=[0.64, 0.46],
            C_matrix=[[0.0, c_ab], [c_ab, 0.0]],
            shared_root=False,
            initial_similarity=0.0,
            num_words=100,
            dim=3,
            rho=rho_eng,
            a=1.15,
            lam=0.055,
            beta_pull=0.028,
            P_split=(1_180_000.0, 1_430_000.0),
            phi_split=(0.33, 0.47),
            branch_m_range=(0.00002, 0.00006),
            branch_c=0.0005,
            sister_c=0.0003,
            max_langs=5,
            seed=seed,
        )

    sim_ab_mat = np.zeros((n_seeds, 81), dtype=float)
    iso_ab_mat = np.zeros((n_seeds, 81), dtype=float)
    for s in range(n_seeds):
        sim = _build(s, c_ab=0.00425).run(total_years=2000.0, dt=25.0)
        iso = _build(s, c_ab=0.0).run(total_years=2000.0, dt=25.0)
        sim_ab_mat[s, :] = [float(S[0, 1]) for S in sim.sim_history]
        iso_ab_mat[s, :] = [float(S[0, 1]) for S in iso.sim_history]

    rep = _build(28, c_ab=0.00425).run(total_years=2000.0, dt=25.0)
    final_ci = compute_ci95(sim_ab_mat[:, -1])
    iso_ci = compute_ci95(iso_ab_mat[:, -1])
    ttest_contact = _paired_ttest_summary(
        sim_ab_mat[:, -1], iso_ab_mat[:, -1], diff_key="mean_diff"
    )
    return {
        "n_seeds": int(n_seeds),
        "rep_seed": 28,
        "c_ab": 0.00425,
        "target_eng_fra": float(target_ef),
        "years": [25.0 * k for k in range(81)],
        "sim_ab_mean": np.mean(sim_ab_mat, axis=0).tolist(),
        "sim_ab_ci95_low": [compute_ci95(sim_ab_mat[:, k])["ci95_low"] for k in range(81)],
        "sim_ab_ci95_high": [compute_ci95(sim_ab_mat[:, k])["ci95_high"] for k in range(81)],
        "iso_ab_mean": np.mean(iso_ab_mat, axis=0).tolist(),
        "final_ci95": final_ci,
        "isolated_floor_ci95": iso_ci,
        "paired_ttest_coupled_vs_no_contact": ttest_contact,
        "abs_err_vs_eng_fra": float(abs(final_ci["mean"] - target_ef)),
        "rep_names": rep.names,
        "rep_pop_history": [p.tolist() for p in rep.pop_history],
        "rep_word0_history": [w.tolist() for w in rep.word0_history],
        "rep_branch_events": [list(e) for e in rep.branch_events],
    }


def run_case5_historical_shocks(wales_result: dict[str, Any] | None = None) -> dict[str, Any]:
    """Case Study 5: Plague spikes (DS-10/DS-20), trade severance/opening, and Welsh 1981 policy."""
    priors = load_historical_priors()
    d_base = priors["wrigley_schofield_vital_rates"]["baseline_death_rate_per_yr"]

    # (a) Plague mortality spikes (Justinianic 541-549 & Black Death 1346-1353)
    plague_events = [
        ScheduledEvent("Justinianic Plague", start_year=541.0, end_year=549.0, target_param="d", target=None, mode="set", value=0.048),
        ScheduledEvent("Black Death", start_year=1346.0, end_year=1353.0, target_param="d", target=None, mode="set", value=0.050),
    ]
    base_pop_sim = LanguageSimulation(
        names=["RegionA", "RegionB"],
        pops=[1_000_000.0, 800_000.0],
        birth_rates=[d_base + 0.0005, d_base + 0.0004],
        death_rates=[d_base, d_base],
        statuses=[0.55, 0.45],
        C_matrix=[[0.0, 0.004], [0.004, 0.0]],
        shared_root=True,
        rho=0.993762,
        a=0.70,
        P_split=1e18,
        t_start=400.0,
        seed=42,
    ).run(t_end=1700.0, dt=25.0)
    plague_sim = LanguageSimulation(
        names=["RegionA", "RegionB"],
        pops=[1_000_000.0, 800_000.0],
        birth_rates=[d_base + 0.0005, d_base + 0.0004],
        death_rates=[d_base, d_base],
        statuses=[0.55, 0.45],
        C_matrix=[[0.0, 0.004], [0.004, 0.0]],
        shared_root=True,
        rho=0.993762,
        a=0.70,
        P_split=1e18,
        t_start=400.0,
        events=plague_events,
        seed=42,
    ).run(t_end=1700.0, dt=25.0)

    # (b) Trade severance (Aurelian 271 CE) vs kept open vs new trade corridor (yr 800)
    def _trade_sim(mode: str) -> LanguageSimulation:
        evs = []
        c0 = 0.006 if mode != "new_route" else 0.0
        if mode == "severance":
            evs.append(ScheduledEvent("AurelianCutoff", start_year=271.0, target_param="C", target=("A", "B"), mode="set", value=0.0))
        elif mode == "new_route":
            evs.append(ScheduledEvent("NewTradeRoute", start_year=800.0, target_param="C", target=("A", "B"), mode="set", value=0.010))
        return LanguageSimulation(
            names=["A", "B"],
            pops=[1_500_000.0, 1_200_000.0],
            birth_rates=[d_base + 0.0002, d_base + 0.0002],
            death_rates=[d_base, d_base],
            statuses=[0.55, 0.45],
            C_matrix=[[0.0, c0], [c0, 0.0]],
            shared_root=True,
            rho=0.993762,
            a=0.60,
            lam=0.20,
            beta_pull=0.10,
            P_split=1e18,
            events=evs,
            seed=11,
        ).run(total_years=2000.0, dt=25.0)

    tr_open = _trade_sim("open")
    tr_sev = _trade_sim("severance")
    tr_new = _trade_sim("new_route")

    if wales_result is None:
        wales_result = calibrate_census_case("wales_welsh_english", coupling_mode="coupled", n_seeds=50)

    return {
        "plague": {
            "years": plague_sim.times,
            "baseline_total": [float(np.sum(p)) for p in base_pop_sim.pop_history],
            "shocked_total": [float(np.sum(p)) for p in plague_sim.pop_history],
            "event_log": plague_sim.event_log,
            "d_reverted_ok": bool(np.allclose(plague_sim.d, [d_base, d_base])),
            "final_pop_drop_pct": float(
                100.0 * (1.0 - np.sum(plague_sim.p) / np.sum(base_pop_sim.p))
            ),
        },
        "trade": {
            "years": tr_open.times,
            "sim_open": [float(S[0, 1]) for S in tr_open.sim_history],
            "sim_severance": [float(S[0, 1]) for S in tr_sev.sim_history],
            "sim_new_route": [float(S[0, 1]) for S in tr_new.sim_history],
            "final_open": float(tr_open.sim_history[-1][0, 1]),
            "final_severance": float(tr_sev.sim_history[-1][0, 1]),
            "final_new_route": float(tr_new.sim_history[-1][0, 1]),
        },
        "welsh_policy": {
            "years": wales_result["years"],
            "obs_share_a": wales_result["obs_share_a"],
            "no_policy_mean": wales_result["mean_sim_share_a"],
            "with_policy_mean": wales_result["post_policy_fit"]["mean_sim_share_a"],
            "s_a_pre": wales_result["post_policy_fit"]["s_a_pre"],
            "s_a_post": wales_result["post_policy_fit"]["s_a_post"],
            "delta_s_a": wales_result["post_policy_fit"]["delta_s_a"],
            "post_rmse_no_policy_pp": wales_result["post_policy_metrics"]["rmse_share_pp"],
            "post_rmse_with_policy_pp": wales_result["post_policy_fit"]["post_metrics"]["rmse_share_pp"],
        },
    }


def summarize_hypothesis_tests(
    ablations: dict[str, Any],
    case4a: dict[str, Any],
    p5: dict[str, Any],
) -> dict[str, Any]:
    """Consolidate all matched-seed paired t-tests for Section 3.2.4 / 3.3.4 and Table 2."""
    case_keys = list(ablations.keys())
    mat_c = np.array(
        [ablations[k]["variants"]["coupled"]["holdout_metrics"]["per_seed_rmse_pp"] for k in case_keys],
        dtype=float,
    )
    mat_u = np.array(
        [ablations[k]["variants"]["uncoupled"]["holdout_metrics"]["per_seed_rmse_pp"] for k in case_keys],
        dtype=float,
    )
    mat_0 = np.array(
        [ablations[k]["variants"]["no_switching"]["holdout_metrics"]["per_seed_rmse_pp"] for k in case_keys],
        dtype=float,
    )
    mean_c = np.mean(mat_c, axis=0)
    mean_u = np.mean(mat_u, axis=0)
    mean_0 = np.mean(mat_0, axis=0)
    n_seeds = int(mat_c.shape[1])

    per_series = {
        k: {
            "coupled_vs_no_switch": ablations[k]["paired_ttest_coupled_vs_no_switch"],
            "coupled_vs_uncoupled": ablations[k]["paired_ttest_coupled_vs_uncoupled"],
        }
        for k in case_keys
    }
    return {
        "n_seeds": n_seeds,
        "df": max(1, n_seeds - 1),
        "case4a_contact_vs_isolated": case4a["paired_ttest_coupled_vs_no_contact"],
        "case4b_per_series": per_series,
        "case4b_pooled_5series": {
            "coupled_vs_no_switch": _paired_ttest_summary(mean_c, mean_0, diff_key="mean_diff_pp"),
            "coupled_vs_uncoupled": _paired_ttest_summary(mean_c, mean_u, diff_key="mean_diff_pp"),
        },
        "case4b_cross_pair_4pair_mean": p5["paired_ttest_4pair_mean_coupled_vs_uncoupled"],
    }


def run_all_validations(n_seeds: int = 50) -> dict[str, Any]:
    """Run all 5 Case Studies, all 5 census ablations, Protocol Test 5, and Swiss 4-lang."""
    ablations = run_ablation_suite(n_seeds=n_seeds)
    wales_coupled = ablations["wales_welsh_english"]["variants"]["coupled"]
    p5 = run_protocol_test5_coupling(n_seeds=n_seeds)
    swiss4 = run_swiss_4lang_check()
    c1 = run_case1_single_branching(n_seeds=n_seeds)
    c2 = run_case2_ancestor_descendant(n_seeds=n_seeds)
    c3 = run_case3_sister_networks(n_seeds=n_seeds)
    c4 = run_case4_contact_borrowing(n_seeds=n_seeds)
    c5 = run_case5_historical_shocks(wales_result=wales_coupled)
    htests = summarize_hypothesis_tests(ablations, c4, p5)

    return {
        "n_seeds": int(n_seeds),
        "case1_single_branching": c1,
        "case2_ancestor_descendant": c2,
        "case3_sister_networks": c3,
        "case4_contact_borrowing": c4,
        "case5_historical_shocks": c5,
        "census_ablations": ablations,
        "protocol_test5_coupling": p5,
        "swiss_4lang": swiss4,
        "hypothesis_tests": htests,
    }


if __name__ == "__main__":
    print("Running quick validation sanity check (20 seeds)...")
    res = run_all_validations(n_seeds=20)
    print("Case 2 IE-CoR parity RMSE:", f"{res['case2_ancestor_descendant']['rmse']:.4f}",
          "Spearman r:", f"{res['case2_ancestor_descendant']['spearman_r']:.3f}")
    rom = res["case3_sister_networks"]["romance"]
    print("Case 3 Romance:", {k: round(v["mean"], 4) for k, v in rom["final_ci95"].items()},
          "targets:", {k: round(v, 4) for k, v in rom["targets"].items()},
          "RMSE:", f"{rom['rmse']:.4f}", "rank ok:", rom["rank_order_preserved"])
    ia = res["case3_sister_networks"]["indo_aryan"]
    print("Case 3 Indo-Aryan RMSE:", f"{ia['rmse']:.4f}", "Spearman r:", f"{ia['spearman_r']:.3f}")
    c4a_t = res["case4_contact_borrowing"]["paired_ttest_coupled_vs_no_contact"]
    print("Case 4A Eng-Fra:", round(res["case4_contact_borrowing"]["final_ci95"]["mean"], 4),
          "target:", round(res["case4_contact_borrowing"]["target_eng_fra"], 4),
          f"vs c=0 p={c4a_t['p_val']:.2e}")
    for cname, ab in res["census_ablations"].items():
        v = ab["variants"]["coupled"]
        t0 = ab["paired_ttest_coupled_vs_no_switch"]
        tu = ab["paired_ttest_coupled_vs_uncoupled"]
        print(f"Census {cname:<26}: a={v['fit']['a']:.3f}, s_A={v['fit']['s_a']:.3f}, "
              f"cal_RMSE={v['cal_metrics']['rmse_share_pp']:.2f}pp, "
              f"hold_RMSE={v['holdout_metrics']['rmse_share_pp']:.2f}pp, "
              f"dAIC(c-u)={ab['delta_aic_coupled_minus_uncoupled']:+.2f}, "
              f"p(c vs 0)={t0['p_val']:.2e}, p(c vs u)={tu['p_val']:.2e}")
