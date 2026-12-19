"""Publication-grade 300 DPI Matplotlib figure suite for all report TODOs.

Generates 9 figures into ``figures/`` matching the palette and styling of
``plot_single_step.py`` and ``try.py``:
  1. fig3_verification_isolated_drift.png
  2. fig4a_case1_single_branching.png
  3. fig4b_case2_ancestor_descendant_iecor.png
  4. fig4c_case3_sister_network_romance.png
  5. fig4d_case4_contact_borrowing.png
  6. fig4e_case4_census_holdout_validation.png
  7. fig4f_case5_historical_shocks.png
  8. fig5_parameter_sensitivity.png
  9. fig6_anomalies_and_insights.png
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np

BG_FIG = "#FAFBFD"
BG_AX = "#FFFFFF"
SLATE_DARK = "#1E293B"
SLATE = "#475569"
GRID = "#CBD5E1"
TEAL = "#1B5E6E"
ORANGE = "#C86428"
EMERALD = "#2E7D5B"
PLUM = "#7B4B94"
CRIMSON = "#B83B5E"
BLUE = "#3B6FB6"
PALETTE = [TEAL, ORANGE, EMERALD, PLUM, CRIMSON, BLUE]


def _setup_rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.facecolor": BG_AX,
        "figure.facecolor": BG_FIG,
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.9,
        "savefig.dpi": 300,
    })


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_AX)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors=SLATE, labelsize=8.5)
    ax.grid(color=GRID, alpha=0.45, linewidth=0.65)


def _fmt_pop(x: float, _pos: Any = None) -> str:
    ax = abs(x)
    if ax < 1e-9:
        return "0"
    if ax >= 1e6:
        m = x / 1e6
        return f"{m:.1f}M" if abs(m * 10 - round(m * 10)) < 1e-6 else f"{m:.2f}".rstrip("0").rstrip(".") + "M"
    if ax >= 1e3:
        k = x / 1e3
        return f"{int(round(k))}k" if abs(k - round(k)) < 1e-6 else f"{k:.1f}k"
    return f"{int(round(x))}"


def _fmt_pct(x: float, _pos: Any = None) -> str:
    return f"{100.0 * x:.0f}%"


def _draw_sphere_panel(ax: Any, times: np.ndarray, w0_arr: np.ndarray, names: list[str], branch_events: list[Any], title: str) -> None:
    ax.set_facecolor(BG_FIG)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 0.80))
        axis.pane.set_edgecolor("#E2E8F0")

    u, v = np.mgrid[0 : 2 * np.pi : 24j, 0 : np.pi : 12j]
    ax.plot_wireframe(
        np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v),
        color="#94A3B8", alpha=0.26, linewidth=0.5,
    )

    child_ev = {}
    for ev in branch_events:
        t_b, parent_name, child_name = float(ev[0]), ev[1], ev[2]
        k_b = int(np.argmin(np.abs(times - t_b)))
        child_ev[names.index(child_name)] = (k_b, names.index(parent_name))

    for i, nm in enumerate(names):
        valid = ~np.isnan(w0_arr[:, i, 0])
        pts = w0_arr[valid, i, :]
        col = PALETTE[i % len(PALETTE)]
        if i in child_ev:
            kb, pidx = child_ev[i]
            fork_pt = w0_arr[max(0, kb - 1), pidx]
            pts_plot = np.vstack([fork_pt[None, :], pts])
            ax.plot(pts_plot[:, 0], pts_plot[:, 1], pts_plot[:, 2], color=col, lw=2.0, label=nm)
            ax.scatter(*fork_pt, facecolor="white", edgecolor=SLATE_DARK, lw=1.2, s=34, zorder=6)
        else:
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=col, lw=2.2, label=nm)
            ax.scatter(*pts[0], color=SLATE_DARK, s=30, zorder=6)
        ax.scatter(*pts[-1], color=col, edgecolor=SLATE_DARK, lw=0.5, marker="^", s=46, zorder=6)

    ax.scatter([], [], [], color=SLATE_DARK, s=24, label="Start (Yr 0)")
    if branch_events:
        ax.scatter([], [], [], facecolor="white", edgecolor=SLATE_DARK, lw=1.1, s=26, label="Branch fork")
    ax.scatter([], [], [], color="#64748B", edgecolor=SLATE_DARK, lw=0.5, marker="^", s=32, label="End")

    ax.set_title(title, fontsize=10.5, fontweight="bold", color=SLATE_DARK, pad=6)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1]); ax.set_zticks([-1, 0, 1])
    ax.tick_params(colors=SLATE, labelsize=7.5, pad=0)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=22, azim=-52)
    ax.legend(fontsize=7.2, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.07), frameon=True, facecolor="white", edgecolor=GRID)


def plot_fig3_verification(verif: dict[str, Any], out_path: Path) -> None:
    """Figure 3: Isolated drift verification (50-seed mean + 95% CI vs exact rho^(2n))."""
    iso = verif["isolated_drift"]
    years = np.array(iso["years"], dtype=float)
    runs = iso["runs"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), facecolor=BG_FIG)
    fig.suptitle(
        f"Figure 3: Isolated Drift Verification (N = {iso['n_seeds']} Seeds, c = 0, m = 0, d = 3)",
        fontsize=13.5, fontweight="bold", color=SLATE_DARK, y=0.98,
    )

    # Panel 1: Exact tangent-space drift across 3 IE-CoR retention rates
    ax = axes[0]
    _style_ax(ax)
    specs = [
        ("d3_rho0.993762", "Romance (ρ=0.9938)", TEAL),
        ("d3_rho0.991276", "Overall IE-CoR (ρ=0.9913)", ORANGE),
        ("d3_rho0.990527", "Indo-Aryan (ρ=0.9905)", PLUM),
    ]
    for key, lbl, col in specs:
        r = runs[key]
        m = np.array(r["pair_mean"])
        lo = np.array(r["pair_ci95_low"])
        hi = np.array(r["pair_ci95_high"])
        th = np.array(r["pair_theo_rho_2n"])
        ax.fill_between(years, lo, hi, color=col, alpha=0.18)
        ax.plot(years, m, color=col, lw=2.0, label=f"{lbl} sim (RMSE={r['pair_rmse']:.3f})")
        ax.plot(years, th, color=col, lw=1.4, ls="--", alpha=0.9)
    ax.plot([], [], color=SLATE, lw=1.4, ls="--", label="Exact analytical ρ^(2n)")
    ax.set_title("50-Seed Mean ± 95% CI vs. Exact ρ^(2n)", fontsize=10.5, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Elapsed Time (Years)", fontsize=9.2, color=SLATE)
    ax.set_ylabel("Pairwise Cosine Similarity S_AB", fontsize=9.2, color=SLATE)
    ax.set_ylim(0.15, 1.03)
    ax.legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, facecolor="white", edgecolor=GRID)

    # Panel 2: Pointwise residual (mean - rho^(2n)) & CI half-width band
    ax = axes[1]
    _style_ax(ax)
    r_mid = runs["d3_rho0.991276"]
    err = np.array(r_mid["pair_mean"]) - np.array(r_mid["pair_theo_rho_2n"])
    hw = np.array(r_mid["pair_ci95_high"]) - np.array(r_mid["pair_mean"])
    ax.fill_between(years, -hw, hw, color=TEAL, alpha=0.16, label="95% Student-t CI half-width")
    ax.axhline(0.0, color=SLATE_DARK, lw=1.0, ls="--")
    ax.plot(years, err, color=TEAL, lw=2.0, label=f"Mean bias (cov={100*r_mid['pair_ci95_coverage']:.0f}%)")
    r_d10 = runs["d10_rho0.991276"]
    err10 = np.array(r_d10["pair_mean"]) - np.array(r_d10["pair_theo_rho_2n"])
    ax.plot(years, err10, color=EMERALD, lw=1.8, ls="-.", label=f"d=10 bias (RMSE={r_d10['pair_rmse']:.3f})")
    ax.set_title("Residual Bias: Simulated Mean − ρ^(2n)", fontsize=10.5, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Elapsed Time (Years)", fontsize=9.2, color=SLATE)
    ax.set_ylabel("Similarity Error (S_sim − ρ^(2n))", fontsize=9.2, color=SLATE)
    ax.set_ylim(-0.04, 0.04)
    ax.legend(fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, facecolor="white", edgecolor=GRID)

    # Panel 3: Tangent-space projection vs naive unprojected 3D Gaussian rescaling
    ax = axes[2]
    _style_ax(ax)
    th = np.array(r_mid["pair_theo_rho_2n"])
    ax.plot(years, th, color=SLATE_DARK, lw=1.8, ls="--", label="Exact analytical ρ^(2n)")
    ax.fill_between(years, r_mid["pair_ci95_low"], r_mid["pair_ci95_high"], color=EMERALD, alpha=0.18)
    ax.plot(years, r_mid["pair_mean"], color=EMERALD, lw=2.1, label=f"Tangent-space Eq. (6) (RMSE={r_mid['pair_rmse']:.3f})")
    ax.fill_between(years, r_mid["naive_unprojected_ci95_low"], r_mid["naive_unprojected_ci95_high"], color=CRIMSON, alpha=0.16)
    ax.plot(years, r_mid["naive_unprojected_mean"], color=CRIMSON, lw=2.1, label=f"Naive unprojected 3D (bias={r_mid['naive_unprojected_final_bias']:+.3f})")
    ax.set_title("Why Tangent Projection Matters (d = 3)", fontsize=10.5, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Elapsed Time (Years)", fontsize=9.2, color=SLATE)
    ax.set_ylabel("Pairwise Cosine Similarity S_AB", fontsize=9.2, color=SLATE)
    ax.set_ylim(0.15, 1.03)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, facecolor="white", edgecolor=GRID)

    fig.subplots_adjust(left=0.055, right=0.98, top=0.86, bottom=0.29, wspace=0.26)
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4a_case1(c1: dict[str, Any], out_path: Path) -> None:
    """Case Study 1: Single ancestral language branching dynamically (c = 0)."""
    times = np.array(c1["rep_times"], dtype=float)
    names = c1["rep_names"]
    n_final = len(names)
    pop_arr = np.full((len(times), n_final), np.nan)
    sim0_arr = np.full((len(times), n_final), np.nan)
    w0_arr = np.full((len(times), n_final, 3), np.nan)
    for k in range(len(times)):
        m = len(c1["rep_pop_history"][k])
        pop_arr[k, :m] = c1["rep_pop_history"][k]
        sim0_arr[k, :m] = c1["rep_sim_history"][k][0][:m]
        w0_arr[k, :m, :] = c1["rep_word0_history"][k]

    fig = plt.figure(figsize=(16.8, 5.7), facecolor=BG_FIG)
    fig.suptitle(
        f"Case Study 1: Single Ancestral Language Branching (c = 0, ρ = {c1['rho']:.4f}, Rep. Seed {c1['rep_seed']} + {c1['n_seeds']}-Seed Band)",
        fontsize=12.8, fontweight="bold", color=SLATE_DARK, y=0.975,
    )

    ax1 = fig.add_subplot(1, 3, 1)
    _style_ax(ax1)
    ax1.axhspan(540_000, 660_000, color="#64748B", alpha=0.11, label="P_split range (540k–660k)")
    child_map = {}
    parent_splits: dict[int, list[dict[str, Any]]] = {i: [] for i in range(n_final)}
    for ev in c1["rep_branch_events"]:
        tb, pn, cn = float(ev[0]), ev[1], ev[2]
        kb = int(np.argmin(np.abs(times - tb)))
        pi, ci = names.index(pn), names.index(cn)
        info = {"tb": tb, "kb": kb, "pi": pi, "ci": ci, "pn": pn, "cn": cn,
                "p_pre": float(pop_arr[kb, pi] + pop_arr[kb, ci]),
                "p_post": float(pop_arr[kb, pi]), "c_init": float(pop_arr[kb, ci])}
        parent_splits[pi].append(info)
        child_map[ci] = info

    for i, nm in enumerate(names):
        col = PALETTE[i % len(PALETTE)]
        valid = np.where(~np.isnan(pop_arr[:, i]))[0]
        splits = sorted(parent_splits[i], key=lambda e: e["kb"])
        if not splits:
            ax1.plot(times[valid], pop_arr[valid, i], color=col, lw=2.1, label=nm)
        else:
            seg = int(valid[0])
            labeled = False
            for ev in splits:
                kb = ev["kb"]
                ax1.plot(np.append(times[seg:kb], ev["tb"]), np.append(pop_arr[seg:kb, i], ev["p_pre"]),
                         color=col, lw=2.1, label=(nm if not labeled else None))
                labeled = True
                seg = kb
            ax1.plot(times[seg:], pop_arr[seg:, i], color=col, lw=2.1)

    for ev in sorted(child_map.values(), key=lambda e: e["tb"]):
        tb, col_p, col_c = ev["tb"], PALETTE[ev["pi"] % len(PALETTE)], PALETTE[ev["ci"] % len(PALETTE)]
        ax1.plot([tb, tb], [ev["p_pre"], ev["p_post"]], color=col_p, ls="--", lw=1.2, alpha=0.75)
        ax1.annotate("", xy=(tb, ev["c_init"]), xytext=(tb, ev["p_pre"]),
                     arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.2", color=col_c, ls="--", lw=1.4))
        ax1.scatter([tb], [ev["p_pre"]], fc="white", ec=col_p, lw=1.6, s=38, zorder=6)
        ax1.scatter([tb], [ev["c_init"]], color=col_c, s=24, zorder=6)
        ax1.annotate(f"Yr {int(tb)}\n{ev['pn']}→{ev['cn']}", xy=(tb, ev["p_pre"]),
                     xytext=(0, 8), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.2, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col_c, lw=0.8))

    ax1.yaxis.set_major_formatter(FuncFormatter(_fmt_pop))
    ax1.set_ylim(0, max(660_000, float(np.nanmax(pop_arr))) * 1.28)
    ax1.set_xlim(-40, times[-1] + 60)
    ax1.set_title("Speaker Populations & Branching Forks", fontsize=10.5, fontweight="bold", color=SLATE_DARK)
    ax1.set_xlabel("Years", fontsize=9.2, color=SLATE)
    ax1.set_ylabel("Speakers", fontsize=9.2, color=SLATE)
    ax1.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16), facecolor="white", edgecolor=GRID)

    # Panel 2: Similarity vs Proto + 50-seed Proto.1 envelope
    ax2 = fig.add_subplot(1, 3, 2)
    _style_ax(ax2)
    ax2.axhspan(0.55, 0.78, color=EMERALD, alpha=0.12, label="IE-CoR sister range (0.55–0.78)")
    b1_m = np.array([np.nan if v is None else v for v in c1["b1_traj_mean"]], dtype=float)
    b1_sd = np.array(c1["b1_traj_sd"], dtype=float)
    ok = ~np.isnan(b1_m)
    ax2.fill_between(times[ok], b1_m[ok] - b1_sd[ok], b1_m[ok] + b1_sd[ok], color=ORANGE, alpha=0.14, label="Branch 1 (±1 SD, 50 seeds)")
    for i in range(1, n_final):
        valid = np.where(~np.isnan(sim0_arr[:, i]))[0]
        if len(valid) == 0:
            continue
        ev = child_map[i]
        s_fork = 1.0 if ev["pi"] == 0 else float(sim0_arr[ev["kb"], ev["pi"]])
        ax2.plot(np.concatenate([[ev["tb"]], times[valid]]), np.concatenate([[s_fork], sim0_arr[valid, i]]),
                 color=PALETTE[i % len(PALETTE)], lw=2.1, label=f"Proto vs {names[i]}")
        ax2.scatter([ev["tb"]], [s_fork], fc="white", ec=PALETTE[i % len(PALETTE)], lw=1.6, s=36, zorder=6)
    ax2.set_ylim(-0.02, 1.08)
    ax2.set_xlim(-40, times[-1] + 60)
    ax2.set_title("Lexical Similarity vs. Proto", fontsize=10.5, fontweight="bold", color=SLATE_DARK)
    ax2.set_xlabel("Years", fontsize=9.2, color=SLATE)
    ax2.set_ylabel("Cosine Similarity (0–1)", fontsize=9.2, color=SLATE)
    ax2.legend(fontsize=7.3, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16), facecolor="white", edgecolor=GRID)

    # Panel 3: 3D unit sphere
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    _draw_sphere_panel(ax3, times, w0_arr, names, c1["rep_branch_events"], "3D Unit Sphere Drift (Word 0)")

    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.25, wspace=0.23)
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4b_case2(c2: dict[str, Any], out_path: Path) -> None:
    """Case Study 2: Ancestor-descendant decay vs. IE-CoR v1.2 (Latin & Vedic Sanskrit)."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), facecolor=BG_FIG)
    fig.suptitle(
        f"Case Study 2: Ancestor–Descendant Comparison vs. IE-CoR v1.2 (N = {c2['n_seeds']} Seeds)",
        fontsize=13.2, fontweight="bold", color=SLATE_DARK, y=0.98,
    )

    # Panel 1: Latin -> Romance (2,000 yrs)
    ax = axes[0]
    _style_ax(ax)
    yrs = np.array(c2["romance_years"])
    ax.fill_between(yrs, c2["romance_ci95_low"], c2["romance_ci95_high"], color=TEAL, alpha=0.20, label="50-seed 95% CI")
    ax.plot(yrs, c2["romance_mean_curve"], color=TEAL, lw=2.2, label="Simulated Latin→Romance")
    ax.plot(yrs, c2["romance_theo_rho_n"], color=SLATE_DARK, lw=1.3, ls="--", label="Analytical ρ^n")
    rom_pts = [r for r in c2["parity_rows"] if r["branch"] == "Romance"]
    for idx, row in enumerate(rom_pts):
        ax.scatter([2000.0], [row["iecor_target"]], color=ORANGE, s=34, zorder=6,
                   label=("IE-CoR targets (2000 yr)" if idx == 0 else None))
    ax.annotate("ita/spa 0.635\npor 0.618\nfra 0.606, ron 0.600", xy=(2000, 0.618), xytext=(1260, 0.44),
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.0),
                fontsize=7.3, color=SLATE_DARK, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=ORANGE, lw=0.8))
    ax.set_title("Latin → Modern Romance (ρ = 0.9938)", fontsize=10.5, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Years Since Divergence", fontsize=9.2, color=SLATE)
    ax.set_ylabel("Cosine Similarity to Ancestor", fontsize=9.2, color=SLATE)
    ax.set_ylim(0.35, 1.03)
    ax.legend(fontsize=7.4, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, facecolor="white", edgecolor=GRID)

    # Panel 2: Vedic Sanskrit -> Pali -> Modern Indo-Aryan (3,250 yrs)
    ax = axes[1]
    _style_ax(ax)
    iyrs = np.array(c2["indo_aryan_years"])
    ax.fill_between(iyrs, c2["indo_aryan_ci95_low"], c2["indo_aryan_ci95_high"], color=PLUM, alpha=0.20, label="50-seed 95% CI")
    ax.plot(iyrs, c2["indo_aryan_mean_curve"], color=PLUM, lw=2.2, label="Simulated Vedic→Indo-Aryan")
    ax.plot(iyrs, c2["indo_aryan_theo_rho_n"], color=SLATE_DARK, lw=1.3, ls="--", label="Analytical ρ^n")
    ind_pts = [r for r in c2["parity_rows"] if r["branch"] == "Indo-Aryan"]
    for idx, row in enumerate(ind_pts):
        ax.scatter([row["elapsed_yrs"]], [row["iecor_target"]], color=CRIMSON, s=36, marker="D", zorder=6,
                   label=("IE-CoR targets" if idx == 0 else None))
    ax.annotate("Pali (0.731)\n~1000 yr", xy=(1000, 0.731), xytext=(1250, 0.80),
                arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0),
                fontsize=7.4, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=CRIMSON, lw=0.8))
    ax.annotate("mar–urd\n0.270–0.305", xy=(3250, 0.29), xytext=(2250, 0.16),
                arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0),
                fontsize=7.4, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=CRIMSON, lw=0.8))
    ax.set_title("Early Vedic → Pali → Modern (ρ = 0.9905)", fontsize=10.5, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Years Since Early Vedic", fontsize=9.2, color=SLATE)
    ax.set_ylabel("Cosine Similarity to Ancestor", fontsize=9.2, color=SLATE)
    ax.set_ylim(0.10, 1.03)
    ax.legend(fontsize=7.4, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, facecolor="white", edgecolor=GRID)

    # Panel 3: Parity Plot (Simulated vs IE-CoR)
    ax = axes[2]
    _style_ax(ax)
    ax.plot([0.2, 0.85], [0.2, 0.85], color=SLATE_DARK, ls="--", lw=1.3, label="Perfect agreement (y = x)")
    for row in c2["parity_rows"]:
        col = TEAL if row["branch"] == "Romance" else CRIMSON
        mk = "o" if row["branch"] == "Romance" else "D"
        yerr = max(row["sim_mean"] - row["sim_ci95_low"], row["sim_ci95_high"] - row["sim_mean"])
        ax.errorbar(row["iecor_target"], row["sim_mean"], yerr=yerr, fmt=mk, color=col, ecolor=col, elinewidth=1.3, capsize=3, ms=5.5)
    ax.scatter([], [], color=TEAL, marker="o", s=34, label="Romance (5 pairs)")
    ax.scatter([], [], color=CRIMSON, marker="D", s=34, label="Indo-Aryan (6 pairs)")
    ax.text(0.05, 0.92, f"RMSE = {c2['rmse']:.4f}\nMAE = {c2['mae']:.4f}\nSpearman ρ = {c2['spearman_r']:.3f}",
            transform=ax.transAxes, va="top", fontsize=8.5, fontweight="bold", color=SLATE_DARK,
            bbox=dict(boxstyle="round,pad=0.35", fc="#EAF5F0", ec=EMERALD, lw=1.0))
    ax.set_title("Simulated vs. IE-CoR Parity", fontsize=10.5, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Empirical IE-CoR Non-Loan Similarity", fontsize=9.2, color=SLATE)
    ax.set_ylabel("50-Seed Simulated Mean ± 95% CI", fontsize=9.2, color=SLATE)
    ax.set_xlim(0.22, 0.80); ax.set_ylim(0.22, 0.80)
    ax.legend(fontsize=7.4, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, facecolor="white", edgecolor=GRID)

    fig.subplots_adjust(left=0.055, right=0.98, top=0.86, bottom=0.26, wspace=0.25)
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4c_case3(c3: dict[str, Any], out_path: Path) -> None:
    """Case Study 3: Rome-Gaul-Dacia + Indo-Aryan sister-language networks."""
    rom = c3["romance"]
    ia = c3["indo_aryan"]
    years = np.array(rom["years"])

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.5), facecolor=BG_FIG)
    fig.suptitle(
        f"Case Study 3: Sister-Language Divergence Networks vs. IE-CoR v1.2 (N = {c3['n_seeds']} Seeds)",
        fontsize=13.2, fontweight="bold", color=SLATE_DARK, y=0.98,
    )

    # Panel 1: Rome-Gaul-Dacia populations
    ax1 = axes[0]
    _style_ax(ax1)
    names = rom["rep_names"]
    pop_arr = np.full((len(years), len(names)), np.nan)
    for k in range(len(years)):
        m = len(rom["rep_pop_history"][k])
        pop_arr[k, :m] = rom["rep_pop_history"][k]
    for i, nm in enumerate(names):
        valid = ~np.isnan(pop_arr[:, i])
        ax1.plot(years[valid], pop_arr[valid, i], color=PALETTE[i % len(PALETTE)], lw=2.1, label=nm)
    ax1.axvline(rom["aurelian_year_sim"], color=CRIMSON, ls=":", lw=1.4, label="271 CE Aurelian cutoff")
    ax1.yaxis.set_major_formatter(FuncFormatter(_fmt_pop))
    ax1.set_title("Roman Provincial Speakers (a = 0.58)", fontsize=10.5, fontweight="bold", color=SLATE_DARK)
    ax1.set_xlabel("Years Since Split (~100 CE)", fontsize=9.2, color=SLATE)
    ax1.set_ylabel("Speakers", fontsize=9.2, color=SLATE)
    ax1.legend(fontsize=7.4, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17), facecolor="white", edgecolor=GRID)

    # Panel 2: Pairwise Romance similarity trajectories (50-seed mean + CI)
    ax2 = axes[1]
    _style_ax(ax2)
    pair_specs = [
        ("Rome-Gaul", "Rome–Gaul (IT–FR)", TEAL),
        ("Rome-Dacia", "Rome–Dacia (IT–RO)", ORANGE),
        ("Gaul-Dacia", "Gaul–Dacia (FR–RO)", EMERALD),
    ]
    for key, lbl, col in pair_specs:
        ax2.fill_between(years, rom["traj_ci95_low"][key], rom["traj_ci95_high"][key], color=col, alpha=0.16)
        ax2.plot(years, rom["traj_mean"][key], color=col, lw=2.2, label=f"{lbl}: {rom['final_ci95'][key]['mean']:.3f}")
        ax2.scatter([2000.0], [rom["targets"][key]], color=col, marker="D", s=44, edgecolor=SLATE_DARK, lw=0.7, zorder=7)
    ax2.axvline(rom["aurelian_year_sim"], color=CRIMSON, ls=":", lw=1.3)
    ax2.text(rom["aurelian_year_sim"] + 25, 0.43, "271 CE\nC_RD drop", color=CRIMSON, fontsize=7.2, fontweight="bold")
    ax2.scatter([], [], color="white", edgecolor=SLATE_DARK, marker="D", s=34, label="IE-CoR target (2000 yr)")
    ax2.text(0.03, 0.06, f"RMSE = {rom['rmse']:.3f} | Rank preserved: {rom['rank_order_preserved']}",
             transform=ax2.transAxes, fontsize=7.8, fontweight="bold", color=SLATE_DARK,
             bbox=dict(boxstyle="round,pad=0.28", fc="#EAF5F0", ec=EMERALD, lw=0.9))
    ax2.set_ylim(0.35, 1.04)
    ax2.set_title("Romance Triangle: 50-Seed Trajectory", fontsize=10.5, fontweight="bold", color=SLATE_DARK)
    ax2.set_xlabel("Years Since Split", fontsize=9.2, color=SLATE)
    ax2.set_ylabel("Pairwise Cosine Similarity S_ij", fontsize=9.2, color=SLATE)
    ax2.legend(fontsize=7.3, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17), facecolor="white", edgecolor=GRID)

    # Panel 3: Combined Romance + 10 Indo-Aryan sister pairs parity
    ax3 = axes[2]
    _style_ax(ax3)
    ax3.plot([0.35, 0.95], [0.35, 0.95], color=SLATE_DARK, ls="--", lw=1.2, label="Perfect match (y = x)")
    for key, _, _ in pair_specs:
        ax3.scatter([rom["targets"][key]], [rom["final_ci95"][key]["mean"]], color=TEAL, s=55, marker="s", edgecolor=SLATE_DARK, lw=0.7, zorder=6)
    for p in ia["pairs"]:
        ax3.scatter([p["iecor_target"]], [p["sim_mean"]], color=ORANGE, s=42, marker="o", alpha=0.9, zorder=5)
    ax3.scatter([], [], color=TEAL, marker="s", s=40, edgecolor=SLATE_DARK, label=f"Romance (RMSE={rom['rmse']:.3f})")
    ax3.scatter([], [], color=ORANGE, marker="o", s=36, label=f"Indo-Aryan 10 pairs (RMSE={ia['rmse']:.3f}, ρ={ia['spearman_r']:.2f})")
    ax3.set_xlim(0.38, 0.95); ax3.set_ylim(0.38, 0.95)
    ax3.set_title("Sister-Pair Validation vs. IE-CoR", fontsize=10.5, fontweight="bold", color=SLATE_DARK)
    ax3.set_xlabel("IE-CoR Non-Loan Similarity", fontsize=9.2, color=SLATE)
    ax3.set_ylabel("50-Seed Simulated Mean", fontsize=9.2, color=SLATE)
    ax3.legend(fontsize=7.3, ncol=1, loc="upper center", bbox_to_anchor=(0.5, -0.17), facecolor="white", edgecolor=GRID)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.29, wspace=0.25)
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4d_case4a(c4: dict[str, Any], out_path: Path) -> None:
    """Case Study 4A: Contact borrowing & competition (unrelated -> English-French target)."""
    years = np.array(c4["years"])
    names = c4["rep_names"]
    n_final = len(names)
    pop_arr = np.full((len(years), n_final), np.nan)
    w0_arr = np.full((len(years), n_final, 3), np.nan)
    for k in range(len(years)):
        m = len(c4["rep_pop_history"][k])
        pop_arr[k, :m] = c4["rep_pop_history"][k]
        w0_arr[k, :m, :] = c4["rep_word0_history"][k]

    fig = plt.figure(figsize=(16.8, 5.7), facecolor=BG_FIG)
    fig.suptitle(
        f"Case Study 4A: Contact-Driven Borrowing & Competition (N = {c4['n_seeds']} Seeds, Target EN–FR = {c4['target_eng_fra']:.3f})",
        fontsize=12.8, fontweight="bold", color=SLATE_DARK, y=0.975,
    )

    ax1 = fig.add_subplot(1, 3, 1)
    _style_ax(ax1)
    for i, nm in enumerate(names):
        valid = ~np.isnan(pop_arr[:, i])
        ax1.plot(years[valid], pop_arr[valid, i], color=PALETTE[i % len(PALETTE)], lw=2.1, label=nm)
    ax1.yaxis.set_major_formatter(FuncFormatter(_fmt_pop))
    ax1.set_title("Competing Populations (a = 1.15, s_A > s_B)", fontsize=10.5, fontweight="bold", color=SLATE_DARK)
    ax1.set_xlabel("Years", fontsize=9.2, color=SLATE)
    ax1.set_ylabel("Speakers", fontsize=9.2, color=SLATE)
    ax1.legend(fontsize=7.3, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16), facecolor="white", edgecolor=GRID)

    ax2 = fig.add_subplot(1, 3, 2)
    _style_ax(ax2)
    ax2.fill_between(years, c4["sim_ab_ci95_low"], c4["sim_ab_ci95_high"], color=TEAL, alpha=0.20, label=f"Contacting 95% CI (c = {c4.get('c_ab', 0.00425):.5f})")
    ax2.plot(years, c4["sim_ab_mean"], color=TEAL, lw=2.2, label=f"LangA vs LangB (end = {c4['final_ci95']['mean']:.3f})")
    ax2.plot(years, c4["iso_ab_mean"], color=SLATE, lw=1.7, ls="--", label=f"Isolated control (end = {c4['isolated_floor_ci95']['mean']:.3f})")
    ax2.axhline(c4["target_eng_fra"], color=ORANGE, lw=1.6, ls=":", label=f"IE-CoR English–French ({c4['target_eng_fra']:.3f})")
    ax2.set_ylim(-0.01, max(0.35, float(max(c4["sim_ab_ci95_high"])) * 1.25))
    ax2.set_title("Lexical Convergence via Borrowing", fontsize=10.5, fontweight="bold", color=SLATE_DARK)
    ax2.set_xlabel("Years", fontsize=9.2, color=SLATE)
    ax2.set_ylabel("Pairwise Cosine Similarity S_AB", fontsize=9.2, color=SLATE)
    ax2.legend(fontsize=7.3, ncol=1, loc="upper center", bbox_to_anchor=(0.5, -0.16), facecolor="white", edgecolor=GRID)

    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    _draw_sphere_panel(ax3, years, w0_arr, names, c4["rep_branch_events"], "3D Word-0 Trajectory Under Contact")

    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.26, wspace=0.23)
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4e_census_holdout(val: dict[str, Any], out_path: Path) -> None:
    """Case Study 4B: 2x3 census holdout validation + ablation / Protocol Test 5."""
    ablations = val["census_ablations"]
    p5 = val["protocol_test5_coupling"]

    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.6), facecolor=BG_FIG)
    fig.suptitle(
        "Case Study 4B: Modern Census Calibration vs. Unseen Holdout Forecasts (N = 50 Seeds)",
        fontsize=14.0, fontweight="bold", color=SLATE_DARK, y=0.975,
    )

    panels = [
        ("wales_welsh_english", "ONS Wales (DS-06): Welsh Share", True),
        ("sutherland_gaelic_english", "NRS Sutherland (DS-07): Gaelic Share", False),
        ("canada_french_english", "StatCan (DS-21): FR/(EN+FR) Share", False),
        ("switzerland_french_german", "Swiss BFS (DS-14): FR/(FR+DE) ≤2000", False),
        ("pakistan_punjabi_urdu", "Pakistan PBS (DS-02): Urdu Share", False),
    ]

    for idx, (cname, title, has_policy) in enumerate(panels):
        ax = axes[idx // 3, idx % 3]
        _style_ax(ax)
        res = ablations[cname]["variants"]["coupled"]
        yrs = np.array(res["years"])
        obs = np.array(res["obs_share_a"])
        mean = np.array(res["mean_sim_share_a"])
        pi_lo = np.array(res["pi95_low"])
        pi_hi = np.array(res["pi95_high"])
        splits = res["splits"]

        cal_yrs = [y for y, sp in zip(yrs, splits) if sp == "cal"]
        hold_yrs = [y for y, sp in zip(yrs, splits) if sp == "holdout"]
        split_x = 0.5 * (cal_yrs[-1] + hold_yrs[0])

        ax.axvspan(yrs[0] - 2, split_x, color=TEAL, alpha=0.04)
        ax.axvline(split_x, color=SLATE_DARK, ls="--", lw=1.1, alpha=0.75)
        ax.fill_between(yrs, pi_lo, pi_hi, color=TEAL, alpha=0.16, label="95% MC pred. band")
        ax.plot(yrs, mean, color=TEAL, lw=2.1, label="Coupled model (const s)")

        if has_policy and "post_policy_fit" in res:
            ax.plot(yrs, res["post_policy_fit"]["mean_sim_share_a"], color=EMERALD, lw=2.0, ls="-.",
                    label=f"Post-1981 Δs={res['post_policy_fit']['delta_s_a']:+.2f}")
            ax.axvline(1981.0, color=EMERALD, ls=":", lw=1.2)

        for sp, mk, col, lbl in (
            ("cal", "o", SLATE_DARK, "Calibration obs."),
            ("holdout", "s", ORANGE, "Holdout obs."),
            ("post_policy", "^", EMERALD, "Post-policy obs."),
        ):
            idxs = [i for i, s in enumerate(splits) if s == sp]
            if idxs:
                ax.scatter(yrs[idxs], obs[idxs], color=col, marker=mk, s=36, zorder=6, label=lbl)

        fit = res["fit"]
        hm = res["holdout_metrics"]
        badge = (
            f"a={fit['a']:.2f}, s={fit['s_a']:.2f}, c={fit['c']:.3f}\n"
            f"Hold RMSE={hm['rmse_share_pp']:.2f} pp (MAE={hm['mae_share_pp']:.2f})"
        )
        ax.text(0.03, 0.05, badge, transform=ax.transAxes, fontsize=7.4, fontweight="bold", color=SLATE_DARK,
                va="bottom", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=TEAL, lw=0.8, alpha=0.94))
        all_y = np.concatenate([obs, pi_lo, pi_hi])
        span = max(0.08, float(np.max(all_y) - np.min(all_y)))
        ax.set_ylim(max(0.0, float(np.min(all_y)) - 0.34 * span), min(1.02, float(np.max(all_y)) + 0.42 * span))
        ax.yaxis.set_major_formatter(FuncFormatter(_fmt_pct))
        ax.set_title(title, fontsize=10.2, fontweight="bold", color=SLATE_DARK)
        ax.set_xlabel("Census Year", fontsize=8.8, color=SLATE)
        ax.set_ylabel("Pair Speaker Share", fontsize=8.8, color=SLATE)
        ax.legend(fontsize=6.8, ncol=2, loc="upper right", facecolor="white", edgecolor=GRID, framealpha=0.92)

    # Panel 6: Ablation Holdout RMSE across all 5 census benchmarks + Protocol Test 5 note
    ax = axes[1, 2]
    _style_ax(ax)
    short_labels = ["Wales", "Sutherland", "Canada", "Swiss", "Pakistan"]
    case_keys = [p[0] for p in panels]
    x = np.arange(len(case_keys))
    w = 0.25
    r0 = [ablations[k]["variants"]["no_switching"]["holdout_metrics"]["rmse_share_pp"] for k in case_keys]
    ru = [ablations[k]["variants"]["uncoupled"]["holdout_metrics"]["rmse_share_pp"] for k in case_keys]
    rc = [ablations[k]["variants"]["coupled"]["holdout_metrics"]["rmse_share_pp"] for k in case_keys]

    ax.bar(x - w, r0, width=w, color="#94A3B8", label="No switching (c=0)")
    ax.bar(x, ru, width=w, color=ORANGE, label="Uncoupled (γ=1)")
    ax.bar(x + w, rc, width=w, color=TEAL, label="Coupled (γ=1+S_AB)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.2)
    max_bar = float(max(max(r0), max(ru), max(rc), 1.0))
    ax.set_ylim(0.0, max_bar * 1.42)
    ax.set_ylabel("Holdout RMSE (percentage points)", fontsize=8.8, color=SLATE)
    ax.set_title("Ablation & LOPO Coupling Check", fontsize=10.2, fontweight="bold", color=SLATE_DARK)
    ax.text(
        0.04, 0.94,
        f"Test 5 LOPO mean RMSE:\nCoupled: {p5['mean_holdout_rmse_coupled_pp']:.2f} pp vs. Uncoupled: {p5['mean_holdout_rmse_uncoupled_pp']:.2f} pp",
        transform=ax.transAxes, va="top", fontsize=7.4, fontweight="bold", color=SLATE_DARK,
        bbox=dict(boxstyle="round,pad=0.25", fc="#EAF5F0", ec=EMERALD, lw=0.8),
    )
    ax.legend(fontsize=7.3, loc="upper right", bbox_to_anchor=(1.0, 0.77), facecolor="white", edgecolor=GRID)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.08, wspace=0.24, hspace=0.35)
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4f_case5_shocks(c5: dict[str, Any], out_path: Path) -> None:
    """Case Study 5: Historical shocks (plagues, trade severance/opening, Welsh 1981 policy)."""
    fig, axes = plt.subplots(1, 3, figsize=(16.6, 5.3), facecolor=BG_FIG)
    fig.suptitle(
        "Case Study 5: Scheduled Historical Shocks with Automatic Reverts",
        fontsize=13.2, fontweight="bold", color=SLATE_DARK, y=0.98,
    )

    # Panel 1: Plague death spikes
    ax = axes[0]
    _style_ax(ax)
    pl = c5["plague"]
    ax.plot(pl["years"], pl["baseline_total"], color=SLATE, ls="--", lw=1.9, label="Unshocked baseline (d=0.035)")
    ax.plot(pl["years"], pl["shocked_total"], color=CRIMSON, lw=2.2, label=f"With plagues ({pl['final_pop_drop_pct']:.1f}% lower)")
    ax.axvspan(541, 549, color=CRIMSON, alpha=0.22, label="Justinianic (541–549 CE, d=0.048)")
    ax.axvspan(1346, 1353, color=ORANGE, alpha=0.25, label="Black Death (1346–1353 CE, d=0.050)")
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_pop))
    ax.set_title("Plague Mortality Spikes (DS-10 / DS-20)", fontsize=10.4, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Calendar Year (CE)", fontsize=9.2, color=SLATE)
    ax.set_ylabel("Combined Speakers", fontsize=9.2, color=SLATE)
    ax.legend(fontsize=7.1, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, facecolor="white", edgecolor=GRID)

    # Panel 2: Trade severance vs opening
    ax = axes[1]
    _style_ax(ax)
    tr = c5["trade"]
    ax.plot(tr["years"], tr["sim_open"], color=TEAL, lw=2.1, label=f"Continuous trade ({tr['final_open']:.3f})")
    ax.plot(tr["years"], tr["sim_severance"], color=CRIMSON, lw=2.1, ls="-.", label=f"271 CE cutoff ({tr['final_severance']:.3f})")
    ax.plot(tr["years"], tr["sim_new_route"], color=EMERALD, lw=2.1, ls="--", label=f"New route yr 800 ({tr['final_new_route']:.3f})")
    ax.axvline(271, color=CRIMSON, ls=":", lw=1.2)
    ax.axvline(800, color=EMERALD, ls=":", lw=1.2)
    ax.set_ylim(0.25, 1.04)
    ax.set_title("Trade Cutoff vs. New Corridor", fontsize=10.4, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Years", fontsize=9.2, color=SLATE)
    ax.set_ylabel("Pairwise Cosine Similarity S_AB", fontsize=9.2, color=SLATE)
    ax.legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, facecolor="white", edgecolor=GRID)

    # Panel 3: Welsh post-1981 prestige policy step
    ax = axes[2]
    _style_ax(ax)
    wp = c5["welsh_policy"]
    ax.plot(wp["years"], wp["no_policy_mean"], color=CRIMSON, ls="--", lw=2.0,
            label=f"No policy (post RMSE={wp['post_rmse_no_policy_pp']:.2f} pp)")
    ax.plot(wp["years"], wp["with_policy_mean"], color=EMERALD, lw=2.2,
            label=f"Post-1981 Δs={wp['delta_s_a']:+.2f} (RMSE={wp['post_rmse_with_policy_pp']:.2f} pp)")
    ax.scatter(wp["years"], wp["obs_share_a"], color=SLATE_DARK, s=30, zorder=6, label="ONS Wales census")
    ax.axvline(1981, color=EMERALD, ls=":", lw=1.3)
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_pct))
    ax.set_title("Welsh Language Policy Step (1981)", fontsize=10.4, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Census Year", fontsize=9.2, color=SLATE)
    ax.set_ylabel("Welsh Speaker Share", fontsize=9.2, color=SLATE)
    ax.legend(fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, facecolor="white", edgecolor=GRID)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.29, wspace=0.24)
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig5_sensitivity(sens: dict[str, Any], out_path: Path) -> None:
    """Figure 5: 2x3 parameter sensitivity sweeps and Tornado dominance ranking."""
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.5), facecolor=BG_FIG)
    fig.suptitle(
        f"Parameter Sensitivity Analysis (N = {sens['n_seeds']} Seeds per Point)",
        fontsize=14.0, fontweight="bold", color=SLATE_DARK, y=0.975,
    )

    # (0,0) Volatility exponent a
    ax = axes[0, 0]
    _style_ax(ax)
    va = sens["volatility_a"]["rows"]
    xs = [r["a"] for r in va]
    ms = [r["minority_share_ci95"]["mean"] for r in va]
    lo = [r["minority_share_ci95"]["ci95_low"] for r in va]
    hi = [r["minority_share_ci95"]["ci95_high"] for r in va]
    ax.axvline(1.0, color=CRIMSON, ls="--", lw=1.3, label="Threshold a = 1")
    ax.fill_between(xs, lo, hi, color=TEAL, alpha=0.18)
    ax.plot(xs, ms, color=TEAL, marker="o", lw=2.2, label="Final minority share f_B")
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_pct))
    ax.set_title("Volatility Exponent (a)", fontsize=10.4, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Exponent a", fontsize=9.0, color=SLATE)
    ax.set_ylabel("Final Minority Share f_B", fontsize=9.0, color=SLATE)
    ax.legend(fontsize=7.6, loc="lower left", facecolor="white", edgecolor=GRID)

    # (0,1) Contact c (dual axis: f_B and S_AB)
    ax = axes[0, 1]
    _style_ax(ax)
    cc = sens["contact_c"]["rows"]
    xs = [r["c"] for r in cc]
    ax.plot(xs, [r["sim_ab_ci95"]["mean"] for r in cc], color=ORANGE, marker="s", lw=2.2, label="Borrowing S_AB(T)")
    ax2 = ax.twinx()
    ax2.plot(xs, [r["minority_share_ci95"]["mean"] for r in cc], color=TEAL, marker="o", ls="--", lw=2.0, label="Minority share f_B(T)")
    ax2.yaxis.set_major_formatter(FuncFormatter(_fmt_pct))
    ax2.spines["top"].set_visible(False)
    ax2.tick_params(colors=TEAL, labelsize=8.0)
    ax.set_title("Contact Strength (c)", fontsize=10.4, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Contact rate c (yr⁻¹)", fontsize=9.0, color=SLATE)
    ax.set_ylabel("Final Similarity S_AB", fontsize=9.0, color=ORANGE)
    ax2.set_ylabel("Minority Share f_B", fontsize=9.0, color=TEAL)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7.3, loc="center right", facecolor="white", edgecolor=GRID)

    # (0,2) Prestige s_A
    ax = axes[0, 2]
    _style_ax(ax)
    ps = sens["prestige_sA"]["rows"]
    xs = [r["s_A"] for r in ps]
    ax.axvline(0.50, color=SLATE, ls=":", lw=1.1)
    ax.fill_between(xs, [r["minority_share_ci95"]["ci95_low"] for r in ps], [r["minority_share_ci95"]["ci95_high"] for r in ps], color=PLUM, alpha=0.18)
    ax.plot(xs, [r["minority_share_ci95"]["mean"] for r in ps], color=PLUM, marker="o", lw=2.2, label="LangB share f_B(T)")
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_pct))
    ax.set_title("Prestige Asymmetry (s_A, s_B = 1−s_A)", fontsize=10.4, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Status s_A", fontsize=9.0, color=SLATE)
    ax.set_ylabel("Final LangB Share f_B", fontsize=9.0, color=SLATE)
    ax.legend(fontsize=7.6, loc="upper right", facecolor="white", edgecolor=GRID)

    # (1,0) Migration ratio m / (b - d)
    ax = axes[1, 0]
    _style_ax(ax)
    mr = sens["migration_ratio"]["rows"]
    xs = [r["ratio_m_over_bd"] for r in mr]
    ys = [r["parent_ratio_ci95"]["mean"] for r in mr]
    ax.axvline(1.0, color=CRIMSON, ls="--", lw=1.3, label="Stability limit m = b − d")
    ax.axhline(1.0, color=SLATE, ls=":", lw=1.0, label="No parent loss (P/P₀ = 1)")
    ax.plot(xs, ys, color=EMERALD, marker="D", lw=2.2, label="Parent P(2000) / P(0)")
    ax.set_title("Migration Ratio m / (b − d)", fontsize=10.4, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Ratio m / (b − d)", fontsize=9.0, color=SLATE)
    ax.set_ylabel("Parent Retention Ratio", fontsize=9.0, color=SLATE)
    ax.legend(fontsize=7.3, loc="upper right", facecolor="white", edgecolor=GRID)

    # (1,1) Vector dimension d
    ax = axes[1, 1]
    _style_ax(ax)
    dd = sens["dimension_d"]["rows"]
    ds = [r["dim"] for r in dd]
    ax.errorbar(ds, [r["iso_2000yr_ci95"]["mean"] for r in dd],
                yerr=[r["iso_2000yr_ci95"]["sd"] for r in dd],
                fmt="o-", color=TEAL, ecolor=TEAL, capsize=4, lw=2.0, label="Isolated mean ±1 SD")
    ax.axhline(dd[0]["theo_rho_160"], color=SLATE_DARK, ls="--", lw=1.2, label="Exact ρ^160")
    ax.plot(ds, [r["unrelated_floor_ci95"]["mean"] for r in dd], color=ORANGE, marker="s", lw=2.0, label="Unrelated noise floor")
    ax.set_xscale("log")
    ax.set_xticks(ds); ax.set_xticklabels([str(d) for d in ds])
    ax.set_title("Vector Dimensionality (d = 3 to 50)", fontsize=10.4, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Vector Dimension d (log scale)", fontsize=9.0, color=SLATE)
    ax.set_ylabel("Cosine Similarity", fontsize=9.0, color=SLATE)
    ax.set_ylim(0.0, 0.42)
    ax.legend(fontsize=7.3, loc="center right", facecolor="white", edgecolor=GRID)

    # (1,2) Tornado parameter dominance + Roman scale check inset
    ax = axes[1, 2]
    _style_ax(ax)
    tor = sens["tornado"][::-1]
    y_pos = np.arange(len(tor))
    d_share = [t["delta_minority_share"] for t in tor]
    d_sim = [t["delta_sim_ab"] for t in tor]
    ax.barh(y_pos - 0.17, d_share, height=0.33, color=TEAL, label="Span in minority share Δf_B")
    ax.barh(y_pos + 0.17, d_sim, height=0.33, color=ORANGE, label="Span in similarity ΔS_AB")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([t["parameter"] for t in tor], fontsize=8.1)
    env_rows = sens["roman_scale_envelope"]["rows"]
    all_ok = all(r["rank_preserved"] for r in env_rows)
    ax.text(0.97, 0.06, f"DS-17 Roman rank ok:\n{all_ok} across all 3 scales",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.3, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#EAF5F0", ec=EMERALD, lw=0.8))
    ax.set_title("Parameter Dominance (Tornado Span)", fontsize=10.4, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Total Mean Output Range", fontsize=9.0, color=SLATE)
    ax.legend(fontsize=7.3, loc="lower right", bbox_to_anchor=(0.98, 0.24), facecolor="white", edgecolor=GRID)

    fig.subplots_adjust(left=0.055, right=0.955, top=0.90, bottom=0.08, wspace=0.30, hspace=0.34)
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig6_anomalies(anom: dict[str, Any], out_path: Path) -> None:
    """Figure 6: Section 3.4 patterns, anomalies, and insights (2x2)."""
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.0), facecolor=BG_FIG)
    fig.suptitle(
        "Section 3.4: Key Patterns, Anomalies, and Modelling Insights",
        fontsize=13.8, fontweight="bold", color=SLATE_DARK, y=0.975,
    )

    # (0,0) Parent population drainage when m > b - d
    ax = axes[0, 0]
    _style_ax(ax)
    pd_data = anom["parent_drainage"]
    yrs = np.array(pd_data["years"])
    for idx, (r_lbl, traj) in enumerate(pd_data["trajectories"].items()):
        ls = "-" if float(r_lbl) < 1.0 else "--"
        ax.plot(yrs, traj, color=PALETTE[idx % len(PALETTE)], ls=ls, lw=2.2, label=f"m / (b−d) = {r_lbl}")
    ax.axhline(1000.0, color=SLATE, ls=":", lw=1.0)
    ax.set_title("(a) Parent-Population Drainage When m > b − d", fontsize=10.6, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Years", fontsize=9.2, color=SLATE)
    ax.set_ylabel("Parent Speaker Count", fontsize=9.2, color=SLATE)
    ax.legend(fontsize=8.0, loc="upper left", facecolor="white", edgecolor=GRID)

    # (0,1) Borrowing stabilization plateau vs isolated decay to zero
    ax = axes[0, 1]
    _style_ax(ax)
    bp = anom["borrowing_plateau"]
    byrs = np.array(bp["years"])
    for idx, (lbl, curve) in enumerate(bp["curves"].items()):
        ax.plot(byrs, curve, color=[SLATE, ORANGE, TEAL][idx], lw=2.2, label=lbl)
    ax.set_ylim(0.0, 1.04)
    ax.set_title("(b) Borrowing Plateau vs. Isolated Decay (4,000 yrs)", fontsize=10.6, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Years", fontsize=9.2, color=SLATE)
    ax.set_ylabel("Pairwise Cosine Similarity S_AB", fontsize=9.2, color=SLATE)
    ax.legend(fontsize=8.0, loc="upper right", facecolor="white", edgecolor=GRID)

    # (1,0) Finite-sample clipped cosine noise floor vs d
    ax = axes[1, 0]
    _style_ax(ax)
    nf = anom["noise_floor_vs_d"]
    ds = np.array(nf["dims"])
    ax.fill_between(ds, nf["empirical_ci95_low"], nf["empirical_ci95_high"], color=ORANGE, alpha=0.20, label="50-seed 95% CI")
    ax.plot(ds, nf["empirical_mean"], color=ORANGE, marker="o", lw=2.2, label="Empirical clipped floor")
    ax.plot(ds, nf["analytical_floor"], color=SLATE_DARK, ls="--", lw=1.6, label="Analytical 1 / √(2πdW)")
    ax.set_xscale("log")
    ax.set_xticks(ds); ax.set_xticklabels([str(int(d)) for d in ds])
    ax.set_title("(c) Finite-Sample Noise Floor on Clipped Similarity", fontsize=10.6, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Vector Dimension d (log scale)", fontsize=9.2, color=SLATE)
    ax.set_ylabel("Mean Clipped S_AB (Unrelated)", fontsize=9.2, color=SLATE)
    ax.legend(fontsize=8.0, loc="upper right", facecolor="white", edgecolor=GRID)

    # (1,1) Post-policy Wales residuals + India C-17 bilingualism gap callout
    ax = axes[1, 1]
    _style_ax(ax)
    wr = anom["wales_post_policy_residuals"]
    if wr is not None:
        wyrs = np.array(wr["years"])
        res_pp = np.array(wr["residuals_pp_no_policy"])
        cols = [TEAL if sp == "cal" else (ORANGE if sp == "holdout" else CRIMSON) for sp in wr["splits"]]
        ax.axhline(0.0, color=SLATE_DARK, ls="--", lw=1.0)
        ax.bar(wyrs, res_pp, width=6.5, color=cols, alpha=0.88)
        y_lo = min(-11.8, float(np.min(res_pp)) - 2.6)
        y_hi = max(4.2, float(np.max(res_pp)) + 2.0)
        ax.set_ylim(y_lo, y_hi)
        ax.annotate(
            "COVID-19\nschool dip",
            xy=(2021, float(res_pp[-1])),
            xytext=(1998, y_lo + 1.0),
            ha="center",
            va="center",
            arrowprops=dict(arrowstyle="->", color=SLATE_DARK, lw=0.95),
            fontsize=7.5,
            color=SLATE_DARK,
        )
        legend_handles = [
            Patch(facecolor=TEAL, alpha=0.88, label="Calibration (1891–1951)"),
            Patch(facecolor=ORANGE, alpha=0.88, label="Holdout (1961–1981)"),
            Patch(facecolor=CRIMSON, alpha=0.88, label="Post-1981 policy era"),
        ]
    else:
        legend_handles = []
    ind = anom["india_bilingualism_gap"]
    ax.text(0.03, 0.06,
            f"DS-01 India C-17 English gap:\nL1 = {ind['english_l1_speakers']/1e6:.2f}M vs. Total = {ind['english_total_l1_l2_l3_speakers']/1e6:.1f}M ({ind['english_l2_l3_share_pct']:.1f}% L2/L3)",
            transform=ax.transAxes, fontsize=7.5, fontweight="bold", color=SLATE_DARK,
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7ED", ec=ORANGE, lw=0.85))
    ax.set_title("(d) Post-Policy Residuals (Wales, Const. s) & L1/L2 Gap", fontsize=10.6, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Census Year", fontsize=9.2, color=SLATE)
    ax.set_ylabel("Residual (Sim − Obs, pp)", fontsize=9.2, color=SLATE)
    if legend_handles:
        ax.legend(handles=legend_handles, fontsize=7.6, loc="upper right", facecolor="white", edgecolor=GRID)

    fig.subplots_adjust(left=0.065, right=0.975, top=0.895, bottom=0.085, wspace=0.22, hspace=0.33)
    fig.savefig(out_path)
    plt.close(fig)


def generate_all_figures(
    verif: dict[str, Any],
    val: dict[str, Any],
    sens: dict[str, Any],
    anom: dict[str, Any],
    out_dir: str | Path = "figures",
) -> list[str]:
    """Generate all 9 report figures at 300 DPI and return their absolute file paths."""
    _setup_rc()
    fdir = Path(out_dir)
    fdir.mkdir(parents=True, exist_ok=True)

    outputs = [
        (fdir / "fig3_verification_isolated_drift.png", lambda p: plot_fig3_verification(verif, p)),
        (fdir / "fig4a_case1_single_branching.png", lambda p: plot_fig4a_case1(val["case1_single_branching"], p)),
        (fdir / "fig4b_case2_ancestor_descendant_iecor.png", lambda p: plot_fig4b_case2(val["case2_ancestor_descendant"], p)),
        (fdir / "fig4c_case3_sister_network_romance.png", lambda p: plot_fig4c_case3(val["case3_sister_networks"], p)),
        (fdir / "fig4d_case4_contact_borrowing.png", lambda p: plot_fig4d_case4a(val["case4_contact_borrowing"], p)),
        (fdir / "fig4e_case4_census_holdout_validation.png", lambda p: plot_fig4e_census_holdout(val, p)),
        (fdir / "fig4f_case5_historical_shocks.png", lambda p: plot_fig4f_case5_shocks(val["case5_historical_shocks"], p)),
        (fdir / "fig5_parameter_sensitivity.png", lambda p: plot_fig5_sensitivity(sens, p)),
        (fdir / "fig6_anomalies_and_insights.png", lambda p: plot_fig6_anomalies(anom, p)),
    ]
    paths: list[str] = []
    for path, fn in outputs:
        fn(path)
        paths.append(str(path.resolve()))
        print(f"  Saved {path}")
    return paths
