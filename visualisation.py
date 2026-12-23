"""Standard Matplotlib plots for all experiments and sensitivity sweeps.

Uses default Matplotlib colors (C0, C1, C2, ...) and white backgrounds,
with automatic camera placement for the 3D unit-sphere word plots so the
spread of the words can be seen clearly from the front side.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np


def _setup_rc() -> None:
    plt.rcdefaults()
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "font.size": 11.0,
        "axes.titlesize": 11.8,
        "axes.labelsize": 10.8,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 8.8,
    })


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


def _best_sphere_view(w0_arr: np.ndarray) -> tuple[float, float]:
    """Choose an upright front-facing view that spreads out the final word positions."""
    n_langs = w0_arr.shape[1]
    pts = w0_arr[~np.isnan(w0_arr[:, :, 0])]
    end_pts = []
    for i in range(n_langs):
        valid = ~np.isnan(w0_arr[:, i, 0])
        if np.any(valid):
            end_pts.append(w0_arr[valid, i, :][-1])
    end_arr = np.asarray(end_pts, dtype=float)

    mean_p = np.mean(pts, axis=0)
    norm_m = float(np.linalg.norm(mean_p))
    u = mean_p / norm_m if norm_m > 1e-9 else np.array([1.0, -1.0, 0.5]) / math.sqrt(2.25)
    az0 = math.degrees(math.atan2(u[1], u[0]))
    el0 = float(np.clip(math.degrees(math.asin(np.clip(u[2], -1.0, 1.0))), 15.0, 44.0))

    best_score = -1e9
    best_view = (el0, az0)
    for el in (15.0, 22.0, 30.0, 38.0, 45.0):
        el_rad = math.radians(el)
        for daz in (-24.0, -12.0, 0.0, 12.0, 24.0):
            az = az0 + daz
            az_rad = math.radians(az)
            v = np.array([
                math.cos(el_rad) * math.cos(az_rad),
                math.cos(el_rad) * math.sin(az_rad),
                math.sin(el_rad),
            ])
            e1 = np.array([-math.sin(az_rad), math.cos(az_rad), 0.0])
            e2 = np.cross(v, e1)

            if len(end_arr) >= 2:
                proj = np.column_stack([end_arr @ e1, end_arr @ e2])
                min_sep = min(
                    float(np.linalg.norm(proj[i] - proj[j]))
                    for i in range(len(proj))
                    for j in range(i + 1, len(proj))
                )
                back_pen = 1.0 if float(np.min(end_arr @ v)) < -0.15 else 0.0
            else:
                min_sep = 0.0
                back_pen = 0.0
            front_score = float(np.mean(pts @ v))
            score = min_sep + 0.35 * front_score - 0.8 * back_pen
            if score > best_score:
                best_score = score
                best_view = (el, az)
    return best_view


def _draw_sphere_panel(
    ax: Any,
    times: np.ndarray,
    w0_arr: np.ndarray,
    names: list[str],
    branch_events: list[Any],
    title: str,
) -> None:
    ax.set_facecolor("white")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor("0.85")

    u, v = np.mgrid[0 : 2 * np.pi : 24j, 0 : np.pi : 12j]
    ax.plot_wireframe(
        np.cos(u) * np.sin(v),
        np.sin(u) * np.sin(v),
        np.cos(v),
        color="0.75",
        alpha=0.35,
        linewidth=0.5,
    )

    child_ev = {}
    for ev in branch_events:
        t_b, parent_name, child_name = float(ev[0]), ev[1], ev[2]
        k_b = int(np.argmin(np.abs(times - t_b)))
        child_ev[names.index(child_name)] = (k_b, names.index(parent_name))

    for i, nm in enumerate(names):
        valid = ~np.isnan(w0_arr[:, i, 0])
        pts = w0_arr[valid, i, :]
        col = f"C{i % 10}"
        if i in child_ev:
            kb, pidx = child_ev[i]
            fork_pt = w0_arr[max(0, kb - 1), pidx]
            pts_plot = np.vstack([fork_pt[None, :], pts])
            ax.plot(pts_plot[:, 0], pts_plot[:, 1], pts_plot[:, 2], color=col, lw=1.9, label=nm)
            ax.scatter(*fork_pt, facecolor="white", edgecolor="black", lw=1.1, s=32, zorder=6)
        else:
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=col, lw=1.9, label=nm)
            ax.scatter(*pts[0], color="black", s=26, zorder=6)
        ax.scatter(*pts[-1], color=col, edgecolor="black", lw=0.45, marker="^", s=44, zorder=6)

    ax.scatter([], [], [], color="black", s=22, label="Start (yr 0)")
    if branch_events:
        ax.scatter([], [], [], facecolor="white", edgecolor="black", lw=1.0, s=24, label="Split point")
    ax.scatter([], [], [], color="0.5", edgecolor="black", lw=0.45, marker="^", s=30, label="End")

    best_el, best_az = _best_sphere_view(w0_arr)
    ax.view_init(elev=best_el, azim=best_az)
    ax.set_title(title, pad=6)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_zticks([-1, 0, 1])
    ax.set_xlabel("x", labelpad=1)
    ax.set_ylabel("y", labelpad=1)
    ax.set_zlabel("z", labelpad=1)
    ax.tick_params(labelsize=8.8, pad=0)
    ax.set_box_aspect([1, 1, 1])
    ax.legend(
        fontsize=8.5,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.05),
        frameon=True,
    )


def plot_fig3_verification(verif: dict[str, Any], out_path: Path) -> None:
    """Isolated drift verification against expected decay rho^(2n)."""
    iso = verif["isolated_drift"]
    years = np.array(iso["years"], dtype=float)
    runs = iso["runs"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    ax = axes[0]
    specs = [
        ("d3_rho0.993762", "Romance (rho = 0.9938)", "C0"),
        ("d3_rho0.991276", "Overall IE-CoR (rho = 0.9913)", "C1"),
        ("d3_rho0.990527", "Indo-Aryan (rho = 0.9905)", "C2"),
    ]
    for key, lbl, col in specs:
        r = runs[key]
        ax.fill_between(years, r["pair_ci95_low"], r["pair_ci95_high"], color=col, alpha=0.18)
        ax.plot(years, r["pair_mean"], color=col, lw=1.8, label=lbl)
        ax.plot(years, r["pair_theo_rho_2n"], color=col, lw=1.2, ls="--")
    ax.plot([], [], color="black", lw=1.2, ls="--", label="Expected decay rho^(2n)")
    ax.set_title(f"Isolated Drift vs Expected Decay (N = {iso['n_seeds']})")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Average lexical similarity S_AB")
    ax.set_ylim(0.15, 1.03)
    ax.legend(loc="lower left", fontsize=8.8)

    ax = axes[1]
    r_mid = runs["d3_rho0.991276"]
    err = np.array(r_mid["pair_mean"]) - np.array(r_mid["pair_theo_rho_2n"])
    hw = np.array(r_mid["pair_ci95_high"]) - np.array(r_mid["pair_mean"])
    r_d10 = runs["d10_rho0.991276"]
    err10 = np.array(r_d10["pair_mean"]) - np.array(r_d10["pair_theo_rho_2n"])
    ax.fill_between(years, -hw, hw, color="C0", alpha=0.16, label="95% CI (d = 3)")
    ax.axhline(0.0, color="black", lw=0.9, ls="--")
    ax.plot(years, err, color="C0", lw=1.8, label=f"Mean error, d = 3 (RMSE = {r_mid['pair_rmse']:.3f})")
    ax.plot(years, err10, color="C2", lw=1.7, ls="-.", label=f"Mean error, d = 10 (RMSE = {r_d10['pair_rmse']:.3f})")
    ax.set_title("Difference from Expected Decay")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("S_sim - rho^(2n)")
    ax.set_ylim(-0.035, 0.035)
    ax.legend(loc="upper left", fontsize=8.8)

    ax = axes[2]
    ax.plot(years, r_mid["pair_theo_rho_2n"], color="black", lw=1.4, ls="--", label="Expected decay rho^(2n)")
    ax.fill_between(years, r_mid["pair_ci95_low"], r_mid["pair_ci95_high"], color="C2", alpha=0.18)
    ax.plot(years, r_mid["pair_mean"], color="C2", lw=1.8, label="Perpendicular drift step (Eq. 6)")
    ax.fill_between(
        years,
        r_mid["naive_unprojected_ci95_low"],
        r_mid["naive_unprojected_ci95_high"],
        color="C3",
        alpha=0.16,
    )
    ax.plot(years, r_mid["naive_unprojected_mean"], color="C3", lw=1.8, label="Simple 3D noise + rescaling")
    ax.set_title("Perpendicular Drift Step vs Simple 3D Noise")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Average lexical similarity S_AB")
    ax.set_ylim(0.15, 1.03)
    ax.legend(loc="lower left", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4a_case1(c1: dict[str, Any], out_path: Path) -> None:
    """Case Study 1: single ancestral language splitting into child languages (c = 0)."""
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

    fig = plt.figure(figsize=(15.6, 5.1))

    ax1 = fig.add_subplot(1, 3, 1)
    ax1.axhspan(540_000, 660_000, color="0.5", alpha=0.12, label="Split threshold P_split")
    child_map = {}
    parent_splits: dict[int, list[dict[str, Any]]] = {i: [] for i in range(n_final)}
    for ev in c1["rep_branch_events"]:
        tb, pn, cn = float(ev[0]), ev[1], ev[2]
        kb = int(np.argmin(np.abs(times - tb)))
        pi, ci = names.index(pn), names.index(cn)
        info = {
            "tb": tb,
            "kb": kb,
            "pi": pi,
            "ci": ci,
            "pn": pn,
            "cn": cn,
            "p_pre": float(pop_arr[kb, pi] + pop_arr[kb, ci]),
            "p_post": float(pop_arr[kb, pi]),
            "c_init": float(pop_arr[kb, ci]),
        }
        parent_splits[pi].append(info)
        child_map[ci] = info

    for i, nm in enumerate(names):
        col = f"C{i % 10}"
        valid = np.where(~np.isnan(pop_arr[:, i]))[0]
        splits = sorted(parent_splits[i], key=lambda e: e["kb"])
        if not splits:
            ax1.plot(times[valid], pop_arr[valid, i], color=col, lw=1.9, label=nm)
        else:
            seg = int(valid[0])
            labeled = False
            for ev in splits:
                kb = ev["kb"]
                ax1.plot(
                    np.append(times[seg:kb], ev["tb"]),
                    np.append(pop_arr[seg:kb, i], ev["p_pre"]),
                    color=col,
                    lw=1.9,
                    label=(nm if not labeled else None),
                )
                labeled = True
                seg = kb
            ax1.plot(times[seg:], pop_arr[seg:, i], color=col, lw=1.9)

    for ev in sorted(child_map.values(), key=lambda e: e["tb"]):
        tb = ev["tb"]
        col_p = f"C{ev['pi'] % 10}"
        col_c = f"C{ev['ci'] % 10}"
        ax1.plot([tb, tb], [ev["p_pre"], ev["p_post"]], color=col_p, ls="--", lw=1.1, alpha=0.8)
        ax1.plot([tb, tb], [ev["p_post"], ev["c_init"]], color=col_c, ls=":", lw=1.1, alpha=0.8)
        ax1.scatter([tb], [ev["p_pre"]], facecolor="white", edgecolor=col_p, lw=1.3, s=30, zorder=6)
        ax1.scatter([tb], [ev["c_init"]], color=col_c, s=22, zorder=6)
        ax1.text(tb, ev["p_pre"] + 22_000, f"Yr {int(tb)}", ha="center", va="bottom", fontsize=8.5)

    ax1.yaxis.set_major_formatter(FuncFormatter(_fmt_pop))
    ax1.set_ylim(0, max(660_000, float(np.nanmax(pop_arr))) * 1.24)
    ax1.set_xlim(-40, times[-1] + 60)
    ax1.set_title("Speaker Populations and Language Splits")
    ax1.set_xlabel("Time (years)")
    ax1.set_ylabel("Number of speakers P_i")
    ax1.legend(fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.axhspan(0.55, 0.78, color="C2", alpha=0.14, label="IE-CoR sister range (0.55-0.78)")
    b1_m = np.array([np.nan if v is None else v for v in c1["b1_traj_mean"]], dtype=float)
    b1_sd = np.array(c1["b1_traj_sd"], dtype=float)
    ok = ~np.isnan(b1_m)
    ax2.fill_between(times[ok], b1_m[ok] - b1_sd[ok], b1_m[ok] + b1_sd[ok], color="C1", alpha=0.15, label="First child (+/- 1 SD, 50 runs)")
    for i in range(1, n_final):
        valid = np.where(~np.isnan(sim0_arr[:, i]))[0]
        if len(valid) == 0:
            continue
        ev = child_map[i]
        s_fork = 1.0 if ev["pi"] == 0 else float(sim0_arr[ev["kb"], ev["pi"]])
        ax2.plot(
            np.concatenate([[ev["tb"]], times[valid]]),
            np.concatenate([[s_fork], sim0_arr[valid, i]]),
            color=f"C{i % 10}",
            lw=1.9,
            label=f"Proto vs {names[i]}",
        )
        ax2.scatter([ev["tb"]], [s_fork], facecolor="white", edgecolor=f"C{i % 10}", lw=1.3, s=30, zorder=6)
    ax2.set_ylim(-0.02, 1.06)
    ax2.set_xlim(-40, times[-1] + 60)
    ax2.set_title("Word Similarity Compared to Proto")
    ax2.set_xlabel("Time (years)")
    ax2.set_ylabel("Average lexical similarity S_ij")
    ax2.legend(fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))

    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    _draw_sphere_panel(ax3, times, w0_arr, names, c1["rep_branch_events"], "Word-0 Movement on 3D Unit Sphere")

    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.25, wspace=0.24)
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4b_case2(c2: dict[str, Any], out_path: Path) -> None:
    """Case Study 2: ancestor-descendant decay compared with IE-CoR."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    ax = axes[0]
    yrs = np.array(c2["romance_years"])
    ax.fill_between(yrs, c2["romance_ci95_low"], c2["romance_ci95_high"], color="C0", alpha=0.18, label="95% CI (50 runs)")
    ax.plot(yrs, c2["romance_mean_curve"], color="C0", lw=1.9, label="Simulated Latin to Romance")
    ax.plot(yrs, c2["romance_theo_rho_n"], color="black", lw=1.2, ls="--", label="Expected rho^n")
    rom_pts = [r for r in c2["parity_rows"] if r["branch"] == "Romance"]
    for idx, row in enumerate(rom_pts):
        ax.scatter(
            [2000.0],
            [row["iecor_target"]],
            color="C1",
            s=34,
            zorder=6,
            label=("Real IE-CoR values (2000 yr)" if idx == 0 else None),
        )
    ax.set_title("Latin to Modern Romance Languages")
    ax.set_xlabel("Time since split (years)")
    ax.set_ylabel("Similarity to ancestor")
    ax.set_ylim(0.35, 1.03)
    ax.legend(loc="lower left", fontsize=8.6)

    ax = axes[1]
    iyrs = np.array(c2["indo_aryan_years"])
    ax.fill_between(iyrs, c2["indo_aryan_ci95_low"], c2["indo_aryan_ci95_high"], color="C0", alpha=0.18, label="95% CI (50 runs)")
    ax.plot(iyrs, c2["indo_aryan_mean_curve"], color="C0", lw=1.9, label="Simulated Vedic to Indo-Aryan")
    ax.plot(iyrs, c2["indo_aryan_theo_rho_n"], color="black", lw=1.2, ls="--", label="Expected rho^n")
    ind_pts = [r for r in c2["parity_rows"] if r["branch"] == "Indo-Aryan"]
    for idx, row in enumerate(ind_pts):
        ax.scatter(
            [row["elapsed_yrs"]],
            [row["iecor_target"]],
            color="C1",
            s=34,
            marker="D",
            zorder=6,
            label=("Real IE-CoR values (1000 & 3250 yr)" if idx == 0 else None),
        )
    ax.set_title("Vedic Sanskrit to Pali and Modern Indo-Aryan")
    ax.set_xlabel("Time since Early Vedic (years)")
    ax.set_ylabel("Similarity to ancestor")
    ax.set_ylim(0.10, 1.03)
    ax.legend(loc="lower left", fontsize=8.5)

    ax = axes[2]
    ax.plot([0.22, 0.80], [0.22, 0.80], color="black", ls="--", lw=1.2, label="y = x")
    for row in c2["parity_rows"]:
        col = "C0" if row["branch"] == "Romance" else "C1"
        mk = "o" if row["branch"] == "Romance" else "D"
        yerr = max(row["sim_mean"] - row["sim_ci95_low"], row["sim_ci95_high"] - row["sim_mean"])
        ax.errorbar(row["iecor_target"], row["sim_mean"], yerr=yerr, fmt=mk, color=col, ecolor=col, capsize=3, ms=5.0)
    ax.scatter([], [], color="C0", marker="o", s=30, label="Romance (5 pairs)")
    ax.scatter([], [], color="C1", marker="D", s=30, label=f"Indo-Aryan (6 pairs, r = {c2['spearman_r']:.2f})")
    ax.set_title(f"Simulated vs Real IE-CoR Similarity (RMSE = {c2['rmse']:.3f})")
    ax.set_xlabel("Real IE-CoR similarity")
    ax.set_ylabel("Simulated similarity (50-seed mean)")
    ax.set_xlim(0.22, 0.80)
    ax.set_ylim(0.22, 0.80)
    ax.legend(loc="upper left", fontsize=8.6)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4c_case3(c3: dict[str, Any], out_path: Path) -> None:
    """Case Study 3: Rome-Gaul-Dacia and Indo-Aryan sister networks."""
    rom = c3["romance"]
    ia = c3["indo_aryan"]
    years = np.array(rom["years"])

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7))

    ax1 = axes[0]
    names = rom["rep_names"]
    pop_arr = np.full((len(years), len(names)), np.nan)
    for k in range(len(years)):
        m = len(rom["rep_pop_history"][k])
        pop_arr[k, :m] = rom["rep_pop_history"][k]
    for i, nm in enumerate(names):
        valid = ~np.isnan(pop_arr[:, i])
        ax1.plot(years[valid], pop_arr[valid, i], color=f"C{i % 10}", lw=1.9, label=nm)
    ax1.axvline(rom["aurelian_year_sim"], color="0.45", ls=":", lw=1.4, label="271 CE Dacia cutoff")
    ax1.yaxis.set_major_formatter(FuncFormatter(_fmt_pop))
    ax1.set_title("Speaker Populations (Rome, Gaul, Dacia)")
    ax1.set_xlabel("Time since split (years)")
    ax1.set_ylabel("Number of speakers P_i")
    ax1.legend(loc="upper left", fontsize=8.6)

    ax2 = axes[1]
    pair_specs = [
        ("Rome-Gaul", "Rome-Gaul (IT-FR)", "C0"),
        ("Rome-Dacia", "Rome-Dacia (IT-RO)", "C1"),
        ("Gaul-Dacia", "Gaul-Dacia (FR-RO)", "C2"),
    ]
    for key, lbl, col in pair_specs:
        ax2.fill_between(years, rom["traj_ci95_low"][key], rom["traj_ci95_high"][key], color=col, alpha=0.16)
        ax2.plot(years, rom["traj_mean"][key], color=col, lw=1.9, label=f"{lbl}: {rom['final_ci95'][key]['mean']:.3f}")
        ax2.scatter([2000.0], [rom["targets"][key]], color=col, marker="D", s=40, edgecolor="black", lw=0.6, zorder=7)
    ax2.axvline(rom["aurelian_year_sim"], color="0.45", ls=":", lw=1.3)
    ax2.scatter([], [], color="white", edgecolor="black", marker="D", s=32, label="Real IE-CoR values")
    ax2.set_ylim(0.45, 1.04)
    ax2.set_title(f"Pairwise Similarity (RMSE = {rom['rmse']:.3f})")
    ax2.set_xlabel("Time since split (years)")
    ax2.set_ylabel("Average lexical similarity S_ij")
    ax2.legend(loc="lower left", fontsize=8.5)

    ax3 = axes[2]
    ax3.plot([0.38, 0.95], [0.38, 0.95], color="black", ls="--", lw=1.2, label="y = x")
    for key, _, _ in pair_specs:
        ax3.scatter([rom["targets"][key]], [rom["final_ci95"][key]["mean"]], color="C0", s=50, marker="s", edgecolor="black", lw=0.6, zorder=6)
    for p in ia["pairs"]:
        ax3.scatter([p["iecor_target"]], [p["sim_mean"]], color="C1", s=40, marker="o", alpha=0.9, zorder=5)
    ax3.scatter([], [], color="C0", marker="s", s=38, edgecolor="black", lw=0.6, label=f"Romance (3 pairs, RMSE = {rom['rmse']:.3f})")
    ax3.scatter([], [], color="C1", marker="o", s=34, label=f"Indo-Aryan (10 pairs, r = {ia['spearman_r']:.2f})")
    ax3.set_xlim(0.38, 0.95)
    ax3.set_ylim(0.38, 0.95)
    ax3.set_title("Simulated vs Real IE-CoR Sister Pairs")
    ax3.set_xlabel("Real IE-CoR similarity")
    ax3.set_ylabel("Simulated similarity (50-seed mean)")
    ax3.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4d_case4a(c4: dict[str, Any], out_path: Path) -> None:
    """Case Study 4A: two unrelated languages borrowing words through contact."""
    years = np.array(c4["years"])
    names = c4["rep_names"]
    n_final = len(names)
    pop_arr = np.full((len(years), n_final), np.nan)
    w0_arr = np.full((len(years), n_final, 3), np.nan)
    for k in range(len(years)):
        m = len(c4["rep_pop_history"][k])
        pop_arr[k, :m] = c4["rep_pop_history"][k]
        w0_arr[k, :m, :] = c4["rep_word0_history"][k]

    fig = plt.figure(figsize=(15.6, 5.1))

    ax1 = fig.add_subplot(1, 3, 1)
    for i, nm in enumerate(names):
        valid = ~np.isnan(pop_arr[:, i])
        ax1.plot(years[valid], pop_arr[valid, i], color=f"C{i % 10}", lw=1.9, label=nm)
    ax1.yaxis.set_major_formatter(FuncFormatter(_fmt_pop))
    ax1.set_title("Speaker Populations Under Contact (a = 1.15)")
    ax1.set_xlabel("Time (years)")
    ax1.set_ylabel("Number of speakers P_i")
    ax1.legend(fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))

    ax2 = fig.add_subplot(1, 3, 2)
    c_val = c4.get("c_ab", 0.00425)
    ax2.fill_between(years, c4["sim_ab_ci95_low"], c4["sim_ab_ci95_high"], color="C0", alpha=0.18)
    ax2.plot(years, c4["sim_ab_mean"], color="C0", lw=1.9, label=f"With contact (c = {c_val:.5f}, end = {c4['final_ci95']['mean']:.3f})")
    ax2.plot(years, c4["iso_ab_mean"], color="0.45", lw=1.6, ls="--", label=f"Isolated (c = 0, end = {c4['isolated_floor_ci95']['mean']:.3f})")
    ax2.axhline(c4["target_eng_fra"], color="C1", lw=1.5, ls=":", label=f"IE-CoR English-French ({c4['target_eng_fra']:.3f})")
    ax2.set_ylim(-0.01, max(0.30, float(max(c4["sim_ab_ci95_high"])) * 1.25))
    ax2.set_title("Word Similarity Lifting Through Borrowing")
    ax2.set_xlabel("Time (years)")
    ax2.set_ylabel("Average lexical similarity S_AB")
    ax2.legend(fontsize=8.5, ncol=1, loc="upper center", bbox_to_anchor=(0.5, -0.17))

    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    _draw_sphere_panel(ax3, years, w0_arr, names, c4["rep_branch_events"], "Word-0 Movement on 3D Unit Sphere")

    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.25, wspace=0.24)
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4e_census_holdout(val: dict[str, Any], out_path: Path) -> None:
    """Modern census calibration vs held-out test years and variant comparison."""
    ablations = val["census_ablations"]
    p5 = val["protocol_test5_coupling"]

    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.6))

    panels = [
        ("wales_welsh_english", "ONS Wales: Welsh Share", True),
        ("sutherland_gaelic_english", "Sutherland: Gaelic Share", False),
        ("canada_french_english", "Canada: French Share", False),
        ("switzerland_french_german", "Swiss BFS: French Share <= 2000", False),
        ("pakistan_punjabi_urdu", "Pakistan PBS: Urdu Share", False),
    ]

    for idx, (cname, label_base, has_policy) in enumerate(panels):
        ax = axes[idx // 3, idx % 3]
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

        ax.axvline(split_x, color="0.45", ls="--", lw=1.1)
        ax.fill_between(yrs, pi_lo, pi_hi, color="C0", alpha=0.18, label="Simulated (95% band)")
        ax.plot(yrs, mean, color="C0", lw=1.9)

        if has_policy and "post_policy_fit" in res:
            ax.plot(
                yrs,
                res["post_policy_fit"]["mean_sim_share_a"],
                color="C2",
                lw=1.8,
                ls="-.",
                label="Post-1981 prestige shift",
            )
            ax.axvline(1981.0, color="C2", ls=":", lw=1.1)

        for sp, mk, col, lbl in (
            ("cal", "o", "black", "Calibration census"),
            ("holdout", "s", "C1", "Held-out census"),
            ("post_policy", "^", "C2", "Post-1981 census"),
        ):
            idxs = [i for i, s in enumerate(splits) if s == sp]
            if idxs:
                ax.scatter(yrs[idxs], obs[idxs], color=col, marker=mk, s=30, zorder=6, label=lbl)

        fit = res["fit"]
        hm = res["holdout_metrics"]
        all_y = np.concatenate([obs, pi_lo, pi_hi])
        span = max(0.08, float(np.max(all_y) - np.min(all_y)))
        ax.set_ylim(max(0.0, float(np.min(all_y)) - 0.24 * span), min(1.02, float(np.max(all_y)) + 0.34 * span))
        ax.yaxis.set_major_formatter(FuncFormatter(_fmt_pct))
        ax.set_title(f"{label_base} (a = {fit['a']:.2f}, RMSE = {hm['rmse_share_pp']:.2f} pp)")
        ax.set_xlabel("Census year")
        ax.set_ylabel("Speaker share")
        ax.legend(fontsize=8.2, ncol=2, loc="upper right")

    ax = axes[1, 2]
    short_labels = ["Wales", "Sutherland", "Canada", "Swiss", "Pakistan"]
    case_keys = [p[0] for p in panels]
    x = np.arange(len(case_keys))
    w = 0.20
    r_last = [ablations[k]["variants"]["coupled"]["naive_baselines"]["last_cal_rmse_pp"] for k in case_keys]
    r_lin = [ablations[k]["variants"]["coupled"]["naive_baselines"]["linear_trend_rmse_pp"] for k in case_keys]
    ru = [ablations[k]["variants"]["uncoupled"]["holdout_metrics"]["rmse_share_pp"] for k in case_keys]
    rc = [ablations[k]["variants"]["coupled"]["holdout_metrics"]["rmse_share_pp"] for k in case_keys]

    ax.bar(x - 1.5 * w, r_last, width=w, color="0.65", label="Last cal value")
    ax.bar(x - 0.5 * w, r_lin, width=w, color="C2", label="Linear trend")
    ax.bar(x + 0.5 * w, ru, width=w, color="C1", label="Uncoupled (gamma = 1)")
    ax.bar(x + 1.5 * w, rc, width=w, color="C0", label="Coupled (1 + S_AB)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    max_bar = float(max(max(r_last), max(r_lin), max(ru), max(rc), 1.0))
    ax.set_ylim(0.0, max_bar * 1.28)
    ax.set_ylabel("Held-out RMSE (pp)")
    ax.set_title(
        f"Holdout Error vs Baselines\n"
        f"(Cross-pair: 1+S_AB = {p5['mean_holdout_rmse_coupled_pp']:.2f} vs {p5['mean_holdout_rmse_uncoupled_pp']:.2f} pp)",
        fontsize=10.6,
    )
    ax.legend(fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4f_case5_shocks(c5: dict[str, Any], out_path: Path) -> None:
    """Case Study 5: plague death-rate spikes, trade cutoff, and 1981 Welsh policy shift."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    ax = axes[0]
    pl = c5["plague"]
    ax.plot(pl["years"], pl["baseline_total"], color="0.45", ls="--", lw=1.7, label="No plagues (d = 0.035)")
    ax.plot(pl["years"], pl["shocked_total"], color="C3", lw=1.9, label=f"With plagues (-{pl['final_pop_drop_pct']:.1f}% speakers)")
    ax.axvspan(541, 549, color="C3", alpha=0.18, label="Justinianic plague (541-549 CE)")
    ax.axvspan(1346, 1353, color="C1", alpha=0.20, label="Black Death (1346-1353 CE)")
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_pop))
    ax.set_title("Plague Death-Rate Spikes (541 & 1346 CE)")
    ax.set_xlabel("Calendar year (CE)")
    ax.set_ylabel("Total speakers")
    ax.legend(loc="upper left", fontsize=8.4)

    ax = axes[1]
    tr = c5["trade"]
    ax.plot(tr["years"], tr["sim_open"], color="C0", lw=1.9, label=f"Continuous trade ({tr['final_open']:.3f})")
    ax.plot(tr["years"], tr["sim_severance"], color="C3", lw=1.9, ls="-.", label=f"271 CE trade cutoff ({tr['final_severance']:.3f})")
    ax.plot(tr["years"], tr["sim_new_route"], color="C2", lw=1.9, ls="--", label=f"New route at yr 800 ({tr['final_new_route']:.3f})")
    ax.axvline(271, color="C3", ls=":", lw=1.1)
    ax.axvline(800, color="C2", ls=":", lw=1.1)
    ax.set_ylim(0.25, 1.04)
    ax.set_title("Trade Cutoff vs New Trade Route")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Average lexical similarity S_AB")
    ax.legend(loc="lower left", fontsize=8.5)

    ax = axes[2]
    wp = c5["welsh_policy"]
    ax.plot(
        wp["years"],
        wp["no_policy_mean"],
        color="C3",
        ls="--",
        lw=1.8,
        label=f"Constant prestige (RMSE = {wp['post_rmse_no_policy_pp']:.2f} pp)",
    )
    ax.plot(
        wp["years"],
        wp["with_policy_mean"],
        color="C2",
        lw=1.9,
        label=f"Post-hoc 1981 prestige fit (RMSE = {wp['post_rmse_with_policy_pp']:.2f} pp)",
    )
    ax.scatter(wp["years"], wp["obs_share_a"], color="black", s=26, zorder=6, label="ONS Wales census")
    ax.axvline(1981, color="C2", ls=":", lw=1.1)
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_pct))
    ax.set_title("1981 Welsh Policy Prestige Shift")
    ax.set_xlabel("Census year")
    ax.set_ylabel("Welsh speaker share")
    ax.legend(loc="upper right", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig5_sensitivity(sens: dict[str, Any], out_path: Path) -> None:
    """Parameter sensitivity sweeps across a, c, s_A, rho, lam, beta_pull, m/(b-d), d, and ranges."""
    fig, axes = plt.subplots(3, 3, figsize=(15.6, 11.4))

    ax = axes[0, 0]
    va = sens["volatility_a"]["rows"]
    xs = [r["a"] for r in va]
    ms = [r["minority_share_ci95"]["mean"] for r in va]
    lo = [r["minority_share_ci95"]["ci95_low"] for r in va]
    hi = [r["minority_share_ci95"]["ci95_high"] for r in va]
    ax.axvline(1.0, color="C3", ls="--", lw=1.2, label="Threshold a = 1")
    ax.fill_between(xs, lo, hi, color="C0", alpha=0.18)
    ax.plot(xs, ms, color="C0", marker="o", lw=1.9, label="Final minority share f_B")
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_pct))
    ax.set_title("Volatility Exponent a")
    ax.set_xlabel("Exponent a")
    ax.set_ylabel("Final minority share f_B")
    ax.legend(loc="upper right", fontsize=8.6)

    ax = axes[0, 1]
    cc = sens["contact_c"]["rows"]
    xs = [r["c"] for r in cc]
    ax.plot(xs, [r["sim_ab_ci95"]["mean"] for r in cc], color="C1", marker="s", lw=1.9, label="Similarity S_AB")
    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.plot(xs, [r["minority_share_ci95"]["mean"] for r in cc], color="C0", marker="o", ls="--", lw=1.8, label="Minority share f_B")
    ax2.yaxis.set_major_formatter(FuncFormatter(_fmt_pct))
    ax2.tick_params(colors="C0")
    ax.set_title("Contact Strength c")
    ax.set_xticks([0.0, 0.005, 0.010, 0.015, 0.020])
    ax.set_xlabel("Contact rate c (yr^-1)")
    ax.set_ylabel("Final similarity S_AB", color="C1")
    ax2.set_ylabel("Minority share f_B", color="C0")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.6)

    ax = axes[0, 2]
    ps = sens["prestige_sA"]["rows"]
    xs = [r["s_A"] for r in ps]
    ax.axvline(0.50, color="0.45", ls=":", lw=1.1)
    ax.fill_between(
        xs,
        [r["minority_share_ci95"]["ci95_low"] for r in ps],
        [r["minority_share_ci95"]["ci95_high"] for r in ps],
        color="C0",
        alpha=0.18,
    )
    ax.plot(xs, [r["minority_share_ci95"]["mean"] for r in ps], color="C0", marker="o", lw=1.9, label="Language B share f_B")
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_pct))
    ax.set_title("Language Prestige s_A (s_B = 1 - s_A)")
    ax.set_xlabel("Prestige s_A")
    ax.set_ylabel("Final Language B share f_B")
    ax.legend(loc="upper right", fontsize=8.6)

    def _plot_twin_sweep(
        ax_main: Any,
        rows_data: list[dict[str, Any]],
        x_key: str,
        title: str,
        xlabel: str,
        leg_loc: str = "best",
    ) -> None:
        x_vals = [r[x_key] for r in rows_data]
        ax_main.plot(
            x_vals,
            [r["sim_ab_ci95"]["mean"] for r in rows_data],
            color="C1",
            marker="s",
            lw=1.9,
            label="Similarity S_AB",
        )
        ax_r = ax_main.twinx()
        ax_r.grid(False)
        ax_r.plot(
            x_vals,
            [r["minority_share_ci95"]["mean"] for r in rows_data],
            color="C0",
            marker="o",
            ls="--",
            lw=1.8,
            label="Minority share f_B",
        )
        ax_r.yaxis.set_major_formatter(FuncFormatter(lambda v, _p=None: f"{100.0 * v:.1f}%"))
        ax_r.tick_params(colors="C0")
        ax_main.set_title(title)
        ax_main.set_xlabel(xlabel)
        ax_main.set_ylabel("Final similarity S_AB", color="C1")
        ax_r.set_ylabel("Minority share f_B", color="C0")
        lns = ax_main.get_lines() + ax_r.get_lines()
        ax_main.legend(lns, [l.get_label() for l in lns], loc=leg_loc, fontsize=8.5)

    _plot_twin_sweep(
        axes[1, 0],
        sens["retention_rho"]["rows"],
        "rho",
        "25-Year Retention Rate rho",
        "Retention rate rho",
        leg_loc="center left",
    )
    _plot_twin_sweep(
        axes[1, 1],
        sens["borrowing_lam"]["rows"],
        "lam",
        "Borrowing Coefficient lambda",
        "Borrowing coefficient lambda",
        leg_loc="center right",
    )
    _plot_twin_sweep(
        axes[1, 2],
        sens["pull_beta"]["rows"],
        "beta_pull",
        "Gradual Pull beta_pull",
        "Pull scaling factor beta_pull",
        leg_loc="center right",
    )

    ax = axes[2, 0]
    mr = sens["migration_ratio"]["rows"]
    xs = [r["ratio_m_over_bd"] for r in mr]
    ys = [r["parent_ratio_ci95"]["mean"] for r in mr]
    ax.axvline(1.0, color="C3", ls="--", lw=1.2, label="m = b - d")
    ax.axhline(1.0, color="0.45", ls=":", lw=1.0, label="No parent loss (P/P_0 = 1)")
    ax.plot(xs, ys, color="C0", marker="o", lw=1.9, label="Parent P(2000) / P(0)")
    ax.set_title("Migration Relative to Growth m / (b - d)")
    ax.set_xlabel("Ratio m / (b - d)")
    ax.set_ylabel("Parent speaker ratio P(2000) / P(0)")
    ax.legend(loc="upper right", fontsize=8.6)

    ax = axes[2, 1]
    dd = sens["dimension_d"]["rows"]
    ds = [r["dim"] for r in dd]
    ax.errorbar(
        ds,
        [r["iso_2000yr_ci95"]["mean"] for r in dd],
        yerr=[r["iso_2000yr_ci95"]["sd"] for r in dd],
        fmt="o-",
        color="C0",
        ecolor="C0",
        capsize=4,
        lw=1.8,
        label="Isolated mean +/- 1 SD",
    )
    ax.axhline(dd[0]["theo_rho_160"], color="black", ls="--", lw=1.2, label="Expected rho^160")
    ax.plot(ds, [r["unrelated_floor_ci95"]["mean"] for r in dd], color="C1", marker="s", lw=1.8, label="Unrelated noise floor")
    ax.set_xscale("log")
    ax.set_xticks(ds)
    ax.set_xticklabels([str(d) for d in ds])
    ax.set_title("Word Vector Dimension d")
    ax.set_xlabel("Dimension d (log scale)")
    ax.set_ylabel("Average lexical similarity")
    ax.set_ylim(0.0, 0.40)
    ax.legend(loc="center right", fontsize=8.5)

    ax = axes[2, 2]
    tor = sens["tornado"][::-1]
    y_pos = np.arange(len(tor))
    d_share = [t["delta_minority_share"] for t in tor]
    d_sim = [t["delta_sim_ab"] for t in tor]
    ax.barh(y_pos - 0.17, d_share, height=0.33, color="C0", label="Change in minority share f_B")
    ax.barh(y_pos + 0.17, d_sim, height=0.33, color="C1", label="Change in similarity S_AB")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([t["parameter"].replace("\n", " ") for t in tor])
    ax.set_title("Output Range Across Parameter Sweeps")
    ax.set_xlabel("Total range in mean output")
    ax.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig6_anomalies(anom: dict[str, Any], out_path: Path) -> None:
    """Patterns, anomalies, and modelling insights (2x2)."""
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2))

    ax = axes[0, 0]
    pd_data = anom["parent_drainage"]
    yrs = np.array(pd_data["years"])
    for idx, (r_lbl, traj) in enumerate(pd_data["trajectories"].items()):
        ls = "-" if float(r_lbl) < 1.0 else "--"
        ax.plot(yrs, traj, color=f"C{idx % 10}", ls=ls, lw=1.9, label=f"m / (b - d) = {r_lbl}")
    ax.axhline(1000.0, color="0.45", ls=":", lw=1.0)
    ax.set_title("(a) Parent Population Drainage When m > b - d")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Parent speaker count")
    ax.legend(loc="upper left", fontsize=8.8)

    ax = axes[0, 1]
    bp = anom["borrowing_plateau"]
    byrs = np.array(bp["years"])
    for idx, (lbl, curve) in enumerate(bp["curves"].items()):
        ax.plot(byrs, curve, color=["0.4", "C1", "C0"][idx], lw=1.9, label=lbl)
    ax.set_ylim(0.0, 1.04)
    ax.set_title("(b) Borrowing Stabilisation vs Isolated Decay")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Average lexical similarity S_AB")
    ax.legend(loc="upper right", fontsize=8.8)

    ax = axes[1, 0]
    nf = anom["noise_floor_vs_d"]
    ds = np.array(nf["dims"])
    ax.fill_between(ds, nf["empirical_ci95_low"], nf["empirical_ci95_high"], color="C1", alpha=0.18, label="95% CI (50 runs)")
    ax.plot(ds, nf["empirical_mean"], color="C1", marker="o", lw=1.9, label="Simulated unrelated floor")
    ax.plot(ds, nf["analytical_floor"], color="black", ls="--", lw=1.4, label="Approx. 1 / sqrt(2*pi*d*W)")
    ax.set_xscale("log")
    ax.set_xticks(ds)
    ax.set_xticklabels([str(int(d)) for d in ds])
    ax.set_title("(c) Random Similarity Noise Floor vs Dimension d")
    ax.set_xlabel("Dimension d (log scale)")
    ax.set_ylabel("Mean similarity S_AB (unrelated)")
    ax.legend(loc="upper right", fontsize=8.8)

    ax = axes[1, 1]
    wr = anom["wales_post_policy_residuals"]
    if wr is not None:
        wyrs = np.array(wr["years"])
        res_pp = np.array(wr["residuals_pp_no_policy"])
        cols = ["C0" if sp == "cal" else ("C1" if sp == "holdout" else "C3") for sp in wr["splits"]]
        ax.axhline(0.0, color="black", ls="--", lw=0.9)
        ax.bar(wyrs, res_pp, width=6.5, color=cols, alpha=0.88)
        y_lo = min(-11.8, float(np.min(res_pp)) - 2.6)
        y_hi = max(4.2, float(np.max(res_pp)) + 2.0)
        ax.set_ylim(y_lo, y_hi)
        ax.annotate(
            "2021 COVID\nschool dip",
            xy=(2021, float(res_pp[-1])),
            xytext=(1998, y_lo + 1.0),
            ha="center",
            va="center",
            arrowprops=dict(arrowstyle="->", color="black", lw=0.9),
            fontsize=8.5,
        )
        legend_handles = [
            Patch(facecolor="C0", alpha=0.88, label="Calibration (1891-1951)"),
            Patch(facecolor="C1", alpha=0.88, label="Held-out (1961-1981)"),
            Patch(facecolor="C3", alpha=0.88, label="Post-1981 policy years"),
        ]
        ax.legend(handles=legend_handles, loc="upper right", fontsize=8.5)
    ax.set_title("(d) ONS Wales Residuals Under Constant Prestige")
    ax.set_xlabel("Census year")
    ax.set_ylabel("Simulated - observed (pp)")

    fig.tight_layout()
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
