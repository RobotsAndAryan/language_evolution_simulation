# Modelling the Evolution of Human Languages

COMP0212 Modelling and Simulation, Group 10 (George Samuelson, Aryan Naik, Rahul Ranjan)

We simulate how language vocabularies and speaker populations evolve together over 1,500–3,250 years by linking a coupled speaker-population ODE to a 100-word Swadesh list stored as unit vectors on a 3D sphere, updated every 25 years. The code is verified against exact analytical drift and speaker conservation, then tested across 50 seeded runs against IE-CoR v1.2 similarities and modern national census series. All summary tables and raw metrics are saved in `results/` (`table2_summary.csv`, `table2_latex.tex`, `*_metrics.json`).

```bash
pip install numpy scipy matplotlib pytest
pytest -v
python3 main.py
```

## Results Summary

### Main Experiments and Sensitivity

| Experiment | Setting | Metric (Sim vs. Data) | Outcome |
|---|---|---|---|
| Isolated drift (`d = 3`, 2,000 yr) | `c = 0`, `m = 0`, `rho = 0.9913`, `N = 50` | RMSE = `0.0091`, 95% CI cov = `96%` | Matches expected `rho^(2n)`; removes `+0.149` simple 3D drift |
| Case 1: Single language splitting | Proto 500k, `c = 0`, `P_split = 540k–660k` | Mean splits = `3.0`, `S_B1 = 0.315` | Child languages diverge past the IE-CoR sister range over 2,000 yr |
| Case 2: Ancestor to descendant | Latin (2,000 yr) and Vedic (3,250 yr) | RMSE = `0.0213`, Spearman `r = 0.845` | Closely tracks Latin→Romance and Vedic→Pali→modern IE-CoR values |
| Case 3a: Rome, Gaul and Dacia | `a = 0.58`, 271 CE cutoff, `rho = 0.9938` | RMSE = `0.0123`; RG `0.785` > RD `0.626` > GD `0.599` | Real IE-CoR ordering kept (`0.777` > `0.635` > `0.582`) |
| Case 3b: Indo-Aryan sisters | 5 languages, 1,500 yr, `rho = 0.9905` | RMSE = `0.0451`, Spearman `r = 0.879` | Contact links keep the 10-pair IE-CoR order |
| Case 4a: Contact borrowing | `S_0 = 0`, `a = 1.15`, `c = 0.00425`, `rho = 0.9910` | `S_AB = 0.197` vs EN–FR `0.200` | Diff = `0.003`; vs `c = 0` (`0.028`): `t(49) = +17.46`, `p = 1.13e-22` |
| ONS Wales census (1891–1981) | `a = 1.05`, `s_A = 0.12`, `c = 0.022` | Holdout RMSE = `1.61 pp` (uncoupled `1.47`, `c = 0` `32.20`) | Wrong `a` = `2.87 pp`; vs `c = 0` `p = 1.04e-106`; vs uncoupled `p = 1.96e-05` |
| Sutherland Gaelic (1881–1971) | `a = 1.30`, `s_A = 0.12`, `c = 0.055` | Holdout RMSE = `2.44 pp` (uncoupled `1.92`, `c = 0` `55.88`) | Wrong `a` = `6.50 pp`; vs `c = 0` `p = 3.10e-102`; vs uncoupled `p = 2.13e-10` |
| Statistics Canada (1951–2021) | `a = 0.91`, `s_A = 0.37`, `c = 0.018` | Holdout RMSE = `0.42 pp` (uncoupled `0.40`, `c = 0` `5.62`) | Wrong `a` = `0.74 pp`; vs `c = 0` `p = 6.68e-105`; vs uncoupled `p = 4.26e-04` |
| Swiss BFS census (1850–2000) | `a = 0.95`, `s_A = 0.45`, `c = 0.018` | Holdout RMSE = `2.27 pp` (uncoupled `2.24`, `c = 0` `2.28`) | Wrong `a` = `2.32 pp`; vs `c = 0` `p = 0.0411`; vs uncoupled `p = 1.73e-04` |
| Pakistan PBS census (1951–2023) | `a = 0.86`, `s_A = 0.54`, `c = 0.013` | Holdout RMSE = `1.65 pp` (uncoupled `1.65`, `c = 0` `4.89`) | Wrong `a` = `2.08 pp`; vs `c = 0` `p = 9.95e-149`; vs uncoupled `p = 0.0020` |
| Pooled 5-series paired `t`-tests | `N = 50` matched seeds (`df = 49`) | Mean RMSE `1.68 pp` vs `c = 0` (`20.18`) and `gamma = 1` (`1.54`) | vs `c = 0` `t = -859.07`, `p = 4.97e-104`; vs uncoupled `t = +6.84`, `p = 1.18e-08` |
| Swiss 4-language (1850–2000) | DE, FR, IT, RM; `a = 0.55` | Holdout RMSE = `3.51 pp` | All 4 national languages survived (`True`) |
| Cross-pair similarity check | Galicia, Wales, Canada, Finland | `1 + S_AB = 8.34 pp` vs `gamma = 1: 9.30 pp` | Lowers mean error (`True`); vs uncoupled `p = 9.54e-85` |
| Case 5: Historical shocks | Plagues, 271 CE cutoff, 1981 Welsh policy | Plague drop `18.9%`; Welsh RMSE `7.75` → `2.09 pp` | Automatic reverts verified (`True`) |
| Sensitivity: Prestige `s_A` | `s_A` in `[0.35, 0.75]`, `s_B = 1 - s_A` | `f_B` range = `0.978` | Largest effect on final speaker share |
| Sensitivity: Volatility `a` | `a` in `[0.50, 1.60]` | `f_B` range = `0.308` | Sharp switch from coexistence (`a < 1`) to minority loss (`a > 1`) |
| Sensitivity: Contact `c` | `c` in `[0.000, 0.020]` yr⁻¹ | `f_B` range = `0.474`, `S_AB` range = `0.440` | Drives both switching speed and borrowing |
| Sensitivity: Vector dimension `d` | `d` in `{3, 5, 10, 25, 50}` | Noise floor `0.0238` → `0.0035` | Mean decay stays flat; random noise shrinks with `d` |
| Sensitivity: Roman pop. scale | Scheidel (low) to Harper (high) | RMSE range = `0.0133–0.0146` | Real IE-CoR order kept at all 3 scales (`True`) |

### Paired `t`-Tests (50 Matched Seeds, `df = 49`)

Because `c = 0` and uncoupled (`gamma = 1`) speaker shares do not depend on `S_AB`, those baselines have zero variance across seeds, so the tests compare the 50 coupled RMSEs against each fixed baseline (Galicia spans only 20 years, shorter than one 25-year word step, so its variance is zero and no `t`-statistic is defined).

| Comparison | Mean diff (coupled − base) | `t(49)` | Exact `p` | Holm `p` |
|---|---:|---:|---:|---:|
| Case 4a: contact vs `c = 0` (`S_AB`) | `+0.1698` | `+17.46` | `1.13e-22` | — |
| ONS Wales: coupled vs `c = 0` (pp) | `-30.5851` | `-974.36` | `1.04e-106` | `4.16e-106` |
| ONS Wales: coupled vs uncoupled (pp) | `+0.1484` | `+4.73` | `1.96e-05` | `7.83e-05` |
| Sutherland Gaelic: coupled vs `c = 0` (pp) | `-53.4216` | `-789.59` | `3.10e-102` | `6.20e-102` |
| Sutherland Gaelic: coupled vs uncoupled (pp) | `+0.5392` | `+7.97` | `2.13e-10` | `1.06e-09` |
| Statistics Canada: coupled vs `c = 0` (pp) | `-5.2000` | `-894.99` | `6.68e-105` | `2.00e-104` |
| Statistics Canada: coupled vs uncoupled (pp) | `+0.0220` | `+3.78` | `4.26e-04` | `8.52e-04` |
| Swiss BFS: coupled vs `c = 0` (pp) | `-0.0129` | `-2.10` | `0.0411` | `0.0411` |
| Swiss BFS: coupled vs uncoupled (pp) | `+0.0251` | `+4.07` | `1.73e-04` | `5.20e-04` |
| Pakistan PBS: coupled vs `c = 0` (pp) | `-3.2395` | `-7018.70` | `9.95e-149` | `4.98e-148` |
| Pakistan PBS: coupled vs uncoupled (pp) | `+0.0015` | `+3.27` | `0.0020` | `0.0020` |
| Pooled 5 series: coupled vs `c = 0` (pp) | `-18.4918` | `-859.07` | `4.97e-104` | — |
| Pooled 5 series: coupled vs uncoupled (pp) | `+0.1472` | `+6.84` | `1.18e-08` | — |
| Cross-pair 4-pair mean: coupled vs uncoupled (pp) | `-0.9373` | `-347.08` | `9.54e-85` | — |

## Figures

### Verification: isolated drift
![Verification](figures/fig3_verification_isolated_drift.png)

Using the perpendicular drift step (Eq. 6), isolated similarity follows the expected decay `rho^(2n)` across all three IE-CoR retention rates. For `d = 3` and `rho = 0.9913`, the RMSE is `0.0091` with `96%` 95% CI coverage (dropping to `0.004` at `d = 10`), whereas naive 3D rescaling drifts too slowly and finishes `+0.149` above the curve. Speaker conservation holds to `1.36e-12`, Gram–Schmidt initialisation matches `S_0` exactly, and extinct languages freeze with zero drift.

### Case 1: single language branching
![Case 1](figures/fig4a_case1_single_branching.png)

One ancestor starting at 500k speakers grows past `P_split` and splits an average of `3.0` times over 2,000 years. In the example run (seed `75`), `Proto` creates `Proto.1`, `Proto.2` and `Proto.3`, with first-child similarity falling to a 50-run average of `0.315` and the 3D sphere showing word 0 moving apart from the shared start.

### Case 2: ancestor and descendant against IE-CoR
![Case 2](figures/fig4b_case2_ancestor_descendant_iecor.png)

Latin to five modern Romance languages over 2,000 years and Early Vedic Sanskrit to Pali and five modern Indo-Aryan languages over 3,250 years. The 50-seed means track `rho^n` and match real IE-CoR values with an RMSE of `0.0213` and Spearman `r = 0.845`.

### Case 3: sister languages (Rome, Gaul, Dacia)
![Case 3](figures/fig4c_case3_sister_network_romance.png)

With the 271 CE Dacia trade cutoff, Rome–Gaul (`0.785`) stays closest, followed by Rome–Dacia (`0.626`) and Gaul–Dacia (`0.599`). These closely match the real IE-CoR values (`0.777`, `0.635` and `0.582`, RMSE `0.0123`) and preserve the exact ordering. The 5-language Indo-Aryan sister network gives RMSE `0.0451` and Spearman `r = 0.879`.

### Case 4: contact borrowing
![Case 4 borrowing](figures/fig4d_case4_contact_borrowing.png)

Starting from two unrelated languages (`S_0 = 0`) with contact rate `c = 0.00425`, borrowing lifts the 50-seed average similarity to `0.197` against the real IE-CoR English–French target of `0.200` (difference `0.003`). The isolated `c = 0` control stays near the 3D noise floor of `0.028` (`t(49) = +17.46`, `p = 1.13e-22`).

### Case 4: census held-out tests
![Case 4 census](figures/fig4e_case4_census_holdout_validation.png)

Calibrating on early census years and forecasting held-out decades gives RMSEs of `1.61 pp` (Wales, `a = 1.05`), `2.44 pp` (Sutherland Gaelic, `a = 1.30`), `0.42 pp` (Canada, `a = 0.91`), `2.27 pp` (Switzerland up to 2000, `a = 0.95`) and `1.65 pp` (Pakistan, `a = 0.86`). Every series beats both the opposite regime of `a` and `c = 0` (pooled difference `-18.49 pp`, `p = 4.97e-104`; Switzerland is close at `p = 0.0411`). On single censuses `gamma = 1` edges out `1 + S_AB` slightly (pooled difference `+0.147 pp`, `p = 1.18e-08`), whereas across the four-pair transfer test `1 + S_AB` lowers mean error from `9.30 pp` to `8.34 pp` (`p = 9.54e-85`). All four Swiss national languages survive through 2000 (`RMSE = 3.51 pp`).

### Case 5: historical shocks
![Case 5](figures/fig4f_case5_historical_shocks.png)

Temporary death-rate spikes for the Justinianic Plague (541–549 CE) and Black Death (1346–1353 CE) leave total speakers `18.9%` lower than the baseline while reverting `d` cleanly afterwards. Cutting trade at 271 CE drops similarity to `0.322` compared with `0.758` when trade stays open, and a new route at year 800 pulls it up to `0.804`. Allowing higher Welsh prestige after 1981 lowers post-1981 error from `7.75 pp` to `2.09 pp`.

### Parameter sensitivity
![Sensitivity](figures/fig5_parameter_sensitivity.png)

Prestige `s_A` has the largest effect on final speaker share (range `0.978`), followed by contact strength `c` (`f_B` range `0.474`, `S_AB` range `0.440`) and the volatility exponent `a` (`0.308`, shifting clearly across `a = 1`). Raising `d` from 3 to 50 keeps the mean decay flat while shrinking the unrelated noise floor from `0.0238` to `0.0035`. Roman population scale (Scheidel, baseline, Harper) keeps the IE-CoR order in every case (`RMSE = 0.0133–0.0146`).

### Patterns and anomalies
![Anomalies](figures/fig6_anomalies_and_insights.png)

Four main patterns stood out: migration above `b - d` drains the parent below its starting size; contacting languages settle at a steady borrowing plateau instead of decaying to zero; unrelated languages still keep a small positive similarity in 3D by chance (shrinking along `1 / sqrt(2*pi*d*W)` as `d` grows); and keeping Welsh prestige fixed after 1981 leaves growing negative residuals from 1991 to 2021.
