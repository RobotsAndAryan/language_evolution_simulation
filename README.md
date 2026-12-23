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
| Case 2: Ancestor to descendant | Latin (2,000 yr) and Vedic (3,250 yr), in-sample cal. | RMSE = `0.0213`, Spearman `r = 0.845` | In-sample branch calibration closely tracks IE-CoR decay; `r` reflects cluster spacing |
| Case 3a: Rome, Gaul and Dacia | `a = 0.58`, 271 CE cutoff, tuned `C`, `rho = 0.9938` | RMSE = `0.0123`; RG `0.785` > RD `0.626` > GD `0.599` | Tuned contact reproduces real IE-CoR order (`0.777` > `0.635` > `0.582`) |
| Case 3b: Indo-Aryan sisters | 5 languages, 1,500 yr, tuned `C`, `rho = 0.9905` | RMSE = `0.0451`, Spearman `r = 0.879` | Tuned contact keeps the 10-pair IE-CoR order |
| Case 4a: Contact borrowing | `S_0 = 0`, `a = 1.15`, tuned `c = 0.00425`, `rho = 0.9910` | `S_AB = 0.197` vs `0.200` benchmark | Diff = `0.003`; vs `c = 0` (`0.028`): `t(49) = +17.46`, `p = 1.13e-22` |
| ONS Wales census (1891–1981) | `a = 1.05`, `s_A = 0.12`, `c = 0.022` | Holdout RMSE = `1.61 pp` (last cal `7.57`, linear `2.90`, uncoupled `1.47`) | Beats last cal, linear, wrong `a` (`2.87 pp`), and `c = 0` (`32.20 pp`) |
| Sutherland Gaelic (1881–1971) | `a = 1.30`, `s_A = 0.12`, `c = 0.055` | Holdout RMSE = `2.44 pp` (last cal `28.93`, linear `5.78`, uncoupled `1.92`) | Beats last cal, linear, wrong `a` (`6.50 pp`), and `c = 0` (`55.88 pp`) |
| Statistics Canada (1951–2021) | `a = 0.91`, `s_A = 0.37`, `c = 0.018` | Holdout RMSE = `0.42 pp` (last cal `1.46`, linear `0.88`, uncoupled `0.40`) | Beats last cal, linear, wrong `a` (`0.74 pp`), and `c = 0` (`5.62 pp`) |
| Swiss BFS census (1850–2000) | `a = 0.95`, `s_A = 0.45`, `c = 0.018` | Holdout RMSE = `2.27 pp` (last cal `1.73`, linear `2.37`, uncoupled `2.24`) | Beats linear, wrong `a` (`2.32 pp`), and `c = 0` (`2.28 pp`); misses post-1960 rebound (last cal wins) |
| Pakistan PBS census (1951–2023) | `a = 0.86`, `s_A = 0.54`, `c = 0.013` | Holdout RMSE = `1.65 pp` (last cal `2.63`, linear `1.73`, uncoupled `1.65`) | Beats last cal, linear, wrong `a` (`2.08 pp`), and `c = 0` (`4.89 pp`) |
| 5-series census mean | `N = 50` seeds (out-of-sample) | Coupled `1.68 pp` vs uncoupled `1.54`, linear `2.73`, last cal `8.46`, `c = 0` `20.18` | Coupled ODE beats last-cal and linear trend on 4 of 5 series |
| Swiss 4-language (1850–2000) | DE, FR, IT, RM; `a = 0.55` | Holdout RMSE = `3.51 pp` | All 4 national languages survived (`True`) |
| Cross-pair similarity check | Galicia, Wales, Canada, Finland | `1 + S_AB = 8.34 pp` vs `gamma = 1: 9.30 pp` | Lowers mean error by `0.96 pp` across wide starting `S_0` |
| Case 5: Historical shocks | Plagues, 271 CE cutoff, 1981 Welsh policy (post-hoc fit) | Plague drop `18.9%` (permanent scar); post-hoc `s_A = 0.512` cuts Welsh RMSE `7.75` → `2.09 pp` | Automatic plague reverts verified (`True`) |
| Sensitivity: Prestige `s_A` | `s_A` in `[0.35, 0.75]`, `s_B = 1 - s_A` | `f_B` range = `0.978` | Largest effect on final speaker share |
| Sensitivity: Volatility `a` | `a` in `[0.50, 1.60]` | `f_B` range = `0.308` | Sharp switch from coexistence (`a < 1`) to minority loss (`a > 1`) |
| Sensitivity: Contact `c` | `c` in `[0.000, 0.020]` yr⁻¹ | `f_B` range = `0.474`, `S_AB` range = `0.440` | Drives both switching speed and borrowing |
| Sensitivity: Borrowing `lambda` | `lambda` in `[0.000, 0.350]` | `S_AB` range = `0.573`, `f_B` range = `0.047` | Largest single-parameter effect on word similarity |
| Sensitivity: Retention `rho` | `rho` in `[0.985, 0.996]` | `S_AB` range = `0.424`, `f_B` range = `0.016` | Controls long-term lexical decay with minor effect on speaker share |
| Sensitivity: Gradual pull `beta_pull` | `beta_pull` in `[0.000, 0.180]` | `S_AB` range = `0.286`, `f_B` range = `0.026` | Smoothly pulls vocabularies closer under sustained contact |
| Sensitivity: Vector dimension `d` | `d` in `{3, 5, 10, 25, 50}` | Noise floor `0.0238` → `0.0035` | Mean decay stays flat; random noise shrinks with `d` |
| Sensitivity: Roman pop. scale | Scheidel (low) to Harper (high) | RMSE range = `0.0133–0.0146` | Real IE-CoR order kept at all 3 scales (`True`) |

### Census Holdout Baselines (RMSE in percentage points)

| Series (holdout points) | `c = 0` | Last cal | Linear trend | Wrong `a` | Uncoupled (`gamma = 1`) | Coupled (`1 + S_AB`) |
|---|---:|---:|---:|---:|---:|---:|
| ONS Wales (3) | `32.20` | `7.57` | `2.90` | `2.87` | **`1.47`** | `1.61` |
| Sutherland Gaelic (4) | `55.88` | `28.93` | `5.78` | `6.50` | **`1.92`** | `2.44` |
| Statistics Canada (6) | `5.62` | `1.46` | `0.88` | `0.74` | **`0.40`** | `0.42` |
| Swiss BFS <= 2000 (4) | `2.28` | **`1.73`** | `2.37` | `2.32` | `2.24` | `2.27` |
| Pakistan PBS (2) | `4.89` | `2.63` | `1.73` | `2.08` | **`1.65`** | **`1.65`** |
| **5-series mean** | `20.18` | `8.46` | `2.73` | `2.90` | **`1.54`** | `1.68` |
| **Cross-pair transfer (4 pairs)** | — | — | — | — | `9.30` | **`8.34`** |

In the 50-seed matched paired `t`-tests (`df = 49`), Case 4a compares two stochastic runs (`c = 0.00425` vs `c = 0`) and confirms contact clearly lifts final similarity (`t(49) = +17.46`, `p = 1.13e-22`). All ten individual census tests comparing coupled against `c = 0` and uncoupled (`gamma = 1`) also show `p_Holm < 0.05` (max `0.0411` vs `c = 0` on Swiss BFS; max `0.0020` vs `gamma = 1` on Pakistan PBS), because those baselines do not depend on `S_AB` and have zero variance across seeds. That means the census `p`-values reflect 50-seed Monte Carlo precision rather than real census sample size (each holdout only has 2–6 decades), so the held-out RMSE table above gives a more useful comparison; full test statistics are saved in `results/validation_metrics.json`.

## Figures

### Verification: isolated drift
![Verification](figures/fig3_verification_isolated_drift.png)

Using the perpendicular drift step (Eq. 6), isolated similarity follows the expected decay `rho^(2n)` across all three IE-CoR retention rates. For `d = 3` and `rho = 0.9913`, the RMSE is `0.0091` with `96%` 95% CI coverage (dropping to `0.004` at `d = 10`), whereas naive 3D rescaling drifts too slowly and finishes `+0.149` above the curve. Speaker conservation holds to `1.36e-12 speakers`, Gram–Schmidt initialisation matches `S_0` exactly, and extinct languages freeze with zero drift.

### Case 1: single language branching
![Case 1](figures/fig4a_case1_single_branching.png)

One ancestor starting at 500k speakers grows past `P_split` and splits an average of `3.0` times over 2,000 years. In the example run (seed `75`), `Proto` creates `Proto.1`, `Proto.2` and `Proto.3`, with first-child similarity falling to a 50-run average of `0.315` and the 3D sphere showing word 0 moving apart from the shared start.

### Case 2: ancestor and descendant against IE-CoR
![Case 2](figures/fig4b_case2_ancestor_descendant_iecor.png)

Latin to five modern Romance languages over 2,000 years and Early Vedic Sanskrit to Pali and five modern Indo-Aryan languages over 3,250 years. This is an in-sample calibration check using branch-level `rho` values from IE-CoR; the 50-seed means track `rho^n` with an RMSE of `0.0213`, and Spearman `r = 0.845` mainly reflects the spacing between the three branch and time clusters.

### Case 3: sister languages (Rome, Gaul, Dacia)
![Case 3](figures/fig4c_case3_sister_network_romance.png)

Contact links `C` are tuned here to test whether plausible historical contact reproduces the real IE-CoR values and ordering. With the 271 CE Dacia trade cutoff, Rome–Gaul (`0.785`) stays closest, followed by Rome–Dacia (`0.626`) and Gaul–Dacia (`0.599`). These closely match the real IE-CoR values (`0.777`, `0.635` and `0.582`, RMSE `0.0123`) and preserve the exact ordering. The 5-language Indo-Aryan sister network gives RMSE `0.0451` and Spearman `r = 0.879`.

### Case 4: contact borrowing
![Case 4 borrowing](figures/fig4d_case4_contact_borrowing.png)

Starting from two unrelated languages (`S_0 = 0`) with tuned contact rate `c = 0.00425`, borrowing lifts the 50-seed average similarity to `0.197` against the synthetic `0.200` overlap benchmark (IE-CoR English–French scale; difference `0.003`). The isolated `c = 0` control stays near the 3D noise floor of `0.028` (`t(49) = +17.46`, `p = 1.13e-22`).

### Case 4: census held-out tests
![Case 4 census](figures/fig4e_case4_census_holdout_validation.png)

Calibrating on early census years and forecasting held-out decades gives RMSEs of `1.61 pp` (Wales, `a = 1.05`), `2.44 pp` (Sutherland Gaelic, `a = 1.30`), `0.42 pp` (Canada, `a = 0.91`), `2.27 pp` (Switzerland up to 2000, `a = 0.95`) and `1.65 pp` (Pakistan, `a = 0.86`). The bottom-right bar chart compares held-out RMSE against last calibration value persistence, linear trend extrapolation, and uncoupled (`gamma = 1`). Our coupled ODE beats both last-cal persistence and linear trend on 4 of 5 series (every series except Swiss French, where 1960 persistence gets `1.73 pp` vs our `2.27 pp` because the ODE misses the post-1960 rebound), and beats both wrong `a` and `c = 0` on all 5 series. On single censuses `gamma = 1` edges out `1 + S_AB` slightly (`1.54 pp` vs `1.68 pp` mean), whereas across the four-pair transfer test `1 + S_AB` lowers mean error from `9.30 pp` to `8.34 pp`. All four Swiss national languages survive through 2000 (`RMSE = 3.51 pp`).

### Case 5: historical shocks
![Case 5](figures/fig4f_case5_historical_shocks.png)

Temporary death-rate spikes for the Justinianic Plague (541–549 CE) and Black Death (1346–1353 CE) leave a permanent `18.9%` drop in total speakers relative to the baseline even though `d` reverts cleanly afterwards. Cutting trade at 271 CE drops similarity to `0.322` compared with `0.758` when trade stays open, and a new route at year 800 pulls it up to `0.804`. On the right, fitting a higher post-1981 Welsh prestige (`s_A = 0.512`) post-hoc to the 1991–2021 censuses (rather than forecasting out of sample) lowers post-1981 error from `7.75 pp` to `2.09 pp`.

### Parameter sensitivity
![Sensitivity](figures/fig5_parameter_sensitivity.png)

The 3×3 sweep grid separates demographic and lexical drivers cleanly: prestige `s_A` has the largest effect on final speaker share (range `0.978`), followed by the volatility exponent `a` (`0.308`, shifting clearly across `a = 1`). On the word side, borrowing `lambda` (`S_AB` range `0.573`), retention `rho` (`0.424`), and gradual pull `beta_pull` (`0.286`) dominate vocabulary similarity while shifting `f_B` by only `1.6–4.7 pp`. Contact strength `c` is the only parameter that strongly drives both (`f_B` range `0.474`, `S_AB` range `0.440`). Raising `d` from 3 to 50 keeps the mean decay flat while shrinking the unrelated noise floor from `0.0238` to `0.0035`. Roman population scale (Scheidel, baseline, Harper) keeps the IE-CoR order in every case (`RMSE = 0.0133–0.0146`).

### Patterns and anomalies
![Anomalies](figures/fig6_anomalies_and_insights.png)

Four main patterns stood out: migration above `b - d` drains the parent below its starting size; contacting languages settle at a steady borrowing plateau instead of decaying to zero; unrelated languages still keep a small positive similarity in 3D by chance (shrinking along `1 / sqrt(2*pi*d*W)` as `d` grows); and keeping Welsh prestige fixed after 1981 leaves growing negative residuals from 1991 to 2021.
