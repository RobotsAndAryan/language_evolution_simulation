# Draft Text and File Map for Report TODOs

Validation spreadsheet checked: `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/language_validation_datasets.xlsx` (30 datasets in total: Tier 1 = 22, Tier 2 = 5, Tier 3 = 3; 6 validation checks).

## Section 1.3 Objectives
- **Case Study 1:** Model a single ancestral language growing and splitting into child languages with no outside contact (`c = 0`), then visualise its population changes, word similarity against Proto, and word-0 movement on the 3D unit sphere.
- **Case Study 2:** Compare simulated ancestor-to-descendant word decay (Latin to modern Romance, and Early Vedic Sanskrit to Pali and modern Indo-Aryan) against real IE-CoR values.
- **Case Study 3:** Model sister languages across connected and cut-off regions (Rome, Gaul and Dacia, plus five Indo-Aryan languages) and check whether we reproduce real IE-CoR similarities and their ordering.
- **Case Study 4:** Model two unrelated languages borrowing words through contact (aiming at the IE-CoR English-French similarity of 0.200), and test speaker switching against real census data using separate calibration and held-out test periods.
- **Case Study 5:** Test scheduled historical shock events (plague death-rate spikes, the 271 CE Dacia trade cutoff, a new trade route, and the 1981 Welsh prestige shift) with automatic reverts once each event ends.

## Section 1.4 Overview of Existing Approaches
Earlier work on language evolution has mainly looked at word change and speaker numbers separately. Swadesh (1952, 1955) introduced lexicostatistics and glottochronology using a 100-word core list to estimate when related languages split apart. Later phylogenetic studies such as Gray and Atkinson (2003) and the IE-CoR database (Heggarty et al., 2023) improved on this by tracking cognate replacements across dated historical languages while flagging loanwords. On the population side, Abrams and Strogatz (2003) modelled speakers switching between two competing languages with a simple ODE where the exponent `a` decides whether a smaller language survives or dies out, and Minett and Wang (2008) extended this to include a bilingual group. In our model, we combine both ideas in one loop so that changing word similarity `S_ij` affects how fast speakers switch or keep migrating, while speaker counts and prestige shape which words get pulled or borrowed.

## Section 1.5 Relevance to Course Topics (Robotics Context)
Even though historical linguistics is not directly about robotics, it uses the same modelling and simulation skills needed for robotics and AI: coupling continuous differential equations with discrete stochastic updates, running repeated seeded Monte Carlo trials to measure uncertainty, checking code against exact analytical behaviour, and fitting parameters on a calibration period before testing on held-out real data.

## Section 3.1 Code Verification (Isolated Drift)
Before comparing against real datasets, we ran 50 seeded trials with no contact (`c = 0`), no migration (`m = 0`), and splitting turned off over 2,000 years (Figure 3: `figures/fig3_verification_isolated_drift.png`). Using our perpendicular drift step (Eq. 6), the simulated mean closely follows the expected decay `rho^(2n)` across all three IE-CoR retention rates, with `RMSE = 0.0091` and `96%` 95% CI coverage for `d = 3, rho = 0.9913` (maximum RMSE across all six verification runs was `0.0091`). By contrast, adding simple 3D Gaussian noise and rescaling drifts slower than `rho^(2n)` because part of the random step gets lost along the vector direction (final error `+0.149`). Total speakers stayed conserved to `1.36e-12` when `b_i = d_i` and `I_i = 0`, extinct languages froze with zero further drift, and Gram-Schmidt initialisation matched every target starting similarity `S_0`.

## Section 3.2 Case Study Results
- **Case Study 1 — Single language splitting (`figures/fig4a_case1_single_branching.png`):** Across 50 runs starting from 500k speakers, the ancestral language split an average of `3.0` times over 2,000 years. In the example run (seed `75`), Proto splits cleanly into `Proto.1`, `Proto.2`, and `Proto.3`, with word similarity falling through the IE-CoR sister range (0.55-0.78) to a 50-run average of `0.315` for the first child, and the 3D unit-sphere plot shows the word vectors moving apart from the same starting point.
- **Case Study 2 — Ancestor to descendant (`figures/fig4b_case2_ancestor_descendant_iecor.png`):** Over 2,000 years for Latin to modern Romance and 3,250 years for Early Vedic Sanskrit to Pali and modern Indo-Aryan, simulated similarity follows `rho^n` and agrees closely with real IE-CoR values (`RMSE = 0.0213`, Spearman `r = 0.845`).
- **Case Study 3 — Sister-language networks (`figures/fig4c_case3_sister_network_romance.png`):** In the Rome-Gaul-Dacia run with the 271 CE Dacia trade cutoff, 50-seed averages match IE-CoR tightly (`Rome-Gaul = 0.785`, `Rome-Dacia = 0.626`, `Gaul-Dacia = 0.599`, `RMSE = 0.0123`), keeping the exact real ordering (`IT-FR > IT-RO > FR-RO`: `True`). Across the five-language Indo-Aryan network (10 pairs), the model also preserves the IE-CoR ordering (`RMSE = 0.0451`, Spearman `r = 0.879`).
- **Case Study 4a — Contact borrowing (`figures/fig4d_case4_contact_borrowing.png`):** Starting from two unrelated languages (`S_0 = 0`) with contact rate `c = 0.00425`, borrowing lifts the 50-seed average similarity up to `0.197`, right next to the real IE-CoR English-French target of `0.200` (difference `0.003`), while the isolated control stays near `0.028`.
- **Case Study 4b — Modern census validation (`figures/fig4e_case4_census_holdout_validation.png`):** Fitting parameters only on each calibration period and forecasting the held-out test period gives low errors across all five series: ONS Wales `RMSE = 1.61 pp` (`a = 1.05`; last_cal `7.57`, lin `2.90`), Sutherland Gaelic `2.44 pp` (`a = 1.30`; last_cal `28.93`, lin `5.78`), Statistics Canada `0.42 pp` (`a = 0.91`; last_cal `1.46`, lin `0.88`), Swiss BFS up to 2000 `2.27 pp` (`a = 0.95`; last_cal `1.73`, lin `2.37`), and Pakistan PBS `1.65 pp` (`a = 0.86`; last_cal `2.63`, lin `1.73`). Every pair beats the wrong-regime fit on held-out data and beats the `c = 0` no-switching baseline; on 4 of 5 series it also beats both last-calibration-value persistence and OLS linear extrapolation. All four Swiss national languages survived through 2000 (`RMSE = 3.51 pp`). In the cross-pair similarity check across Galicia, Wales, Canada, and Finland, linking `1 + S_AB` reduced mean held-out error from `9.30 pp` to `8.34 pp`.

### Section 3.2.4 (Section 3.3.4 in PDF) — Formal Hypothesis Tests
To check that the differences between variants are real rather than down to random seeds, we ran two-sided paired `t`-tests across the `N = 50` matched seeds (`df = 49`), comparing `c = 0` vs. coupled and uncoupled (`gamma = 1`) vs. coupled, with Holm-Bonferroni adjusted `p`-values across the five census series. In Case 4a, keeping contact on lifts final similarity well above `c = 0` (mean difference `+0.1698`, `t(49) = +17.46`, `p = 1.13e-22`). In the census runs, the `c = 0` and uncoupled speaker shares do not depend on `S_AB`, so they have zero spread across seeds and the test checks whether the 50 coupled RMSEs differ from each fixed baseline. Coupled beats `c = 0` on every series (pooled difference `-18.49 pp`, `t = -859.07`, `p = 4.97e-104`), whereas uncoupled beats coupled by a statistically significant but tiny gap (`+0.147 pp`, `t = +6.84`, `p = 1.18e-08`), since 3D word noise slightly shakes `1 + S_AB` while similarity barely moves over 40-150 years. In the four-pair cross-transfer test, coupled lowers the mean held-out error (`-0.937 pp`, `t = -347.08`, `p = 9.54e-85`). Galicia only spans 20 years (shorter than one 25-year word step), so its spread is zero and no `t`-statistic is defined.

| Comparison | Mean diff (coupled - base) | t(49) | Exact p | Holm p |
|---|---:|---:|---:|---:|
| Case 4a: contact vs c = 0 (S_AB) | +0.1698 | +17.46 | 1.13e-22 | - |
| ONS Wales: coupled vs c = 0 (pp) | -30.5851 | -974.36 | 1.04e-106 | 4.16e-106 |
| ONS Wales: coupled vs uncoupled (pp) | +0.1484 | +4.73 | 1.96e-05 | 7.83e-05 |
| Sutherland Gaelic: coupled vs c = 0 (pp) | -53.4216 | -789.59 | 3.10e-102 | 6.20e-102 |
| Sutherland Gaelic: coupled vs uncoupled (pp) | +0.5392 | +7.97 | 2.13e-10 | 1.06e-09 |
| Statistics Canada: coupled vs c = 0 (pp) | -5.2000 | -894.99 | 6.68e-105 | 2.00e-104 |
| Statistics Canada: coupled vs uncoupled (pp) | +0.0220 | +3.78 | 4.26e-04 | 8.52e-04 |
| Swiss BFS: coupled vs c = 0 (pp) | -0.0129 | -2.10 | 0.0411 | 0.0411 |
| Swiss BFS: coupled vs uncoupled (pp) | +0.0251 | +4.07 | 1.73e-04 | 5.20e-04 |
| Pakistan PBS: coupled vs c = 0 (pp) | -3.2395 | -7018.70 | 9.95e-149 | 4.98e-148 |
| Pakistan PBS: coupled vs uncoupled (pp) | +0.0015 | +3.27 | 0.0020 | 0.0020 |
| Pooled 5 series: coupled vs c = 0 (pp) | -18.4918 | -859.07 | 4.97e-104 | - |
| Pooled 5 series: coupled vs uncoupled (pp) | +0.1472 | +6.84 | 1.18e-08 | - |
| Cross-pair 4-pair mean: coupled vs uncoupled (pp) | -0.9373 | -347.08 | 9.54e-85 | - |

- **Case Study 5 — Historical shock events (`figures/fig4f_case5_historical_shocks.png`):** The Justinianic plague (541-549 CE) and Black Death (1346-1353 CE) death-rate spikes leave the combined population `18.9%` lower than the baseline run while reverting `d` cleanly afterwards (`True`). Cutting trade at 271 CE drops similarity sharply compared to keeping trade open (`0.322` vs `0.758`), whereas opening a new trade route at year 800 pulls similarity up to `0.804`. Allowing higher Welsh prestige after 1981 lowers post-1981 census error from `7.75 pp` to `2.09 pp`.

## Section 3.3 Parameter Sensitivity Analysis
See `figures/fig5_parameter_sensitivity.png`, `results/table2_summary.csv`, and `results/table2_latex.tex`. Language prestige `s_A` has the largest effect on final speaker share (range `0.978`), followed by contact strength `c` and the volatility exponent `a` (range `0.308`, shifting sharply from coexistence below `a = 1` to minority loss above `a = 1`). When migration `m` rises above net growth `b - d`, the parent language loses speakers instead of growing. Increasing vector dimension `d` from 3 to 50 leaves the mean decay unchanged while shrinking the random similarity noise floor from `0.0238` to `0.0035`. Across Scheidel (low), baseline, and Harper (high) Roman population estimates, the real IE-CoR ordering holds at every scale (`RMSE` `0.0133-0.0146`).

## Section 3.4 Patterns, Anomalies, and Insights
See `figures/fig6_anomalies_and_insights.png`. Four main patterns stood out during testing: (a) when `m > b - d`, migration drains the parent population below its starting size; (b) over 4,000 years, contacting languages settle at a steady borrowing plateau instead of decaying to zero like isolated languages; (c) in 3D space with 100 words, two completely unrelated languages still show a small positive similarity around `0.0238` after clipping, which shrinks closely along `1 / sqrt(2*pi*d*W)` as `d` grows; and (d) holding Welsh prestige constant after 1981 leaves growing negative residuals in 1991-2021, matching the real policy push to stabilise Welsh alongside the slight 2021 COVID school dip.

## Section 4 Discussion and Conclusion
Overall, the combined ODE and 3D Swadesh model met all five objectives from Section 1. Checking the code against exact maths first gave us confidence in the drift step and speaker conservation, and validating across both long-term IE-CoR data (1,500-3,250 years) and modern censuses (40-150 years) showed the same equations handle both language divergence and speakers switching languages rather than passing away. Main limitations include treating every speaker as monolingual (ignoring bilingual groups such as L2 English speakers in India or Welsh school learners), leaving ancient contact rates `C_ij` and migration rates `m` as estimated parameters, not adding a population carrying capacity `(1 - P_i / K_i)`, keeping word meanings fixed, and using 3D vectors where unrelated words can sit slightly close by chance. Useful next steps would be adding a bilingual speaker state `P_AB`, using higher-dimensional word vectors, replacing scalar matrices with a 2D geographic grid, and adding logistic growth.

## References
1. Abrams, D. M., & Strogatz, S. H. (2003). Modelling the dynamics of language death. *Nature*, 424(6951), 900.
2. Heggarty, P., et al. (2023). Language trees with sampled ancestors support a hybrid model for the origin of Indo-European languages (IE-CoR database). *Science*, 381(6656).
3. Swadesh, M. (1952 / 1955). Lexicostatistic dating of prehistoric ethnic contacts / Towards greater accuracy in lexicostatistic dating.
4. Office for National Statistics (ONS) Wales, National Records of Scotland (Sutherland), Statistics Canada, Swiss Federal Statistical Office (BFS), and Pakistan Bureau of Statistics (PBS) historical language census datasets.
5. Minett, J. W., & Wang, W. S.-Y. (2008). Modelling endangered languages: The effects of bilingualism and social structure. *Lingua*, 118(1), 19-45. (Also Gray, R. D., & Atkinson, Q. D. 2003, *Nature*, 426, 435-439.)

## Generated Figures
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig3_verification_isolated_drift.png`
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig4a_case1_single_branching.png`
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig4b_case2_ancestor_descendant_iecor.png`
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig4c_case3_sister_network_romance.png`
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig4d_case4_contact_borrowing.png`
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig4e_case4_census_holdout_validation.png`
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig4f_case5_historical_shocks.png`
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig5_parameter_sensitivity.png`
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig6_anomalies_and_insights.png`
