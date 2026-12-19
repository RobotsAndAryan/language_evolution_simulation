# Preliminary Report TODOs — Code & Figure Completion Map

Validation workbook audited: `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/language_validation_datasets.xlsx` (30 datasets: Tier 1 = 22, Tier 2 = 5, Tier 3 = 3; 6 validation protocol tests).

| Report Section / TODO | Output File(s) | Key Result |
|---|---|---|
| Sec 3.1 / Fig 3: Isolated Drift Verification | `figures/fig3_verification_isolated_drift.png`, `results/verification_metrics.json` | Max pair RMSE = `0.0091`, 95% CI cov = `87.7%`, conservation err = `1.36e-12` |
| Sec 1.3 & 3.2 Case 1: Single Branching (c=0) | `figures/fig4a_case1_single_branching.png` | Mean branches = `3.00` |
| Sec 1.3 & 3.2 Case 2: Ancestor–Descendant | `figures/fig4b_case2_ancestor_descendant_iecor.png` | Latin→Romance & Vedic→Pali→Modern RMSE = `0.0213`, Spearman r = `0.845` |
| Sec 1.3 & 3.2 Case 3: Sister Networks | `figures/fig4c_case3_sister_network_romance.png` | Romance RMSE = `0.0123` (rank ok: `True`); Indo-Aryan RMSE = `0.0451`, r = `0.879` |
| Sec 1.3 & 3.2 Case 4A: Contact Borrowing | `figures/fig4d_case4_contact_borrowing.png` | Final S_AB = `0.197` vs EN–FR `0.200` |
| Sec 1.3 & 3.2 Case 4B: Census Holdout & Ablations | `figures/fig4e_case4_census_holdout_validation.png`, `results/validation_metrics.json` | Wales, Sutherland, Canada, Switzerland (≤2000), Pakistan + LOPO Test 5 |
| Sec 1.3 & 3.2 Case 5: Historical Shocks | `figures/fig4f_case5_historical_shocks.png` | Plague drop = `18.9%`, Welsh post-1981 RMSE `7.75` → `2.09` pp |
| Sec 3.3 / Table 2: Parameter Sensitivity | `figures/fig5_parameter_sensitivity.png`, `results/table2_latex.tex`, `results/table2_summary.csv` | Volatility a, contact c, prestige s_A, migration m/(b-d), dimension d, DS-17 Roman scales |
| Sec 3.4: Patterns, Anomalies & Insights | `figures/fig6_anomalies_and_insights.png` | Parent drainage, borrowing plateau, 3D noise floor, post-policy Wales & India L1/L2 gap |

## Generated Figure Paths
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig3_verification_isolated_drift.png`
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig4a_case1_single_branching.png`
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig4b_case2_ancestor_descendant_iecor.png`
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig4c_case3_sister_network_romance.png`
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig4d_case4_contact_borrowing.png`
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig4e_case4_census_holdout_validation.png`
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig4f_case5_historical_shocks.png`
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig5_parameter_sensitivity.png`
- `/home/aryan-naik/Documents/UCL/Y2/T1/Mod_Sim/coursework/figures/fig6_anomalies_and_insights.png`
