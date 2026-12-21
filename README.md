# Modelling the Evolution of Human Languages

COMP0212 Modelling and Simulation, Group 10 (George Samuelson, Aryan Naik, Rahul Ranjan)

## 1 Introduction

### 1.1 Project Purpose
We aim to model and simulate how language vocabularies change over time due to a mix of both internal and external factors. Internal factors could involve random changes to words and meanings over time due to a difference in how the next generation chooses to carry over the word. External factors, by contrast, could include influence from neighbouring languages which may occur due to peaceful reasons like trade and diversification of the society or aggressive reasons like invasions and possibly even natural disasters. Together, we implement a model which measures the spread, lexical divergence (how a language changes compared to its original/ancestor), borrowing (how a language might borrow words from another) and also how the speakers of a certain language may change and even possibly go extinct (which means the people just switch languages instead of passing away) over historical timescales of 1500–2500 years.

### 1.2 Significance
This model is useful in historical studies, particularly for ancient languages and civilisations since ancient records are rarely found and it is even more rare to find linguistic or population-related records. Hence our model is useful where researchers require a way to test their estimates of demographics of a certain civilisation and how they might change over time. As our model simplifies what factors could affect a language's evolution, narrowing it down and explicitly defining them, seeing their effects could provide insight into what factors actually drive a language in either borrowing words, converging towards a neighbouring language or possibly even the complete loss of its speaker base.

### 1.3 Objectives (Case Studies)
1. Single ancestral language branching dynamically under population growth.
2. Ancestor–descendant comparison (Latin → Romance, Vedic → Pali → modern Indo-Aryan) against IE-CoR data.
3. Sister-language divergence across connected vs. isolated regions (Rome, Gaul, Dacia).
4. Contact-driven borrowing and competition (French words in English, and census speaker shifts in Wales, Scotland, Canada, Switzerland and Pakistan).
5. Historical shock events (plague death-rate spikes, trade cutoffs and new routes, prestige shifts).

## 2 Model

### 2.1 How it works
The model has two parts that feed into each other every 25 years. The speaker populations follow a coupled system of ODEs (solved with RK45), and every language has a list of 100 Swadesh words stored as unit vectors on a 3D sphere. Over each 25-year window the ODEs update the speaker populations `P_i` using birth and death rates, migration between parent and child languages and speakers switching between contacting languages. At the end of the window, the speaker counts, prestige `s_i` and contact links (`C_ij`, `M_ij`) decide how strongly neighbouring languages affect each other's words. After updating all the word vectors we calculate the average similarity `S_ij` in `[0, 1]` for every pair and feed it back into the ODEs for the next 25 years, as speakers find it easier to switch between languages that share more words.

The number of languages can change during a run. If `P_i >= P_split`, a fraction `phi` of its speakers splits off into a child language which starts with the exact same 100 word vectors. If the speaker count drops below an extinction threshold, the language is marked extinct and its words are frozen. Scheduled historical events (plagues, trade cutoffs, language-policy changes) can change parameters at specific years.

### 2.2 Methodology
Before a language splits or meets another one, its speakers only change due to the birth rate `b_A` and death rate `d_A`:

```
dP_A/dt = (b_A - d_A) P_A
```

We kept `b` and `d` separate so that events like plagues can be modelled directly by changing `d` for a set period of time. For `n` active languages with a migration matrix `M_ij` and a symmetric contact matrix `C_ij`, each language follows:

```
dP_i/dt = (b_i - d_i) P_i + I_i
          + sum_j ( M_ji S_ji P_j - M_ij S_ij P_i )
          + sum_j C_ij gamma_ij ( s_i P_j f_(i|ij)^a - s_j P_i f_(j|ij)^a )
```

where `f_(i|ij) = P_i / (P_i + P_j)` and `gamma_ij = 1 + S_ij`.

- **Conservation of speakers:** the migration and switching terms have opposite signs for languages `i` and `j`, so when `b = d` the total number of speakers stays constant. A language goes extinct because people switch languages rather than passing away.
- **Role of `1 + S_ij`:** two completely unrelated languages (`S = 0`) can still swap speakers at a base rate of 1, while closely related ones switch faster. We also test `gamma = 1` to see whether similarity actually reduces the error on real census data.
- **Role of `a`:** following Abrams and Strogatz, `a > 1` makes people follow the majority more strongly and drives the smaller language to extinction, whereas `a < 1` lets both coexist. We also keep `m < b - d` so the parent is never drained to zero.

The words themselves change in three stages every 25 years: random drift (a Gaussian step perpendicular to the word on the sphere, `rho`), a gradual pull towards neighbouring languages (`eta`), and probabilistic word borrowing (`lambda`) with a small random pronunciation offset.

## Code layout

| File | What it does |
|---|---|
| `events.py` | scheduled historical events (plague, trade cutoff, prestige change) that revert automatically |
| `data_loaders.py` | loads the validation spreadsheet, IE-CoR, census series and priors |
| `simulation.py` | the full coupled ODE + 3D Swadesh model, Monte Carlo runner |
| `verification.py` | checks the code against exact maths (drift, speaker conservation, orthogonalisation) |
| `validation.py` | compares the model against IE-CoR and census data |
| `sensitivity.py` | parameter sweeps and anomaly checks |
| `visualisation.py` | makes all the figures |
| `main.py` | runs everything and writes `figures/` and `results/` |
| `tests/` | `pytest` checks |
| `data/` | IE-CoR similarities, census series and priors used for validation |

Run it with:

```
pip install numpy scipy matplotlib pytest
pytest -v
python3 main.py
```

Every run uses set seeds (50 seeds for the Monte Carlo ensembles) so results are repeatable.

## Figures

### Verification: isolated drift
![Verification](figures/fig3_verification_isolated_drift.png)

Before trusting anything, we checked the code against exact maths. The simulated similarity of an isolated language decays at the predicted rate (`d = 3`, `rho = 0.9913`), the 95% confidence band covers the exact curve 96% of the time, and the largest pair error is 0.0091. Speaker conservation holds to `1.4e-12` and the extinction freezing has zero drift.

### Case 1: single language branching
![Case 1](figures/fig4a_case1_single_branching.png)

One ancestor grows past `P_split` and splits into child languages (about 3 splits on average). The sphere shows the words of each language drifting apart from the shared start.

### Case 2: ancestor and descendant against IE-CoR
![Case 2](figures/fig4b_case2_ancestor_descendant_iecor.png)

Latin → Romance over 2000 years and Vedic → Pali → modern Indo-Aryan over 3250 years. The model matches the real IE-CoR values with an RMSE of 0.0213 and a Spearman correlation of 0.845.

### Case 3: sister languages (Rome, Gaul, Dacia)
![Case 3](figures/fig4c_case3_sister_network_romance.png)

With the 271 CE trade cutoff, Rome–Gaul (0.785) stays closest, then Rome–Dacia (0.626) and Gaul–Dacia (0.599). The real IE-CoR values are 0.777, 0.635 and 0.582, so the order is kept (RMSE 0.0123). A 5-language Indo-Aryan sister network gives an RMSE of 0.0451.

### Case 4: contact borrowing
![Case 4 borrowing](figures/fig4d_case4_contact_borrowing.png)

With a small contact rate, English and French settle at a similarity of 0.197 compared with the real 0.200, whereas an isolated pair would drop to about 0.028 (paired t-test over 50 seeds, p = 1.13e-22).

### Case 4: census held-out tests
![Case 4 census](figures/fig4e_case4_census_holdout_validation.png)

We calibrate on the early census points and forecast the later held-out ones. Errors are 1.61 pp (Wales), 2.44 pp (Sutherland Gaelic), 0.42 pp (Canada), 2.27 pp (Switzerland) and 1.65 pp (Pakistan). Every dataset does better than the opposite regime of `a`, and including `1 + S_ij` reduces the error on unseen pairs from 9.30 pp to 8.34 pp (p = 9.54e-85). Paired t-tests over 50 seeds show every series beats `c = 0` (pooled p = 4.97e-104), but on single censuses `gamma = 1` is slightly better than `1 + S_ij` (pooled difference 0.15 pp, p = 1.18e-08).

### Case 5: historical shocks
![Case 5](figures/fig4f_case5_historical_shocks.png)

The plague death-rate spikes leave the total population 18.9% lower and `d` reverts cleanly afterwards. Cutting trade at 271 CE drops similarity to 0.322 compared with 0.758 if trade stays open, and a new route at year 800 pulls it up to 0.804. Allowing higher Welsh prestige after 1981 lowers the post-1981 census error from 7.75 pp to 2.09 pp.

### Parameter sensitivity
![Sensitivity](figures/fig5_parameter_sensitivity.png)

Prestige `s_A` has the largest effect on the final speaker share (range 0.978), followed by contact strength `c` and the exponent `a`. Raising `d` from 3 to 50 leaves the mean decay unchanged but shrinks the random noise floor from 0.0238 to 0.0035. The IE-CoR order of the Roman languages holds for the Scheidel, baseline and Harper population estimates.

### Patterns and anomalies
![Anomalies](figures/fig6_anomalies_and_insights.png)

Four things stood out: migration larger than `b - d` drains the parent, contacting languages settle at a plateau instead of decaying to zero, unrelated languages still look slightly similar in 3D by chance, and keeping Welsh prestige constant after 1981 leaves growing residuals.

## Data

Validation uses the official IE-CoR v1.2 similarities (27 Indo-European varieties, 351 pairs), ten census series, and the dataset list in `language_validation_datasets.xlsx`. The summary numbers are in `results/` (`table2_summary.csv`, `*_metrics.json`).

## Limitations
We treat every speaker as monolingual, leave `C_ij` and `m` as estimated parameters, do not include a carrying capacity, keep word meanings fixed and use 3D vectors where unrelated words can sit close by chance. Next steps would be a bilingual speaker state, higher-dimensional vectors, a 2D geographic grid and logistic growth.

## References
1. Abrams, D. M., & Strogatz, S. H. (2003). Modelling the dynamics of language death. *Nature*, 424, 900.
2. Heggarty, P., et al. (2023). Language trees with sampled ancestors support a hybrid model for the origin of Indo-European languages. *Science*, 381.
3. Swadesh, M. (1952, 1955). Lexicostatistic dating of prehistoric ethnic contacts.
4. Gray, R. D., & Atkinson, Q. D. (2003). Language-tree divergence times support the Anatolian theory of Indo-European origin. *Nature*, 426, 435–439.
5. Minett, J. W., & Wang, W. S.-Y. (2008). Modelling endangered languages: the effects of bilingualism and social structure. *Lingua*, 118, 19–45.
