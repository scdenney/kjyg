# Stage 3: the timing test

Does the journal's reform vocabulary rise before, with or after the state's economic-policy
measures? The outcome is the count (quarterly net reform density, standardized). The policy series
is the scope-weighted sum of the nine domestic marketization measures by quarter. The workhorse is
a local projection: the count `h` quarters ahead on the policy series, the previous quarter's
count, a linear trend and leader-era indicators, with Newey--West errors. Because only eight
quarters carry a measure, the paper's p-value comes from re-dating the measures at random.

| Script | Output | In the paper |
|---|---|---|
| `01_build_series.R` | `outputs/timeseries/quarterly_series.csv` | every estimate |
| `02_var_granger.R`, `09_granger_diagnostic.py` | VAR, Granger and the step from Granger to the projection | SI S4 |
| `03_figures.R` | `01_timeline` | main Figure 1 |
| `04_legitimation.py` | projections in both directions, leave-one-measure-out, policy by discourse direction | SI S4, S5 |
| `05_leadlag_by_era.py` | `06_era_forest`, era windows | SI Figure S3; SI S6 |
| `06_measures_leadlag.py`, `10_outcome_measures.py` | other operationalizations of the count, the wider lexicon | SI S2, S4 |
| `11_policy_arms.py`, `16_arms_horizons.py`, `17_review_checks.py` | the three kinds of measure, each on its own vocabulary and estimated jointly | SI S5 |
| `12_event_study.py`, `13_implied_series.py` | the raw count around each event quarter and their average (`eventstudy_events.csv`, `eventstudy_means.csv`); the response placed on the calendar (an output only, no longer in the SI) | SI Figure S2 |
| `14_vocab_split.py` | `12_measure_views`, `13_vocab_split`, `14_llm_share` | main Figure 2; SI Figure S7 (`14_llm_share` is no longer in the SI) |
| `15_robustness.py` | horizons, pre-trend, controls, errors, lexicon and corpus variants | SI S4 |
| `18_sili_path.py` | practical benefit by issue | SI Figure S6 |
| `31_ri_intervals.py` | `ri_intervals.csv`: randomization-calibrated 95% intervals, h=-4..8, for the count and each kind (beta +/- c_h SE, c_h the 95th percentile of |t| over 1,000 placements); asserts the committed coefficients and p; runs in Stage 7 after 16 and 24 | intervals of main Figures 3 and 4 |
| `27_kinds_figure.py` | `23_kinds`: each kind at every horizon, randomization intervals from 31 | main Figure 4 |
| `30_packages.py` | the two broadest packages (2002-3, 2014-2) against the six other event quarters: joint projection, randomization on each alone, per-event values (`packages.csv`, `packages_events.csv`) and `26_packages`; runs in Stage 7 | main Figure 5; SI S6 |
| `28_lp_path.py` | `25_lp_path`: the coefficient at each quarter from four before a measure to eight after, with randomization intervals from 31 (asserts the committed coefficients) | main Figure 3 |
| `19_word_dependence.py`, `20_policy_checks.py`, `21_era_breadth.py`, `23_era_split.py`, `24_opening_dip.py` | which words and which measures carry the rise; eras by word family; the opening fall | SI S3, S5, S6, S7 |
| `25_first_year.py`, `26_ri_histogram.py` | the first-year and two-year searches; `22_ri_histogram` | the randomization p of the main text; SI Figure S1 |
| `22_dependence_tables.py` | SI tables from the outputs of 19 to 25 and Stage 7 | SI S4 to S7 |
| `29_prose_numbers.py` | `outputs/tables/prose_numbers.csv` | numbers stated only in prose |

Scripts 19 to 26 run in Stage 7 of `run_all.sh`, because they reuse the projection and the random
placements defined in `code/07_reform_share/03_estimate.py`.

Shared conventions: every script drops the one duplicate record (2000-2) the way the count does;
year-only measures sit in the second quarter; `00_utils.R` holds the R helpers and the figure font.
