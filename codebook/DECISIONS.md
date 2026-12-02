# Codebook decision log — the four delegated sign-offs

The domain expert (Steven Denney, with input from Peter Ward) delegated four open codebook
decisions and asked for an **adversarial** resolution recorded **transparently**. Each was resolved
by an adversarial workflow — **9 panel agents** (pro/anti pairs + a neutral corpus auditor and a
web/date verifier) feeding a **judge** that weighed them on the merits — then accepted (with the
refinements noted) by the operator. Evidence traces to the materials mined in
[`CODEBOOK_RESOLUTION.md`](./CODEBOOK_RESOLUTION.md): the Ward WhatsApp archive, Yang Mun-su 2009,
the Rosenfeld–Wallace review, and direct inspection of `data/corpus/kjyg.parquet`.

Process: adversarial workflow `kjyg-codebook-decisions` (run `wf_2e936440`), accepted 2026-06-23.

---

## D1 — Trade / external opening → **REFINED SPLIT** (confidence: high)

**Ruling.** Keep `trade_decentralization` as a reform subtype but **redefine it to DOMESTIC devolution
only** (a domestic actor — firm/province/ministry — gains foreign-trade decision/contract/disposal
authority; the 리신효 1992-4 "who-decides" type). **Move external opening** (SEZ / 경제개발구 /
합영·합작 / inbound foreign capital / 라선·개성) **off the core reform axis** into a separate orthogonal
`external_opening` flag, run as a parallel lead/lag arm — not part of the domestic-reform series.

**Why.** Ward's heuristics #6/#7 (*"discussion of foreign investment is unrelated to central control of
the domestic economy"*, chat 2025-04-22) and Yang's separate-domain treatment of 대외무역/자력갱생
(pp.54–55) both target *external opening* — **not** the 리신효-type claim, which is about *who inside the
DPRK decides* (domestic devolution, structurally identical to enterprise autonomy). The expert's **own**
1990s reform-content doc labels 리신효 1992-4 as reform ("Trade decentralization"), so deleting the
subtype would override his own ground truth on a heuristic about a *different* phenomenon. The corpus
auditor confirmed the cut is operational: ~70–75% of trade content (foreign-world description, SEZ/
foreign-capital, routine 외화벌이) carries no domestic-autonomy signal and is cleanly excludable; only
the ~2–8% devolution-of-authority residual is reform-relevant — exactly what the redefined subtype keeps.

**Dissent.** "Demote the whole subtype" loses (discards the expert's coded signal; conflates devolution
with opening) but is **partly adopted** — its core instruction (external opening → separate tracked
variable) *is* the ruling. "Don't touch the subtype" also loses: the old cue list (`외화`, `대외무역`)
swept in routine ops and external opening that Ward #6/#7 exclude.

**Edits.** `codebook.md` §2 redefined (who-decides test); `외화`/`대외무역` dropped from bare cues;
`reform_definition.md` indicator 3 qualified; `seed_terms.csv` adds `external_opening` group (합영, 합작,
경제개발구, 경제특구, 외국투자, 라선); `policy_timeline.csv` `arm=external_opening` for 합영법/라진선봉/
경제개발구법. **Cue-hygiene fixes (mandatory):** 수입 is ambiguous (import vs 수입=income — ~14/26
수입-titled articles are revenue); protect 번수입 from any 수입 trade filter.

**Residual for Ward:** the ~2–8% entangled cases (a province gaining direct *foreign*-trade rights — both
domestic devolution and external) are routed to `trade_decentralization`; confirm.

---

## D2 — Taxonomy size → **PARSIMONY** (markers lexicon-only; no agriculture subtype) (confidence: high)

**Ruling.** (1) `retrench_marker` / `ambiguous_marker` stay **lexicon-only** `concept_group`s (Stage-2 +
keyword priors); they are **never** Stage-1 subtypes and never aggregated into the subtype series —
`retrench` is the PRIMARY three-valued label. (2) **No `agriculture` subtype**: 포전담당책임제 / 분조관리제
→ `enterprise_autonomy`; agriculture is carried as an orthogonal **sector** flag aligned to
`policy_timeline.csv` `category=agriculture`. (3) Reform-subtype set stays the existing 6 IDs.

**Why.** Signal-sparsity is decisive: 포전담당책임제 appears in **2/3,036** articles, 포전담당 in 3,
분조관리제 in 27 — too thin for a Stage-3 lead/lag series. High-volume agriculture vocabulary (농업 28.6%)
is mostly generic plan-fulfillment / 증산 campaigning — the mobilization register the codebook puts *out*
of scope — so an agriculture subtype would import false positives while the true signal stayed too thin.
Ward's own definition makes the farm coequal with the factory (공장/농장/기업소), so farm devolution **is**
`enterprise_autonomy` by design. Promoting a marker to a subtype would double-encode the signal and create
the contradiction of a `retrench_marker` subtype on a `reform`-labeled article.

**Dissent.** The coverage panel's lead/lag-symmetry argument (the policy series has an agriculture track,
so the discourse series needs one) is **partly adopted** — as a *sector flag at Stage 3*, not a subtype.
Symmetry is preserved by mapping `enterprise_autonomy` discourse + sector flag against `category=agriculture`
policy. **Residual:** revisit data-driven if Stage-2 fastText surfaces a distinct farm-devolution cluster
*and* `enterprise_autonomy` discourse fails to track agriculture-category policy.

---

## D3 — Ambiguous seeds → **TERM-BY-TERM, role-confined** (confidence: high)

A new `role` column on `seed_terms.csv` separates the FP-tolerant discovery role from the label-bearing
role: `anchor` (active reform anchors), `marker` (feed expansion/prior, never auto-label),
`context_only` (excluded from both expansion and prior; used only in the LLM article-level prompt),
`external_flag` (the D1 external-opening group).

- **예비 → QUARANTINE (`role=context_only`).** Doc-freq ~17.7%, modal sense = 내부예비/잠재력 동원
  (self-reliance mobilization, a NEGATIVE indicator). As an active anchor it would drag the embedding
  centroid toward the mobilization cluster and teach the prior that self-reliance = reform. Its genuine
  cover-word reform sense is recovered at the **article level** (예비 + 계획외생산유통/직매점 context;
  Yang pp.19–21), not the context-free lexical layer.
- **기업전략 → KEEP (`ambiguous_marker`, `role=marker`).** Period-flipped (3 occ. 1986–99 → 63 in
  2014–21; Ward 2026-04-23), doc-freq only ~3.6%; serves the mandatory periodization. Never auto-labels.
- **사회주의적소유 → ADD (`retrench_marker`, `role=marker`).** Co-occurs with retrench anchors ~68%;
  Yang (p.37) treats property/소유 as a permanent retrenchment domain that uses reform vocabulary only to
  attack it. The most useful seed for surfacing the new `retrench` register. Retrench seed / hard-negative,
  **never** a reform anchor.

**Why.** Both panels agreed on the spine (separate discovery from labeling) and split only on 예비; the
exclude side wins there because fastText learns from the *dominant* context, so the highest-frequency
ambiguous euphemism pollutes the neighbor expansion itself. The include side's "cover-words ARE the
signal" is **partly adopted** — relocated to the LLM prompt where context can disambiguate.

---

## D4 — Policy timeline → **sharpen dates; scope discipline** (confidence: high on dates, medium on scope)

**Ruling.** (1) Dates **verified** against independent sources; four sharpened to day precision. (2) An
`arm` column routes the lead/lag test: `domestic_reform` (primary), `external_opening` (the D1 arm),
`robustness_only`. (3) **2019 헌법 revision → `robustness_only`** (it codifies the 2014-05-30 5·30 SERMS
already in the series — keeping it primary double-counts / risks circularity). (4) **2020-08 → `robustness_only`**
(right-censored: corpus ends 2020-4, no post-event runway; real content = 2021 8th Congress, outside corpus).
(5) **합영법 (1984-09-08) / 라진선봉 (1991-12-28) / 경제개발구법 (2013-05-29) → `arm=external_opening`**
(D1 — match against the external-opening discourse arm, not the domestic-reform test).

Verified date corrections: 합영법 1984-09-08 · 라진선봉 1991-12-28 · 7·1 2002-07-01 · PDS 2005-10-01 ·
화폐개혁 2009-11-30 · 6·28 2012-06-28 · 경제개발구법 2013-05-29 · 5·30 2014-05-30 · 2018-04 line change.

**Journal history (resolved, recorded here not in the series):** founded ~1956; last pre-suspension issue
1967; **suspended 1968–1985** (19 yrs); resumed 1986; quarterly from 1987; ended 2020. Ward's "1967, 19
yrs" and Yang's "1968–1985" are the **same fact** — the corpus correctly starts 1986. Use Yang's 1968.

**Dissent / residual.** Dropping 2019 and 2020-08 risks discarding the events most aligned with the lead/lag
design (a discourse-LEADS test into the 2019 codification; a discourse-FOLLOWS-reversal endpoint at 2020-08).
Resolved by **keeping them as `robustness_only`** (not deleting) so directional balance/power isn't silently
lost. The external-opening rows are solid as *dates* but their reform valence is exactly what D1 takes off
the core axis — they belong to the `external_opening` arm. Confidence on the scope cuts: **medium**.

---

## Cross-consistency check (judge)

- **D1 → D2:** `external_opening` is an orthogonal flag, so the reform-subtype set stays 6. ✓
- **D1 → D4:** the 3 external-opening policy rows are re-armed, so the domestic-reform test matches only
  domestic discourse against domestic policy. ✓
- **D2 → D4:** agriculture is a sector flag + `category=agriculture`, so 6·28/포전담당 policy maps against
  `enterprise_autonomy` farm-devolution discourse — no orphan track. ✓
- **D3 → D2:** 사회주의적소유 + retrench markers stay lexicon-only, consistent with `retrench` as primary. ✓

## Residual sign-offs still genuinely for Ward

1. The ~2–8% entangled domestic-devolution-of-foreign-trade articles (D1).
2. Revisit an agriculture subtype only if Stage-2 surfaces a distinct farm-devolution cluster (D2).
3. The `role` column scheme and adding 사회주의적소유 as a retrench seed (D3).
4. The soft (robustness-only, not deleted) treatment of 2019 / 2020-08 (D4, medium confidence).

## Downstream code follow-ups (when the codebook is frozen)

- Stage 1 `00_config.py` + the `CLAUDE.md` interface contract: primary label `reform`/`retrench`/`neither`;
  **multi-label** subtypes; add `external_opening` and `sector` as orthogonal flags on `labels.jsonl`.
- Stage 2 vocab code must **respect `role`**: drop `context_only` rows and exclude `external_flag` from the
  reform-vocabulary expansion (expand it separately).

---

## Few-shot exemplar set — adversarial-review revision (2026-06-24)

A second adversarial review (3 skeptic agents over the fixed Stage-1 code) flagged the few-shot set.
Resolved as follows; `labeled_examples.jsonl` now holds **13 exemplars (8 reform / 4 neither / 1 retrench)**.

- **Removed a live TODO from every prompt.** `neg_centralization_hardneg` carried
  `year_issue="TODO(expert): cite"`, which was rendered into the few-shot user turn (the TODO filter only
  scanned `id`/`excerpt_ko`). It is a *constructed* hard negative (Ward chat, not a dated article), so
  `year_issue` is now `"n/a"`. No fabricated citation.
- **Filled two demonstrated gaps with REAL corpus text (provisional, for Ward review):**
  - `kju_beonsuip_2003_1` → reform / `incentives_distribution` (the 7·1-era 번수입/net-income register the
    codebook calls dominant post-2002, previously taught by **zero** exemplars).
  - `ext_hapyong_1993_4` → `external_opening=true` **with `reform_class=neither`** — the D1 orthogonality
    case (foreign opening is not domestic reform), previously **never** demonstrated (all 11 prior
    exemplars emitted `external_opening=false`).
- **EN/KO prompt parity fix:** the EN rationale length cap said 30 words in one line and 25 in another;
  unified to 25 to match the KO block, so the planned EN-vs-KO A/B is not confounded by prompt content.

### Residual exemplar gaps the VALIDATION GATE (`03_validate_sample.py`) must measure, not assume away
1. **`finance_banking` subtype has 0 exemplars.** Clean reform-leaning finance/banking articles are scarce
   in the corpus (most 재정·은행 titles are orthodox/descriptive → `neither`). Left uncovered rather than
   ship a mislabeled exemplar. Subtype precision for finance is therefore unvalidated — flag in the audit.
2. **Retrench is taught by ONE borderline exemplar.** Expect low recall; the validation sheet over-samples
   `reform`/`retrench` (already wired) — report retrench precision/recall explicitly.
3. **Few-shot leans reform (8/13) and the prompt carries a pro-reform topic heuristic.** The prior failure
   was over-*retrench*; the residual risk now is over-*reform*, especially filling the genuinely-empty
   2009–2012 trough with false positives. The audit must report the reform false-positive rate, with the
   2009–2012 window called out, before the quarterly series is believed.

---

## 2026-06-25 — Analytical decisions (Stage 3 measurement + estimation)

These are estimation/measurement rulings (not label-schema changes; `PROMPT_VERSION` unchanged).

1. **One discourse series for figure AND inference: net lexical density.** Figure 1, the LP, Granger,
   the event study, and the jackknife all use `net_density` (mean distinct reform-anchor terms/article
   minus the retrench-marker analogue). Rationale: a prior draft plotted the EXAONE-32B *classifier*
   share in Figure 1 while the analysis regressed the *lexicon* — two ~uncorrelated series (r≈0.07–0.17),
   and the plotted one was null while the regressed one was significant. Indefensible; unified.
2. **Headline policy series = reform-DIRECTION events only** (`direction==reform`), not all domestic
   events. Rationale: the all-events series conflates reform and retrenchment; the directional claim the
   paper makes is reform→reform. β_h3=+0.28, p=0.004; era-robust (KJU-only +0.25); reverse null.
3. **Symmetry is asymmetric (SI):** only reform→reform is significant. Retrench→retrench is null
   (β=−0.04, p=0.67) and underpowered (5 clustered events); reported suggestively. Reading:
   re-centralization is the ideological default (needs no elaboration); liberalizing departures must be
   justified — so the discourse machinery activates for reform specifically.
4. **Omnibus VAR Granger is demoted, not relied on.** It is null on the sparse reform-direction signal
   (p=0.28). Decomposition (SI `tab:si-granger-decomp`, `09_granger_diagnostic.py`) shows this is the
   blunt omnibus joint test diluting a 3-quarter-concentrated effect + omitting controls — isolate the
   lag with controls (= the LP) and it's significant. The directed LP is the headline.
5. **Inferential status: lead–lag, NOT causation.** The LP (like Granger) tests predictive precedence +
   directional asymmetry, which adjudicates legitimation vs signaling but does not establish causation
   (a latent common cause is not excluded). Body language audited to "follows/precedes/consistent with."
6. **Figures: paper uses exactly three** (01_series, 04_lp, 06_era_forest). The IRF/CCF/event-study are
   exploratory diagnostics (outputs only, documented, not relied on); the raw event study was cut from
   the paper as too noisy (~10 clustered events) to corroborate.

---

## 2026-06-26 — Figure 1 presentation + a methods-consultant audit (presentation/reporting, not label-schema; `PROMPT_VERSION` unchanged)

1. **Figure 1 = DEVIATION plot, not absolute levels.** Plot the standardized net-density series (z;
   baseline 0 = 1987-2020 mean) — which is *exactly* what the LP regresses (`D_net_z`) — so the figure
   shows change, not an always-positive level against a zero the series never approaches. Two-panel
   (discourse deviations + aligned policy strip).
2. **Small-n noise handled by an article-weighted 1-year moving average** (replaces the LOESS), which
   pools the denominator and down-weights the thin founding-era quarters (within-era SD 1.43/0.92/0.50;
   n≈13/20/38 per quarter). Raw quarterlies stay (faint, sized by article count, now WITH a legend).
   Nothing interpolated/shrunk/dropped.
3. **Honest division of labor, stated in text.** The lead-lag is NOT eyeball-able (β=+0.28 SD vs ~1 SD
   quarter-to-quarter noise, concentrated at h=3): Figure 1 is descriptive (presence + era-stability);
   the directed LP (Figure 2) carries the timing claim. Caption cut ~20→~8 lines; detail moved to body.
4. **Two era partitions are BOTH valid — do not conflate.** Leadership-era (KIS≤1994/KJI/KJU =
   0.91/1.07/0.92) labels the figure's shaded bands; the analytical sub-period (founding≤2002 /
   retrenchment 2003-2011 / KJU = 1.01/1.04/0.92, hard-coded in `05/06`) is what the body cites. Both
   recompute exactly from `net_density`.
5. **Granger table is VAR(2) (SC/BIC-selected), not VAR(4)** — the shipped numbers were always lag-2;
   only the captions/prose were mislabeled. Numeric corrections (vs the output CSVs): κ 0.08→0.05,
   0.25→0.22; main validation marginals 733/223/2079 (EN run) → 921/303/1811 (KO primary, =30%).
6. **Reproducibility:** `make_tables.py` caches the two SI tables that read gitignored per-model JSONL
   to tracked summary CSVs (`model_sensitivity_counts.csv`, `intermodel_ko_kappa.csv`); `paper/Makefile`
   syncs `outputs/figures → paper/figures`; `run_all.sh paper()` regenerates tables first; `patchwork`
   added to the R dependency lists.

---

## 2026-06-26 — Continuous LLM intensity arm: built, cross-checked, parked (robustness, not headline)

ALICE job `4028771` (EXAONE-3.5-32B, self-consistency k=7, temp 0.7, prompt `v5-review-13fs`) completed
clean: `outputs/classification/intensity_scores.jsonl`, 3,035 rows (full corpus minus the 2000-2 dup),
0 errors/nulls. `08_intensity_leadlag.py` auto-detects it and builds the quarterly series
(`outputs/timeseries/intensity_series.csv`, 133 quarters 1987-1..2020-4, gaps 1995-4/2019-4/2020-3
correctly absent). Ruling: the intensity arm is a **robustness confirmation of the discrete labels, not
an independent measure or a new headline.**

1. **Construct validity.** corr(intensity_mean, discrete classifier `net_reform`) = **0.98** (same 32B
   model, intensity = p_reform - p_retrench ~ the discrete call) -> adds little signal beyond the labels.
   corr(intensity_mean, lexical `net_density`) = **0.07** -> orthogonal to the lexicon (useful
   triangulation: LLM and keyword measures capture different things).
2. **Lead-lag null, consistently.** The h=3 LP (policy -> discourse, justification direction) is null
   across every transform (native x / corpus rank / era_z) and threshold (x>0.0..0.5): p_h3 0.43-0.81,
   reverse placebos non-sig (`outputs/tables/intensity_leadlag.csv`). Inherited from the r=0.98 link --
   a graded intensity does NOT recover significance in the direction the binary label was already null.
   Does NOT bear on the +0.28 reform-direction headline (different specification).
3. **Texture caveat.** Native intensity has only 15 distinct values (= (votes_reform-votes_retrench)/7
   at k=7); the `rank` transform de-lumps it. Noted, not a problem at quarterly aggregation.
4. **Status: PARKED.** Not added to Figure 1 or the paper. May return to it as a robustness panel.
   Artifacts retained: `intensity_scores.jsonl`, `intensity_series.csv`, `intensity_leadlag.csv`.

---

## 2026-06-27 — Issue→calendar-quarter mapping CONFIRMED (external source)

**Question raised:** we index discourse by journal issue number (`year_issue` = `YYYY-N`, N∈1..4) and
treat issue N as calendar quarter N, but the corpus records **no publication dates** — verified: the
parquet has only `year_issue` (no month/date field) across all three sources, and the `nlp_corpora`
docs (`data/kyongje_yongu/README.md`, `kjyg.md`) likewise store only year+issue. So the mapping was an
assumption.

**Resolved — external record (web) + internal cross-check.** *Kyŏngje Yŏngu* was published **quarterly on
the 30th of January, April, July, and October** (Science and Encyclopedia Press Group; ceased end-2020).
Those are the first months of each calendar quarter, so **issue N falls inside calendar quarter N — the
assumed mapping is correct.** Tiered confidence after searching across all available info:
1. **Quarterly, 4 issues/year — CERTAIN.** Confirmed internally from our own corpus (31 of 34 years carry
   exactly 4 issues; the only 3 exceptions are the known gaps 1995-4/2019-4/2020-3; issue number never
   exceeds 4) AND by every external source; cf. the journal-history note above ("quarterly from 1987").
2. **issue N = calendar quarter N — CERTAIN.** Months Jan/Apr/Jul/Oct are the first month of each calendar
   quarter; the binning is unambiguous regardless of exact day.
3. **The specific "30th" — single-authority.** Traces to 38 North, "In Memoriam Kyŏngje Yŏngu," 2025
   (specialist source). Could not independently corroborate the day-of-month — LoC / WorldCat / Stimson
   all blocked direct fetch (HTTP 403) and would confirm only "quarterly" anyway. Day-of-month does not
   affect any quarterly analysis. **Author decision (2026-06-27): cite 38 North as is.**

**Consequence for the lead–lag (minor, conservative):** each issue appears near the *start* of its
quarter (30th of the quarter's first month), so its content reflects the preceding weeks. This uniform
forward-shift is identical for every issue (absorbed by the design) and, if anything, makes the
"discourse follows policy by ~3 quarters" result conservative — the publication date slightly precedes
the quarter it is labelled with. One methods sentence to add: "We index discourse by journal issue
(four per year, published the 30th of Jan/Apr/Jul/Oct); issue n falls within calendar quarter n, against
which policy events (binned by event date) are aligned."

**Bonus (from nlp_corpora):** the missing `2020-3` is not a handling gap — that file is a misfiled
*Ryŏksa Kwahak* (Historical Science) issue, rejected by the build's journal-identity guard.

---

## 2026-06-27 — Outcome-variable (reform-discourse measure) architecture: co-primary breadth + length-normalized intensity

Triggered by an author audit of the discourse measure (what we measure / how, exactly). Three threads
investigated empirically (`code/03_timeseries/10_outcome_measures.py` → `outputs/tables/outcome_measures.csv`;
every variant run through the SAME headline LP, so betas compare directly to the +0.281 net-presence headline).

**(a) Article length — NOT a confound in the per-article measure; normalization must be done correctly.**
Mean despaced article length falls ~3× over the corpus (≈8,500 → ≈2,600 chars; −39 chars/qtr, R²=0.85).
But net presence is **uncorrelated with length across quarters (r=0.05)** and the headline is **unchanged
when mean length is added as an LP covariate (β 0.281→0.287, p=0.004)** — reform vocabulary stayed flat
per-article as articles shrank. Per author guidance + the text-as-data literature (Grimmer & Stewart 2013;
DBCTA best-practice synthesis — length is handled *inside* the measure as a rate, not as a regression
control), we ALSO adopt a length-internal measure. **Done correctly it reproduces the result**: the
**pooled** rate (Σ reform tokens ÷ Σ length per quarter = "ratio-of-means") gives **net +0.260 / reform
+0.276, p=0.010, reverse null**. The earlier "length breaks it" (β=−0.06) was two non-standard errors:
normalizing *distinct presence* by length (incoherent — presence is not a length-scaling count) and using
the *per-article mean of rates* ("mean-of-ratios", over-weights tiny articles → only +0.174, p=0.073).
Distinct-÷-length is **omitted** (incoherent); per-article-mean-rate is kept as an appendix row that shows
*why* pooling is required.

**(b) Frequency vs presence — presence wins.** Counting every occurrence (frequency) is still significant
(+0.123, p=0.036) but **weaker**: repetition adds noise, not signal. Distinct presence is the better
breadth measure; frequency is an appendix robustness row.

**(c) "Net" is really "reform"; the asymmetry is a feature.** Reform presence alone carries the whole
result (+0.274, p=0.011); **retrench alone is null** (presence +0.028 p=0.55; rate +0.036 p=0.62). Reform
and retrench co-move *positively* (r=+0.37) — they are NOT opposite poles of one axis, so netting subtracts
a positively-correlated null series (barely moves β: 0.281 vs 0.274). The retrench null = the existing
symmetry finding, now reported inline as a main-text comparison rather than buried.

**DECISION (author, 2026-06-27) — manuscript architecture:**
- **MAIN = two CO-PRIMARY constructs that agree** (robustness to the measurement-construct choice itself):
  (1) **breadth** = mean distinct reform anchor terms / article (net +0.281 / reform +0.274); (2) **intensity**
  = pooled length-normalized reform-token rate (net +0.260 / reform +0.276). Both ~+0.27, p≈0.01, reverse
  null. The two correlate r=0.56 — same story, different operationalization (one length-robust, one
  length-normalized). **Reform-only variants noted; retrench null under BOTH** (asymmetry, inline).
- **APPENDIX robustness:** per-article mean rate (+0.174, p=0.073 — documents the pooling choice); frequency
  vs presence (+0.123 — repetition dilutes). **Omit** the distinct-÷-length artifact entirely (per author).
- **Length is NOT added as a regression covariate in the main spec** — it is handled inside the intensity
  measure (the field-standard rate); the covariate check is retained only as a one-line robustness note.
- New code: `code/03_timeseries/10_outcome_measures.py` (reproducible variant table + series). Manuscript
  rewrite (co-primary framing in main text + figure/table updates + appendix battery) is the NEXT step,
  NOT yet done.

---

## 2026-06-27 — Early-90s domestic reform events added (1993 Plenum → primary; 1991 New Trade System → robustness_only)

**Question (author):** the domestic-reform series started at 1996; were genuine late-80s/early-90s reform
policies excluded, and is that justified? Audit (`policy_timeline_candidates.csv`) had flagged four early
domestic candidates; two are **in-window** (post-1987 corpus start): the **1991 New Trade System** (신무역체계,
domestic devolution of foreign-trade authority — the 리신효 "who-decides" type, D1 → domestic) and the
**1993-12 KWP 21st Plenum** buffer-period readjustment. The two pre-1987 ones (8·3 Movement 1984; combined-
enterprise / 독립채산제 reorganization 1985) stay OUT — outside the corpus, no discourse runway.

**Empirical decomposition (each event added singly, headline LP h=3):**
- **+1993 Plenum alone STRENGTHENS** the result: breadth net +0.281→**+0.292** (p=.002), intensity +0.260→
  +0.244 (p=.016). Discourse rose ~3q after it; despite an arguably mixed direction it fits the pattern.
- **+1991 New Trade System alone WEAKENS** it: breadth →+0.239 (p=.022, survives), intensity →+0.198
  (**p=.090, null**). Discourse did NOT follow it. +both → intensity null (p=.114), co-primaries disagree.

**Ruling (author, 2026-06-27):**
1. **1993 Plenum → PRIMARY** (`domestic_reform`, `direction=reform`, intensity 1). Clean; strengthens.
2. **1991 New Trade System → `robustness_only`** (D4 rule for medium-confidence / date-uncertain events,
   as with 2019 & 2020-08). Reasons: year-only date (month unverified; web search could not pin it — Soviet-
   bloc collapse Dec 1991 crashed DPRK trade ~80%, so it reads as crisis response, not elaborated reform);
   entangled with the simultaneous external Rajin-Sonbong push (D1 gray zone). **It is a FINDING, reported:**
   the early-90s trade decentralization amid systemic collapse did not get the legitimation treatment later
   marketizing reforms did. TODO(Ward): pin the month + confirm domestic-vs-external.

**Effect on the headline (PRIMARY now 12 reform-direction domestic events, 1993-12 → 2018-04):**
- Co-primary: breadth net **+0.292 (p=.002)** / reform-only +0.284 (p=.007); intensity net **+0.244
  (p=.016)** / reform-only +0.257 (p=.018); retrench null both ways. Co-primaries AGREE (r=0.56).
- LP aggregate +0.290 (p=.0023), reverse min p=0.172. Measures: M0 +0.292, M1 +0.165, M2 +0.007 (null).
- Era-robust: all-eras +0.290, drop-founding +0.259, KJU-only +0.248, pre-KJU +0.432.
- **Jackknife 12/12 positive AND significant** (was 11/11) — strengthened.
- Granger unchanged (demoted): omnibus p=0.277 → +FE 0.143 → isolate lag-3 0.042 → LP 0.004; VAR(2)
  policy→discourse p=0.213.

**Updated:** `codebook/policy_timeline.csv` (+2 rows); all Stage 3 Python (04/05/06/08/09/10) + R
(02_var_granger, 03_figures) + `paper/make_tables.py` re-run; Fig 1 policy strip now opens at the 1993
Plenum (1991 excluded as robustness_only). The 2026-06-27 outcome-architecture entry's co-primary betas
(+0.281 etc.) were computed on the prior 11-event timeline; the +0.292 etc. here supersede them (same axes,
+1 primary event). `policy_timeline_candidates.csv` flags updated.

---

## 2026-06-27 — Three ideological LINE declarations reclassified out of the reform series (병진 2013, 5-yr strategy 2016, 총집중로선 2018)

**Author ruling.** 병진로선 (2013-03), the 7th-Congress 5-year development strategy (2016-05), and the
경제건설 총력집중 line (2018-04) are **NOT reforms** — they are `category=general` ideological/strategic
LINE or planning *declarations*, not concrete marketizing or enterprise-management measures. Moved out of
the reform-direction domestic series. New arm **`excluded_nonreform`** (distinct from `robustness_only`,
whose exclusions are methodological — circularity/censoring/date-uncertainty — not substantive): `arm=
excluded_nonreform`, `direction=none`, retained in `policy_timeline.csv` for context but matched by NO
analysis filter and absent from the Fig 1 reform strip. The substantive cut differs from the 1991 case
(that one is a real reform held back for date/entanglement reasons).

**Effect — removing them SHARPENS the headline** (they were diluting it: ideological line statements draw
no reform-vocabulary response). PRIMARY reform-direction series is now **9 concrete measures, 1993-12 →
2014-05-30** (1993 Plenum, 1996 punjo, 1998 constitution, 2001 10·3, 2002 7·1, 2003 markets, 2012 6·28,
2014 포전담당, 2014 5·30):
- Co-primary: breadth net **+0.312 (p=.002)** / reform +0.307 (p=.004); intensity net **+0.287 (p=.004)** /
  reform +0.305 (p=.003); retrench null both ways; co-primaries AGREE (r=0.56).
- LP aggregate +0.309 (p=.0017), reverse min p=0.276. **Jackknife 9/9 positive AND significant.**
- Era-robust: all +0.309, drop-founding +0.279, KJU-only +0.287, pre-KJU +0.432.
- Measures: M0 +0.312, M1 +0.139, M2 +0.030 (null). Appendix: per-article rate +0.203 (p=.023),
  frequency +0.127 (p=.037).
- Granger still demoted: omnibus 0.182 → +FE 0.153 → isolate lag-3 0.045 → LP 0.004; VAR(2) p→d 0.149.

**Updated:** `policy_timeline.csv` (3 rows reclassified); all Stage 3 Python + R + `make_tables.py` re-run;
Fig 1 reform strip now ends at 2014-05-30 (the three line events removed). Supersedes the 12-event numbers
in the prior 2026-06-27 entry. Arm tally: domestic_reform 14 (9 reform + 5 retrench), external_opening 3,
robustness_only 3 (1991, 2019, 2020-08), excluded_nonreform 3.

---

## 2026-06-27 — External opening INCLUDED as a first-class tested arm (reversing D1's a-priori exclusion); two-arm design + three-way asymmetry

**Author ruling (emphatic):** "external opening is fair game ... if anything is being excluded, it needs to
be included." This REVERSES the D1 codebook decision that sequestered external opening as untested. External
opening (1984 Joint Venture Law, 1991 Rajin-Sŏnbong zone, 2013 Economic Development Zones Law) + the 1991
New Trade System (moved off `robustness_only` → `external_opening`) are now INCLUDED in the analysis.

**What inclusion does (computed, reported honestly):** folding external-opening *policy* events into the
single headline series NULLS it (+0.31→+0.19, p=0.10) — because external-opening measures draw no reform-
discourse response (vocabulary mismatch: SEZ/foreign-capital policy is discussed in opening vocabulary
합영/경제개발구/외자, not the domestic-marketization lexicon). The pure external arm (opening vocab × external
policy) is flat null (+0.06, p=0.70); adding opening vocabulary to the discourse does not rescue it.

**DECISION (author chose, AskUserQuestion):** the TWO-ARM design — external opening is a first-class *tested*
arm reported alongside the headline, NOT merged into it and NOT hidden. The result is a **three-way
asymmetry** (`11_policy_arms.py` → `outputs/tables/policy_arms.csv` → `tab:arms`):
- **Domestic marketization reform → reform discourse: +0.31 (p=0.004) — FOLLOWS** (the headline, unchanged).
- **External opening → opening discourse: +0.06 (p=0.70) — no response** (3 in-corpus events, underpowered).
- **Retrenchment → retrench discourse: −0.04 (p=0.67) — no response** (5 events, underpowered).
Finding: the journal legitimates the loosening of *internal* allocation specifically — not outward opening,
not re-centralization. This makes the old D1 exclusion an EMPIRICAL result rather than an assumption.

**Headline UNCHANGED** at +0.31 (domestic-only); all Stage-3 filters reverted to `arm==domestic_reform` for
the headline; the external arm is a separate computation (`11_policy_arms.py`). NTS stays `external_opening`
(included, in the external arm, not robustness). Line declarations stay `excluded_nonreform` (author: not
reforms). Methodological exclusions (2019 circularity, 2020-08 censoring) stay `robustness_only`.

**Late-80s audit (workflow w2l0jm6ej, 16 agents):** confirms 1987-1990 has NO datable domestic reform
measure (plan-launch + mobilization era; internal reforms 8·3/련합기업소 are pre-1987). The era's only
liberalization was external (1984 JV Law, 1988 inter-Korean opening, 1991 Rajin) — now in the external arm.
Folded into a Methods footnote.

**Paper/figures updated:** Fig 1 strip now shows external-opening events (blue ▲, distinct from reform ●
/ retrench ○); Table 1 lists all three types at `\footnotesize` (fits one page); `tab:arms` added; abstract
+ Results asymmetry now three-way; Methods reframes external opening as tested-not-dismissed. All figure
captions converted to the working-paper-skill `\figcap{title}{note}` format (Figure N / Title / Note).
Process lesson (recorded): I had wrongly applied the stale D1 rule when the author said "add them" earlier;
the author's instruction overrides the codebook — external opening was always meant to be in.

---

## 2026-06-27 — Paper REWRITTEN around the TRIFURCATION (policy splits three ways); justification + Figure 1 + new forest figure

Author goal: rewrite around the three-arm approach, justify the trifurcation, revise Figure 1, propagate.

**The trifurcation as the organizing frame.** Economic policy splits into three axes with distinct stakes
and distinct vocabularies: (1) **domestic marketization** (loosens internal allocation; cuts against the
socialist plan; the contested departure most needing justification), (2) **external opening** (foreign
capital/trade via bounded enclaves; framable as expedient/contained), (3) **retrenchment** (re-central-
ization; the orthodox default). **Justification (intro framework para):** if discourse merely tracked
policy, all three arms would respond; legitimation theory predicts only the contested internal departure
is elaborated. So trifurcating is a **falsification test**, not bookkeeping — it separates a generic
"discourse follows policy" story from the narrower claim that the journal legitimates internal
marketization specifically. This is the paper's contribution.

**New/changed artifacts.**
- `code/03_timeseries/11_policy_arms.py` now also writes a **forest figure** (`outputs/figures/07_arms_forest`):
  the three arms with 95% HAC CIs — only domestic marketization clears zero ([0.10, 0.52]); opening
  [-0.25, 0.38] and retrench [-0.21, 0.13] straddle it. Added to Makefile FIGS + run_all.sh.
- **Figure 1 rebuilt as a THREE-TRACK strip** (`03_figures.R`): domestic reform / external opening /
  retrenchment on separate labeled rows; title "policy splits three ways."
- **Paper:** new intro trifurcation-justification paragraph; abstract leads with "sharply trifurcated";
  Results headline subsection retitled "Discourse follows domestic marketization --- and nothing else"
  and built around the three-arm divergence (new **Figure 3** = the forest, `fig:arms`); Discussion frames
  the trifurcation as the contribution ("which departures a regime must publicly justify"). Methods now
  states the three-axis design explicitly (each axis = a separate arm vs its matched vocabulary).

**Numbers unchanged** (+0.31 / +0.06 / -0.04). Headline still the domestic-marketization arm.

**Verified** (adversarial workflow: consistency / factcheck / prose-delivery). Fixed: "domestic" mislabeling
the full timeline (abstract + Methods → "economic-policy"); Methods described 2 arms, now 3; orphan
`fig:era-forest` now \cref'd; axis-name standardized to "domestic marketization"; Fig 1 caption updated to
"three tracks"; several AI-tell prose fixes (dropped "Our central move"/"Crucially", de-anthropomorphized
"feels compelled", recast negative-parallelisms, fixed faulty parallelism). Build clean (main 17pp / SI 11pp,
0 undefined refs). Figure order: 1 series(3-track), 2 LP, 3 trifurcation forest, 4 era forest.

---

## 2026-06-27 — External-opening arm re-powered (3 -> 13 events) via strict case-coding; events-vs-quarters labeling

**Author:** "n=3 cases for external opening" is too thin; compile + add more — "but be very strict, only true
policy changes, not minor issues." Compiled via an adversarial research workflow (wku8w9woy: 4 web-search
angles -> per-date verification -> synth; sources = Encyclopedia of Korean Culture, KCNA decrees,
NKEconWatch, 38 North, NK News). The workflow returned 15 verified measures; **strict filter kept 10**
(foundational FDI/SEZ laws + major named zones/SARs + program launches), **dropped 5 as minor** (the
2011-05 Kumgang re-designation, the 2011-12 Hwanggumphyong implementing law [duplicate of the June-2011
establishment], the single-zone 2015 Mubong / 2015 Kyongwon / 2017 Kangnam EDZs). Also excluded by the
workflow: the 1998 Hyundai-Asan tourism (inter-Korean business, would double-count Kumgang) + two
administrative non-measures.

**ADDED (10, external_opening / reform):** 1992-10 FDI legal package; 1993-01 Free Economic & Trade Zone
Law; 2002-09 Sinuiju SAR; 2002-11 Kumgang Tourist Region Law; 2002-11 Kaesong Industrial District Law;
2010-01 Rason revival; 2011-06 Hwanggumphyong-Wihwa established; 2013-11 first EDZ batch (13 zones);
2014-06 Wonsan-Kumgang tourist zone; 2014-07 second EDZ batch (6 zones).

**RESULT — external arm goes from underpowered to a WELL-POWERED NULL.** external_opening/reform: 3 -> 13
in-corpus events across 12 distinct quarters. The h=3 external arm: +0.06 (p=0.70, CI [-0.25,+0.38], n=3)
-> **+0.05 (p=0.64, CI [-0.16,+0.26], n=13)** -- point estimate stable at ~0, CI tightened by a third. This
converts the trifurcation from "domestic significant, others too thin to tell" into a GENUINE falsification
test: domestic marketization responds (+0.31, CI excludes 0); external opening does NOT (well-powered null);
retrenchment does NOT (still thin, n=5, suggestive). Headline domestic arm UNCHANGED (+0.31) -- separate arm.

**EVENTS vs QUARTERS labeling (author noticed Fig 3 says 9/13/5 while Fig 4 says n=30).** They measure
different units: Fig 3 (07_arms_forest / trifurcation) labels POLICY EVENTS (occurrences = identifying
variation); Fig 4 (06_era_forest) labels QUARTERLY OBSERVATIONS (panel length). Fixed: `05_leadlag_by_era.py`
now reports BOTH (n_quarters + n_events) per era; Fig 4 relabeled "(30 qtrs, 3 events)" + retitled
"domestic-marketization response holds in every era" + flagged as the domestic arm only (the other two axes
are too sparse to era-slice). HONEST CAVEAT surfaced: the Kim-Jong-un-era robustness (+0.29) rests on only
**3 marketizing events** -- now stated in the figure, the era table, and the Results text.

**Updated:** policy_timeline.csv (+10 rows); 11_policy_arms.py (CIs + forest figure); 05_leadlag_by_era.py
(event counts); 03_figures.R (Fig 1 strip now 14 external triangles); make_tables.py (Table 1 short one-line
labels to fit 28 events on one page; era table gains Events column; arms footnote re-powered); abstract +
Results + captions + SI updated (external well-powered, 13 events). Build clean (main 17pp / SI 11pp).

**STRICTNESS REVISION (same day, adversarial verify wxzjegl2m):** the verifier flagged 3 of the 10
additions as inconsistent with the author's strict rule and they were DROPPED: (1) 2014-07 second EDZ batch
(6 provincial zones = same category as the excluded single EDZs Mubong/Kyongwon/Kangnam, just gazetted
together); (2) 2010-01 Rason revival (a re-designation + law revision of the already-coded 1991 Rason zone,
like the excluded 2011-05 Kumgang re-designation); (3) 1993-01 FETZ Law (implementing law for the 1991
Rason designation, like the excluded 2011-12 Hwanggumphyong law). **Final strict additions = 7** (1992 FDI
package; 2002 Sinuiju SAR; 2002 Kumgang law; 2002 Kaesong law; 2011-06 Hwanggumphyong establishment;
2013-11 first EDZ batch; 2014-06 Wonsan tourist zone). External arm = **10 in-corpus events / 9 distinct
quarters**: **beta=-0.06, p=0.27, CI [-0.18, +0.05]** -- a tight, well-powered null whose interval excludes
the domestic +0.31. Numbers/framing/labeling all re-verified clean (the consistency + factcheck finders
passed; only the strictness items needed fixing). Final figure order + the events-vs-quarters labeling
unchanged. Build clean (main 17pp / SI 11pp).

---

## 2026-06-27 — Event-study figure + smoothing interpretation (main text); LLM graded-intensity null (SI)

Author (looking at Figure 1): the early-2000s reform cluster shows a visible discourse rise, but the Kim
Jong-un cluster doesn't seem to spike, despite the LP saying the response holds in KJU. How to reconcile?

**The reconciliation (grounded in the data).** The LP measures a CONDITIONAL, lag-specific deviation, not
the raw level. KJU discourse runs ~0.18 SD BELOW the grand mean and is unusually calm (era z-mean
-0.18, SD 0.50). But the discourse path AFTER each KJU marketizing event spikes at exactly tau=+3:
2013-Q1 (+0.63 after 6.28) and 2015-Q1 (+1.04 after the 2014 reforms); mean h=3 = +0.90 SD. The
article-weighted 1-year MA (which tames founding-era noise) averages a single-quarter spike into the
surrounding quiet quarters, so the blue line stays flat -- the spike is real but smoothed away, and it
rises from below the mean back toward it rather than clearing it. This is the "not eyeball-able" point at
its sharpest.

**Implemented (author chose 1+2 main text, 3 SI):**
- **(1) Interpretation paragraph in the Discussion** reflecting on why the timing must be estimated, with
  the event-time numbers (~+0.6 SD all events, ~+0.9 SD KJU at h=3).
- **(2) Event-study figure in the MAIN text (new Figure 3, fig:eventstudy; `code/03_timeseries/12_event_study.py`
  -> `08_eventstudy`).** Event-time average net discourse around the 9 domestic-marketization events (and
  the 3 KJU events), tau=-4..+8, 95% bands. The spike the calendar series smooths away is plain at tau=+3:
  +0.63 (all, SE 0.27, ~2.3 SE) and +0.90 (KJU, SE 0.11). Framed as the DESCRIPTIVE companion to the LP
  (Figure 2); event counts small (9/3), bands wide -- visualizes, does not test. (Distinct from the OLD
  cut event study, which stacked ALL policy types +-8q and was noise.) Placed after the LP; figure order
  now 1 series, 2 LP, 3 event-study, 4 trifurcation forest, 5 era forest.
- **(3) LLM graded-intensity arm reported in the SI as a documented null** (`tab:si-intensity`, re-ran
  `08_intensity_leadlag.py` vs the current timeline). EXAONE-32B self-consistency score (k=7 votes,
  p_reform-p_retrench): NO spec significant (continuous +0.01 p=0.72; best threshold +0.10 p=0.09). It
  correlates 0.98 with the binary classifier and 0.07 with the lexicon -> collapses to the discrete label,
  inherits the classifier's null. Closes the loop: for this genre the transparent lexicon, not the LLM, is
  the instrument that detects the timing. Wired into run_all.sh + Makefile FIGS.

Headline numbers UNCHANGED. Build clean (main 17pp / SI 12pp).

---

## 2026-06-27 — LEXICON RECONSTITUTION: validate the LLM "expanded" terms; one strict canonical list + a reform-adjacent robustness tier

**Question (author).** The robustness "LLM-expanded lexicon (M1, 88 terms)" was treated as a single blob.
Auditability is not a reason to prefer the 56-term hand list (an 88-term list is equally inspectable). The
author wanted an aggressively-validated, strict-but-expansive canonical lexicon — words actually in the
corpus and justifiably reform language — not a permissive blob, and not dilution of the finding.

**Evidence that forced the call.** The 32 LLM-added terms are not one thing. Re-estimating the headline LP
under different constitutions showed: hand-only +0.31; hand + a few genuine-reform additions ≈+0.31 (p
*improves*); hand + ALL 32 (the old M1) +0.14, founding-skewed. The dilution came from orthodox-ownership /
ideology / sci-tech / bare-sector terms the expansion swept in — NOT from "more reform vocabulary." So the
binary hand-vs-expanded axis was wrong; the right axis is core-reform / reform-adjacent / not-reform.

**Validation (the method).** All 32 gate-passing LLM candidates were validated term-by-term against
`reform_definition.md` via a workflow: per term, two independent judges (one on denotation vs the six reform
mechanisms, one on actual KWIC corpus usage) + an adversarial arbiter, **burden of proof on inclusion**
(a term enters canonical only if it clearly denotes a loosening mechanism, not merely co-occurs).

**RULING (author chose "trust the strict validation").**
- **3 promoted to canonical anchors** (`role=anchor`, proper concept_groups): 로동보수 (labor remuneration,
  mech 4), 생활비 (wage, mech 4), 지방예산제 (local-budget system, mech 6).
- **11 admitted to a new `role=adjacent` reform-adjacent tier** (robustness only, NOT in the canonical
  measure): 가치형태 경영전략 경제계산 로동에의한분배 로력일 로력조직 생산계획 생산단위 순소득 자재보장 작업반.
  Three of these (경제계산/순소득/로동에의한분배) match codebook mechanisms but their standalone usage is
  orthodox/accounting; author opted NOT to promote them (keep strict).
- **18 rejected as not-reform** (dropped): orthodox ownership (전인민적소유 협동적소유 협동경리), ideology/
  mobilization (정치적자각 창조적적극성 사회주의경쟁), sci-tech "enterprise sciencism" (과학연구단위 + the
  knowledge-economy register the LLM reads as reform), bare-sector (잠업 축산업 정보당수확고 영농방법 영농설비),
  and descriptive (대보수 대중소비품 소비품류통 사회적분업체계 수요에의한분배 화페의안정성).
- Also removed a **pre-existing duplicate** 가치법칙 row → canonical = **58 distinct anchors** (55 human + 3
  LLM-validated). `seed_terms_expanded.csv` (the obsolete 88-blob) deleted; tiers now live in `seed_terms.csv`
  (`role=anchor`/`adjacent`); `06_measures_leadlag.py` repointed (M0=anchors, M1=anchors+adjacent).

**Numbers (re-run, all of Stage 3).** Headline breadth **+0.32 (p=0.0002)**, intensity **+0.28 (p=0.001)**;
reform-adjacent robustness **+0.24 (p=0.0006)**; classifier null +0.03 (p=0.49); era KJU **+0.35**; jackknife
9/9; arms external −0.06 / retrench −0.04 (unchanged); event study τ+3 +0.61 all / +1.08 KJU. The cleaner
lexicon nudged the headline UP and sharpened p by ~10×.

**Streamlining (author: "don't go overboard with LLM robustness, especially nulls").** Dropped the graded
LLM-intensity null table (`tab:si-intensity`, ρ=0.98 with the classifier — redundant); folded to one clause
on the classifier line. Replaced the "LLM-expanded lexicon" measures row with the validated "reform-adjacent"
row. LLM-is-null now stated once. The SI "expanded lexicon (M1)" section reframed as discovery+validation.

**New artifact.** Full canonical lexicon appendix table (`tab:si-lexicon`, EN / McCune–Reischauer / Hangul /
source[hand vs LLM-validated]); romanization in `codebook/romanization.csv` (author to spot-check). Build
clean (main 17pp / SI 12pp, 0 undefined refs).

---

## 2026-06-27 — LLM-LITE: drop the LLM classifier as a discourse measure; formatting pass

**Ruling (author).** The EXAONE-32B classifier robustness arm is "too noisy and not really effective."
Drop it. The LLM is used ONLY for (1) term \emph{discovery} and (2) agent-based term \emph{validation} ---
never as a discourse measure. "LLM measurement is not necessary; set it aside." This makes it an
\emph{LLM-lite} paper whose focus is LLM term-discovery.

**Removed (content):**
- The EXAONE-32B classifier (net) row from the measures table (Table 4 now = 2 co-primary transparent
  measures + the reform-adjacent liberal-lexicon robustness row only).
- The entire main-text "LLM measurement of this genre is fragile" subsection (cross-model κ, council,
  Sonnet spot-check).
- The entire SI "LLM measurement is fragile: validation" section + its three tables
  (model_sensitivity, crossmodel, intermodel_ko) and the council-abstention fact.
- The graded-intensity material was already dropped (2026-06-27 lexicon block).
- `make_tables.py`: deleted the M2 row and the κ-table / council generators; orphaned .tex removed.

**Reframed (kept the productive LLM uses):** Stage 1 LLM article-reading is retained but described as
\emph{term-discovery only} (it flags the LLM-vs-lexicon disagreement set; not a discourse measure). The
register-shift section now rests on term-discovery (not "the classifier share rebounds"). Abstract, intro,
Methods, and Discussion recast: the LLM \emph{proposes} vocabulary and an agent-based protocol validates it;
the auditable lexicon is the measurement instrument. The reform-adjacent tier is presented as a
\emph{deliberately liberal} robustness vocabulary (the author's "liberal approach"). Headline numbers
UNCHANGED (+0.32, etc.).

**Formatting pass (match the TDX / GEI house style; cf. roc-natid-cbc, demo_nat_reconsidered, py_census).**
- Added `\usepackage{float}`; all floats now `[H]`.
- \textbf{Relocated all 10 main-text floats inline}, next to first reference (removed the end-of-paper
  "Figures and tables" gather). Each figure/table now sits in the Results where it is discussed.
- Figures keep the house `\figcap{Title}{Note}` (bold "Figure N:" + italic "Note:"); table captions
  tightened to titles with the note below; the measures-table duplicate note fixed.
- SI: proper title block added, S-numbering for figures too (`\thefigure`), all floats `[H]` ---
  formatted like the main document.
- Build clean: main 16pp / SI 11pp, 0 undefined refs.

---

## 2026-06-28 — Stage 4: the legitimation-text layer + the function-adjudication ruling

**New empirical step (author request):** move from *that* reform discourse follows domestic
marketization (~3 quarters, the Stage-3 headline) to *what* the following discourse is and *what
function it serves*. New module `code/04_legitimation_text/` (01--09): pools the reform-intense
articles (>=2 distinct anchors, net-positive) in the `tau+1..tau+4` window of each of the 9
domestic-reform events; characterizes the text by keyness, KWIC, mechanism profile, functional
register, fastText neighbours/collocations/co-occurrence, and an exploratory topic model. Three case
studies: **A = 7·1 Measures (2002, KJI)**, **B = 5·30/SERMS (2014, KJU)**, **C = 2003 market
legalization (KJI)** (author choice: era balance + mechanism spread). Outputs under
`outputs/legitimation_text/`. Descriptive only --- no new identification beyond Stage 3.

**Keyness circularity defense (method ruling).** Articles are selected on the 58 anchors, so keyness vs
the full corpus just re-discovers anchors (shown as a FOIL: 8/20 top terms anchor-derived). The PRIMARY
reference is reform-intense writing *elsewhere* (outside every event window): anchors net out (4/20), and
the non-anchor *framing* vocabulary surfaces (List A). Light, documented josa/eomi normalization +
dispersion filter (doc-freq) + a heuristic hortative stoplist denoise the eojeol list. Anchor salience is
reported separately. The full unfiltered keyness CSV ships so a reader can re-rank.

**Function adjudication (the substantive ruling; confidence: high on the dual finding).** The author
asked what FUNCTION the post-reform talk serves --- legitimation, or information/technical, or other. A
theory-driven register decomposition (cue-token shares) answers it from content: pooled across the 9
events the talk is **~equal parts ideological legitimation (0.41) and technical/informational codification
(0.42)**, interwoven in the same passages, with **mobilizational exhortation a minor third register
(0.17)**. The journal both *authorizes* the market-like categories (reconciling 번수입/실리/독립채산제 with
socialist principle + leader authority) AND *codifies* them (defining the categories and how to calculate
and apply them). Case variation: the most heterodox/contested departures (7·1 2002 = 0.49 ideological;
markets 2003 = 0.46) drew a more justificatory response; the 2014 enterprise-accounting reform (SERMS =
0.50 technical) a more operational one. Versus baseline reform writing the composition is only mildly
reweighted (lift ~0.88--0.99): the policy event triggers more *volume* of this dual-function talk ~3
quarters later, not a different *kind*.

**Reframing ruling (author choice, 2026-06-28):** broaden the paper's interpretation from "legitimation"
to **"legitimation + codification"** (option 1), rippling to the abstract + Discussion, with mobilization
named as the explicit tertiary/minor register (a characteristic element of NK state-society). The
lead--lag headline ("follows, not signals") is untouched --- whether legitimating or codifying, the talk
is post-hoc. New main-text §4.3 "what the following discourse does"; new SI §S6; Figure (function-register
+ mechanism panels); `tab:cases`; a boxed KWIC exhibit. The dominant anchor in every pool is 실리
(*silli*, "practical benefit").

**LLM use (consistent with the LLM-lite stance):** the agent workflow drafts term/KWIC English glosses +
case narratives + the §4.3 prose; the author validates (glosses flagged `gloss_source=llm`). The numeric
pipeline (pools, keyness, registers, shares) is deterministic and LLM-free.

---

## 2026-07-27 — LEXICON REVISION (co-author expert review): 17 anchors are not reform proper; canonical 58 → 40

**Provenance.** Co-author (Peter Ward) expert review of the 58-anchor canonical lexicon, relayed by the
author 2026-07-27 with instruction to apply and re-estimate. This supersedes the anchor-tier composition
of the 2026-06-27 reconstitution; the validation method and the reform-adjacent tier it created stand.

**The axis.** The flagged terms denote the administrative/institutional machinery of the planned economy
(cost-accounting systems, enterprise forms, funds, procurement and trade plumbing, local-budget and
labor-remuneration institutions). They are **reform-adjacent, not reform**: they name the apparatus reform
operates on, and appear in orthodox usage throughout the corpus. Reform proper remains the vocabulary of
loosening itself (market space, value-law/price language, practical-benefit and earned-income framing,
the named reform umbrellas 우리식경제관리방법 / 사회주의기업책임관리제, devolved rights 계획권/계약권/판매권, etc.).

**RULING (applied to `seed_terms.csv`).**
- **16 anchors → `role=adjacent`** (concept_group KEPT for mechanism traceability): 독립채산제,
  2중독립채산제, 련합기업소, 경영상독자성, 기업소기금 (enterprise_autonomy); 무역체계, 외화
  (trade_decentralization); 수매, 상품화폐관계 (price_marketization); 고정재산재생산, 사회순소득, 지방예산제
  (finance_banking); 로동보수 (incentives_distribution); 지방공업 (other); 분조관리제, 상대적독자성
  (enterprise_autonomy). Note 로동보수 and 지방예산제 reverse two of the three 2026-06-27 LLM-candidate
  promotions; only 생활비 remains an LLM-discovered canonical anchor.
- **유일가격 → `role=marker`, `concept_group=retrench_marker`** (was price_marketization anchor). It is the
  orthodox unitary-price pole that reform escapes, not reform vocabulary; retrenchment list 9 → 10.
- **종자 DROPPED from the lexicon entirely** (row deleted; was `other`/anchor with an unresolved
  TODO(expert) "confirm reform vs slogan use"). The review's reform-adjacent additions list deliberately
  omits it; resolved as slogan use — neither reform nor reform-adjacent.
- Resulting tiers: **canonical anchors 40** (39 hand + 1 LLM-validated), **reform-adjacent 27** (11
  LLM-validated 2026-06-27 + 16 expert-reclassified 2026-07-27), retrench markers 10, external flags 6,
  context_only 1; `seed_terms.csv` 86 rows. M1 (canonical+adjacent) union = 67 terms.

**Anchor composition after:** enterprise_autonomy 9, price_marketization 9, incentives_distribution 10,
finance_banking 4, trade_decentralization 3, other 5.

**Downstream.** Full re-estimation of the density chain (stage-1 keyword scripts), stage 3 (LP, event
study, arms, era, measures M0/M1/M2, VAR/Granger, implied series, vocab split), and stage 4 (pools re-gate
at ≥2 distinct anchors; author-validated glosses merged back by term). Old 58-anchor results preserved in
git history and the revision memo (`docs/lexicon_revision_2026-07-27.md`); not carried as a paper row.

## 2026-09-23 — CORPUS v2 ADOPTED (authors' decision): OCR-filled empty articles + the three missing quarters

**Decision.** The authors adopted corpus v2 as the analysis corpus (`data/corpus/kjyg.parquet`;
v1 archived as `data/corpus/kjyg_v1.parquet`). v2 = v1 + OCR text for 81 of v1's 82 empty
articles (scans supplied 2026-09-23, `data/raw/supplement_2026-09/`) + the missing quarters
1995-4 (OCR, 16 articles), 2019-4 (47) and 2020-3 (37) (PDF text layers, same extractor as the
other 2019-2020 issues). 3,136 articles; 136 of 136 quarters; one empty article remains (2011-3,
리원경; no scan).

**Method (code/01b_ocr/).** Qwen3.6-35B-A3B-FP8 VLM OCR at 300 dpi with per-page context (year,
issue, leaders who can be named, title/author), chosen over dots.mocr, Chandra 2 and
PaddleOCR-VL-1.6 in a 20-page pilot; 89 spelling rules validated against v1 (they change 21 of
15.4M v1 characters); 22 look-alike syllable pairs swapped only where v1 trigram evidence supports
it (0 changes on v1); 297 logged fixes from an in-session Claude Opus review of the 1,314 words
flagged by a trigram screen and disputed by dots.mocr; six fully verified pages. Residual CER
≈0.2% on two random pages. DPRK orthography is never normalized.

**Consequences.** Lexicon, codebook and policy timeline unchanged. `MISSING_QUARTERS` emptied.
LLM labels are not extended (prompt changed since labelling; see CLAUDE.md), and the 82
empty-content auto-`neither` rows are dropped from classifier denominators. All headlines hold and
strengthen slightly (LP h=3 β +0.286→+0.298, p 0.0003→<0.0001; domestic arm +0.384→+0.398); the
"before Kim Jong-un" era row moves p 0.05→0.061. Memo: `docs/corpus_v2_2026-09-23.md`.
`PROMPT_VERSION` unchanged (no label-schema change).

## 2026-09-24 — Section 6.3 re-measured: passage-level coding of rhetorical act (three LLM coders, no human coding)

**Decision (authors).** The cue-word function lexicons of §6.3 are replaced by passage-level coding of
rhetorical act. Every ~4-sentence passage (49,546) is scored on five yes/no questions (justify, define,
prescribe, mobilize, other; `code/05_function_coding/codebook_questions.json`). Three coders: Jev
(TypeSafe System One, primary, all passages), Qwen3.6-35B-A3B-FP8 via vLLM on ALICE (secondary, all
passages), Claude Sonnet in session (1,998 stratified + 1,000 largest Jev–Qwen disagreements). **No human
coding** (author call); validation is inter-coder agreement and adjudication. The coders see only the
shared preamble and questions, never the codebook's example passages. The lexical discourse series and
the timing test do not use these scores. Codebook: `code/05_function_coding/00_codebook.md` (DRAFT for
Peter Ward's sign-off; three boundary questions marked TODO(expert)).

**What informed it.** The cue lexicons were era-confounded and near baseline; per-case claims from them
(2002/2003 more justificatory, 2014 more operational) did not replicate and were dropped.

## 2026-09-24 — Figure/table audit: corrections that change claims

- **External-opening vocabulary:** 라선 as a bare substring matched 올라선/따라선/라선 "spiral". It now
  counts only the zone name (`11_policy_arms.py` PATTERNS; `seed_terms.csv` unchanged). The arm moved from
  −0.07 (p .19) to −0.17 (p .001), negative under every leave-one-term-out. Paper: opening "draws no rise;
  if anything the opening vocabulary falls."
- **Era windows:** before 2012 the positive estimate rests on the July 2002 measures (KJI window −0.18,
  pre-KJU −0.11 without them). Figure 6 retitled; "positive in every era" dropped.
- **Units:** β3 is SD per unit of policy scope (typical measure ≈0.6 SD).
- **Policy series naming:** VAR/Granger and the CCF diagnostic now read `policy_reform_sum`
  (reform-direction only; `policy_intensity_sum` also adds retrenchment). Granger numbers unchanged.
- **Dedupe:** 04, 06, 10, 11 now drop the 2000-2 duplicate like the density series (third-decimal changes).
- **Term discovery:** new source-article gate in `02_validate_terms.py` (reads v1, the corpus it ran on);
  `04_audit_in_source.py` shows all 32 validated terms occur in their source articles.
