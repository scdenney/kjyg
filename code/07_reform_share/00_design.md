# Stage 7 design: the share of reform passages, an independent timing check

Written 2026-09-30, before any coder call. This file fixes the design and the analyses; anything
reported beyond it is labelled exploratory.

## Why this stage

The paper's timing result rests on one measurement: the lexical count of reform anchors. Stage 6
(pairwise comparison) validated that count article by article. Its quarterly series is a weak
instrument for the timing test, for three reasons:
- **No zero.** A Bradley–Terry scale has no zero, so the 55% of articles with no reform content
  still spread out on whatever else the model ranks them by.
- **Near-ties.** Near-ties between two non-reform articles enter the fit.
- **Standardization.** The extra variance shrinks a coefficient measured in SD units.

The timing test needs a measure of *how much* reform discussion each quarter carries, with a true
zero. This stage builds one without any lexicon: each passage is asked whether it discusses
domestic economic-management reform, and an article's score is the share of its passages that do.

## Construct

The same construct as Stage 6 v2 and the paper: discussion of reform in domestic economic
management, whatever its tone.
- **Counts:** passages that describe, explain, define, justify or instruct how to apply measures
  moving authority, price-setting, trade decisions or reward away from central plan
  administration, including in the journal's framing (경제관리개선, 우리 식, under central
  guidance).
- **Excluded:**
  - leader and ideology content
  - campaigns
  - method
  - science-and-technology fixes
  - criticism of capitalist economies
  - rejection of reform or defence of planning against it
  - external opening
- **The question** (`question.json`, contract `kjyg-reformshare-v1`) is a domain input awaiting
  Peter Ward's sign-off.

## Design

Passages:
- The Stage 5 passages (`data/processed/function/passages.parquet`): 49,546 passages of about four
  sentences, covering every article in full (3,133 articles; the duplicate title and the empty body
  are dropped as everywhere).
- Each coder sees the article title, the previous passage (context only) and the passage. Never
  the year, issue or author.

Coders:
- **Jev** (`jev-1.13.0`, primary): one Noul question per passage; the outcome is P(yes).
- **Qwen3.6-35B-A3B-FP8** (secondary, offline vLLM on ALICE, thinking off): the same question, with
  P(yes) from the answer token's logprobs, as in Stage 5.

## Measures

- **Primary.** The article score is the mean P(yes) over its passages: the share of the article
  that discusses reform, with a true zero. The quarterly series is the article-weighted mean, as for
  `net_density`.
- **Secondary.** The pooled quarterly share: the sum of P(yes) over the quarter's passages divided
  by its passage count. This is the analogue of the paper's pooled intensity measure.

## Pre-specified analyses

1. **Agreement with the lexicon.** For each coder:
   - article Spearman ρ with the distinct reform-anchor count and with the net count, overall and
     within era
   - quarterly r with `reform_density` and `net_density`, in levels and within era
   - mean share by Stage 1 label

   The benchmark is the two coders' own agreement: passage r, article ρ, quarterly r.
2. **Timing (the point of the stage).** The paper's local projection, with the same policy series,
   controls and HAC, on the standardized quarterly share, for each coder and both measures:
   - β_h for h = 0..8, with HAC p
   - randomization p from 1,000 random placements of the observed policy values (reused across
     horizons), one- and two-sided
   - Holm over the nine horizons
   - the reverse projection (policy at t+h on the share at t, h = 0..4), reported as its minimum p,
     as in `10_outcome_measures.py`

   The paper's claim is a rise at h=3 within the pre-specified window h = 1..4, with no
   anticipation. The share series supports it if β₃ > 0 with one-sided randomization p < 0.05 and
   the reverse projection shows nothing. It does not if β₃ is near zero or negative.
3. **Length.** The within-era correlation of the article share with log length.

## Additions after the first Jev results (2026-09-30)

These were specified after the Jev share series showed no h=3 rise (β₃ = +0.01), and are labelled
as post hoc wherever reported.

- **A third coder.** Gemma 4 12B (Google), via Ollama on ai2 (RTX 4090), gets the identical Qwen
  prompt, with P(yes) from first-token logprobs. It is a third model family, so a Jev-specific
  reading can be told apart from a general one.
- **Supporting analyses** (`04_decompose.py`), which ask what the lexical post-measure rise is made
  of:
  1. **Event by event.** For each of the eight event quarters, each series at τ+3 minus its era
     mean (SD units), for the lexical series and each coder's share.
  2. **Margins.** The h=3 projection on the share of articles carrying any anchor (extensive) and on
     the mean anchor count among them (intensive). The coder analogues are the share of articles
     with a passage rated above 0.5, and the expected number of reform passages per article.
  3. **Vocabulary in and out of reform discussion (passage level).**
     - A passage is *anchor-bearing* if it contains a canonical anchor (same substring rule as the
       lexicon, on the passage text).
     - Post-measure windows are τ = 1..4 after the eight event quarters. Baseline is quarters
       outside every [−4, +8] window, as in Stage 5.
     - **Compared, within era:** (i) the share of passages that are anchor-bearing; (ii) the mean
       coder P(reform) among anchor-bearing passages; (iii) the share of passages that are
       anchor-bearing but judged not to discuss reform (P < 0.5).
     - **Interpretation.** If the post-measure lexical rise is vocabulary adopted outside reform
       discussion, (i) and (iii) rise while (ii) falls.
  4. **Anchors.** Which anchors account for the τ+3 rise after 2002-3 and 2014-2 (per-anchor
     change in article presence), descriptive.

## Additions of 2026-10-01 (post hoc)

Specified after `timing.csv` had been read at every horizon: the three share series fall at h=0 and
h=4 and rise at h=5 (+0.33 / +0.35 / +0.37), none of which the pre-specified analysis above
anticipated. `05_horizons.py` applies to the shares the diagnostics the paper applies to the lexical
series' own h=6 coefficient (`code/03_timeseries/15_robustness.py`), and adds tests that do not
depend on a single horizon. Everything it produces is labelled post hoc wherever reported.

1. **Jackknife.** Drop each of the nine measures in turn, h = 0, 3, 4, 5.
2. **Cluster.** The 2001–2003 measures and all others entered together at h = 3, 4, 5; their
   difference; the projection with the cluster dropped.
3. **Later measures as controls** at h=5 (policy led 2, 3 and 5 quarters).
4. **Largest rise and fall over the horizons.** Randomization p for the largest (smallest) HAC t over
   h=0..8 and over h=1..4, from the same 1,000 placements.
5. **Averages over stretches of quarters.** The projection on the series averaged over h=1..4,
   h=5..8 and h=1..8.
6. **Count minus share.** The projection on the difference of the standardized count and each
   standardized share at h=3, h=5 and over the h=1..4 average: whether the two measures respond
   differently.
7. **Event by event, τ = −4..8**, and article-level means by event-time window against baseline.

The h=5 jackknife, cluster split, lead controls and averages were re-implemented blind from this
specification on 2026-10-01 and agree with `horizons.csv` and `timing.csv` to machine precision. The
reading of the results was cross-checked blind by two independent readers
(`docs/rewrite_2026-10-01/reconcile.md`).

## Additions of 2026-10-01, joint test (post hoc)

Specified after both peaks had been seen: the count at h=3 and the share of reform passages at
h=5. The authors examined all nine horizons from the start and predicted none of them, so the
paper treats every horizon alike and no longer uses the h=1..4 window for inference. The joint
test asks how often random timing of the measures produces, in both measures at once, a rise after
a measure that is larger than any rise before it. `06_joint.py`:

- Forward HAC t-statistics t_h, h=0..8, from the paper's projection; lead t-statistics u_k,
  k=1..4, from the pre-trend specification of `code/03_timeseries/15_robustness.py`.
- R = max over h=1..8 of t_h; B = max over k=1..4 of u_k.
- J_after = min(R_count, R_share); J_order = min(R_count − B_count, R_share − B_share).
- Share = the mean of the three coders' standardized shares (primary); each coder also reported.
- p from the 1,000 random placements of `03_estimate.py` and the 135 circular shifts.

## Reading the results

All results are reported for both coders, whatever they show. If the two coders disagree on
timing, that is reported as disagreement, not resolved by choosing one.

## Additions of 2026-11-11: second version of the question, checked against human coding

Written before any call with the new question.

**Why.** Peter Ward returned 179 of the 240 Stage 9 passages (`data/human_coding/`). Weighted to the
corpus, he reads 2.8% of passages as discussing reform; the three model coders read 4 to 10%. Of the
passages the paper calls reform passages (mean probability at least 0.5), he agrees on 37%. He never
says yes where all three models clearly say no (0 of 57). The passages the models accept and he
rejects are about independent accounting, combined enterprises, enterprise funds, pay scales and
bonuses, distribution according to work and local budgets, with nothing said about units gaining
discretion. That is the line his 2026-07-27 lexicon ruling drew (`codebook/DECISIONS.md`: the
standing institutions of the planned economy are reform-adjacent, not reform). The v1 question was
condensed from `codebook/reform_definition.md`, which predates that ruling and lists those
institutions as cues, so the question and the lexicon measured different constructs.

**The question** (`question_v2.json`, contract `kjyg-reformshare-v2`) keeps v1's construct, prompt
shape and exclusions and adds the ruling: a passage counts only if it states or presupposes that
discretion over plans, contracts, sales, funds, pay or prices moves to the unit, that prices are
agreed or follow supply and demand, or that activity outside the plan is permitted. It names no
Korean term that v1 did not name, and it says nothing about practical benefit, so that the share's
response after a measure is not decided by the wording. A domain input awaiting Peter Ward's
sign-off.

**Coders.** Qwen3.6-35B-A3B-FP8 and Gemma 4 12B, both through vLLM on ALICE
(`alice/jobs/reform_share_v2_vllm.slurm`), all 49,546 passages. Gemma's v1 run went through Ollama
on ai2; the job re-codes the 240 sampled passages under v1 with both models so that the change of
backend can be told apart from the change of question. Jev is not re-run (paid service; the two
open models can be re-run by anyone).

**Check against the human coding** (`code/09_human_validation/02_score.py`). For each coder and
each version of the question, on the hand-coded passages weighted to the corpus by cell: the reform
share against the human share, precision and recall at 0.5, Cohen's kappa, and the AUC of the
probability.
- The 179 passages coded by 2026-11-11 are the development set: his comments were read before v2
  was written.
- The 61 passages not yet coded (items 80 and 181 to 240) are the held-out set. v2 is not revised
  after this note without saying so here.

**Rule.** v2 replaces v1 as the paper's passage reading if, for both coders, kappa and precision
rise and the weighted share moves toward the human share. If not, v1 stays and the paper reports
the gap. Either way the timing and content scripts (`03_estimate.py` to `07_dependence.py`, Stage
8) are re-run unchanged on the v2 scores and reported beside v1.

**Outcome (2026-11-11, job 5534633).** Qwen3.6 coded all 49,546 passages under v2 in 1 h 20 min.
Gemma 4 did not run: the cluster's shared vLLM environment cannot load the model, and nothing may be
installed into it. The design named two coders; one ran, and no second v2 coder was substituted.

Re-coding the 240 sampled passages under v1 reproduced the stored September probabilities (r 0.99;
4 of 240 answers changed sides), so the harness is the same.

Against the 179 hand-coded passages, weighted to the corpus (`outputs/human_validation/agreement.csv`):

| Qwen3.6 | Share at 0.5 | Precision | Recall | Kappa | AUC |
|---|---|---|---|---|---|
| v1 | 8.4% | 0.31 | 0.93 | 0.44 | 0.97 |
| v2 | 1.4% | 0.50 | 0.24 | 0.32 | 0.92 |

The human share is 2.8%. Precision rises and the share moves toward the human share, but it falls
below it, and recall and kappa fall. **By the rule above v2 does not replace v1.** The narrower
question removes passages the coder accepts along with passages he rejects: it still accepts bare
independent accounting and passages that condemn revisionism, and it rejects passages he accepts
on an implied grant of discretion (bonuses paid from savings, incentives set by the sub-work team,
taxes on activity outside the plan). His line is not one this wording, or this model, reproduces.

Timing under v2 (`08_second_version.py`, `outputs/reform_share/v2/timing.csv`): no first-year rise
(largest first-year t -0.48, randomization p 0.975; beta_3 -0.06) and a rise at h=5 (+0.47,
Newey-West p 0.001; two-year randomization p 0.082, 0.088 under shifts). That is the first
version's pattern, so the check on the count does not depend on where the question draws the line.

The paper keeps v1 as its passage reading and reports the human check and v2 in SI Section S7.
The 61 passages still to be coded remain a held-out check of both versions.

## Additions of 2026-11-11 (afternoon): a third reading, with the human coder's worked examples

Written before any call for this reading.

**Why.** Steven decided that the content analysis should rest on passages the human coder would
accept, and that the 61 passages still uncoded will not be coded: the 179 are the human sample.
Rewording the question did not reproduce his line (v2, above), and no recombination of the
existing probabilities does either (leave-one-out logistic models on the three v1 coders and v2
reach kappa 0.28 to 0.38 against 0.46 for the v1 mean). What the question cannot say in a sentence
may still be shown: the model can be given passages he coded, with his answer and his reason.

**Design** (`code/09_human_validation/03_fewshot_sets.py`).
- The question is the first version, unchanged: it is the question he answered.
- The 179 coded passages are split into three folds, stratified by his answer and by band. Example
  set k holds 24 passages drawn only from the other two folds: 12 he accepted and 12 he rejected,
  nine of those from the bands where the models said yes or were unsure and three from the
  clearly-no band. Each example shows the title, the passage, his answer and his comment.
- A coded passage is judged with the set built without its fold, so its own answer is never in its
  prompt. Every statistic against the human coding uses these out-of-fold answers only.
- An uncoded passage is judged with all three sets, and its probability is their mean.
- Coder: Qwen3.6-35B-A3B-FP8 through vLLM on ALICE, answer-token probabilities as before
  (`alice/jobs/reform_share_v3_fewshot.slurm`).
- Only passages the first version's coders did not all clearly reject are re-read: the uncertain and
  clearly-yes bands, 4,446 passages. The clearly-no band (45,100 passages) is taken as no, because
  he rejected all 57 of its sampled passages; its 80 sampled passages are re-read as a check.

**Rule.** This reading defines the reform passages of the content analysis (Stage 8) if its
out-of-fold precision and recall against the human coding, weighted to the corpus at the 0.5 cut,
are both at least 0.60 (on the answers he marked sure or fairly sure; see the amendment below). If either is lower, the content analysis keeps the first version with its
stated caveat, and the SI reports this reading as a second attempt that did not reach his line.
Whatever the outcome, its timing test is reported beside the other two readings.

**Amended the same afternoon, before any answer from this reading had been seen.** The coder marked
each answer as a guess (24 passages), fairly sure (29) or sure (126). The first job (5535073) drew
its examples without regard to that and was cancelled while the model was loading; its output was
not read. Two changes:
- Examples are never guesses. Answers marked sure are taken first, then fairly sure; in the event 71
  of the 72 examples are marked sure. Folds are stratified by sureness as well.
- The rule is applied to the 155 answers he marked sure or fairly sure, because a model cannot be
  asked to reproduce a guess. The figures for all 179 answers and for the 126 sure ones are
  reported beside it.

For reference, the first version on the same subsets (mean of three coders): precision 0.37, recall
0.67 on all 179; 0.33 and 0.87 on the 155; 0.34 and 0.91 on the 126. The models find nearly every
passage he is sure discusses reform, and he accepts about a third of what they accept.

**Limits known in advance.** One human coder, 38 passages accepted: the out-of-fold figures have
wide intervals, which are reported. One model coder. The examples come from the same sample that
checks them, which cross-fitting handles for the coded passages but which means the reading as a
whole is fitted to this coder.

**Outcome of the third reading (2026-11-11, job 5535080, 55 min).** All 4,526 target passages were
coded under each of the three example sets. The sets agree on which side of 0.5 a passage falls for
81 to 89% of passages (correlations 0.81 to 0.88). One of the 80 sampled clearly-no passages is
accepted. The reading accepts 2,995 passages, 6.0% of the corpus; 2,058 are also reform passages of
the first version.

Out of fold, weighted to the corpus (`outputs/human_validation/agreement.csv`):

| Qwen3.6 | Answers | Precision | Recall | Kappa |
|---|---|---|---|---|
| first version, no examples | all 179 | 0.31 | 0.93 | 0.44 |
| with worked examples | all 179 | 0.42 | 0.84 | 0.54 |
| with worked examples | sure or fairly sure, 155 (the rule) | 0.36 | 0.96 | 0.51 |
| with worked examples | sure, 126 | 0.37 | 1.00 | 0.53 |

**The rule is not met** (precision 0.36 against 0.60). The examples make the model more selective
and give the highest kappa of any reading, but it still accepts more than two passages for each one
he accepts. The first version stays the definition of the reform passages.

Timing (`v3/timing.csv`): no first-year rise (randomization p 0.916, 0.949 under shifts); beta_5
+0.31 (Newey-West p 0.012), two-year p 0.315.

**What the content analysis does instead.** No model reading draws his line, so the description of
content is checked against his answers directly (`code/08_reform_content/03_readings.py`): the
themes of the two narrower readings, and his answers theme by theme for the 81 hand-coded passages
inside the first version's set. He accepts most sampled passages on enterprise funds (9 of 16) and
prices (4 of 6) and few on pay according to work (3 of 19), the leaders' instructions (1 of 8), farm
accounting (2 of 9) and combined enterprises (0 of 5). The paper reports this beside the themes.
