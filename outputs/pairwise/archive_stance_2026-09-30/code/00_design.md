# Stage 6 design: pairwise scaling as a check on the lexical measure

Written 2026-09-30, before any coder call. This file fixes the design and the analyses; anything
reported beyond it is labelled exploratory.

## Purpose

The discourse measure is lexical `net_density`: distinct canonical reform anchors minus distinct
retrenchment markers per article, averaged over the quarter. A word count can miss reform argued
in other words and can count words used to reject reform. This stage builds a second measure of the
same construct from model judgments, without any lexicon, and asks whether it agrees with the
count. It is a validity check. It does not replace the lexical measure, and no headline claim
rests on it.

## Construct

Net reform stance, on one axis: how far an article argues for loosening the classical
command-economy template, with defence of re-centralization below neutral. This mirrors
`net_density` (reform minus retrenchment). The question wording (`questions.json`) is condensed
from `codebook/reform_definition.md` §1–3.1:
- the positive indicators (devolved authority, negotiated prices, domestic trade authority,
  material incentives, supply outside the plan)
- the predicate-versus-frame rule
- the hard negatives (centralization as predicate, denial of reform, orthodoxy defence,
  enterprise sciencism)
- the exclusion of external opening, as in the D1 split

It is a domain input awaiting Peter Ward's sign-off.

## Design

Unit and text:
- **Unit:** the article, 3,134 of them (duplicate title dropped, one empty body dropped).
- **What the coder sees:** title and body; long bodies are cut at 8,000 characters, which affects
  348 articles. Never the year, issue or author.

Pairs (seed 20260930), following the DiGiuseppe & Flynn design as replicated with Jev:
- each article draws 8 random distinct opponents from the whole corpus
- unordered duplicates dropped: 25,038 pairs, median 16 comparisons per article, minimum 9
- random orientation, and a connected graph

Held-out and repeat pairs:
- 10% of pairs (2,504) are held out as test pairs, the textscale validation split, taken by pair
- 500 pairs are asked of Jev twice

Coders:
- **Jev** (`jev-1.13.0`, primary): every pair in both orders, plus the retest; 50,576 requests.
  Each request asks a Choice (first / second / equal) and a Noul.
- **Qwen3.6-35B-A3B-FP8** (secondary, offline vLLM on ALICE, thinking off): every pair in its
  random order, plus the reversed order for the test pairs; 27,542 prompts. The answer is 1 or 2,
  read from first-token logprobs.
- The lexicon was built with EXAONE (term discovery) and Claude-family agents (validation). Neither
  coder here was involved.

## Outcome and model

- **Jev primary outcome:** per request, `y = p_first / (p_first + p_second)`, the Choice with the
  tie mass renormalized away.
- **Jev alternatives:** the Noul probability, and hard wins with ties split at random, each tie
  drawn separately.
- **Qwen:** `y = P("1") / (P("1") + P("2"))` from the top-20 logprobs.
- **Model:** Bradley–Terry on soft outcomes, `logit P(first wins) = θ_first − θ_second`.
  - Each (pair, order) response is one observation, so the two orders cancel position bias.
  - Ridge penalty λ chosen by Laplace marginal likelihood on the grid 2^-8..2^8.
  - Laplace standard errors.
  - This is a port of `fit_bt_fast` in jev-replication-2026/scripts/paper_lib.R.
- **Retest rows** enter only the retest check.

## Pre-specified analyses

1. **Agreement with the lexicon** (primary; each coder separately):
   a. Pearson r between the quarterly article-weighted mean θ and `net_density`, over the 136
      quarters, in levels and within era (each series demeaned by era: KIS ≤1994, KJI 1995–2011,
      KJU ≥2012).
   b. Spearman ρ between article θ and the article net count (distinct anchors − markers), overall
      and within era. The same ρ after partialling log article length and era out of both, since
      the distinct-anchor count rises with length.
   c. Mean θ by the Stage 1 EXAONE label (reform / neither / retrench), on the articles it labelled.
   Agreement is judged against a reliability benchmark, not a threshold: the correlation between
   the two coders' own quarterly series.
2. **Timing.** The headline h=3 local projection (same policy series, controls and HAC as
   `15_robustness.py`) with the standardized quarterly θ series as outcome, for each coder.
   - Score uncertainty is carried by 20 draws of θ from N(θ̂, se²), combined with Rubin's rules.
   - Also h=0..8, for the figure.
   - Reported as whether the timing result holds under an independent measure.
3. **Quality of the scale:**
   - **Held-out prediction:** fit on train pairs; predict each test pair's pooled judgment (mean
     over the orders asked, in id1 orientation). Report accuracy with an Agresti–Coull 95% CI and
     the integrated calibration index (ICI; textscale's definition: pool as P(favoured wins),
     smooth the observed outcome on it, mean absolute gap to the diagonal over 0.50–0.99; lowess in
     place of mgcv). Also cross-coder: Jev's train fit predicting Qwen's test judgments, and the
     reverse.
   - **Position:**
     - bias b = mean(p_first,fwd + p_first,rev − 1)/2
     - winner flip rate between orders
     - first-slot pick rate
     - (Jev on all pairs; Qwen on the test pairs)
   - **Transitivity:** the share of fully observed triangles (all three pairs compared) whose pooled
     winners are not a 3-cycle.
   - **Retest (Jev):** same-winner rate and mean |Δy| on the 500 repeated pairs.
   - **Between coders:** Jev–Qwen correlation of θ (article) and of the quarterly series.
   - **Budget:** refit on random subsets of pairs (1/8, 1/4, 1/2; 5 draws each) and correlate the
     quarterly series with the full fit.
   - **Order and variant:** θ from fwd-only and rev-only fits, and from the Noul and hard-win
     variants, correlated with the main θ.
4. **Length.** A BT fit with a length term, `θ_first − θ_second + γ·(log len_first − log len_second)`.
   Report γ with its se, and the correlation of θ with and without the term. Report the
   within-era correlation of θ with log length.

### Clarifications after the first Jev fit (2026-09-30, before any comparison with the lexicon)

- **ICI (item 3).** Textscale smooths *hard* winners because its annotations are hard answers.
  These judgments are graded probabilities, so the ICI that measures calibration smooths the
  graded pooled judgment on the prediction. The hard-winner version is also reported, for
  comparison with textscale.
- **The length term (item 4).** Length is constant within an article, so γ is identified only
  through the ridge prior on θ. It measures how score and length go together across articles; it
  is not a within-article test of a preference for longer text. The design has no within-article
  length variation.

### Exploratory, added after the pre-specified Jev results (2026-09-30)

The Jev quarterly series agreed weakly with `net_density`, and the h=3 projection on it was null.
Two follow-ups were added to see whether the pre-specified construct (a quarterly *mean* of net
stance) hides agreement. They are labelled exploratory everywhere they are reported.
- **Tail shares.** The quarterly share of articles in the pro-reform tail of each scale (top
  decile, top quintile), and in the bottom decile. This is closer to what the lexical count
  measures.
- **The Stage 1 series.** The same projection on the Stage 1 EXAONE label series (net reform
  share), the other model-judgment reading of the corpus, alongside the reform-only lexical
  density.

## What would count against the lexicon

A quarterly correlation well below the two coders' own agreement, or a timing test that fails
under both coders, would mean the word count and the model judgments measure different things.
Both results are reported whatever they show.
