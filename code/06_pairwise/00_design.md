# Stage 6 design: pairwise scaling as a check on the lexical measure

Version 2, written 2026-09-30 before any call under this question. This file fixes the design and
the analyses; anything reported beyond it is labelled exploratory.

## Purpose

The paper measures how much the journal discusses domestic economic-management reform: "how much
reform vocabulary the journal prints each quarter" (Methods), as evidence for its policy-information
argument that the journal "describes and explains policy changes in technical detail". The measure
is a transparent count: distinct canonical reform anchors per article, minus distinct retrenchment
markers, averaged over the quarter. The paper uses language models "to discover and validate terms,
never to measure discourse".

This stage is a convergent-validity check on that count. A model reads two articles and says which
contains more reform discussion. A Bradley–Terry fit turns about 25,000 such judgments into a score
per article. The check asks two things:
1. Where the count says an article carries more reform, does a reader agree?
2. Where the count says a quarter carries more reform discussion, does the judged content agree?

It is not a rival measure. The timing test on the pairwise series is at most a robustness row.

## History

Version 1 (same day) asked about net reform *stance* ("argues more for loosening"). That construct
is not the paper's, so the run was replaced; it is archived with its results in
`outputs/pairwise/archive_stance_2026-09-30/`. The pairs, coders, fitter and diagnostics carry over
unchanged. The question and the primary analyses changed.

## Construct and question

- **The construct:** the amount of an article's content that is about reform in domestic economic
  management. That is, measures moving authority, price-setting, trade decisions or reward away
  from central plan administration, whether the content describes, explains, defines, justifies or
  instructs, whatever its tone.
- **The scope** follows `codebook/reform_definition.md` §1–3.1. Content in the journal's framing
  (경제관리개선, 우리 식, under central guidance) counts.
- **Excluded:**
  - leader and ideology content
  - campaigns
  - method
  - science-and-technology fixes ("enterprise sciencism")
  - criticism of capitalist economies
  - rejection of reform or defence of planning against it
  - external opening (the D1 split, tested as its own arm in the paper)
- **The instruction** is to judge how much of each article is about these measures, not length or
  word frequency. `questions.json` (contract `kjyg-pairwise-v2`) is a domain input awaiting Peter
  Ward's sign-off.

## Design (unchanged from v1)

Unit and text:
- **Unit:** the article, 3,134 of them.
- **What the coder sees:** title and body; bodies are cut at 8,000 characters, which affects 348
  articles. Never the year, issue or author.

Pairs (seed 20260930):
- each article draws 8 random opponents from the whole corpus
- 25,038 unique pairs, median 16 comparisons per article, random orientation, connected graph

Held-out and repeat pairs:
- 10% of pairs (2,504) are held out for validation
- 500 pairs are asked of Jev twice

Coders:
- **Jev** (`jev-1.13.0`, primary): every pair in both orders, plus the retest. Each request asks a
  Choice (first / second / equal) and a Noul.
- **Qwen3.6-35B-A3B-FP8** (secondary, offline vLLM on ALICE, thinking off): every pair in its
  random order, plus both orders on the test pairs. The answer is 1 or 2, read from first-token
  logprobs.
- The lexicon was built with EXAONE and Claude-family agents; neither coder was involved.

Outcomes:
- **Jev:** `y = p_first / (p_first + p_second)`; alternatives are the Noul and hard wins.
- **Qwen:** `y = P("1") / (P("1") + P("2"))`.

Fit:
- BT on soft outcomes, one observation per response.
- Ridge λ by Laplace marginal likelihood on 2^-8..2^8, with Laplace standard errors.
- A port of `fit_bt_fast` (jev-replication-2026/scripts/paper_lib.R).

## Pre-specified analyses

1. **Articles (primary; the lexicon scores articles).** Spearman ρ between the article score and:
   - the distinct reform-anchor count
   - the net count (anchors − markers)

   Each overall, within era, and after partialling log length and era out of both ranks. Also the
   mean score by Stage 1 EXAONE label (reform / neither / retrench).
2. **Quarters (primary).** Pearson r between the quarterly article-weighted mean score and:
   - the reform-only lexical density (`quarterly_series.reform_density`)
   - the headline `net_density`

   Each in levels and within era, the comparison the timing test makes. The benchmark is the two
   coders' own quarterly correlation.
3. **The lexicon's known weak spot.**
   - **The group:** articles whose title names a capitalist or bourgeois target (자본주의,
     제국주의, 부르죠아) and that carry at least one reform anchor. The lexicon counts their
     anchors, but the construct excludes criticism of capitalist economies.
   - **Reported:** how many there are, their median score percentile among all anchor-carrying
     articles, and how far `net_density` moves if they are dropped.
4. **Timing (secondary, a robustness row).**
   - The headline h=3 local projection (same policy series, controls and HAC as
     `15_robustness.py`) on the standardized quarterly score, for each coder.
   - Score uncertainty is carried by 20 draws of θ, combined with Rubin's rules.
   - Also h=0..8, for the figure.
5. **Quality of the scale:**
   - **Held-out prediction:** fit on train pairs and predict each test pair's pooled judgment.
     Report accuracy with an Agresti–Coull CI. The ICI is computed against the graded judgment,
     with textscale's hard-winner ICI alongside. Also cross-coder prediction.
   - **Position:** bias b, winner flip rate, first-slot share.
   - **Consistency:** transitive triangles, and the Jev retest.
   - **Between coders:** Jev–Qwen correlation at the article and quarter level.
   - **Budget:** refits on 1/8, 1/4 and 1/2 of the pairs.
   - **Variants:** fwd-only, rev-only, Noul and hard-win scores against the main score.
6. **Length.**
   - A BT fit with a length term. Length is constant within an article, so γ is identified only
     through the ridge prior; it is the association of score with length across articles, not a
     within-article test of a length preference.
   - Also the within-era correlation of the score, and of the anchor count, with log length.

## Exploratory, added after the pre-specified Jev results (2026-09-30)

- **The observation.** The Jev scale runs high in 1987–1994, where the anchor count runs low.
- **Why that may be.** The co-author review of 2026-07-27 moved 16 terms naming planned-economy
  machinery (독립채산제 and others) from the anchors to a reform-adjacent tier. The pairwise
  question draws no such line.
- **The check.** The agreement statistics were recomputed against a count of anchors plus the
  reform-adjacent tier, with the projection on that count for reference. This is labelled
  exploratory wherever it is reported.

## Scope of this stage (2026-09-30, after the Jev results)

The pairwise scale serves as validation of the lexicon at the article level, with quarterly
agreement reported descriptively. Its quarterly series is not used as a test of the timing claim,
for three reasons:
- **No zero.** A BT scale has no zero, so the 55% of articles with no reform content spread out on
  whatever else the model ranks them by.
- **Near-ties.** Renormalizing the tie mass away (the pre-specified outcome) turns near-ties
  between two non-reform articles into preferences. Counting ties as half a win (variant
  `tiehalf`) raises within-era quarterly agreement with reform density from 0.44 to 0.51.
- **Standardization.** The extra variance shrinks a coefficient measured in SD units.

The local projection on it is still computed (`lp.csv`) and reported in the memo. The independent
timing check is Stage 7 (`code/07_reform_share/`): the share of each article's passages that
discuss reform, a measure with a true zero.

## Reading the results

- **Agreement.** Close agreement at both levels, near the two coders' own agreement, supports the
  count as a measure of reform discussion.
- **Article-level only.** Agreement on articles but not on quarters would mean the count identifies
  reform articles but its quarterly averages track something else.
- **Weak spot.** Section 3 says how much of any gap is the lexicon counting market words used in
  critique.

All results are reported whatever they show.
