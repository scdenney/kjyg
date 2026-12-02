# What counts as "reform language" in *Kyŏngje Yŏngu* — Stage 1/7 v1 Baseline Definition

> **HISTORICAL RECORD (June 2026; superseded for lexical scoring on 2026-07-27):** This file
> records the initial broad construct that seeded Stage 1 and Stage 7 (`question.json`, v1). On
> 2026-07-27 (`DECISIONS.md`), expert review narrowed the canonical lexicon to 40 reform anchors and
> 10 retrenchment markers (moving 16 planned-economy management terms to `adjacent`), which also
> defines Stage 7 `question_v2.json`.
>
> **Original header (June 2026):** This definition was synthesized by reading
> the conceptual categories already used in `codebook/sources/` (the three expert .docx
> files). It is a starting point for Stage-1 labeling, **not** a finished construct.
> Every `TODO(expert)` marks a decision only the domain expert should make.
>
> Sources read to draft this:
> - `codebook/sources/경제연구 Reformist Content 1986-1990.docx`
> - `codebook/sources/경제연구 Reformist Content 1990s.docx`
> - `codebook/sources/경제연구 Reformist Article list.docx`

## 1. The construct

**Reform language** is text in which a *Kyŏngje Yŏngu* article advocates, justifies, or
normalizes a *loosening of the classical command-economy template* — i.e. some movement of
real economic authority, pricing, trade, or material reward **away from purely centralized,
plan-administered allocation and toward decentralized, results-driven, or
market-mediated mechanisms** — while still framed inside DPRK socialist ideology.

The unit of analysis for Stage 1 is the **article** (one row of `kjyg.parquet`). An article
is coded `reform` if it contains a non-trivial passage doing the above, even if the rest of
the article is conventional. **RESOLVED → article-level "any-presence," judged on the BODY not
the title:** reform content is routinely smuggled into the body under an orthodox title (*Yang
2009 @ pp.14–15* — a 1988 paper titled "가격의 일원화…" argues for de facto market pricing). The
classifier must therefore see the **whole article**. The primary label is **three-valued**:
`reform` / `retrench` / `neither` (see §3). See [`CODEBOOK_RESOLUTION.md`](./CODEBOOK_RESOLUTION.md).

The construct is **substantive, not lexical**: the same word can be reform or non-reform
depending on what it licenses. The 1990s source doc already makes this distinction — e.g.
`합의가격` (negotiated price) is coded reform because pricing authority devolves to the
producer-buyer relationship, whereas `유일가격` (unitary state price) appears as the baseline
it departs *from*.

## 2. Positive indicators (presence of reform language)

An article tends toward `reform` when it does one or more of the following. The categories
mirror the headers used in the source docs and become the Stage-1 subtypes (see
`codebook/codebook.md`).

1. **Devolution of enterprise authority.** Granting firms (or 련합기업소 / sub-firms)
   independent planning, contracting, sales, fund-disposal, or management-and-use rights;
   reducing the state to setting only aggregate targets. Cues: `독립채산제`, `경영상독자성`,
   `계획권`, `계약권`, `판매권`, `기업소기금`, `자체충당금`, `련합기업소`.
   *Source anchor:* 유시영 1987-1; 최원철 1989-4; 한철만 1989-3; 권용남 1990-2.

2. **Decentralized / negotiated price-setting.** Prices formed by producer-buyer agreement,
   by supply and demand, or by the law of value rather than by a single administered price.
   Cues: `합의가격`, `수요와공급`, `가치법칙`, `직매점`, `가격공간`.
   *Source anchor:* 리동구 1988-2; 전숙영 1990-4; 리동현 1995-2.

3. **Trade decentralization — DOMESTIC devolution of trade authority (who decides), NOT external
   opening.** Letting producing ministries, provinces, or firms conduct foreign trade *directly*
   instead of only through 대외경제위원회; unit-level export/import planning; retained foreign
   currency. This is reform because a *domestic* actor gains decision authority (a sibling of
   enterprise autonomy). Cues: `새로운무역체계`, `무역체계`, `무역회사`, `수출입계획`. *Source anchor:*
   리신효 1992-4. **Not this indicator:** external opening — inbound foreign capital / SEZ / 경제개발구
   / 합영·합작 — which is **off the core reform axis** and tracked as the orthogonal `external_opening`
   flag (Ward heuristics #6/#7; Yang pp.54–55). Bare `외화`/`대외무역` are routine ops, not devolution.

4. **Material incentives & results-based distribution.** Tying firm or worker outcomes to
   earned income, practical benefit, or distribution-by-work as a *management reform*
   rationale. Cues: `번수입`, `실리`, `경제적실리`, `사회주의분배원칙`, `창의창발성`.
   *Source anchor:* article-list titles 2002–2004.

5. **Production / supply outside the plan.** Mobilizing idle labor, by-products, sidelines,
   cooperative or household forms, procurement, or farmers'-market channels to meet demand
   the plan does not. Cues: `부업반`, `가내편의봉사`, `협동식당`, `수매`, `농민시장`,
   `지방공업`. *Source anchor:* 전숙영 1990-4; 장정현 1991-3.

6. **Financial / monetary instruments of decentralization.** Enterprise self-financing,
   state income levies and their "rational mobilization," monetary regulation, fixed-asset
   reproduction financing. Cues: `국가기업리득금`, `자금원천`, `통화조절`, `고정재산재생산`.
   *Source anchor:* article-list titles 2003–2006.

> **Framing note (RESOLVED — the predicate-vs-frame rule).** In *Kyŏngje Yŏngu*, reform is
> almost never named as "reform"; it is presented as *improving socialist economic management*
> (`경제관리개선`), as "our own" (`우리 식의`) form, or under central guidance
> (`국가의 중앙집권적지도밑에`). The "under central guidance" wrapper is **non-disqualifying when it
> merely FRAMES a real market/autonomy claim** — *Yang @ pp.50–51*: "계획경제를 기본으로 한다는
> 전제가 붙어 … 반감되기는 했지만 … 시장을 포함한 경제공간들을 활용한다는 것을 공식적으로 이야기한다는
> 것 자체는 엄청난 변화." It is **DISQUALIFYING (→ `retrench`) when centralization is the main
> PREDICATE** — Ward's verified hard negative (chat 2025-05-19): "당의 령도와 국가의 중앙집권적인
> 지도밑에 모든 경제기관, 기업소들 … 한결같이 움직인다…" (→ *"Let freedom reign in SOEs everywhere!"*).
> **Test:** is the Party-guidance phrase a subordinate frame around a devolution claim (→ `reform`),
> or the main assertion that authority flows top-down (→ `retrench`)? *TODO(expert): finalize the
> exact prompt wording of this test.*
>
> **Yang's diagnostic phrase-pair (verified).** `과도적성격` ("transitional character of socialist
> society," used to justify change) → **reform** stance; `본성적요구` / `공산주의적성격` /
> `본질적특성` → **anti-reform** (*Yang @ pp.22–23*).

## 3. Negative / out-of-scope indicators (NOT reform language)

Code `not_reform` when the article is dominated by, and does not also advance, any positive
indicator above:

- **Ideological / loyalty / leader content only** — 김일성·김정일·김정은 eulogy, 주체/선군
  exegesis, 령도/혁명 framing with no allocative change.
- **Pure re-affirmation of central planning** — defending 계획의 일원화/세부화, the unitary
  price system, or 사회주의원칙 *against* devolution. (Reform-adjacent vocabulary can appear
  here defensively — this is the hard-negative case; see `labeled_examples.jsonl`
  `TODO_neg002`.)
- **Mobilization / self-reliance exhortation** — 자력갱생, 속도전, 증산 campaigns that demand
  more output without changing *who decides* or *how prices/rewards form*.
- **General macro description or methodology** — statistics-method articles, accounting
  identities, or descriptive reporting with no normative push toward decentralization.
- **Retrenchment advocacy** — text arguing to *re-centralize*, tighten markets, or reverse a
  prior loosening. **RESOLVED → its own label `retrench`** (the primary label is three-valued:
  `reform`/`retrench`/`neither`), so the Stage-3 discourse series mirrors the policy timeline's
  `direction` column. Yang treats property (`사회주의적소유`) as a *permanent retrenchment domain*
  that uses reform vocabulary only to attack it (*Yang @ p.37*); R&W: omission/silencing is itself
  data (*R&W @ p.274*). Anti-reform anchors are in `seed_terms.csv` (`retrench_marker`).

### 3.1 Hard negatives (calibration — articles that LOOK reformist but are not)

1. **Centralization predicate** — dense enterprise vocabulary but the claim is unified top-down
   movement under 당의 령도/중앙집권적 지도. *Verified exemplar seeded in `labeled_examples.jsonl`
   (`neg_centralization_hardneg`).*
2. **Denial-of-reform** — names 개혁/개방/분권화/자유화 only to reject it: "새로운 무역체계 … 결코
   무역의 자유화나 지방분권화를 의미하는 것이 아니며" (*Yang @ pp.17–18*).
3. **Property / orthodoxy defense** — defends 사회주의적소유 / 공산주의적성격 as inherent requirement
   (*Yang @ pp.22–23, p.37*).
4. **"Enterprise sciencism"** — using *technology* to fix industrial problems, not management
   delegation. Ward's explicit false-positive warning (chat 2026-04-23). Do not let the model
   conflate tech-upgrade language with autonomy.

## 4. Boundary cases for the expert to rule on

- TODO(expert): Is a *theoretical/abstract* discussion of the law of value (가치법칙) reform,
  or only when tied to actual price devolution?
- **SEZ / 경제개발구 / 합영·합작 — SPLIT OUT of core domestic reform (RESOLVED, D1).** External opening
  (inbound foreign capital, SEZs, joint ventures, 라선·개성) is **off the core reform axis** and tracked
  as the orthogonal `external_opening` flag; `trade_decentralization` keeps only domestic devolution of
  trade authority (who-decides). Ward #6/#7 and Yang (pp.54–55) target external opening, not the
  리신효-type domestic devolution. Empirically ~70–75% of "trade" content is external/routine and cleanly
  excludable; the residual domestic-devolution signal is what the subtype retains. *(Residual: ~2–8% of
  articles entangle both — a province gaining direct foreign-trade rights — routed to
  `trade_decentralization` because the devolution claim is present; flagged for Ward in `DECISIONS.md`.)*
- **Subtype = MULTI-LABEL (RESOLVED).** The journal's domains move independently (*Yang @ pp.37–55*);
  Ward's design is two-step (classify governance, then score autonomy, chat 2025-05-19). Keep
  outputs discrete but allow several subtypes per article.
- **Agriculture is a SECTOR flag, not a subtype (RESOLVED, D2).** Farm devolution (포전담당책임제 /
  분조관리제 — work-team responsibility, output retention) is coded `enterprise_autonomy` with an
  orthogonal `sector=agriculture` flag (포전담당책임제 appears in only 2/3,036 articles — too sparse for
  its own subtype). Pure crop-science / yield-campaign articles get neither (the agricultural parallel
  to the "enterprise sciencism" hard negative, §3.1 #4).
- **2009–2012 is genuinely empty (RESOLVED, ground-truth).** Ward checked each year: no reformist
  content in *Kyŏngje Yŏngu* 2009–2012, resuming ~2014 (chat 2026-04-23/06-02). This is real, not
  unflagged — and it means 6·28 (2012) likely has *no contemporaneous* reform discourse. The
  lead/lag analysis should expect this gap.

## 5. How this feeds the pipeline

- **Stage 1 (LLM classification):** Section 2/3 become the instruction body of the classifier
  prompt; the EXAONE model gets the definition + indicators + few-shot examples from
  `labeled_examples.jsonl`. See `codebook/README.md` for the prompt-assembly workflow.
- **Stage 2 (fastText):** `codebook/seed_terms.csv` provides the seed vocabulary per
  `concept_group`; this definition explains *why* those terms cluster as reform.
- **Stage 3 (time series):** the article-level `reform` labels aggregate to a quarterly series
  tested against `codebook/policy_timeline.csv`.
