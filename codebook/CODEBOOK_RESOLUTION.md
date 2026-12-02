# Codebook resolution — evidence from the domain-expert materials

This document answers the open codebook questions using the supplementary materials the domain
expert provided: the WhatsApp work archive with **Peter Ward** (2018–2026), the recent 2025–2026
chat, **Yang Mun-su (양문수) 2009, "북한 문헌, 어떻게 읽을 것인가: 『경제연구』의 사례"** (the published
manual for reading exactly this journal), and **Rosenfeld & Wallace, "Information Politics and
Propaganda in Authoritarian Societies"** (theory). Citations are `source @ location`. The
load-bearing chat and Yang passages below were **verified verbatim** against the sources.

> The two anchors throughout: **Ward effectively co-designed the classifier in the chat** (a
> 9-point heuristic + a two-step scheme + verbatim hard negatives, Apr 2025–Jun 2026), and these
> converge with **Yang's published method**. Where both agree, a decision is recommended; where
> only one speaks, it is flagged for the expert.

---

## Q1 — Coding rules

**(a) Multi-label subtypes + a separate primary label.** Two-stage labeling: a primary article-level
class, plus a multi-label set of the concept subtypes (an article may carry more than one). Yang
organizes the journal into independent concept-domains (소유, 통화, 이윤, 가격, plan–market,
대외무역/자력갱생) that move in *different directions at different times* (*Yang @ pp.37–55*), which
argues against one dominant label per article. Ward's own design is two-step — a binary topic filter
plus a graded reform score (*chat @ 2025-05-19, "classify them as to whether they are about the
governance of 공장/농장/기업소 … Then … score … the relative emphasis placed on enterprise-level
autonomy, and managerial discretion"*). Denney: *"i think classify is better — more discrete"* — so
keep the **outputs discrete** (subtype labels), but allow multiple per article.

**(b) Article-level "any-presence," code on the BODY not the title.** Reform content is routinely
smuggled into the body under an orthodox title (*Yang @ pp.14–15*: a 1988 paper titled "가격의
일원화…" argues for de facto market pricing). → Code `reform` if a non-trivial reform passage appears
anywhere; **the LLM must see the whole article**, not title/abstract (Denney already prefers whole
articles).

**(c) Retrenchment is its own label.** Make the primary variable **three-valued: `reform` /
`retrench` / `neither`.** There is a distinct anti-reform / re-centralizing register — "plan from
the achieved level" (달성된 수준에서 계획화), Gosplan/Gosnab central allocation (*chat @ 2022-01-11*) —
and Yang treats property (소유) as a *permanent active retrenchment domain* that uses reform
vocabulary only to attack it (*Yang @ p.37*). Rosenfeld & Wallace: what is **omitted/silenced is
itself data** (*R&W @ p.274*). A `retrench` vs `neither` split lets the Stage-3 discourse series
mirror the `direction` column in `policy_timeline.csv`.

**(d) The "under the Party's central guidance" (당의 령도밑에) wrapper — the SUBJECT of the
centralization verb decides it.** Yang and Ward appear to conflict; the reconciliation is the
rule to adopt:
- *Non-disqualifying when the wrapper merely **frames** a real devolution/market-utilization claim* —
  Yang: "계획경제를 기본으로 한다는 전제가 붙어 … 반감되기는 했지만 … 시장을 포함한 경제공간들을 활용한다는
  것을 공식적으로 이야기한다는 것 자체는 엄청난 변화" (*Yang @ pp.50–51*).
- *Disqualifying (and a `retrench` signal) when **centralization is the main predicate** — i.e., the
  claim is that everything moves "한결같이" as one under central direction* — Ward's verified hard
  negative: "당의 령도와 국가의 중앙집권적인 지도밑에 모든 경제기관, 기업소들과 … 생산자들이 한결같이
  움직인다…" → Ward (sarcastic): *"Let freedom reign in SOEs everywhere!"* (*chat @ 2025-05-19*).
- **Test for the prompt:** is the Party-guidance phrase a *subordinate frame* around a market/autonomy
  claim (→ still `reform`), or the *main assertion* that authority flows top-down (→ `retrench`)?

*Needs expert sign-off:* the precise prompt wording for "main predicate vs subordinate frame";
whether `retrench` is a third value or a parallel flag (three-valued recommended).

---

## Q2 — Negative examples / hard negatives

**Pure non-reform** = doctrinal repetition + leader citation + appeals to "사회주의경제의 본성적 요구"
with no prescriptive-control tension and no transitional-character justification (*Yang @ p.8*:
"…한 목소리 … 원론적인 설명 … 비슷비슷한 이야기들이 지속적으로 반복"). Matches R&W's "domination/eulogy"
propaganda class — stiltedness *signals regime strength*, not persuasion (*R&W @ p.265*).

**Diagnostic phrase-pair (Yang, verified):** "사회주의 사회의 **과도적 성격**" (transitional character) as
justification = **reform**; "**공산주의적 성격 / 본성적 요구 / 본질적 특성**" = **anti-reform** (*Yang @
pp.22–23*).

**Four hard-negative templates** (use to find real examples in the corpus):
1. **Centralization hard-negative** — dense enterprise vocabulary (경제관리/기업소/생산자) but the
   predicate is unified top-down movement under 당의 령도/중앙집권적 지도. *Verbatim exemplar in hand:
   chat @ 2025-05-19 (now seeded as a labeled negative).*
2. **Denial-of-reform** — names 개혁/개방/분권화/자유화 only to reject it: "새로운 무역체계 … 결코 무역의
   자유화나 지방분권화를 의미하는 것이 아니며" (*Yang @ pp.17–18*).
3. **Property-defense / orthodoxy** — defends 사회주의적소유 / 공산주의적 성격 as inherent requirement
   (*Yang @ p.37, pp.22–23*).
4. **"Enterprise sciencism"** — uses technology to fix industrial problems (not management
   delegation); Ward's explicit false-positive warning (*chat @ 2026-04-23: "enterprise sciencism
   (using tech to fix industrial problems)" vs "enterprise management delegation"*).

---

## Q3 — Policy timeline

**Existing 17 events are sound.** Strengthen and annotate rather than overhaul:
- **2002-07 7·1 measures = the watershed.** Yang: plan–market combination becomes discussable, 번수입
  /사회순소득 performance indicators adopted after 7·1 (*Yang @ p.22 fn.36, pp.40, 48*).
- **2009–2012 reform-discourse TROUGH (key empirical finding).** Ward, reading the journal directly:
  reformist content present 2002–2008, then **nothing reformist 2009, 2010, 2011, 2012** (each
  checked), resuming ~2014 (*chat-recent @ 2026-04-23: "This is 2002~11. You'll see there's nothing
  for 2009 to 2011" / "Checked 2012, nothing. The bumper harvest will likely begin in 2014"*). This
  brackets the 2009 화폐개혁 failure. **Consequence for the lead/lag test:** 6·28 (2012, coded reform)
  likely has *no contemporaneous reform discourse* in 경제연구 — expect this, it is not a coding error.

**⚠ Circularity guard (methodological).** Yang-derived *discourse* turns (1999 실리주의 / anti-profit
articles vanish; 2003–2008 선군 emphasis; 2007 사회순소득지표) are **discourse signals, not policy
decrees.** They are kept OUT of `policy_timeline.csv` and recorded separately in
`discourse_milestones.csv` — putting journal-derived dates into the policy series would make the
lead/lag test circular. Use them only to *validate* the Stage-1 series, never as the policy series.

**Caveat for the timeline notes:** discourse signals that authorities *recognize* a problem, not that
they *enacted* a fix (*Yang @ p.33: "해결방안을 제대로 실천·실행하는지는 별개의 문제"*); and R&W's
**ratcheting** — once success is claimed, walking it back is costly, so discourse may persist/lag
after a policy reverses (*R&W @ pp.266–267*).

*Needs sign-off:* exact decree dates already flagged TODO; whether 2016/2019/2020 marginal events
are in scope; journal suspension date (Yang says 1968–1985; Ward said 1967 — use Yang's 1968).

---

## Q4 — Post-2011 (and lineage) vocabulary

Added to `seed_terms.csv` (reform-positive) and a new `retrench_marker` group (anti-reform anchors);
each row carries its evidence in `notes`. Highlights:

- **Reform-positive:** 우리식경제관리방법, 포전담당책임제, 분조관리제, 시장공간, 경제적공간, 사회순소득,
  실리주의, 상표, 가격의 능동적 조절, 상품화폐관계, 가치법칙, 물질적자극, 상대적독자성, 계획외생산유통,
  번수입지표, and **과도적성격** (Yang's #1 reform marker).
- **Retrench markers (new):** 당의 령도, 중앙집권적지도, 계획의 일원화·세부화, 달성된 수준에서 계획화,
  본성적요구, 공산주의적성격, 국방공업우선, 선군경제건설로선.
- **Ambiguous / period-sensitive:** 기업전략 (anti-reform early, reform later — *chat @ 2026-04-23*);
  예비, 사회주의적소유 (context-dependent, high false-positive — flagged).

*Needs sign-off:* approve adding `retrench_marker` / `ambiguous_marker` to the closed concept-group
set; confirm inclusion of the high-false-positive terms.

---

## Q5 — Reform definition & design

- **Read the journal as SIGNALING / elite-coordination, not literal policy or eulogy.** Ward: *"We
  use 경제연구 to demonstrate that NK uses propaganda to signal to core constituencies about policy
  change"* (*chat @ 2025-04-17*). R&W: well-framed propaganda can move audiences toward
  previously-rejected policies (the warrant for discourse *preceding* policy, *R&W @ p.268*); an
  internal policy journal fits the elite-coordination/cohesion reading (*R&W @ pp.267, 269, 274*).
- **Reform = market-oriented enterprise autonomy / managerial discretion** (price-setting, labor
  allocation, contracting), diagnosed by the **price mechanism** and **source of value** (*chat @
  2022-04-25*). Ward's heuristics #1/#2/#9 (enterprise management, innovation, pricing = relaxation)
  vs #3/#4 (party guidance, 인민대중 = central control).
- **⚠ Trade / foreign-capital tension — the biggest unresolved conflict.** Ward's heuristics #6/#7:
  *"discussion of foreign investment is unrelated to central control of the domestic economy"* and
  *"an interest in capitalist methods abroad is also unrelated to it"* (*chat @ 2025-04-22,
  verified*). Yang treats 대외무역/자력갱생 as a *separate domain* with its own trajectory (*Yang @
  pp.54–55*). **Both point to splitting external-opening (SEZ / 경제개발구 / 합영·합작) OUT of the core
  domestic-reform construct** — which **overrides the current draft**, where `trade_decentralization`
  is a core reform subtype. *This is flagged in `codebook.md`/`reform_definition.md` as
  TODO(expert) — Ward's explicit yes is needed before changing the taxonomy.*
- **Design validated.** Three parallel arms (LDA / LDA+LLM / LLM-only; *chat @ 2025-05-16*),
  whole-article hand-labeled few-shots (~25, spanning eras; *chat @ 2025-05-19*). Yang independently
  models the same method (theme frequency/timing + close reading; *Yang @ p.25*).
- **Periodization is mandatory** (same term flips valence across eras; provide few-shots from
  1986–90, 1990s, 2002–11, 2010s). Construct should claim to measure **discourse**, not realized
  institutional change (Ward is skeptical of the institutionalization thesis; *chat @ 2021-11-08*).

---

## Solid vs. needs expert sign-off

**Solid (Ward + Yang, or Ward + theory) — applied to the codebook:** retrenchment as its own label;
multi-label subtypes; any-presence over dominant-theme; the predicate-vs-frame wrapper rule; the four
hard-negative templates; the 2009–2012 reform trough; 7·1 as watershed; the signaling/coordination
framing; period-sensitive coding; the Q4 vocabulary; the circularity guard on discourse-derived dates.

**Needs Ward's explicit sign-off (flagged TODO in the files):**
1. **Exclude/demote foreign trade + 합영·합작 from the core domestic-reform construct** (his heuristic
   #6/#7 vs the current draft) — the most consequential decision.
2. Approving new concept-group IDs (`retrench_marker`, possibly `agriculture`).
3. High-false-positive terms (예비, 기업전략, 사회주의적소유).
4. Exact undated policy events; in-scope window for 2016–2020 marginal events; the 1968 suspension date.
5. The exact prompt operationalization of "main predicate vs subordinate frame."
