# Reform-discourse taxonomy (codebook) — DRAFT

> **STATUS: DRAFT for the domain expert.** Subtypes, definitions, and cue terms below are
> derived from the English conceptual headers and Korean excerpts in `codebook/sources/`.
> Example titles are real titles from those source docs (not invented). `TODO(expert)` marks
> every place needing a domain decision.
>
> Companion files: `reform_definition.md` (the binary construct), `seed_terms.csv`
> (machine-readable cue lexicon), `labeled_examples.jsonl` (few-shot positives).

## How to use this taxonomy

> **Resolved from the domain-expert materials** (Ward chat + Yang Mun-su 2009). See
> [`CODEBOOK_RESOLUTION.md`](./CODEBOOK_RESOLUTION.md) for the full evidence and citations.

- **Primary Stage-1 label is THREE-VALUED: `reform` / `retrench` / `neither`.** Retrenchment
  (anti-reform / re-centralizing discourse) is its own class, not folded into `not_reform` —
  it is a distinct register (Gosplan-style central allocation; defense of 사회주의적소유) and it
  lets the Stage-3 discourse series mirror the `direction` column in `policy_timeline.csv`.
  *(Yang @ p.37; Ward chat 2022-01-11; R&W @ p.274.)*
- **Subtypes are MULTI-LABEL** (an article may carry more than one). The journal's economic
  domains move in different directions at different times, so a single dominant subtype loses
  signal. *(Yang @ pp.37–55; Ward's two-step "classify then score" design, chat 2025-05-19.)*
- **Code on article-level "any-presence," from the BODY not the title** — reform content is
  routinely smuggled into the body under an orthodox title, so the LLM must see the whole
  article. *(Yang @ pp.14–15.)*
- The subtype IDs are the canonical strings used across `seed_terms.csv`, `labeled_examples.jsonl`,
  and the classifier output schema — **do not rename them** without updating those files.

Canonical subtype IDs: `enterprise_autonomy`, `trade_decentralization`, `price_marketization`,
`incentives_distribution`, `finance_banking`, `other`.

> **Taxonomy decisions — RESOLVED by adversarial review** (see [`DECISIONS.md`](./DECISIONS.md)):
> 1. **`trade_decentralization` stays a reform subtype but is redefined to DOMESTIC devolution only**
>    (a domestic actor gains foreign-trade decision/contract/disposal authority — the 리신효 1992-4
>    "who-decides" type). **External opening** (SEZ / 경제개발구 / 합영·합작 / inbound foreign capital /
>    라선·개성) comes OFF the core reform axis into a separate orthogonal **`external_opening` flag** —
>    Ward #6/#7 and Yang (pp.54–55) target *external opening*, not domestic devolution (**D1**).
> 2. **Markers are lexicon-only.** `retrench_marker` / `ambiguous_marker` are `seed_terms.csv`
>    `concept_group`s feeding Stage-2 + keyword priors; they are **never** Stage-1 subtypes and never
>    aggregated into the subtype series. `retrench` is the PRIMARY three-valued label. **No `agriculture`
>    subtype** (포전담당책임제 appears in 2/3,036 articles): farm devolution → `enterprise_autonomy` +
>    an orthogonal **sector** flag aligned to `policy_timeline.csv` `category=agriculture` (**D2**).
>
> The six canonical reform-subtype IDs are unchanged. `external_opening` is a separate orthogonal flag,
> **not** a 7th reform subtype.

---

## 1. `enterprise_autonomy` — Enterprise-level autonomy in planning and operations

**Definition.** Devolution of real decision authority to the firm or 련합기업소: independent
cost accounting and the bundle of rights that comes with it (planning, contracting, sales,
disposal of enterprise funds, management-and-use of assigned means of production), and the
reorganization of the state→firm relationship so the state sets aggregate targets while firms
"walk on their own feet."

**Korean cue terms.** 독립채산제, 2중독립채산제, 련합기업소, 경영상독자성, 경영권, 계획권,
계약권, 판매권, 기업소기금, 자체충당금, 관리리용권, 사회주의기업책임관리제 *(later term —
TODO(expert) verify in corpus)*.

**Example titles (from sources).**
- 「련합기업소는 우리 식의 새로운 기업소조직형태」 — 유시영, <경제연구> 1987-1.
- 「대안의 사업체계를 철저히 관철하고 독립채산제를 바로 실시하는것은 기업관리개선의 기본담보」 — 최원철, 1989-4.

---

## 2. `trade_decentralization` — Trade decentralization (DOMESTIC devolution only)

**Definition (D1-revised).** Devolution of foreign-trade DECISION authority from the central
대외경제위원회 to *domestic* actors — producing ministries, provinces, or firms: unit-level
export/import planning, sectoral/provincial trading companies operated by domestic producers, and
retained foreign-currency earnings. **Code on the WHO-DECIDES test:** reform = a domestic actor
gains the right to conduct/contract/dispose of trade (structurally identical to enterprise autonomy).
This is **NOT** external opening — foreign capital coming *in* (SEZ / 경제개발구 / 합영·합작 /
inbound investment / 라선·개성) is tracked separately as the orthogonal **`external_opening`** flag,
OFF the core reform axis (Ward #6/#7; Yang pp.54–55). See [`DECISIONS.md`](./DECISIONS.md) D1.

**Korean cue terms.** 새로운무역체계, 무역체계, 무역회사, 수출입계획. *(`외화` and `대외무역` are
dropped from the bare cue list — bare 외화/외화벌이 is routine foreign-trade ops, not devolution;
they count only with a unit-level retained-earnings/decision-authority claim.)* External-opening cues
(합영, 합작, 경제개발구, 경제특구, 외국투자, 라선) live under `external_opening`, not here.

**Example titles (from sources).**
- 「새로운 무역체계의 본질적특징과 그 우월성」 — 리신효, <경제연구> 1992-4.

---

## 3. `price_marketization` — Decentralized / negotiated price-setting

**Definition.** Movement away from the single administered price (`유일가격`) toward prices set
by producer-buyer agreement, by supply and demand, or by the law of value — including the
retail and procurement channels (직매점, 수매, 농민시장) where such prices form.

**Korean cue terms.** 합의가격, 수요와공급, 가치법칙, 유일가격 *(as the contrast baseline;
in `seed_terms.csv` it sits in the retrenchment marker list since the 2026-07-27 revision)*,
가격공간, 직매점, 수매 *(reform-adjacent tier since 2026-07-27)*, 농민시장.

**Example titles (from sources).**
- 「가격의 일원화와 그 실현에서 나서는 몇가지 문제」 — 리동구, <경제연구> 1988-2.
- 「상업기업소에서의 원료기지조성과 그 중요특성」 — 리동현, <경제연구> 1995-2.

---

## 4. `incentives_distribution` — Material incentives & results-based distribution

**Definition.** Tying enterprise or worker outcomes to *earned income* and *practical
benefit* rather than plan fulfillment alone; invoking distribution-by-work and worker
initiative as the rationale for management reform. This is the dominant register of the
post-2002 (7·1-era) article list.

**Korean cue terms.** 번수입, 실리, 경제적실리, 사회주의분배원칙, 창의창발성, 적극성.

**Example titles (from sources).**
- 「공장, 기업소에서 번수입의 본질과 그 분배에서 나서는 원칙적요구」 — <경제연구> 2002.
- 「기업소경영활동에서 번수입을 늘이기 위한 방도」 — <경제연구> 2003.

---

## 5. `finance_banking` — Financial / monetary instruments of decentralization

**Definition.** Enterprise self-financing and the financial plumbing of decentralization:
state enterprise income levies and their "rational mobilization," monetary/currency
regulation, financing of fixed-asset reproduction, and enterprise reserve funds viewed as a
finance problem.

**Korean cue terms.** 국가기업리득금 (변형: 국가기업리익금 — TODO(expert) confirm form),
자금원천, 통화조절, 고정재산재생산, 기업소기금 *(overlaps with §1; code by emphasis)*.

**Example titles (from sources).**
- 「국가기업리득금과 그 합리적동원에서 제기되는 몇가지 문제」 — <경제연구> 2004.
- 「현시기 나라의 통화조절분야에서 제기되는 몇가지 원칙적문제에 대하여」 — <경제연구> 2006.

---

## 6. `other` — Other reform-adjacent forms (non-plan / cooperative / local)

**Definition.** Reform-relevant forms that do not fit the five core groups: mobilizing idle
labor, by-products, sidelines, cooperative or household service forms, and locally-resourced
industry to meet demand outside the central plan. Use as a catch-all; if a residual pattern
recurs, promote it to its own subtype (TODO(expert)).

**Korean cue terms.** 협동식당, 가내편의봉사, 부업반, 지방공업, 가내반, 경제관리개선 *(umbrella
phrase)*.

**Example titles (from sources).**
- 「협동식당의 본질적특징과 그 역할」 — 장정현, <경제연구> 1991-3.
- 「가내편의봉사의 본질적특성」 — 전숙영, <경제연구> 1990-4.

---

## Taxonomy questions — RESOLVED (see [`DECISIONS.md`](./DECISIONS.md))

- ✅ **External opening** (SEZ / 경제개발구 / 합영) → a separate orthogonal `external_opening` flag,
  OFF the core reform axis; `trade_decentralization` keeps only DOMESTIC devolution (**D1**).
- ✅ **Retrenchment** → its own value of the PRIMARY three-valued label (`reform`/`retrench`/`neither`);
  anti-reform anchors are `retrench_marker` lexicon rows, never a subtype (**D2**, **D3**).
- ✅ **Multi-label** subtype coding (an article may carry several), on article-level any-presence (**D2**).
- ✅ **Post-2011 vocabulary** extended in `seed_terms.csv` (사회주의기업책임관리제 present; 포전담당책임제 /
  분조관리제 → `enterprise_autonomy`). The 2009–2012 reform-discourse trough is **genuinely empty**
  (Ward checked each year), not a gap to fill.

**Remaining for the expert (genuine residuals, see `DECISIONS.md` "Residual sign-offs"):** the ~2–8%
articles where a province gains direct *foreign*-trade rights (entangled domestic-devolution × external);
whether to revisit an agriculture subtype if Stage-2 surfaces a distinct farm-devolution cluster.
