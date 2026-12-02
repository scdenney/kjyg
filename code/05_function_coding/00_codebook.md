# Rhetorical-function codebook for *Kyŏngje Yŏngu* passages — DRAFT v0.1 (2026-09-23)

> **STATUS: draft for co-author sign-off (Peter Ward) before the codebook is frozen.** Categories,
> definitions and examples are built from the project's existing domain inputs:
> `codebook/reform_definition.md` (frame-vs-predicate rule, Yang's diagnostic pair, hard negatives),
> `codebook/labeled_examples.jsonl`, the co-author's excerpt notes in `codebook/sources/*.docx`,
> the 2026-07-27 lexicon review (`codebook/DECISIONS.md`), and the draft theory section
> (`paper/Draft intro, theory and case information.docx`, "Propaganda as policy information
> transmission"). Once frozen, the hash of this file and of `codebook_questions.json` is recorded in
> every coding run.

## 1. What is being coded

The **unit** is a passage of about four sentences (`data/processed/function/passages.parquet`). The
question is not *whether* the passage is about reform (that is the lexicon's job) but **what the
passage is doing**: the rhetorical act it performs. The typology follows the paper's own claim that
a regime mouthpiece "articulate[s] the details and underlying logic of government policy, not only
to justify it … but also to enhance public understanding … and to aid with effective
implementation":

| code | act | the paper's term |
|---|---|---|
| `justify` | supplies a warrant for a practice, category, or departure | legitimation |
| `define` | fixes what a category means or how a mechanism works | policy narrative / explanation |
| `prescribe` | states operational rules, procedures, responsibilities | implementation guidance |
| `mobilize` | exhorts effort, speed, or commitment | mobilization |
| `other` | reports, narrates, or describes without doing the above | — |

Coding is **multi-label**: a passage can justify and prescribe at once. Each code is answered as its
own yes/no question with a probability. `other` is answered too (it is not the complement of the
rest), so that a passage doing nothing rhetorical is positively identified.

Two rules apply to every code.
- **Judge the predicate, not the vocabulary.** 사회주의, 당의 령도, 실리 and the like occur in every
  function. What matters is what the sentence asserts (the frame-vs-predicate rule of
  `reform_definition.md` §2).
- **Leader quotations are coded by what the quoted sentence does.** 《…》 preceded by
  교시하시였다/지적하시였다/말씀하시였다 is a *warrant* (→ `justify`) when the author uses it to license a
  claim; but if the quoted sentence itself defines (…이다) or instructs (…하여야 합니다), it also carries
  that code. Do not let `justify` swallow every quotation.

## 2. The codes

### `justify` — supplies a warrant
**Definition.** The passage gives a reason why a practice, category, or change is legitimate,
necessary, correct, or superior.
**Includes.** (a) *Warrant by authority*: a leader's instruction or Party line invoked to license
the claim. (b) *Warrant by doctrine / reconciliation*: the practice is shown to accord with socialist
principle, collectivism, or 주체; the "under central guidance" wrapper placed around a devolution
claim (국가의 중앙집권적지도밑에 … 자체로) is this move. (c) *Warrant by necessity or superiority*:
현실발전의 요구, 과도적성격 (Yang pp. 22–23), 우월성, …때문이다 / 그러므로 reasoning that concludes a
practice is right. (d) *Justification by denial*: "…결코 무역의 자유화나 지방분권화를 의미하는것이
아니며" (Yang pp. 17–18), pre-empting an objection.
**Excludes.** A bare description of the mechanism with no evaluative conclusion (→ `define`); an
instruction without a reason (→ `prescribe`); praise of the leader with no practice being licensed
(→ `other`); affirmation of central control as the main predicate with no departure being defended
(Ward's hard negative; → `other`).
**Positive examples.** 리동현 1995-2: "…수확물의 원가요소들이 현저히 다르기때문이다. … 그러므로 …
값을 옳게 정해주는것이 중요한 문제로 나선다" (reasoning to a conclusion). 권용남 1990-2: "련합기업소에
준 권한이 계획성의 원칙에 기초하고있다는것이며…" (reconciliation). 유시영 1987-1: "…현실발전의 요구에 맞게
생산자들의 책임성, 혁명적열의와 창의창발성을 더욱 높이 발양시킬수 있게 한다" (necessity/superiority).
**Negative examples.** `neg_centralization_hardneg` ("당의 령도와 국가의 중앙집권적인 지도밑에 … 한결같이
움직인다는것은 … 하나와 같이 움직인다는것을 말한다"): defines central control, defends no departure →
`define`/`other`, not `justify`. `neg_eulogy_2014_1`: eulogy → `other`.

### `define` — fixes meaning or explains a mechanism
**Definition.** The passage states what a category, institution, or indicator is, what its features
are, or how a mechanism operates, in expository terms.
**Includes.** Definitional frames (X는/란 …이다, …을 말한다, …을 의미한다, …의 본질은 …데 있다,
중요특징은 …); enumeration of rights, components, or steps; worked calculations and the meaning of
indicators (번수입, 국가기업리득금, 자체충당금 …); explanation of how inputs, funds, or prices are
formed. Defining the *machinery* of the planned economy (독립채산제, 기업소기금, 지방예산제: the
2026-07-27 "reform-adjacent" axis) is `define`, whatever one thinks of the machinery.
**Excludes.** A definition immediately turned into an instruction (add `prescribe`); a definition
whose point is that the thing is correct or superior (add `justify`); narrative of events.
**Positive examples.** 유시영 1987-1: "련합기업소는 계획단위, 생산단위, 집행단위로서 … 기업소조직형태이다.
… 계획을 자체로 세울수 있는 권한, … 계약을 맺고 경제거래를 자립적으로 할수 있는 권한 … 이 주어졌다."
리신효 1992-4: "새로운 무역체계의 중요특징은 생산자들이 대외무역을 직접 하게 하는 … 데 있다. … 라는것을
의미한다." 장정현 1991-3: how 협동식당 obtain inputs through 수매 and 농민시장 outside the plan.
`kju_serms_2016_3`: "사회주의기업책임관리제는 … 기업관리방법이다."
**Negative examples.** "기업소번수입공간을 옳게 리용하는것은 기업소경영활동을 개선하기 위한 중요방도이다"
alone is a claim of importance (→ `justify`), not a definition; "…년 …월 …에서 …이 채택되였다" is a report
(→ `other`).

### `prescribe` — states what must be done
**Definition.** The passage lays down rules, procedures, allocations of authority or responsibility,
or conditions that actors must observe.
**Includes.** Deontic sentences with procedural content (…하여야 한다, …해야 할것이다, …하여서는
안된다, …을 원칙으로 한다, …에 따라 …하도록 한다); specification of who decides, who pays, in what
order, at what rate; leader quotations whose quoted sentence is an instruction (…하여야 합니다).
**Excludes.** General exhortation without an operational object ("힘있게 다그쳐나가야 한다"; →
`mobilize`); a stated requirement whose sentence is really an argument for the practice ("…은
중요한 요구이다" with reasons; → `justify`).
**Positive examples.** 한철만 1989-3: "련합기업소와 아래 기업소들이 다같이 경영상 독자성을 실현할수
있도록 경영권을 행사하여 경영업무를 수행하게 해야 할것이다. … 아래 기업소는 시키는 일이나 하게 하여서는
안된다." 장정현 1991-3: "협동식당의 운영에서는 원자재도 자체로 보장하는것이 원칙으로 된다." 리동현 1995-2:
"…단위별로 편향없이 수확물의 값을 옳게 정해주는것이 중요한 문제로 나선다" (borderline: prescribe + justify).
**Negative examples.** "인민경제 모든 부문에서 최고생산수준을 결정적으로 돌파할데 대하여 중요하게 강조하였다"
(→ `mobilize`/`other`).

### `mobilize` — exhorts
**Definition.** The passage calls on actors to intensify effort, speed, loyalty, or struggle, without
specifying an operational rule.
**Includes.** 힘있게/힘차게 다그쳐(나가야), 박차를 가하여, 총력을 집중, 투쟁, 떨쳐나서, 결정적전환, campaign
and speed language (속도전, 증산), appeals to revolutionary zeal (혁명적열의) as the thing to raise.
**Excludes.** An instruction with an operational object (→ `prescribe`); an argument that effort
matters because of a principle (→ `justify`).
**Positive example.** `retrench_plan_2009_1`: "…생산정상화와 현대화를 밀접히 결합시켜 힘있게 밀고나감으로써
… 최고생산수준을 결정적으로 돌파할데 대하여…"
**Negative example.** "창의창발성을 더욱 높이 발양시킬수 있게 한다" as a *consequence* of a granted right
is `justify` (superiority), not `mobilize`.

### `other` — none of the above
**Definition.** The passage reports, narrates, describes conditions or history, praises, or states
facts and figures without warranting, defining, prescribing, or exhorting.
**Includes.** Chronicle of measures and dates; statistics; descriptions of foreign practice
(`neg_technical_2014_1`); eulogy and commemoration (`neg_eulogy_2014_1`); section headings and
transitions.
**Excludes.** Anything that carries one of the four acts, even in one sentence of the four.

## 3. Boundary decisions (for the co-author)

- TODO(expert): A leader quotation that both licenses and instructs — code both `justify` and
  `prescribe` (current rule), or `justify` only?
- TODO(expert): "…은 중요한 요구이다 / 필수적요구이다" without a stated reason: `justify` (assertion of
  necessity) or `prescribe`? Current rule: `justify` when the sentence asserts necessity or
  importance, `prescribe` only when an operational object is specified.
- TODO(expert): Retrenchment passages (defence of 계획의 일원화, 사회주의적소유) justify *orthodoxy*
  rather than a departure. Current rule: they are `justify` all the same; the direction is read from
  the lexicon and the mechanism axis, not from this codebook.
- TODO(expert): confirm that the mechanism axis (the six subtype IDs of `codebook/codebook.md`) is
  attached from the lexicon hits in the passage rather than asked of the coder.

## 4. How the codes are asked

Each code is one Noul (yes/no) question in `codebook_questions.json`, whose `preamble` restates §1
in the coder's instructions. The worked examples in §2 shaped the questions' wording but are **not** in the
prompt: every coder receives only the preamble and the five questions (no few-shot examples). The coder sees the article title, the previous passage, and the passage.
It does not see the year, the issue, the author, or any event marker. Two independent coders answer
the same questions from the same three fields: Jev (primary, `02_code_jev.py`, calibrated
probabilities) and an open model on ALICE (secondary, `03_code_vllm.py`, P(yes) from the answer
token's logprob). There is no human coding (author decision, 2026-09-23); validation is
inter-coder agreement, each coder's own confidence, and reporting every result under both coders.
