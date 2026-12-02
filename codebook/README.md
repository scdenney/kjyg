# Codebook — reform discourse in *Kyŏngje Yŏngu* (경제연구)

This directory is the **domain-expert layer** of the project. It defines what "reform
language" means in *Kyŏngje Yŏngu*, supplies the labeled examples and seed vocabulary the
analysis stages consume, and records the policy events the discourse will be tested against.

Originally **seeded from the expert materials in `sources/`** and marked DRAFT; now substantially
**resolved against the full domain-expert record** (Ward WhatsApp archive + Yang Mun-su 2009 +
Rosenfeld–Wallace) — see **[`CODEBOOK_RESOLUTION.md`](./CODEBOOK_RESOLUTION.md)** for the
evidence-cited answers. Remaining `TODO(expert)` items are the genuine sign-off decisions listed
at the end of that file.

## Files

| File | What it is | Feeds |
|------|-----------|-------|
| `CODEBOOK_RESOLUTION.md` | **Evidence-cited answers** to the open coding questions, mined from the WhatsApp archive, Yang 2009, and the R&W review. | reading order: start here |
| `DECISIONS.md` | **Decision log** for the four delegated sign-offs (trade/external split, taxonomy size, ambiguous seeds, policy dates/scope), resolved by adversarial panels + a judge. Records ruling, rationale, dissent, and residual sign-offs. | the authoritative record of what was decided and why |
| `reform_definition.md` | Definition of reform language: construct, positive indicators, negative/hard-negative indicators, the predicate-vs-frame wrapper rule, boundary cases. Now three-valued (`reform`/`retrench`/`neither`). | Stage 1 prompt body |
| `codebook.md` | The taxonomy: six reform subtypes (multi-label), each with definition, Korean cue terms, and real example titles. | Stage 1 subtype labels; Stage 2 concept groups |
| `seed_terms.csv` | Cue lexicon (`term_ko, gloss_en, concept_group, role, notes`), 86 rows. The **`role`** column routes use: `anchor` (the 40 canonical reform anchors, 2026-07-27 revision), `adjacent` (the 27-term reform-adjacent robustness tier), `marker` (feed expansion/prior, never auto-label), `context_only` (excluded from both — e.g. 예비), `external_flag` (the `external_opening` group). | **Stage 2** expansion (respect `role`); keyword priors for Stage 1 |
| `labeled_examples.jsonl` | Few-shot examples (one JSON object/line): 9 positives + 3 negatives incl. a verified centralization hard negative. | **Stage 1** few-shot prompt |
| `policy_timeline.csv` | DPRK economic-**policy** events (`date, …, intensity, arm, source_note`), dates verified to day precision. The **`arm`** column routes the lead/lag test: `domestic_reform` (primary), `external_opening` (the D1 arm), `robustness_only` (2019 / 2020-08, kept but off the primary series). | **Stage 3** policy-event series |
| `discourse_milestones.csv` | Yang-derived **discourse** turns (1999/2003–08/2007/2009–12), kept SEPARATE from the policy series to avoid circularity in the lead/lag test. | Stage 1/3 **validation anchors only** |
| `sources/` | The original expert `.docx` materials (read-only provenance). | provenance for all of the above |

## `sources/` — provenance

- `경제연구 Reformist Article list.docx` — year-indexed list of reform-flagged article **titles**
  (solid coverage 2002–2008; empty 2009–2011 and after). → titles reused in `codebook.md`.
- `경제연구 Reformist Content 1986-1990.docx` — labeled reform **excerpts** under English headers
  (Enterprise-level autonomy; Devolved price-setting; Production outside the plan). → `labeled_examples.jsonl`.
- `경제연구 Reformist Content 1990s.docx` — labeled excerpts (Enterprise autonomy; Trade
  decentralization; Decentralization of price-setting). → `labeled_examples.jsonl`.

To re-read a source `.docx` as plain text:
```bash
python3 - <<'PY'
import zipfile, xml.etree.ElementTree as ET
NS='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
z=zipfile.ZipFile("sources/경제연구 Reformist Content 1990s.docx")
root=ET.fromstring(z.read("word/document.xml"))
for p in root.iter(NS+'p'):
    print(''.join(t.text for t in p.iter(NS+'t') if t.text))
PY
```

## How the codebook feeds each stage

### Stage 1 — LLM classification (EXAONE on ALICE)
The classifier prompt is assembled from three codebook pieces:
1. **Definition + indicators** → instruction body, from `reform_definition.md` §2–§3.
2. **Subtype menu** → the six canonical IDs from `codebook.md` (if subtype coding is enabled).
3. **Few-shot examples** → positives from `labeled_examples.jsonl`; the expert must add the
   `TODO_neg*` negatives before the run.

The Stage-1 code reads these files (it does **not** hardcode the definition) and emits an
article-level dataset that aggregates to a quarterly `reform` time series. Keep the subtype IDs
in `codebook.md`, `seed_terms.csv`, and `labeled_examples.jsonl` **identical** — Stage 1's
output schema and Stage 2's grouping both key on them.

### Stage 2 — fastText embeddings
`seed_terms.csv` is the seed set. Train embeddings on the corpus, then expand each
`concept_group`'s seeds by nearest neighbors to map the vocabulary/structure of reform
discourse and its temporal semantic shift. Glosses and `notes` are documentation only.

### Stage 3 — time series
`policy_timeline.csv` becomes the policy-event series. Aligned to the quarterly reform-discourse
series from Stage 1, it drives the lead-lag test (does discourse follow / coincide / precede
policy?) via VAR / Granger / IRFs. **This timeline is a STARTER, not authoritative** — the
expert must verify dates, intensities, and direction before any causal claim.

## Workflow for the domain expert (how to extend)

1. **Read `reform_definition.md`** and resolve every `TODO(expert)`, especially:
   single- vs multi-label subtypes; whether retrenchment is its own class; the
   "under central guidance" packaging rule; treatment of the empty 2009–2011 window.
2. **Add negative examples** to `labeled_examples.jsonl` (replace the two `TODO_neg*` stubs
   with real non-reform passages from `data/corpus/kjyg.parquet`, including at least one
   "hard negative" that uses reform vocabulary defensively).
3. **Grow `seed_terms.csv`** for the post-2011 period (e.g. 사회주의기업책임관리제, 포전담당책임제)
   so later reform vocabulary is covered.
4. **Verify `policy_timeline.csv`** — confirm exact dates (many are `TODO`), set `intensity`,
   confirm each `direction`, and decide which marginal events are in scope.
5. **Extend the title list** in `codebook.md` for 2009–2020, or flag those years as
   genuinely low-reform.

### Conventions
- Subtype IDs are a closed set: `enterprise_autonomy`, `trade_decentralization`,
  `price_marketization`, `incentives_distribution`, `finance_banking`, `other`. Changing one
  means updating `codebook.md`, `seed_terms.csv`, `labeled_examples.jsonl`, and Stage-1/2 code.
- DPRK orthography throughout (로동/령도/리용, 련합기업소). Leader names are plain
  김일성/김정일/김정은 (already decoded in the corpus).
- `labeled_examples.jsonl` is line-delimited JSON; keep one object per line, UTF-8.
- Quote excerpts from `sources/`; **do not invent** passages. Mark anything uncertain `TODO(expert)`.
