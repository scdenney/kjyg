# Stage 8: what the reform writing is about (descriptive)

When the journal writes about reform, what is it talking about? This stage takes the passages that
the three Stage 7 coders read as discussing reform in domestic economic management and describes
their subject matter: where they are, which words distinguish them from the rest of the journal,
which policy domains of the reform word list they name, and which themes a topic model finds in
them, by leadership era. It is description only: no regressions, no p-values, no timing claims.
Brief: `docs/rewrite_2026-10-01/brief_reform_content.md`. Draft subsection:
`docs/rewrite_2026-10-01/draft_reform_content.tex`.

    uv run --no-project --with pandas --with pyarrow --with numpy --with scikit-learn \
        --with matplotlib python code/08_reform_content/01_describe.py

About 25 seconds; deterministic (two runs give identical CSVs). Reads only the passages, the three
coders' passage scores, `codebook/seed_terms.csv` and the Stage 4 helpers; writes only to
`outputs/reform_content/`, `outputs/figures/19_reform_content.{pdf,png}` (copied to
`paper/figures/`) and `paper/tables/reform_content_{keyness,themes}.tex`.

## Definitions

- **Reform passage:** mean `p_reform` over Jev, Qwen3.6 and Gemma 4 at least 0.5 (2,310 of 49,546).
  **Comparison passages:** all others. Checks: all three coders at least 0.5 (1,500) and Jev alone
  at least 0.5 (2,116).
- **Eras:** Kim Il-sung to 1994, Kim Jong-il 1995--2011, Kim Jong-un from 2012.
- The brief expected about 727 passages for "all three coders at least 0.5". The data give 1,500
  (the same as the minimum of the three at least 0.5); no nearby definition gives 727 (all three at
  least 0.75 gives 745). The script applies the definition as written.

## Methods

| Output | Method |
|---|---|
| where | count and share of reform passages by era and year; share of articles with at least one |
| keyness | Stage 4's eojeol tokenizer, one-suffix normalizer and stoplist (`04_legitimation_text/00_config.py`); signed Dunning G² and Hardie log ratio copied from `02_keyness.py`; reform passages against comparison passages, overall and within each era; a term must occur in at least max(10, ⌈1%⌉) reform passages, have two or more characters and not be a number; top 30 positive terms per scope |
| word-list flags | `is_anchor`: the term contains one of the 40 anchors (whitespace-stripped, raw or normalized form); `is_adjacent`: contains a reform-adjacent term and no anchor; `part_of_anchor`: the term is a fragment of an anchor (e.g. 가격 in 가격공간; kept in the CSV, not used in the text) |
| domains | whitespace-stripped substring match of each anchor in the passage text (not the title), grouped by `concept_group`; share of reform passages with at least one anchor of each group, and with none |
| themes | NMF (init `nndsvda`, `random_state` 0, `max_iter` 1000) on TF-IDF of the normalized tokens of the 2,310 reform passages only (min_df 5, max_df 0.5; 3,530 terms); each passage assigned its largest-weight theme; k = 6..10 all saved in `nmf_grid.csv` |
| checks | the two alternative sets get the same keyness and domain tables; for the themes, passages in the main set keep their fitted weights and the 172 Jev-only passages are projected onto the fitted themes (the all-three set is a subset of the main set) |

**Choice of k = 9.** Five themes recur from k = 7 to k = 10 with nearly the same top terms (pay
according to work; leaders' instructions; prices, costs and value; combined enterprises and two-tier
accounting; farm accounting and ownership). At k = 8 one k = 7 theme separates into enterprise funds
and materials and state guidance against enterprise independence. k = 9 splits the k = 8 Kim Jong-un theme into the
socialist enterprise responsibility management system (28% of that era's reform passages) and a
theme that recurs in every era, workers as masters of management (10%, 5%, 13%); at k = 8 the
second was absorbed into the first, which made one institution look like 39% of the era. k = 10
splits state guidance into a 97-passage theme on unified guidance and a theme on income and
expenditure that overlaps enterprise funds. No theme at k = 9 is below 5% of passages.

## Hand-written inputs (drafted with a language model, checked 2026-10-14)

- `theme_labels.csv`: one label per theme, with a note; `top5` must equal the fitted theme's top
  five terms or the script stops (guards against relabelling the wrong theme after a change).
- `glossary.csv`: gloss and McCune--Reischauer for all 139 Korean terms in any top-30 keyness list
  or any theme's top 15. `source = lexicon.tex` where the term and gloss come from
  `paper/tables/lexicon.tex`; `source = llm` otherwise. Several tokens are truncated by the
  normalizer (창발 from 창발성, 상대적독자 from 상대적독자성, 주동 from 주동적으로); the note says so.
- `examples.csv`: one example passage per theme with a full English translation
  (`source = llm_translation`). North Korean spelling is kept in the Korean text, which the script
  reads from the passages file.

## Presentation (2026-11-13)

The main text interprets the era vocabulary around control of enterprise resources, income and
decisions, retaining Table 2 and the bounded package examples. The nine-theme distribution figure
(`19_reform_content.pdf`) is displayed in submission SI S8 as Figure S1. Moving it does not change
the fitted themes, assignments or scores. The full term inventories remain in replication R6.

## Outputs (`outputs/reform_content/`)

| File | Contents |
|---|---|
| `where_by_era.csv`, `where_by_year.csv` | reform passages by era and year, each definition; articles with at least one |
| `keyness_top30.csv` | top 30 per scope and definition, with glosses and word-list flags |
| `keyness_summary.csv` | per scope: thresholds, anchors and adjacent-tier terms among the top 30, overlap with the main overall list |
| `keyness_all_main.csv` | every candidate term, main definition, four scopes |
| `anchor_groups.csv` | share of reform and comparison passages naming each domain, and naming no anchor, by era and definition |
| `anchor_terms.csv` | each anchor: reform passages containing it, overall and by era |
| `nmf_grid.csv` | the k = 6..10 solutions (top 15 terms, sizes) |
| `themes.csv` | k = 9: label, size, share overall and by era, articles, years, share with no anchor, top 15 terms |
| `theme_terms.csv` | top 15 terms per theme with glosses |
| `theme_top_passages.csv` | the three highest-weight passages per theme |
| `theme_examples.csv` | the example passages, Korean and translation |
| `themes_by_definition.csv` | theme shares by era under each definition, including the two narrower readings of Stage 7 (`v2`, `v3`) when their scores exist |
| `themes_by_reading.csv`, `themes_human.csv` | `03_readings.py`: the themes under the first version and the two narrower readings; the human coder's answers theme by theme for the 81 hand-coded passages inside the first version's set. Table `reform_content_readings.tex` |
| `passage_themes.csv` | every reform passage: coder scores, theme, nine weights |

`paper/tables/reform_content_keyness.tex` (top 15 overall) and `reform_content_themes.tex` are bare
`tabular`s in the style of the other SI tables; the caption goes in `si.tex`.

## Cautions

- The reform passages are model readings; no passage was coded by a person.
- NMF on short passages in DPRK orthography, without a morphological analyzer, is noisy: the
  solution depends on k, the token filter and the min_df/max_df cut. Themes are described by their
  top terms and passages and labelled by us.
- Each passage gets one theme; many mix two. Top-weighted passages often come from one article
  (all three of the top passages for farm accounting, enterprise funds and two of the top three for
  combined enterprises).
- The combined-enterprise theme comes from 25 articles, 121 of its 130 passages from 1987--97.
