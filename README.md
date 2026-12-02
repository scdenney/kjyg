# Reform Discourse in Kyŏngje Yŏngu (경제연구), 1987–2020

Replication repository for *"No Previews in Pyongyang: Reform Discourse and Policy Change in North
Korea, 1987--2020"* (Steven Denney, Leiden University, and Peter Ward, Sejong Institute).

The paper asks when North Korea's main economics journal writes about reform relative to the
state's economic-policy measures: before them (debate or signaling), with them (coordination) or
after them (transmission or justification).

## What the paper finds

- **Discourse follows policy.** The journal's reform vocabulary rises within the year after a
  domestic marketization measure, most three quarters after it (+0.30 SD per unit of scope, 95%
  randomization interval 0.10 to 0.49). A rise that large somewhere in the first year occurs in 3
  percent of random placements of the measures (one-sided randomization $p = 0.030$). We detect no
  rise before a measure.
- **Only marketization.** We detect no rise after external-opening or retrenchment measures.
- **After the broadest packages.** Within domestic marketization, the rise follows the two broadest
  packages—the July 1 measures of 2002 and the enterprise and farm measures of 2014 (+0.41 SD per
  unit of scope)—and we detect none after the six narrower event quarters (+0.02 SD).
- **What rises and its limits.** Most of the lexical rise (+0.24 of +0.30 SD) comes from one slogan
  already in print (*practical benefit*, 실리), applied across sectoral management articles in
  passages that pair doctrinal or policy reasons with operational rules. Language models' readings
  of each passage without the word list show no first-year rise, and blind hand coding of a sampled
  subset agrees.

## How it is built

| Stage | What it does | Code |
|---|---|---|
| 1 | The count: reform anchors per article, quarterly net density (the measure) | `code/01_classify/04_keyword_baseline.py`, `06_density_series.py` |
| 3 | The timing test: local projections, kinds of measure, eras, robustness | `code/03_timeseries/` |
| 5 | Rhetorical acts of each passage and content of the two peak issues | `code/05_function_coding/` |
| 6 | Pairwise comparison of articles, a check on the count across articles | `code/06_pairwise/` |
| 7 | The passage share, checks on the count, randomization intervals, and packages | `code/07_reform_share/`, `code/03_timeseries/19`–`31` |
| 8 | Themes and era vocabulary of the reform passages | `code/08_reform_content/` |
| 9 | The passage readings against blind hand coding | `code/09_human_validation/` |

Upstream, run once: `code/01_classify/` (EXAONE article labels, Extended Replication Material R2),
`code/01b_ocr/` (the 2026 corpus supplement), `code/02b_lexicon_expansion/` (term discovery, June
2026). Retired: `code/02_embeddings/` (fastText; nothing in the paper uses it).

`bash run_all.sh` reruns every local stage in dependency order from the corpus and the stored model
outputs (Stages 8 and 9 in part need the hand-coding file, see below) and builds all three PDFs (`main.pdf`, `si.pdf`, `replication.pdf`).
[`REPRODUCE.md`](./REPRODUCE.md) documents the environment, stored model runs, and parameters;
[`docs/crosswalk.md`](./docs/crosswalk.md) maps every figure and table to its script.

## Layout

```
kjyg/
├── run_all.sh, REPRODUCE.md, requirements.txt   # how to rerun
├── data/corpus/            # kjyg.parquet (v2, the analysis corpus), kjyg_v1.parquet
├── data/processed/         # OCR correction log and reference transcriptions, the Sonnet sample
├── codebook/               # lexicon, policy timeline, reform definition, DECISIONS.md
├── code/                   # one folder per stage (see above)
├── outputs/                # stored model outputs, tables, figures
├── paper/                  # main.tex, si.tex, replication.tex, tables/, figures/, Makefile
└── docs/                   # crosswalk.md (every exhibit and its script), corpus v2 memo
```

## Not included

- **The hand coding of sampled passages** (`data/human_coding/kjyg_reform_coding_240.xlsx`).
  The stored outputs derived from it are included, so every table and figure builds. Rerunning
  Stage 9 and the readings table of Stage 8 (`code/08_reform_content/03_readings.py`) needs the
  file, which is available from the authors on request. The worked examples given to the model
  in the third reading (`code/07_reform_share/fewshot/`) and the fold file
  (`outputs/human_validation/folds.csv`) contain hand-coded answers and are left out with it.
- **The cluster job scripts** that ran the model coders on Leiden's ALICE cluster. The models,
  prompts and parameters of every stored run are listed in `REPRODUCE.md`.
- **Original archival scans** of the 2026 supplement (library holdings; not redistributed).

## The corpus

`data/corpus/kjyg.parquet` is corpus v2 (adopted 2026-09-23): 3,136 articles, one row per article,
1987–2020, all 136 issue-quarters. Columns: `title, author, year_issue, word_count, file_path,
content, source`. v2 adds OCR text for 81 of the 82 articles that were empty in v1 and the issues
1995-4, 2019-4 and 2020-3 (`source` = `ocr_2026_09` / `pdf_text`); see
`docs/corpus_v2_2026-09-23.md` and `code/01b_ocr/`. Both versions are in the public
[`nlp_corpora`](https://github.com/scdenney/nlp_corpora) repository under `data/kyongje_yongu/`.
DPRK orthography throughout (로동/령도/리용).

```python
import pandas as pd
df = pd.read_parquet("data/corpus/kjyg.parquet")
df["year"] = df["year_issue"].str.split("-").str[0].astype(int)
```

## License

See [`LICENSE`](./LICENSE): analysis and build scripts are licensed under the **MIT License**, and
derived analysis outputs, generated tables/figures, and codebooks are licensed under **CC BY 4.0**.
The corpus (`data/corpus/kjyg.parquet`) follows its release in
[`scdenney/nlp_corpora`](https://github.com/scdenney/nlp_corpora) (Denney 2026).
