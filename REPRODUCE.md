# Reproducing the analysis

Replication guide for *"No Previews in Pyongyang: Reform Discourse and Policy Change in North Korea,
1987--2020."* Every number, table and figure in the paper, the submission SI, and the extended
replication material comes from the scripts below, run on the corpus and on stored language-model
outputs. `docs/crosswalk.md` maps each exhibit to its script.

```bash
bash run_all.sh            # everything local in dependency order: about 50 minutes on 20 cores
bash run_all.sh 3          # one stage: 1, 3, 5, 6, 7, 8, 9 or paper
```

## Environment

- **Python 3.12** through [`uv`](https://docs.astral.sh/uv/). `run_all.sh` installs the pinned
  packages of `requirements.txt` into an isolated environment (pandas 3.1.1, pyarrow 26.0.1, numpy
  2.5.4, scipy 1.18.1, statsmodels 0.15.0, matplotlib 3.11.2, scikit-learn 1.9.1, openpyxl 3.1.5).
- **R 4.6** with `vars`, `tseries`, `urca`, `lmtest`, `nanoparquet`, `jsonlite`, `dplyr`, `tidyr`,
  `readr`, `ggplot2`, `here`; `showtext` and `sysfonts` set the figure font.
- **LaTeX** (TeX Live 2026) with `pdflatex` and `biber`; fonts EB Garamond (figures look for the OTF
  files in `~/Library/Fonts`, `~/.local/share/fonts` or `/usr/share/fonts/OTF` and fall back to the
  default family if absent).
- `PYTHONHASHSEED=0` is exported by `run_all.sh`. `07_dependence.py` uses a fork-based process pool
  (Linux or macOS). `bash run_all.sh paper` writes exact Python and R session info to
  `outputs/session_info.txt`.

## Data

- `data/corpus/kjyg.parquet`: the analysis corpus, v2 (3,136 articles, 1987--2020, all 136
  issue-quarters). v1 (3,036 articles) is `data/corpus/kjyg_v1.parquet`. Both are released in the
  public [`nlp_corpora`](https://github.com/scdenney/nlp_corpora) repository
  (`data/kyongje_yongu/`). v2 is v1 plus the 2026 supplement from library holdings, built by
  `code/01b_ocr/build_v2.py` (`code/01b_ocr/README.md`). Original archival scans in `data/raw/` are
  not redistributed; the OCR correction log (`data/processed/ocr/review/fixes.jsonl`) and verified
  reference transcriptions (`data/processed/ocr/groundtruth/*.gt.txt`) are tracked here.
- `codebook/`: the lexicon (`seed_terms.csv`), romanizations (`romanization.csv`), policy timeline
  (`policy_timeline.csv`), matched measure terms (`measure_terms.csv`), reform definition, and
  `DECISIONS.md`, the dated record of every coding decision.
- `data/human_coding/kjyg_reform_coding_240.xlsx` (not included in this repository; available from the authors on request): blind hand coding of sampled passages (Stage 9).
  `01_sample.py` drew 240 passages (40 per cell across six strata) in shuffled random order; the
  hand coder completed items 1--79 and 81--180 (179 coded passages, 61 uncoded), and `02_score.py`
  weights each realized cell count back to full-corpus stratum totals.

## What the pipeline reads but does not regenerate

Language-model outputs are stored as JSON lines under `outputs/` and converted to parquet by each
stage (`--finish` or `ingest`). Re-calling the models is optional and hosted endpoints need not
return identical probabilities across versions.

| Stored output | Model & decoding parameters | Produced by / how to re-run |
|---|---|---|
| `outputs/classification/labels.jsonl` (legacy article labels; Replication R2) | `exaone3.5:32b` (Ollama on ALICE, Korean 13-shot prompt, `temperature=0`) | `MODEL=exaone3.5:32b KJYG_PROMPT_LANG=ko sbatch alice/jobs/classify_exaone.slurm` |
| `outputs/function/{jev,vllm}_scores.jsonl`, `third_batches/*.json` (rhetorical acts) | Jev (`jev-1.13.0`, TypeSafe API, authenticated commercial endpoint); `Qwen/Qwen3.6-35B-A3B-FP8` (vLLM on ALICE, `temperature=0`, `max_tokens=1`, `enable_thinking=False`, top-20 yes/no logprobs); Claude Sonnet (September 2026 Claude Code batch run on 2,998 sampled passages, verbalized probabilities; snapshot ID not pinned) | Jev: `TYPESAFE_API_KEY=... python code/05_function_coding/02_code_jev.py --workers 8`; Qwen3.6: `alice/jobs/code_function_vllm.slurm`; Sonnet: `07_code_third.py build` / `ingest` |
| `outputs/pairwise/{jev,qwen}_pairs.jsonl` | Jev (`jev-1.13.0`, both pair orders) and `Qwen/Qwen3.6-35B-A3B-FP8` (`temperature=0`) | `code/06_pairwise/02_code_jev.py`, `alice/jobs/pairwise_vllm.slurm` |
| `outputs/reform_share/{jev,qwen,gemma}_passages.jsonl` (passage question, v1) | Jev (`jev-1.13.0`), `Qwen/Qwen3.6-35B-A3B-FP8` (vLLM), `gemma4:12b` (Ollama, `temperature=0`, top-20 yes/no logprobs) | `code/07_reform_share/01_code_jev.py`, `alice/jobs/reform_share_vllm.slurm`, `02b_code_ollama.py` |
| `outputs/reform_share/v2/qwen_passages.jsonl` (narrower discretion question, v2) | `Qwen/Qwen3.6-35B-A3B-FP8` (`question_v2.json`, `temperature=0`) | `alice/jobs/reform_share_v2_vllm.slurm` |
| `outputs/reform_share/v3/qwen_examples_{1,2,3}_passages.jsonl` (24-shot worked examples) | `Qwen/Qwen3.6-35B-A3B-FP8` (3-fold cross-fitted prompts on the 4,446 non-`clearly_no` passages) | `alice/jobs/reform_share_v3_fewshot.slurm` |
| `outputs/lexicon_expansion/` (June 2026 term-discovery trace) | Candidate generation and multi-model vetting | `code/02b_lexicon_expansion/` (historical one-off; promoted terms are now in `seed_terms.csv`) |
| OCR text of 2026 supplement scans (188 pages, 97 articles inside `kjyg.parquet`) | `Qwen/Qwen3.6-35B-A3B-FP8` (`temperature=0`, `seed=2025`, `enable_thinking=False`, 300 dpi rendering; 1995-4 source spreads at 200 ppi), cross-checked against `dots.mocr`, corpus trigram screening, and reviewed fixes (`fixes.jsonl`); residual CER 0.20% (`7 / 3,524` Hangul characters on 2 randomly sampled pages, `score_final.py`) | `code/01b_ocr/README.md` |

Each ALICE job header gives its upload and submit commands. The jobs read
`data/processed/function/passages.jsonl`, which `01_segment_passages.py` writes beside the parquet.

## Stages

| Stage | What it does | Scripts | Paper |
|---|---|---|---|
| 1 | The count: anchors per article, quarterly net density | `code/01_classify/04_keyword_baseline.py`, `06_density_series.py` | every result on the count |
| 3 | The timing test on the count: local projections in both directions, kinds of measure, eras, robustness | `code/03_timeseries/01`--`06`, `09`--`18` | main Figures 1--2; SI S2--S5; Replication R1--R3 |
| 5 | Rhetorical acts and content of the two peak issues | `code/05_function_coding/01`--`11` | main Figure 6, Table 2; SI S8--S9; Replication R6--R7 |
| 6 | Pairwise comparison of articles (Bradley--Terry) | `code/06_pairwise/01`--`05` | SI S7; Replication R4 |
| 7 | The passage share, checks on the count, randomization intervals, and packages | `code/07_reform_share/01`--`09`; `code/03_timeseries/19`--`31` | main Figures 3--5; headline randomization $p$; SI S3--S7; Replication R3--R5 |
| 8 | Themes and era vocabulary of the reform passages | `code/08_reform_content/01`--`03` | Replication R6 |
| 9 | The passage readings against the hand coder; worked-example sets | `code/09_human_validation/01_sample.py`, `03_fewshot_sets.py`, `02_score.py` | Methods, Discussion; SI S7 |
| paper | Prose-only numbers, tables, figures, three PDFs, crosswalk | `code/03_timeseries/29_prose_numbers.py`, `paper/make_tables.py`, `paper/Makefile`, `paper/make_crosswalk.py` | `paper/out/{main,si,replication}.pdf`, `docs/crosswalk.md` |

`bash run_all.sh` executes the cross-stage dependency graph automatically:
`stage1 -> stage3 -> 01_segment_passages -> stage9 (01_sample, 03_fewshot_sets) -> stage7 -> stage9 (02_score) -> stage8 -> stage5 -> stage6 -> paper`.

Long steps: `07_dependence.py` about 15 minutes (20 cores), `19_word_dependence.py` about 20
minutes, `06_joint.py` about 4.

**Retired.** Stage 2 (`code/02_embeddings/`, fastText) and Stage 4 (cue-word analysis of post-measure
text) feed nothing in the paper and are not run.

## The policy series and the specification

The policy series is the scope-weighted sum of the nine domestic marketization measures
(`arm == domestic_reform`, `direction == reform` in `codebook/policy_timeline.csv`), by quarter.
The projection regresses the standardized count `h` quarters ahead on that series, the previous
quarter's count, a linear trend and leader-era indicators, with Newey--West errors
(`max(1, h)` lags) scaling the $t$-statistic. Randomization inference places the eight observed
quarterly policy values in random quarters (1,000 placements, seed fixed in
`code/07_reform_share/03_estimate.py`) or shifts the whole series circularly (135 offsets).

## Paper

```bash
bash run_all.sh paper       # or: make -C paper   (pdflatex, biber, pdflatex twice; no latexmk)
make -C paper anon          # anonymous main.pdf and si.pdf in paper/out-anon/
```

The main text, submission SI and extended replication material compile separately. The main text
refers to the SI by section and exhibit numbers; both supplements refer to main-text exhibits by
hard-coded numbers. Grep all three sources before renumbering. `make -C paper` builds
`paper/out/main.pdf`, `paper/out/si.pdf` and `paper/out/replication.pdf`.

## Headline result

On the lexical count (net reform-vocabulary density, standardized), reform vocabulary rises within
the year after a domestic marketization measure, most three quarters after it: +0.30 SD per unit of
scope (95% randomization interval 0.10 to 0.49, 132 quarters; `outputs/tables/lp_path.csv`). A rise
that large somewhere in the first year occurs in 3 percent of random placements (one-sided
randomization $p = 0.030$; $0.051$ under circular shifts; $0.060$ over two years; `first_year.csv`).
We detect no rise before a measure (largest pre-measure coefficient +0.15 at $h = -1$, 95%
randomization interval -0.20 to +0.50) and no relation in the reverse projection (smallest
Newey--West $p = 0.12$ over $h = 0\text{--}8$). We detect a rise only after domestic marketization,
following the two broadest packages of 2002 and 2014 (+0.41 SD per unit of scope against +0.02 for
the six other event quarters; `packages.csv`), driven mainly by the *practical-benefit* (실리)
family (+0.24 of +0.30 SD), while passage readings without the word list show no first-year rise.

## Notes on upstream corpus rebuilds

- Rebuilding `data/corpus/kjyg.parquet` from scratch (`code/01b_ocr/build_v2.py`) requires the
  non-redistributed raw PDFs/scans in `data/raw/` and the PDF text extractor in a sibling checkout
  of [`scdenney/nlp_corpora`](https://github.com/scdenney/nlp_corpora); the built `kjyg.parquet` is
  shipped directly in `data/corpus/` and in `nlp_corpora`.
