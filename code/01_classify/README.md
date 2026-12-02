# Stage 1 — LLM Classification of Reform Discourse

> **Status, 2026-11.** What this folder does for the paper today: `04_keyword_baseline.py` and
> `06_density_series.py` build the count, the paper's measure. The EXAONE article labels
> (`outputs/classification/labels.jsonl`; EXAONE-3.5 32B, Korean prompt, 2,953 v1 articles) are a
> stored run used only for one SI figure and for term discovery. Scripts `03`, `05` and `07` to `11`
> are earlier experiments that feed nothing in the paper. The text below describes the June 2026
> setup and is kept as the record of how the labels were produced; `alice/sync.sh` and
> `alice/setup_env.sh`, which it mentions, were removed, and `alice/README.md` is the current guide.

Label every article in *Kyŏngje Yŏngu* (경제연구) for the **presence/absence of
reform-oriented economic discourse** (plus an optional reform *subtype*), using
an EXAONE instruct model run on the Leiden ALICE HPC cluster. The article-level
labels are then aggregated to a **quarterly time series** that feeds Stage 3
(VAR / Granger-causality / IRFs testing whether discourse follows, coincides
with, or precedes policy change).

## Inputs

| Input | Path | Status |
|---|---|---|
| Corpus | `data/corpus/kjyg.parquet` (3,036 articles, 1987–2020) | ready |
| Reform definition | `codebook/reform_definition.md` | DRAFT (expert review) |
| Subtype codebook | `codebook/codebook.md` | DRAFT (expert review) |
| Few-shot exemplars | `codebook/labeled_examples.jsonl` | DRAFT (expert review) |

The classification is only as good as the codebook. The three files above exist
in DRAFT form and still carry `TODO(expert)` decisions (single- vs multi-label
subtypes, an external-opening subtype, etc.). **Do not run a production pass
until the domain expert signs off.** When the codebook changes, bump
`PROMPT_VERSION` in `00_config.py`; the classifier refuses to mix prompt
versions in one `labels.jsonl` (see Resumability below).

**Schema alignment (must stay in sync with the codebook):** the binary label is
`reform` vs **`not_reform`** (the codebook spelling), and exemplars use
`concept_group` / `excerpt_ko`, which `01_build_prompt.py` normalizes to
`subtype` / `excerpt`. If the codebook renames these, update `00_config.py`
(`REFORM_LABELS`, `REFORM_SUBTYPES`) and the loader in `01_build_prompt.py`.

## Label schema

- **Primary (binary):** `reform` | `non_reform`
- **Subtype (enum, optional):** `enterprise_autonomy`, `trade_decentralization`,
  `price_marketization`, `incentives_distribution`, `finance_banking`, `other`,
  `none` (the last only when `non_reform`).
- **Self-reported confidence:** `high` | `medium` | `low` (used for calibration).

All enums live in `00_config.py` and are injected verbatim into both the prompt
and the parser, so they cannot drift apart.

## Method

1. **`00_config.py`** — single source of truth: paths, model id
   (`LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct` by default), label schema, decoding
   params (`temperature=0`, `seed=42`), batch size, the `article_id` hash.
2. **`01_build_prompt.py`** — assembles the system prompt from the codebook and
   builds the chat messages for one article (few-shot exemplars injected as prior
   turns). The model is constrained to emit a one-line JSON object.
3. **`02_classify_articles.py`** — resumable batch inference over the corpus
   (vLLM preferred, transformers fallback). Writes one JSON row per article to
   `outputs/classification/labels.jsonl`. **This is the GPU-heavy step; run it
   under SLURM, never on a login node.**
4. **`03_validate_sample.py`** — draws a stratified-by-decade hand-validation
   sample (over-sampling reform-labeled / low-confidence / failure cases), writes
   a blank coding sheet, and computes human-vs-model Cohen's kappa once filled.

## Outputs

| Output | Path |
|---|---|
| Article-level labels | `outputs/classification/labels.jsonl` |
| Run provenance | `outputs/classification/run_meta.json` |
| Validation sheet + scores | `outputs/classification/validation/` |

`labels.jsonl` carries the join key `id = sha1(title‖year_issue)[:16]`, used to
aggregate to the quarterly series and to merge across stages.

## Resumability

- Each rerun reads `labels.jsonl`, collects done `id`s, and classifies only the
  rest, appending after every batch (a crash loses at most one batch).
- Deterministic decoding (`temperature=0`, fixed seed) means a redo of any row
  reproduces the same label, so a truncated final line is safe to recompute.
- `--restart` backs up the old file and relabels from scratch.
- The run refuses to append rows whose `prompt_version` differs from the current
  config unless `--allow-mixed-prompt` is given.

## How to run

### Local smoke tests (no GPU, no model download)

```bash
# Inspect the assembled prompt + a sample message:
python code/01_classify/01_build_prompt.py --demo

# Exercise the resume/parse/append plumbing with a stub backend:
python code/01_classify/02_classify_articles.py --backend stub --dry-run 5
```

### Real run on ALICE

The cluster workflow lives in `alice/` (env setup, sync, SLURM job, monitoring).
In short:

```bash
bash alice/sync.sh push                 # push code + corpus + codebook to the cluster
ssh alice4 'bash ~/kjyg/alice/setup_env.sh'   # one-time: build the venv
ssh alice4 'cd ~/kjyg && sbatch alice/jobs/classify_exaone.slurm'
ssh alice4 'squeue -u denneysc'         # monitor
bash alice/sync.sh pull                 # pull outputs/classification back
```

See `alice/README.md` for the full cluster guide, including how to scale the
model (2.4B vs 7.8B vs 32B) and the GPU/partition choices.

### Validate

```bash
python code/01_classify/03_validate_sample.py --make-sheet --n 150
# ... hand-code human_label in the CSV ...
python code/01_classify/03_validate_sample.py --score
```

## Open questions for the user

- **Codebook sign-off:** the three `codebook/*` files are DRAFTs with open
  `TODO(expert)` items (single- vs multi-label subtypes; whether to add an
  external-opening subtype). Resolve these before a production run, then bump
  `PROMPT_VERSION`. Their content determines everything downstream.
- **Prompt language:** the system prompt is currently English-instruction over
  Korean text. A Korean-language prompt may score higher; A/B during validation.
- **Subtype granularity:** the six subtypes are a first cut from the strategy
  doc; confirm against the `codebook/sources/*.docx` "Reformist Content" notes.
- **Content truncation:** `CONTENT_CHAR_LIMIT` (12k chars) guards the context
  window for long 2019/2020 PDF extractions; revisit after a token-length audit.
