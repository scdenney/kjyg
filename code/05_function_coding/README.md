# Stage 5: rhetorical acts of each passage

What the discourse after a measure *does*. Every passage (~4 sentences) is scored on five yes/no
questions — justify, define, prescribe, mobilize, other — by three independent LLM coders. The acts have
no human coding (author decision, 2026-09-23; only the Stage 7 reform question was hand-coded, Stage 9). The lexical discourse series and the headline timing
test do not use these scores.

| Step | File | Output |
|---|---|---|
| codebook | `00_codebook.md`, `codebook_questions.json` | categories with DPRK examples (co-author excerpts, labeled examples); the five questions as asked |
| segment | `01_segment_passages.py` | `data/processed/function/passages.{parquet,jsonl}` (49,546 passages, 3,133 articles; the coders on ALICE read the JSON lines) |
| primary coder | `02_code_jev.py` | `outputs/function/jev_scores.parquet` — Jev (TypeSafe `jev-1.13.0`), calibrated probability per question; ~106M input tokens, ~$4.5 |
| secondary coder | `03_code_vllm.py`, `alice/jobs/code_function_vllm.slurm` | `outputs/function/vllm_scores.parquet` — Qwen3.6-35B-A3B-FP8 via vLLM on ALICE (gpu_lucdh A40, ~6 h), P(yes) from answer-token logprobs |
| third coder | `07_code_third.py build` → Sonnet subagents → `ingest` | `outputs/function/sonnet_scores.parquet` — 1,998-passage stratified random sample + 1,000 largest Jev–Qwen disagreements; verbalized probabilities |
| agreement | `04_agreement.py` | `outputs/tables/function_{pilot,code_corr,agreement,sample_composition,sample_eventtime,adjudication}.csv` |
| estimation | `05_estimate.py` | `outputs/tables/function_{articles.parquet,lp,ri,eventtime,crosssection,loo,by_event}.csv` |
| acts figure | `09_main_figure.py` | `outputs/figures/27_function_comparison.{pdf,png}` (SI Figure S2; stored era-matched means and differences, no estimation) |
| the rise | `10_package_content.py` | second design (main 5.5, SI S8): `outputs/function/rise_{terms,articles,acts,examples}.csv` and `paper/tables/rise_{terms,articles,acts,table2}.tex`, describing the reform-term passages of the two peak issues (2003-2, 2015-1). First design (replication R6): `package_*.csv`, `package_{words,themes,acts}.tex`, all articles of the first year. Hand-written inputs: `rise_titles.csv`, `rise_quotes.csv`. Design: `docs/package_content_2026-11-18.md` |
| main figure | `11_package_figure.py` | `outputs/figures/28_package_content` (main Figure 6) and `29_package_issues` (SI Figure S1), from the stored CSVs |
| paper assets | `06_paper_assets.py` | `outputs/figures/09_function_profile.pdf` (Extended Replication Material figure), `paper/tables/function_*.tex` |

The coder never sees the year, issue, author or event markers: only the article title, the previous
passage (context) and the passage. Jev and Sonnet outputs are archived; re-calling them is optional.

ALICE notes (hard-won, 2026-09-23): the shared vLLM venv has no pandas (the script falls back to the
stdlib and a JSONL copy of the passages); do not `module load CUDA` (it shadows torch's bundled CUDA
12.9 libraries), call the venv's python directly; on the 44 GB A40 run text-only with `enforce_eager`
and `max_num_seqs=64` or CUDA-graph profiling runs out of memory; Qwen's first token for 아니 is "아",
so the no-set matches the prefix 아.

Results: main-text subsection "What the rise consists of" (Figure 6, Table 2), submission SI S8 and S9, and
Extended Replication Material R6 and R7. SI Figure S2 compares reform-dense articles with era-matched economic-management articles over all years;
`paper/make_revision_tables.py` still writes the matching table `function_main.tex` from `outputs/function/comparators.csv`, which no document now includes. `08_comparators.py` adds the
full comparison of reform-intense articles with other writing (replication R7, `function_comparators.tex`).

The old Stage 4 cue-count exercise is retired. R7 records its measurement history and distinguishes
cue-hit shares from the current passage-level readings. None of its cue counts enters the current
acts scores or comparisons. The main discussion uses checked examples and reports the model pattern
without interpreting score levels as human-validated prevalence.
