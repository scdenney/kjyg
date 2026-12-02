# Stage 6 — pairwise-comparison check on the lexical measure

An independent, lexicon-free measure of the same construct. A model is shown two articles and asked
which argues more for loosening the command economy; a Bradley–Terry fit turns about 25,000 such
judgments into a score for every article. The quarterly mean of the score is compared with
`net_density`, and the headline local projection is re-run on it. It validates the lexical measure;
it does not replace it, and no headline claim rests on it. The design and the analyses were fixed in
`00_design.md` before any coder call.

Design sources:
- DiGiuseppe & Flynn's LLM paired-comparison design, as replicated with Jev in
  `../jev/jev-replication-2026/`: the pair sampler, the Choice + Noul question pair, both
  presentation orders, and `fit_bt_fast`, which is ported here exactly (agreement with the R
  original to 4e-16 on simulated data).
- Ornstein's textscale: the held-out pair split, and accuracy plus the integrated calibration index
  (ICI) as the test of the scale.

| Step | File | Output |
|---|---|---|
| design | `00_design.md`, `questions.json` | construct, pairs, pre-specified analyses; the question as asked (domain input, awaiting Peter Ward's sign-off) |
| shared | `pw_common.py` | question hash and pair rendering, stdlib only (imported on ALICE) |
| pairs | `01_build_pairs.py` | `data/processed/pairwise/{articles,pairs}.{parquet,jsonl}`: 3,134 articles, 25,038 pairs (2,504 test, 500 retest) |
| primary coder | `02_code_jev.py` | `outputs/pairwise/jev_pairs.parquet`: Jev (`jev-1.13.0`), every pair in both orders plus the retest; 50,576 requests, about 460M input tokens, about $19 |
| secondary coder | `03_code_vllm.py`, `alice/jobs/pairwise_vllm.slurm` | `outputs/pairwise/qwen_pairs.parquet`: Qwen3.6-35B-A3B-FP8 via offline vLLM on ALICE (gpu_lucdh A40); each pair in its random order, test pairs in both; P("1") from first-token logprobs |
| scale | `04_fit_bt.py` | `outputs/pairwise/bt_scores.parquet`, `bt_diagnostics.csv`, `bt_budget.csv` |
| validation | `05_validate.py` | `outputs/pairwise/{validity,lp,labels,quarterly}.csv`, `outputs/figures/15_pairwise.{pdf,png}` (a diagnostic, not placed in the paper), `paper/tables/pairwise_{validity,quality}.tex` |

What the coders see: the article title and body, cut at 8,000 characters (348 articles), and never
the year, issue, author or any event marker.

ALICE: the job uses the same shared venv and conventions as Stage 5 (see
`code/05_function_coding/README.md`). Prompts are long (two articles), so `max_model_len` is 16384 and
`max_num_seqs` is 16. Prompts over the limit are skipped and logged, never cut further. The answer
tokens "1" and "2" are single tokens in Qwen's vocabulary.

Results are in `docs/independent_check_2026-09-30.md` and SI Section S7 (pairwise comparison).
