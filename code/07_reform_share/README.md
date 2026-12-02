# Stage 7: the share of reform passages, a check on the count

A quarterly measure of how much of the journal discusses reform in domestic economic management,
built without the lexicon. Every Stage 5 passage is asked one yes/no question. An article's score is
the mean probability over its passages, and the quarterly series is the article-weighted mean. The
series goes through the paper's own projection, randomization inference and reverse projection.
Stage 6 (pairwise) checks the count across articles; this stage checks it over time. Design:
`00_design.md`, written before any coder call, with each later addition dated.

| Step | File | Output |
|---|---|---|
| design | `00_design.md`, `question.json`, `question_v2.json` | the construct and the analyses; the question in its two versions (domain inputs awaiting Peter Ward's sign-off) |
| coders, first version | `01_code_jev.py`, `02_code_vllm.py` + `alice/jobs/reform_share_vllm.slurm`, `02b_code_ollama.py` | `outputs/reform_share/{jev,qwen,gemma}_passages.jsonl`: Jev `jev-1.13.0`; Qwen3.6-35B-A3B-FP8 on ALICE (vLLM, about 1 h); Gemma 4 12B on ai2 (Ollama) |
| coder, second version | `02_code_vllm.py` + `alice/jobs/reform_share_v2_vllm.slurm` | `outputs/reform_share/v2/qwen_passages.jsonl`: Qwen3.6 on ALICE (Gemma 4 cannot be loaded in the cluster's vLLM environment); `v2/check/`: the 240 hand-coded passages re-coded under the first version |
| third reading | `02_code_vllm.py --examples` + `alice/jobs/reform_share_v3_fewshot.slurm`; `09_third_reading.py` | `outputs/reform_share/v3/qwen_examples_{1,2,3}_passages.jsonl`: Qwen3.6 answers the first version after seeing 24 passages the human coder answered, with his reasons; three example sets, cross-fitted (`code/09_human_validation/03_fewshot_sets.py`). `09` keeps one probability per passage, out of fold for every hand-coded passage |
| estimation | `03_estimate.py` | `articles.parquet`, `quarterly.csv`, `agreement.csv`, `timing.csv`; `17_reform_share` (SI figure); `reform_share.tex` |
| decomposition | `04_decompose.py` | `events.csv`, `margins.csv`, `windows.csv`, `anchors.csv`; `reform_share_{events,windows}.tex` |
| horizons | `05_horizons.py` | `horizons.csv`, `events_tau.csv`, `eventtime.csv`; `reform_share_horizons.tex` |
| joint test | `06_joint.py` | `joint.csv`, `joint_paths.csv`; `reform_share_joint.tex` |
| dependence | `07_dependence.py` | `dep_*.csv`: quarter jackknife, 10,000 draws, median and trimmed shares |
| later readings | `08_second_version.py` | `v2/` and `v3/`: `quarterly.csv`, `timing.csv`, `agreement.csv`; `si_share_v2.tex`. `--check` reproduces the first version's numbers with the same code. The second version is a sensitivity reading: it did not agree better with the human coder, so the paper keeps the first (`00_design.md`, last section) |

The passages are Stage 5's (`data/processed/function/passages.parquet`; the coders read the JSON
lines beside it). A coder sees the title, the previous passage and the passage, never the year, issue
or author. The human check of the question is Stage 9 (`code/09_human_validation/`). Results: SI
Section S7; `docs/independent_check_2026-09-30.md` for the first version.
