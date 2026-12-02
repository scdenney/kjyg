# Stage 9: human coding of the reform question

Added 2026-10-19 after Peter Ward's review comment #21 ("Perhaps we should do some human coding
then?"). It reverses the 2026-09-23 decision to validate the model coders by inter-coder agreement
alone. Agreement among three language models cannot show whether they share a blind spot on North
Korean economic prose, and the passage share is the check that fails, so the reform question is
coded by hand on a sample.

- **Coder:** Peter Ward (co-author; reads the journal in Korean). The paper says the coder is an author.
- **Question:** `code/07_reform_share/question.json`, unchanged, in English, with the Korean terms the
  models saw. The coder sees what the models saw: title, previous passage, passage. No date, no
  author, no model answer.
- **Sample:** 240 passages, 40 in each of six cells: the models' reading (clearly no, uncertain or
  disputed, clearly yes) by timing (issue in the first year after a domestic measure, h=1..4, or not).
  Seed 20261019. 190 articles, 97 issues.
- **Analysis (`02_score.py`):** every statistic is weighted to the corpus by cell size. Per coder:
  the reform share (cut at 0.5 and as a mean probability) against the human share, precision,
  recall, kappa and AUC, overall and inside and outside the first year; stratified-bootstrap
  intervals for the shares. A shared blind spot shows as a model share below the human share, an
  over-inclusive reading as one above it, and a bias tied to timing as a gap that differs between
  the two windows.
- **Returned coding:** `data/human_coding/kjyg_reform_coding_240.xlsx` (received 2026-11-11). He
  coded the first 180 passages of the randomly ordered sheet and skipped one. The other 61 will not
  be coded (author decision, 2026-11-11), so the 179 are the human sample: a random subset of every
  cell, weighted by the coded count per cell.
- **Second version of the question:** the coded passages showed the models reading the standing
  institutions of the planned economy as reform. `code/07_reform_share/question_v2.json` draws the
  line where the coder and the 2026-07-27 lexicon ruling draw it (design note in
  `code/07_reform_share/00_design.md`). `02_score.py` scores the v2 coder too. Outcome: precision
  rose (0.31 to 0.50 for Qwen3.6) but recall and kappa fell, so the paper keeps the first version
  and reports the second as a sensitivity reading. A third reading shows the model
  his coded passages as worked examples, cross-fitted in three folds (`03_fewshot_sets.py`; design
  in `code/07_reform_share/00_design.md`). Out of fold it reaches precision 0.42 and recall 0.84
  (kappa 0.54), below the bar set for adopting it. No model reading draws his line, so the content
  analysis reports his answers theme by theme (`code/08_reform_content/03_readings.py`).
- **Confidence:** he marked 24 answers as guesses, 29 as fairly sure and 126 as sure. `02_score.py`
  scores the confident answers on their own as well, and the worked examples never use a guess.
- **Scope:** the reform question only; the rhetorical acts are not hand-coded.

Run:
```
uv run --with pandas --with pyarrow --with openpyxl python code/09_human_validation/01_sample.py
uv run --with pandas --with pyarrow --with openpyxl python code/09_human_validation/02_score.py
```
Outputs: `outputs/human_validation/coding_sheet.xlsx` (sent to the coder 2026-10-19), `key.csv` (the
strata and model probabilities; never sent), `sample240.jsonl` (the 240 passages as the coders see
them, for re-coding on ALICE), `agreement.csv` and `shares.csv`.
