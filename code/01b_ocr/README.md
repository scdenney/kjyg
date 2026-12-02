# Stage 1b — OCR of the 2026-09 corpus supplement

Turns the scans in `data/raw/supplement_2026-09/` (81 single articles that are empty in the v1
corpus, and the missing quarters 1995-4, 2019-4 and 2020-3) into text for corpus v2 (`data/corpus/kjyg.parquet`, built by `build_v2.py`; v1 is `kjyg_v1.parquet`).
Runs on ALICE; the local steps are staging, scoring and correction.

| File | Role |
|---|---|
| `prep_inputs.py` | local: stage ASCII-named PDFs in `data/processed/ocr/pdfs/`, split the rotated 1995-4 spreads, write `manifest_{pilot,full}.csv` with per-page context |
| `prompts.py` | journal prompt (DPRK orthography kept as printed, title/author marking, notes after `=== NOTES ===`) plus per-page context: year, issue, leaders who can be named, article title and author |
| `ocr_client.py` | vLLM client, copied from textbook_kr-ocr (commit 9951359); adds the context column and fixed task prompts for OCR-specialist models |
| `models.sh`, `fixed_prompts/` | serve flags and task prompts per model (`MODEL_KEY`) |
| `serve_and_ocr.slurm` | one A100 80GB on `gpu-short`: start vLLM, OCR a manifest, stop |
| `download_models.slurm` | model downloads on `cpu-short` |
| `postcorrect.py` | logged rule corrections: South Korean spellings the v1 corpus never uses, 폐 -> 페, and 김정은 before 2010 -> 김정일 |
| `confusion.py` | look-alike syllable misreads (판/관, 전/건, 법/범 ...): swap only where the read syllable makes a trigram v1 never has and the swap makes well-attested ones |
| `suggest_fixes.py` | one-syllable, corpus-backed suggestions for flagged words (a review aid; nothing applied) |
| `screen_vocab.py` | flag words holding a 3-character sequence never seen in the v1 corpus (likely misreads) |
| `build_review_queue.py` | rank pages for review: screen flags, lexicon near-misses, leftover leader errors, disagreement with second-reader models |
| `review_crops.py` | render a page as column crops for reading against the scan |
| `review_fixes.py` | apply reviewed fixes (`data/processed/ocr/review/fixes.jsonl`, each with reviewer and note); fully verified pages (`groundtruth/*.gt.txt`) replace the OCR text |
| `score_pilot.py` | CER against the 2019-4 text layer and hand-corrected pages (`data/processed/ocr/groundtruth/`), spelling and leader checks, per model, raw and corrected |

ALICE layout: `/zfsstore/user/denneysc/kjyg_ocr/{code,pdfs,output,logs}`, vLLM venv shared with
gei_textbooks (never install into it), weights in `/zfsstore/user/denneysc/.hf_cache`.

```bash
uv run --no-project --with pymupdf --with pillow --with numpy --with pandas python code/01b_ocr/prep_inputs.py
rsync -a --exclude __pycache__ code/01b_ocr/ alice3:/zfsstore/user/denneysc/kjyg_ocr/code/
rsync -a data/processed/ocr/pdfs/ alice3:/zfsstore/user/denneysc/kjyg_ocr/pdfs/
ssh alice3 'cd /zfsstore/user/denneysc/kjyg_ocr/code && sbatch --export=ALL,MODE=pilot,MODEL_KEY=qwen36 serve_and_ocr.slurm'
rsync -a alice3:/zfsstore/user/denneysc/kjyg_ocr/output/ data/processed/ocr/output/
uv run --no-project --with pymupdf --with rapidfuzz python code/01b_ocr/score_pilot.py data/processed/ocr/output/pilot_*
```

Hybrid correction (decided 2026-09-23): Qwen3.6 does the bulk OCR of all pages; the text then
goes through `postcorrect.py` (fixed rules) and `confusion.py` (look-alike syllables), and Claude Opus reviews in session only the pages
`build_review_queue.py` ranks highest, reading the flagged spans against 300 dpi crops.
Each reviewed correction is a line in `fixes.jsonl`; the corpus build applies rules, then
look-alike corrections, then fixes, then verified pages. A stratified sample of fully read pages gives the residual
error rate for the data appendix. Opus corrects the OCR text only; it is not a discourse
measure.

Pilot history: `pilot_v1_qwen36` (job 5088076, 2026-09-23) used the prompt without context at
200 dpi. Clean 2019-4 print came out at 0.5–1.0% CER, but low-resolution article scans were
converted to South Korean spelling (화폐 for 화페, 105 times in one article) and named 김정은 in
1988 and 2005 texts. The v2 pilot adds the context, 300 dpi and post-correction, and compares
models.
