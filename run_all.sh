#!/usr/bin/env bash
# run_all.sh — reproduce the kjyg analysis from the corpus and the stored coder outputs.
#
# Usage:  bash run_all.sh [stage]     stage ∈ {1,3,5,6,7,8,9,paper,all}   (default all)
#
# What runs here is deterministic and local: Python through uv with the pinned packages of
# requirements.txt, R (vars, tseries, urca, lmtest, nanoparquet, jsonlite, tidyverse, here;
# showtext and sysfonts for the figure font), and pdflatex + biber for the paper.
#
# What does not run here: the language-model coders. Their outputs are stored under outputs/
# as JSON lines and each stage only converts them to parquet. To call the coders again, see
# REPRODUCE.md (Jev needs an API key; Qwen and Gemma run on ALICE through alice/jobs/*.slurm).
# Stages 2 (fastText) and 4 (cue-word text analysis) were retired: nothing in the paper uses them.
set -euo pipefail
export PYTHONHASHSEED=0
cd "$(dirname "$0")"
STAGE="${1:-all}"
py() { uv run --python 3.12 --no-project --with-requirements requirements.txt python "$@"; }

prep_passages() {
  [ -f data/processed/function/passages.parquet ] || py code/05_function_coding/01_segment_passages.py
}

stage1() {
  echo "== Stage 1: the count (anchors per article, quarterly net density) =="
  py code/01_classify/04_keyword_baseline.py        # outputs/classification/keyword_baseline.jsonl
  py code/01_classify/06_density_series.py          # outputs/timeseries/density_series.csv
  # The EXAONE article labels (outputs/classification/labels.jsonl; replication R2) are a
  # stored ALICE run: alice/jobs/classify_exaone.slurm, see REPRODUCE.md.
}

stage3() {
  echo "== Stage 3: the timing test on the count =="
  Rscript code/03_timeseries/01_build_series.R      # outputs/timeseries/quarterly_series.csv
  Rscript code/03_timeseries/02_var_granger.R       # replication R2: VAR and Granger
  Rscript code/03_timeseries/03_figures.R           # main Figure 1 (01_timeline)
  py code/03_timeseries/04_legitimation.py          # local projections in both directions (SI tab:si-lp, symmetry)
  py code/03_timeseries/06_measures_leadlag.py      # two measures and the wider lexicon
  py code/03_timeseries/05_leadlag_by_era.py        # replication Figure R2 (06_era_forest); era windows
  py code/03_timeseries/10_outcome_measures.py      # replication R1: operationalizations of the count
  py code/03_timeseries/11_policy_arms.py           # the three kinds of measure at h=3
  py code/03_timeseries/16_arms_horizons.py         # SI S5: the kinds at every horizon, randomization p
  py code/03_timeseries/12_event_study.py           # replication Figure R1 (08_eventstudy)
  py code/03_timeseries/13_implied_series.py        # 11_implied_main: kept as an output
  py code/03_timeseries/09_granger_diagnostic.py    # replication R2: from Granger to the projection
  py code/03_timeseries/14_vocab_split.py           # main Figure 2 (12_measure_views); replication Figure R5 (13_vocab_split)
  py code/03_timeseries/15_robustness.py            # SI S4: horizons, pre-trend, sensitivity
  py code/03_timeseries/17_review_checks.py         # SI S4--S5: kinds estimated jointly, reverse-projection intervals
  py code/03_timeseries/18_sili_path.py             # practical-benefit quarterly share (sili_path.csv)
}

stage5() {
  echo "== Stage 5: rhetorical acts and peak-issue content (stored Jev, Qwen3.6 and Sonnet codes) =="
  py code/05_function_coding/01_segment_passages.py # data/processed/function/passages.{parquet,jsonl}
  py code/05_function_coding/02_code_jev.py --finish    # stored JSONL -> parquet (no API call)
  py code/05_function_coding/03_code_vllm.py --finish
  [ -f data/processed/function/third_sample.csv ] || py code/05_function_coding/07_code_third.py build
  py code/05_function_coding/07_code_third.py ingest    # stored third_batches/*.json -> sonnet_scores.parquet
  py code/05_function_coding/04_agreement.py
  py code/05_function_coding/05_estimate.py
  py code/05_function_coding/06_paper_assets.py     # SI S9 tables and replication R7 tables/figures
  py code/05_function_coding/08_comparators.py      # replication R7: reform writing against other writing (needs Stage 7 parquets)
  py code/05_function_coding/09_main_figure.py      # replication Figure R7 (27_function_comparison)
  py code/05_function_coding/10_package_content.py  # main Table 2, SI S8, replication R6 (needs Stages 7 and 8)
  py code/05_function_coding/11_package_figure.py   # main Figure 6 (28_package_content), SI Figure S1 (29_package_issues); needs 10
}

stage6() {
  echo "== Stage 6: pairwise comparison of articles (stored Jev and Qwen3.6 judgments) =="
  py code/06_pairwise/01_build_pairs.py
  py code/06_pairwise/02_code_jev.py --finish
  py code/06_pairwise/03_code_vllm.py --finish
  py code/06_pairwise/04_fit_bt.py
  py code/06_pairwise/05_validate.py                # replication R4: quality and validity of the pairwise scale
}

stage7() {
  echo "== Stage 7: the passage share and the checks on the count =="
  prep_passages
  py code/07_reform_share/01_code_jev.py --finish
  py code/07_reform_share/02_code_vllm.py --finish
  py code/07_reform_share/02b_code_ollama.py --out outputs/reform_share --finish
  py code/07_reform_share/03_estimate.py            # shares at h=3 and quarterly.csv
  py code/07_reform_share/04_decompose.py           # event quarters, passages in and out of reform writing
  py code/07_reform_share/05_horizons.py            # replication R4: the shares at every horizon
  py code/07_reform_share/06_joint.py               # SI S7 / replication R4: the joint test (about 4 min)
  py code/07_reform_share/07_dependence.py          # SI S7: quarter jackknife, 10,000 draws (about 15 min, 20 cores)
  py code/07_reform_share/02_code_vllm.py --out outputs/reform_share/v2 --finish   # second version of the question (Qwen3.6): stored JSONL -> parquet
  for k in 1 2 3; do                                 # third reading (worked examples, three cross-fitted sets): stored JSONL -> parquet
    py code/07_reform_share/02_code_vllm.py --out outputs/reform_share/v3 --name qwen_examples_$k --finish
  done
  [ -f outputs/human_validation/folds.csv ] || py code/09_human_validation/03_fewshot_sets.py
  py code/07_reform_share/09_third_reading.py       # third reading: one probability per passage, out of fold for hand-coded passages
  py code/07_reform_share/08_second_version.py      # SI S7: the share under the later readings, beside the first (about 5 min)
  py code/03_timeseries/19_word_dependence.py       # SI S7: which words make up the count (about 20 min)
  py code/03_timeseries/20_policy_checks.py         # SI S3: excluded timeline items added back
  py code/03_timeseries/21_era_breadth.py           # replication R3: breadth of the vocabulary by period
  py code/03_timeseries/23_era_split.py             # replication Figure R3 (21_era_split): before and under Kim Jong-un
  py code/03_timeseries/24_opening_dip.py           # replication R3: the fall in opening vocabulary
  py code/03_timeseries/25_first_year.py            # the first-year and two-year searches (the paper's randomization p)
  py code/03_timeseries/26_ri_histogram.py          # randomization histogram; needs 25
  py code/03_timeseries/30_packages.py              # main Figure 5 (26_packages); SI S6: the two broadest packages against the other six
  py code/03_timeseries/31_ri_intervals.py          # randomization intervals for main Figures 3 and 4 (about 3 min); needs 16 and 24
  py code/03_timeseries/27_kinds_figure.py          # main Figure 4 (23_kinds); needs 31
  py code/03_timeseries/28_lp_path.py               # main Figure 3 (25_lp_path); needs 31, asserts the committed betas
  py code/03_timeseries/22_dependence_tables.py     # SI and replication tables built from the outputs above
}

stage8() {
  echo "== Stage 8: what the reform passages are about =="
  [ -f outputs/human_validation/key.csv ] || py code/09_human_validation/01_sample.py
  py code/08_reform_content/01_describe.py          # replication Figure R4 (19_reform_content); keyness and themes
  py code/08_reform_content/02_by_era.py            # replication R6 era table (reform_content_eras) and period table
  py code/08_reform_content/03_readings.py          # replication R6: themes under each reading and human coder answers
}

stage9() {
  echo "== Stage 9: the passage readings against the human coder =="
  prep_passages
  py code/09_human_validation/01_sample.py          # redraws the sample and checks it against the key already sent
  py code/09_human_validation/03_fewshot_sets.py    # folds and worked-example sets for the third reading (seeded; reproduces the committed files)
  py code/09_human_validation/02_score.py           # outputs/human_validation/{agreement,shares,bands}.csv
}

paper() {
  echo "== Paper: tables from outputs/, figures into paper/figures/, then the main, submission SI and replication PDFs =="
  py code/03_timeseries/29_prose_numbers.py         # the numbers stated only in prose -> outputs/tables/prose_numbers.csv
  py paper/make_tables.py
  make -C paper
  py paper/make_crosswalk.py                        # docs/crosswalk.md: every exhibit and the script behind it
  {
    echo "# Python (uv) environment"
    uv run --python 3.12 --no-project --with-requirements requirements.txt python -m pip list 2>/dev/null || cat requirements.txt
    echo ""
    echo "# R sessionInfo()"
    Rscript -e "sessionInfo()" 2>/dev/null || true
  } > outputs/session_info.txt
}

case "$STAGE" in
  1) stage1;; 3) stage3;; 5) stage5;; 6) stage6;; 7) stage7;; 8) stage8;; 9) stage9;; paper) paper;;
  all)
    stage1
    stage3
    prep_passages
    py code/09_human_validation/01_sample.py
    py code/09_human_validation/03_fewshot_sets.py
    stage7
    py code/09_human_validation/02_score.py
    stage8
    stage5
    stage6
    paper
    ;;
  2|4) echo "stage $STAGE was retired (see the header of this file)"; exit 1;;
  *) echo "unknown stage: $STAGE"; exit 1;;
esac
echo "done: $STAGE"
