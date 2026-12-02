# Archived: pairwise run on net reform *stance* (2026-09-30)

This first Stage 6 run asked "which article argues more for loosening the command economy", with
defence of re-centralization ranked below neutral (contract `kjyg-pairwise-v1`, questions hash
7f4d12cf3778a9a6). That is a stance construct. The paper measures how much the journal *discusses*
domestic economic-management reform (Methods: "how much reform vocabulary the journal prints each
quarter"; the introduction's policy-information argument). The run was therefore replaced by one
that asks about discussion (`kjyg-pairwise-v2`, `code/06_pairwise/questions.json`). The Qwen stance
job (ALICE 5119886) was cancelled part-way; its partial output is on ALICE under
`kjyg_pairwise/archive_stance_2026-09-30/`.

Jev results, all 50,576 requests ($19.47):
- **Reliability.** Held-out accuracy 94.8% [93.8, 95.6]; ICI against the graded judgment 0.052;
  retest same winner 99.2%; transitive triangles 99.8% of 607.
- **Articles.** Spearman ρ with the net anchor count 0.38. Mean score by Stage 1 label: reform
  +1.92, neither −0.21, retrench −1.38.
- **Quarters.** r with net_density 0.25 (0.29 within era). h=3 local projection β = +0.07
  (p = 0.51).
- **Exploratory.** The EXAONE label series gives β₃ = +0.04 (p = 0.35) and correlates 0.60 with the
  stance series.

Reading: the average argued stance of what the journal prints does not move after a measure. This
is not a test of the paper's claim, which is about the volume of reform discussion.

Files: the Jev responses, the BT scores and diagnostics, the validation csvs, the figure and tables
as they were, and `code/` holds the question file, design memo and fit/validation scripts as run.
