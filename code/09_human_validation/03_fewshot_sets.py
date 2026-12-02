# -*- coding: utf-8 -*-
"""Stage 9 / 03: worked examples from the human coding, for a third reading of the passage question.

Rewording the question did not reproduce the human coder's line (question v2). This script prepares
a reading in which the model answers the *first* version of the question, the one the human coder
answered, after seeing passages he coded with his answer and his written reason.

Cross-fitting keeps every check honest. The 179 coded passages are split into three folds,
stratified by his answer, by band and by whether he marked the answer as sure. Example set k is
drawn only from the folds other than k: 12 passages he accepted and 12 he rejected (9 of them from
the bands where the models said yes or were unsure, the hard cases, and 3 from the clearly-no
band). An example is never one of his guesses (confidence 1): answers he marked sure are taken
first, then answers he marked fairly sure. A coded passage is judged with the
set built without its fold, so its own answer is never in its prompt. An uncoded passage is judged
with all three sets and the three probabilities are averaged.

Only passages the first version's coders did not all clearly reject are re-read (the uncertain and
clearly-yes bands, 4,446 passages), plus the sampled passages of the clearly-no band as a check.
The clearly-no band is otherwise taken as no: the human coder rejected all 57 of its sampled
passages.

Writes
  code/07_reform_share/fewshot/examples_{1,2,3}.json   the three example sets
  outputs/human_validation/folds.csv                   fold of each coded passage, and which sets use it
  outputs/human_validation/targets_v3.jsonl            the passages to re-read, as a coder sees them

    uv run --python 3.12 --no-project --with-requirements requirements.txt python code/09_human_validation/03_fewshot_sets.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / "human_validation"
FEW = ROOT / "code" / "07_reform_share" / "fewshot"
SHEET = ROOT / "data" / "human_coding" / "kjyg_reform_coding_240.xlsx"
SEED, K = 20261111, 3
N_YES, N_NO_HARD, N_NO_EASY = 12, 9, 3

_s = importlib.util.spec_from_file_location("sample", HERE / "01_sample.py")
S = importlib.util.module_from_spec(_s)
_s.loader.exec_module(S)


def main() -> None:
    p = S.load()                                              # every passage with its v1 band
    key = pd.read_csv(OUT / "key.csv")
    h = pd.read_excel(SHEET, sheet_name="Coding")[["item", "reform", "confidence", "comment"]]
    d = key.merge(h, on="item")
    d = d[d.reform.isin(["Yes", "No"])].merge(p[["passage_id", "title", "text"]], on="passage_id")
    assert d.comment.notna().all(), "a coded passage has no written reason"
    rng = np.random.default_rng(SEED)

    # folds, stratified by answer, band and whether he was sure
    d["sure"] = d.confidence == 3
    d["fold"] = 0
    for _, g in d.groupby(["reform", "band", "sure"]):
        order = rng.permutation(len(g))
        d.loc[g.index[order], "fold"] = np.arange(len(g)) % K + 1

    FEW.mkdir(parents=True, exist_ok=True)
    for k in range(1, K + 1):
        pool = d[(d.fold != k) & (d.confidence >= 2)]           # never a guess

        def take(g: pd.DataFrame, n: int) -> pd.DataFrame:      # sure answers first, then fairly sure, each in random order
            g = g.iloc[rng.permutation(len(g))]
            return g.sort_values("sure", ascending=False, kind="stable").iloc[:n]

        ex = pd.concat([take(pool[pool.reform == "Yes"], N_YES),
                        take(pool[(pool.reform == "No") & (pool.band != "no")], N_NO_HARD),
                        take(pool[(pool.reform == "No") & (pool.band == "no")], N_NO_EASY)])
        ex = ex.iloc[rng.permutation(len(ex))]                # mixed order, so the answer is not predictable from position
        d[f"in_set_{k}"] = d.item.isin(ex.item)
        assert not d.loc[d.fold == k, f"in_set_{k}"].any()
        assert len(ex) == N_YES + N_NO_HARD + N_NO_EASY, f"set {k}: too few confident answers to draw from"
        recs = [{"item": int(r.item), "confidence": int(r.confidence), "title": r.title, "text": r.text,
                 "answer": "예" if r.reform == "Yes" else "아니", "reason": " ".join(str(r.comment).split())}
                for r in ex.itertuples()]
        (FEW / f"examples_{k}.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"set {k}: {len(recs)} examples ({sum(r['answer'] == '예' for r in recs)} yes; "
              f"{sum(r['confidence'] == 3 for r in recs)} marked sure); "
              f"fold {k} holds {int((d.fold == k).sum())} coded passages ({int(((d.fold == k) & (d.reform == 'Yes')).sum())} yes)")
    d[["item", "passage_id", "band", "first_year", "reform", "confidence", "fold"] + [f"in_set_{k}" for k in range(1, K + 1)]].to_csv(
        OUT / "folds.csv", index=False)

    targets = p[(p.band != "no") | p.passage_id.isin(key.passage_id)]
    targets.sort_values("passage_id")[["passage_id", "id", "title", "prev_text", "text"]].to_json(
        OUT / "targets_v3.jsonl", orient="records", lines=True, force_ascii=False)
    print(f"targets: {len(targets):,} passages ({int((targets.band != 'no').sum()):,} outside the clearly-no band, "
          f"{int((targets.band == 'no').sum())} sampled inside it)")


if __name__ == "__main__":
    main()
