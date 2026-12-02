# -*- coding: utf-8 -*-
"""Stage 7 / 09: assemble the third reading of the passage question into one probability per passage.

The third reading (00_design.md, "Additions of 2026-11-11 (afternoon)") has Qwen3.6 answer the first
version of the question after seeing passages the human coder answered, with his reasons. Three
example sets were built by cross-fitting (code/09_human_validation/03_fewshot_sets.py), and the
4,526 target passages were coded once per set (alice/jobs/reform_share_v3_fewshot.slurm).

For each passage this script keeps one probability:
  a hand-coded passage    the answer from the example set built without its fold (out of fold);
  another re-read passage the mean over the three example sets;
  a passage not re-read   0: the first version's coders all clearly rejected it, and the human coder
                          rejected all 57 sampled passages of that band.

Writes outputs/reform_share/v3/qwen_passages.parquet (every passage, same columns the other readings
use, plus the per-set probabilities) and v3/assembly.csv (how the three sets agree, and what the
re-read sample of the clearly-no band shows).

    uv run --python 3.12 --no-project --with-requirements requirements.txt python code/07_reform_share/09_third_reading.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V3 = ROOT / "outputs/reform_share/v3"
HV = ROOT / "outputs/human_validation"
SETS = (1, 2, 3)


def main() -> None:
    p = pd.read_parquet(ROOT / "data/processed/function/passages.parquet", columns=["passage_id", "id"])
    for k in SETS:
        s = pd.read_parquet(V3 / f"qwen_examples_{k}_passages.parquet", columns=["passage_id", "p_reform"])
        p = p.merge(s.drop_duplicates("passage_id").rename(columns={"p_reform": f"p_set{k}"}), on="passage_id", how="left")
    sets = [f"p_set{k}" for k in SETS]
    p["reread"] = p[sets].notna().all(axis=1)
    assert p[sets].notna().any(axis=1).equals(p.reread), "a passage was coded by some example sets and not others"

    folds = pd.read_csv(HV / "folds.csv")[["passage_id", "fold"]]
    p = p.merge(folds, on="passage_id", how="left")
    p["out_of_fold"] = p.fold.notna()
    assert p.loc[p.out_of_fold, "reread"].all(), "a hand-coded passage was not re-read"
    oof = np.select([p.fold == k for k in SETS], [p[f"p_set{k}"] for k in SETS], default=np.nan)
    p["p_reform"] = np.where(p.out_of_fold, oof, np.where(p.reread, p[sets].mean(axis=1), 0.0))
    assert p.p_reform.notna().all()
    V3.mkdir(parents=True, exist_ok=True)
    p[["passage_id", "id", "p_reform", *sets, "reread", "out_of_fold"]].to_parquet(V3 / "qwen_passages.parquet", index=False)

    key = pd.read_csv(HV / "key.csv")[["passage_id", "band"]]
    r = p[p.reread]
    rows = [("passages re-read", len(r)), ("passages not re-read, taken as no", int((~p.reread).sum())),
            ("passages at or above 0.5", int((p.p_reform >= 0.5).sum())),
            ("share of all passages at or above 0.5", float((p.p_reform >= 0.5).mean()))]
    for a, b in ((1, 2), (1, 3), (2, 3)):
        rows.append((f"correlation between example sets {a} and {b}", float(r[f"p_set{a}"].corr(r[f"p_set{b}"]))))
        rows.append((f"same side of 0.5, sets {a} and {b}", float(((r[f"p_set{a}"] >= .5) == (r[f"p_set{b}"] >= .5)).mean())))
    no = p.merge(key[key.band == "no"], on="passage_id")
    rows.append(("sampled clearly-no passages re-read", len(no)))
    rows.append(("of those, at or above 0.5", int((no.p_reform >= 0.5).sum())))
    out = pd.DataFrame(rows, columns=["item", "value"])
    out.to_csv(V3 / "assembly.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
