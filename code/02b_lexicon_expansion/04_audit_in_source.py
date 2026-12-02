# -*- coding: utf-8 -*-
"""Audit: were the extracted candidate terms present in the articles they were extracted from?

The extraction prompt (01_extract_terms.py) runs on articles with zero canonical anchors, so a
proposed anchor term cannot be in its source article; the raw output nonetheless contains such
echoes (and other absent terms). This audit measures, per model, the share of proposed terms
present in their source article, and checks that every term that went to term-by-term validation
(term_validation.csv) occurs in at least one of its source articles. It reads the committed
candidate files and the v1 corpus the discovery was run on; it does not change the lexicon.

Writes outputs/lexicon_expansion/in_source_check.csv (one row per validated term) and prints the
per-model rates.

    uv run --no-project --with pandas --with pyarrow python code/02b_lexicon_expansion/04_audit_in_source.py
"""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "outputs/lexicon_expansion"
despace = lambda s: re.sub(r"\s+", "", str(s))  # noqa: E731

c = pd.read_parquet(ROOT / "data/corpus/kjyg_v1.parquet", columns=["title", "year_issue", "content"])
c["id"] = [hashlib.sha1(f"{t}||{y}".encode()).hexdigest()[:16] for t, y in zip(c.title, c.year_issue)]
hay = dict(zip(c.id, (c.title.fillna("") + c.content.fillna("")).map(despace)))

src = {}
for f in sorted(EXP.glob("candidates_*.jsonl")):
    tot = ins = 0
    for line in open(f, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        h = hay.get(r["id"], "")
        for t in r.get("terms", []):
            d = despace(t)
            present = d in h
            tot += 1; ins += present
            s = src.setdefault(d, {"proposals": 0, "in_source": 0})
            s["proposals"] += 1; s["in_source"] += present
    print(f"[in-source] {f.name}: {ins:,} of {tot:,} proposed terms present in their source article ({ins/tot:.1%})")

val = pd.read_csv(EXP / "term_validation.csv")
out = pd.DataFrame([{"term": t, "final_bin": b, **src.get(despace(t), {"proposals": 0, "in_source": 0})}
                    for t, b in zip(val.term, val.final_bin)])
out.to_csv(EXP / "in_source_check.csv", index=False)
n_ok = int((out.in_source >= 1).sum())
print(f"[in-source] validated terms present in at least one source article: {n_ok} of {len(out)}")
assert n_ok == len(out), "a validated term was never present in its source article"
