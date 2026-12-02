# -*- coding: utf-8 -*-
"""M2 council — consensus reform_class across the kept models, with abstention.

Turns the cross-family fragility into a calibrated uncertainty measure: per article,
the council label is the MAJORITY reform_class among the kept models; a tie / no
majority becomes `ambiguous` (the council ABSTAINS). The abstention rate is itself a
reported finding -- the share of this euphemistic genre that current models cannot
agree on. Optionally confidence-weighted if the inputs carry a per-class probability.

  python code/01_classify/09_council.py A.jsonl B.jsonl C.jsonl --names exaone7.8b exaone32b qwen72b

Output: outputs/classification/council_labels.jsonl (id, year_issue, council_class,
votes, n_models, unanimous, abstain) + a printed summary (abstention rate, distribution,
pairwise agreement).
"""
import argparse, json
from collections import Counter
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "classification" / "council_labels.jsonl"


def majority(votes, agree=0.5):
    """Return (label, unanimous). Abstain ('ambiguous') unless the top label's share
    exceeds `agree` (0.5 = strict majority; 1.0 = unanimous-or-abstain)."""
    c = Counter(votes)
    if not c:
        return "ambiguous", False
    top, n = c.most_common(1)[0]
    frac = n / len(votes)
    ok = (n == len(votes)) if agree >= 1.0 else (frac > agree)
    return (top, n == len(votes)) if ok else ("ambiguous", False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="kept-model label jsonl files")
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--agree", type=float, default=0.5,
                    help="required top-label share (0.5=majority, 1.0=unanimous-or-abstain)")
    a = ap.parse_args()
    names = a.names or [Path(f).stem for f in a.files]
    if len(names) != len(a.files):
        raise SystemExit("--names must match number of files")

    frames = []
    for f, nm in zip(a.files, names):
        d = pd.read_json(f, lines=True)[["id", "year_issue", "reform_class"]].copy()
        d = d[d.reform_class != ""].rename(columns={"reform_class": nm})
        frames.append(d.set_index(["id", "year_issue"])[nm])
    m = pd.concat(frames, axis=1, join="inner").reset_index()
    print(f"[council] {len(m)} articles labelled by all {len(names)} models: {names}")

    recs, abstain = [], 0
    for _, row in m.iterrows():                 # iterrows: safe with dotted column names
        votes = [row[nm] for nm in names]
        lab, unan = majority(votes, agree=a.agree)
        if lab == "ambiguous":
            abstain += 1
        recs.append({"id": row["id"], "year_issue": row["year_issue"], "council_class": lab,
                     "votes": dict(Counter(votes)), "n_models": len(names),
                     "unanimous": unan, "abstain": lab == "ambiguous"})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for x in recs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    dist = Counter(x["council_class"] for x in recs)
    unan = sum(1 for x in recs if x["unanimous"])
    print(f"[council] abstention(ambiguous) = {abstain}/{len(recs)} ({100*abstain/len(recs):.1f}%)")
    print(f"[council] unanimous = {unan}/{len(recs)} ({100*unan/len(recs):.1f}%)")
    print(f"[council] council_class distribution = {dict(dist)}")
    print(f"[council] wrote {OUT}")


if __name__ == "__main__":
    main()
