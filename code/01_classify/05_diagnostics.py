# -*- coding: utf-8 -*-
"""Stage 1 diagnostics + validation against the keyword baseline.

Profiles the EXAONE labels (class/subtype/flag distributions, parse health) and
compares them to the rule-based keyword baseline (04_keyword_baseline.py):
agreement, Cohen's kappa, and the confusion matrix. Writes a JSON + prints a
summary. Human hand-coding is the gold standard but is deferred in the autonomous
run; the keyword baseline is the available external reference.

Run:  python code/01_classify/05_diagnostics.py
"""
import json
from pathlib import Path
from collections import Counter
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LABELS = ROOT / "outputs" / "classification" / "labels.jsonl"
BASELINE = ROOT / "outputs" / "classification" / "keyword_baseline.jsonl"
OUT = ROOT / "outputs" / "classification" / "validation" / "diagnostics.json"
CLASSES = ["reform", "retrench", "neither"]


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    return (po - pe) / (1 - pe) if pe != 1 else float("nan")


def main():
    df = pd.read_json(LABELS, lines=True)
    df["year"] = df["year_issue"].str.split("-").str[0].astype(int)
    df["decade"] = (df["year"] // 10 * 10).astype(str) + "s"
    n = len(df)
    rep = {"n_labelled": int(n)}

    # --- label health ---
    rep["parse_error_rate"] = round(float(df.get("parse_error", pd.Series([False]*n)).mean()), 4)
    rep["oov_rate"] = round(float(df.get("oov", pd.Series([False]*n)).mean()), 4)
    rep["reform_class_dist"] = {k: int(v) for k, v in df["reform_class"].value_counts().items()}
    rep["reform_class_share"] = {k: round(v, 4) for k, v in df["reform_class"].value_counts(normalize=True).items()}
    rep["external_opening_n"] = int(df["external_opening"].fillna(False).astype(bool).sum())
    rep["sector_dist"] = {k: int(v) for k, v in df["sector"].value_counts().items()}
    rep["confidence_dist"] = {k: int(v) for k, v in df["confidence"].value_counts().items()}

    # subtypes (multi-label list column)
    sub = Counter()
    for s in df["subtypes"]:
        for t in (s if isinstance(s, list) else []):
            sub[t] += 1
    rep["subtype_counts"] = dict(sub.most_common())

    # by decade
    rep["reform_share_by_decade"] = {
        d: round(float((g["reform_class"] == "reform").mean()), 4)
        for d, g in df.groupby("decade")
    }
    rep["net_reform_by_decade"] = {
        d: round(float((g["reform_class"] == "reform").mean() - (g["reform_class"] == "retrench").mean()), 4)
        for d, g in df.groupby("decade")
    }

    # --- agreement vs keyword baseline ---
    if BASELINE.exists():
        bl = pd.read_json(BASELINE, lines=True)[["id", "reform_class"]].rename(
            columns={"reform_class": "baseline_class"})
        m = df[["id", "reform_class"]].merge(bl, on="id", how="inner")
        rep["baseline_n"] = int(len(m))
        rep["baseline_agreement"] = round(float((m["reform_class"] == m["baseline_class"]).mean()), 4)
        rep["baseline_kappa"] = round(cohen_kappa(m["reform_class"].tolist(),
                                                  m["baseline_class"].tolist()), 4)
        conf = pd.crosstab(m["reform_class"], m["baseline_class"])
        rep["baseline_confusion"] = conf.to_dict()
        # reform-vs-rest binary agreement (the headline construct)
        mb = (m["reform_class"] == "reform")
        bb = (m["baseline_class"] == "reform")
        rep["reform_binary_agreement"] = round(float((mb == bb).mean()), 4)
        rep["reform_binary_kappa"] = round(cohen_kappa(mb.tolist(), bb.tolist()), 4)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    print(f"\n[diag] wrote {OUT}")


if __name__ == "__main__":
    main()
