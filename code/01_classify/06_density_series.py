# -*- coding: utf-8 -*-
"""Continuous reform-discourse-intensity series from the seed lexicon.

The LLM classifier (Stage 1) measures explicit reform *advocacy* conservatively
in this euphemism-heavy genre. As a complementary, more granular discourse signal
we measure the SALIENCE of reform vocabulary per quarter: the mean number of
distinct reform-anchor seed terms present per article (and the retrench analogue).
This is a transparent lexical-salience measure (cf. dictionary methods) and the
primary discourse series carried into the Stage 3 lead/lag analysis.

Reads outputs/classification/keyword_baseline.jsonl (per-article reform_hits /
retrench_hits from 04_keyword_baseline.py) and writes a quarterly series.

Run:  python code/01_classify/06_density_series.py
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs" / "classification" / "keyword_baseline.jsonl"
OUT = ROOT / "outputs" / "timeseries" / "density_series.csv"


def main():
    d = pd.read_json(BASE, lines=True)
    d["year"] = d.year_issue.str.split("-").str[0].astype(int)
    d["quarter"] = d.year_issue.str.split("-").str[1].astype(int)
    g = d.groupby(["year", "quarter"], as_index=False).agg(
        n_articles=("id", "size"),
        reform_density=("reform_hits", "mean"),       # mean distinct reform terms / article
        retrench_density=("retrench_hits", "mean"),
        reform_any_share=("reform_hits", lambda s: (s > 0).mean()),
        retrench_any_share=("retrench_hits", lambda s: (s > 0).mean()),
    )
    g["net_density"] = g.reform_density - g.retrench_density
    g["year_issue"] = g.year.astype(str) + "-" + g.quarter.astype(str)
    g["qdate"] = g.year + (g.quarter - 0.5) / 4
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cols = ["year_issue", "year", "quarter", "qdate", "n_articles",
            "reform_density", "retrench_density", "net_density",
            "reform_any_share", "retrench_any_share"]
    g[cols].sort_values(["year", "quarter"]).to_csv(OUT, index=False)
    print(f"[density] wrote {len(g)} quarters -> {OUT}")
    print("[density] reform_density by decade (mean):")
    d["dec"] = (d.year // 10 * 10).astype(str) + "s"
    print(d.groupby("dec").reform_hits.mean().round(2).to_string())


if __name__ == "__main__":
    main()
