# -*- coding: utf-8 -*-
"""Stage 5 / 04 -- pilot diagnostics and two-coder agreement for the function scores.

There is no human gold standard (author decision 2026-09-23). Validation rests on three things this
script reports: (1) each coder's own score distribution and confidence (share of passages in the
uncertain band 0.35-0.65 per code; how often no code reaches 0.5; the correlation matrix of the five
codes, which should NOT be near-identity if the questions separate); (2) agreement between the two
independent coders, Jev and the open model (Pearson r of probabilities, Cohen's kappa and raw
agreement on 0.5-thresholded labels, overall and by leader era); (3) the disagreement set itself,
written out with the passage text so it can be read.

Runs with whichever score files exist:
    outputs/function/jev_scores.parquet     (02_code_jev.py)
    outputs/function/vllm_scores.parquet    (03_code_vllm.py)
Writes:
    outputs/tables/function_pilot.csv        per coder x code: mean, quantiles, uncertain share
    outputs/tables/function_code_corr.csv    per coder: 5x5 correlation of the codes
    outputs/tables/function_agreement.csv    per code (and era): r, kappa, agreement, n
    outputs/function/exemplars.md            top-8 passages per code per coder (highest p)
    outputs/function/disagreements.csv       passages where the coders differ most, with text

    uv run --no-project --with pandas --with pyarrow --with numpy python code/05_function_coding/04_agreement.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FN = ROOT / "outputs/function"
TAB = ROOT / "outputs/tables"
CODES = ["justify", "define", "prescribe", "mobilize", "other"]
P = [f"p_{c}" for c in CODES]
ERA = lambda y: np.where(y <= 1994, "KIS", np.where(y <= 2011, "KJI", "KJU"))  # noqa: E731


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else np.nan, po


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    passages = pd.read_parquet(ROOT / "data/processed/function/passages.parquet",
                               columns=["passage_id", "year_issue", "year", "title", "text"])
    coders = {}
    for name in ("jev", "vllm", "sonnet"):          # sonnet: third coder on a sample only (07_code_third.py)
        f = FN / f"{name}_scores.parquet"
        if f.exists():
            coders[name] = pd.read_parquet(f, columns=["passage_id"] + P).merge(passages, on="passage_id")
    if not coders:
        raise SystemExit("no score files yet")

    # ---- 1. per-coder distributions and confidence
    pilot, corr = [], []
    for name, d in coders.items():
        for c in CODES:
            p = d[f"p_{c}"].dropna()
            pilot.append({"coder": name, "code": c, "n": len(p), "mean": p.mean(), "q10": p.quantile(.1),
                          "median": p.median(), "q90": p.quantile(.9), "share_ge_0.5": (p >= .5).mean(),
                          "uncertain_0.35_0.65": p.between(.35, .65).mean()})
        pilot.append({"coder": name, "code": "(no code >= 0.5)", "n": len(d),
                      "share_ge_0.5": (d[P[:4]].max(axis=1) < .5).mean()})
        cm = d[P].corr().round(3); cm.insert(0, "coder", name); corr.append(cm)
    pd.DataFrame(pilot).round(3).to_csv(TAB / "function_pilot.csv", index=False)
    pd.concat(corr).to_csv(TAB / "function_code_corr.csv")
    print(pd.DataFrame(pilot).round(2).to_string(index=False))

    # ---- 2. exemplars: highest-probability passages per code, per coder
    with (FN / "exemplars.md").open("w", encoding="utf-8") as fh:
        fh.write("# Highest-probability passages per code (for reading, not for the paper)\n")
        for name, d in coders.items():
            for c in CODES:
                fh.write(f"\n## {name}: {c}\n")
                for r in d.nlargest(8, f"p_{c}").itertuples():
                    fh.write(f"\n**{r.year_issue} | p={getattr(r, f'p_{c}'):.2f} | {r.title}**\n\n{r.text}\n")

    # ---- 3. pairwise coder agreement (every pair present, on their common passages)
    names = list(coders)
    if len(names) >= 2:
        rows = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                na, nb = names[i], names[j]
                m = coders[na].merge(coders[nb][["passage_id"] + P], on="passage_id", suffixes=(f"_{na}", f"_{nb}"))
                if "sonnet" in (na, nb):     # agreement on the random sample only, not the chosen disagreements
                    rnd = pd.read_csv(ROOT / "data/processed/function/third_sample.csv")
                    m = m[m.passage_id.isin(set(rnd[rnd.part == "random"].passage_id))]
                m["era"] = ERA(m.year)
                for scope, g in [("all", m)] + [(e, m[m.era == e]) for e in ("KIS", "KJI", "KJU")]:
                    for c in CODES:
                        x, y = g[f"p_{c}_{na}"], g[f"p_{c}_{nb}"]
                        ok = x.notna() & y.notna()
                        if ok.sum() < 20:
                            continue
                        k, po = kappa(x[ok] >= .5, y[ok] >= .5)
                        rows.append({"pair": f"{na}-{nb}", "scope": scope, "code": c, "n": int(ok.sum()),
                                     "r": x[ok].corr(y[ok]), "kappa_0.5": k, "agreement_0.5": po,
                                     f"share_a": (x[ok] >= .5).mean(), f"share_b": (y[ok] >= .5).mean()})
        ag = pd.DataFrame(rows).round(3)
        ag.to_csv(TAB / "function_agreement.csv", index=False)
        print(ag[ag.scope == "all"].to_string(index=False))
        # composition on the third coder's random sample, all coders side by side
        if "sonnet" in coders:
            samp = pd.read_csv(ROOT / "data/processed/function/third_sample.csv")
            ids = set(samp[samp.part == "random"].passage_id)
            side = pd.DataFrame({n: d[d.passage_id.isin(ids)][P].mean() for n, d in coders.items()}).round(3)
            side.to_csv(TAB / "function_sample_composition.csv")
            print("[agreement] composition on the random sample:\n" + side.to_string())
            # event-time check on the stratified sample, every coder on the same passages:
            # within-era (post tau+1..+4 minus baseline) and (pre tau-4..-1 minus baseline), mean over eras
            st = samp[samp.part == "random"][["passage_id", "stratum"]]
            st[["era", "win"]] = st.stratum.str.split("|", expand=True)
            rng = np.random.default_rng(20260923)
            rows_s = []
            for n, d in coders.items():
                m = d[["passage_id"] + P].merge(st, on="passage_id")
                for c in CODES:
                    col = f"p_{c}"
                    def diff(x, w):
                        return np.mean([x[(x.era == e) & (x.win == w)][col].mean() - x[(x.era == e) & (x.win == "baseline")][col].mean()
                                        for e in ("KIS", "KJI", "KJU")])
                    for w in ("post_1_4", "pre_-4_-1"):
                        bs = [diff(m.sample(len(m), replace=True, random_state=int(rng.integers(1e9))), w) for _ in range(300)]
                        rows_s.append({"coder": n, "code": c, "window": w, "diff_vs_baseline": diff(m, w), "se": float(np.std(bs)), "n": len(m)})
            ev = pd.DataFrame(rows_s).round(4)
            ev.to_csv(TAB / "function_sample_eventtime.csv", index=False)
            print("[agreement] sample event-time check:\n" + ev.pivot_table(index=["code"], columns=["coder", "window"], values="diff_vs_baseline").round(3).to_string())
    # adjudication: on the Jev-Qwen disagreement part of the third coder's sample, whom does Sonnet side with?
    if {"jev", "vllm", "sonnet"} <= set(coders):
        samp = pd.read_csv(ROOT / "data/processed/function/third_sample.csv")
        dis = set(samp[samp.part == "disagreement"].passage_id)
        m = (coders["jev"][["passage_id"] + P].merge(coders["vllm"][["passage_id"] + P], on="passage_id", suffixes=("_j", "_v"))
             .merge(coders["sonnet"][["passage_id"] + P], on="passage_id"))
        m = m[m.passage_id.isin(dis)]
        adj = []
        for c in CODES:
            j, v, s3 = m[f"p_{c}_j"], m[f"p_{c}_v"], m[f"p_{c}"]
            split = (j >= .5) != (v >= .5)
            adj.append({"code": c, "n_passages": len(m), "n_split_at_0.5": int(split.sum()),
                        "sonnet_sides_jev": ((s3 >= .5) == (j >= .5))[split].mean() if split.any() else np.nan,
                        "r_sonnet_jev": s3.corr(j), "r_sonnet_vllm": s3.corr(v),
                        "mean_jev": j.mean(), "mean_vllm": v.mean(), "mean_sonnet": s3.mean()})
        adj = pd.DataFrame(adj).round(3)
        adj.to_csv(TAB / "function_adjudication.csv", index=False)
        print("[agreement] adjudication on the disagreement set:\n" + adj.to_string(index=False))
    if {"jev", "vllm"} <= set(coders):
        a, b = coders["jev"], coders["vllm"]
        m = a.merge(b[["passage_id"] + P], on="passage_id", suffixes=("_jev", "_vllm"))
        m["max_gap"] = np.nanmax(np.abs(m[[f"{p}_jev" for p in P]].to_numpy() - m[[f"{p}_vllm" for p in P]].to_numpy()), axis=1)
        m.nlargest(300, "max_gap")[["passage_id", "year_issue", "title", "max_gap"] +
                                  [f"{p}_{s}" for p in P for s in ("jev", "vllm")] + ["text"]] \
            .round(3).to_csv(FN / "disagreements.csv", index=False)
        print(f"[agreement] wrote {TAB/'function_agreement.csv'} and {FN/'disagreements.csv'}")


if __name__ == "__main__":
    main()
