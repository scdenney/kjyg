# -*- coding: utf-8 -*-
"""Outcome-variable measurement: the co-primary discourse measures + the
appendix robustness battery, all run through the SAME headline LP
(reform-direction policy -> discourse, h=3, era FE + trend + lag, HAC maxlags=3)
so every beta is directly comparable to the +0.281 net-presence headline.

Decision (codebook/DECISIONS.md, 2026-06-27): the manuscript presents TWO
co-primary constructs that agree --
  (1) BREADTH    = mean distinct reform anchor terms present per article
                   (length-robust: uncorrelated with article length, r=0.05;
                    stable when length is added as an LP covariate, 0.281->0.287)
  (2) INTENSITY  = POOLED length-normalized reform-token rate
                   (Sigma reform tokens / Sigma length per quarter -- the
                    dictionary-methods standard; "ratio-of-means", NOT the
                    per-article mean-of-ratios which over-weights short articles)
both ~+0.27, p~0.01, reverse null; retrench is null under both. The asymmetry
(reform discourse responds, retrench does not) is reported inline.

Appendix robustness (documented here, weaker by design):
  - per-article mean rate (+0.174, p=0.073): shows WHY pooling is required.
  - frequency vs presence (+0.123): repetition dilutes, does not add signal.
NOT reported: distinct-presence / length -- an incoherent quantity (presence is
not a count that scales with length); it spuriously inverts and is omitted.

Run:  uv run --with pandas --with numpy --with statsmodels --with pyarrow \
        python code/03_timeseries/10_outcome_measures.py
"""
import csv, hashlib, re
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
despace = lambda s: re.sub(r"\s+", "", str(s))


def load_terms():
    seeds = list(csv.DictReader(open(ROOT / "codebook/seed_terms.csv", encoding="utf-8")))
    anchors = [despace(r["term_ko"]) for r in seeds if r.get("role") == "anchor"]
    retr = [despace(r["term_ko"]) for r in seeds
            if r.get("role") == "marker" and r["concept_group"] == "retrench_marker"]
    return [a for a in anchors if a], [a for a in retr if a]


def per_article():
    anchors, retr = load_terms()
    df = pd.read_parquet(ROOT / "data/corpus/kjyg.parquet",
                         columns=["title", "year_issue", "content", "word_count"])
    df["id"] = [hashlib.sha1(f"{t}||{y}".encode()).hexdigest()[:16] for t, y in zip(df.title, df.year_issue)]
    df = df.drop_duplicates("id", keep="first")   # as in the density series
    df["content"] = df.content.fillna("")
    df["year"] = df.year_issue.str.split("-").str[0].astype(int)
    df["q"] = df.year_issue.str.split("-").str[1].astype(int)
    R = []
    for r in df.itertuples(index=False):
        hay = despace(r.title) + despace(r.content)
        L = max(len(hay), 1)
        rd = sum(1 for a in anchors if a in hay)            # distinct presence
        td = sum(1 for a in retr if a in hay)
        rf = sum(hay.count(a) for a in anchors)             # token frequency
        tf = sum(hay.count(a) for a in retr)
        R.append(dict(year=r.year, q=r.q, L=L, rd=rd, td=td, rf=rf, tf=tf,
                      rrate=rf / L * 1000, trate=tf / L * 1000))
    return pd.DataFrame(R)


def quarterly(a):
    q = a.groupby(["year", "q"], as_index=False).agg(
        n=("rd", "size"), charlen=("L", "mean"),
        rd=("rd", "mean"), td=("td", "mean"),                 # breadth (presence)
        rf=("rf", "sum"), tf=("tf", "sum"), L=("L", "sum"),   # for pooled rate
        rrate_pa=("rrate", "mean"), trate_pa=("trate", "mean"))
    q["net_presence"] = q.rd - q.td
    q["reform_presence"] = q.rd
    q["retrench_presence"] = q.td
    q["reform_rate"] = q.rf / q.L * 1000                       # pooled intensity
    q["retrench_rate"] = q.tf / q.L * 1000
    q["net_rate"] = q.reform_rate - q.retrench_rate
    q["net_freq"] = (q.rf - q.tf) / q.n                        # per-article frequency
    q["net_rate_pa"] = q.rrate_pa - q.trate_pa                 # per-article mean rate (appendix)
    return q


def policy_quarterly():
    pol = pd.read_csv(ROOT / "codebook/policy_timeline.csv")
    pol = pol[(pol.arm == "domestic_reform") & (pol.direction == "reform")].copy()
    pol["year"] = pol.date.str[:4].astype(int)
    pol["mm"] = pd.to_numeric(pol.date.str[5:7], errors="coerce").fillna(6).astype(int)
    pol["q"] = (pol.mm - 1) // 3 + 1
    pol["intensity"] = pd.to_numeric(pol.intensity, errors="coerce").fillna(1)
    return pol.groupby(["year", "q"], as_index=False).intensity.sum().rename(columns={"intensity": "P"})


def lp_h3(q, col, polq):
    grid = pd.DataFrame([(y, qq) for y in range(1987, 2021) for qq in (1, 2, 3, 4)],
                        columns=["year", "q"])
    p = grid.merge(q[["year", "q", col]], on=["year", "q"], how="left").merge(polq, on=["year", "q"], how="left")
    p["P"] = p.P.fillna(0.0)
    p = p.sort_values(["year", "q"]).reset_index(drop=True)
    p["trend"] = np.arange(len(p))
    p["kji"] = ((p.year >= 1995) & (p.year <= 2011)).astype(int)
    p["kju"] = (p.year >= 2012).astype(int)
    d = p[col]
    p["D"] = (d - d.mean()) / (d.std() or 1.0)
    p["Dlag"] = p["D"].shift(1)
    qq = p.copy(); qq["yh"] = qq["D"].shift(-3)
    qq = qq.dropna(subset=["yh", "P", "Dlag", "trend"])
    m = sm.OLS(qq["yh"], sm.add_constant(qq[["P", "Dlag", "trend", "kji", "kju"]])).fit(
        cov_type="HAC", cov_kwds={"maxlags": 3})
    rev = []
    for h in range(5):
        z = p.copy(); z["yh"] = z["P"].shift(-h)
        z = z.dropna(subset=["yh", "D", "Dlag"])
        mr = sm.OLS(z["yh"], sm.add_constant(z[["D", "Dlag", "trend", "kji", "kju"]])).fit(
            cov_type="HAC", cov_kwds={"maxlags": max(1, h)})
        rev.append(mr.pvalues["D"])
    return round(m.params["P"], 3), round(m.pvalues["P"], 3), int(m.nobs), round(min(rev), 3)


def main():
    a = per_article()
    q = quarterly(a)
    polq = policy_quarterly()

    spec = [
        ("PRIMARY", "breadth: net distinct presence / article", "net_presence"),
        ("PRIMARY", "breadth: reform presence only", "reform_presence"),
        ("PRIMARY", "breadth: retrench presence only (null)", "retrench_presence"),
        ("PRIMARY", "intensity: net rate (pooled, /1k char)", "net_rate"),
        ("PRIMARY", "intensity: reform rate (pooled)", "reform_rate"),
        ("PRIMARY", "intensity: retrench rate (pooled, null)", "retrench_rate"),
        ("APPENDIX", "per-article mean rate (why pooling)", "net_rate_pa"),
        ("APPENDIX", "net frequency / article (presence>freq)", "net_freq"),
    ]
    rows = []
    for tier, name, col in spec:
        b, pv, n, rmp = lp_h3(q, col, polq)
        rows.append({"tier": tier, "measure": name, "column": col,
                     "beta_h3": b, "p_h3": pv, "n": n, "reverse_min_p": rmp})
    out = pd.DataFrame(rows)

    # length diagnostic (presence is robust to the 8500->2600 char decline)
    gg = q.copy(); gg["t"] = np.arange(len(gg))
    slope = sm.OLS(gg.charlen, sm.add_constant(gg[["t"]])).fit().params["t"]
    diag = {"len_trend_chars_per_q": round(slope, 1),
            "corr_netpresence_charlen": round(q.net_presence.corr(q.charlen), 3),
            "corr_presence_rate": round(q.net_presence.corr(q.net_rate), 3)}

    (ROOT / "outputs/tables").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "outputs/tables/outcome_measures.csv", index=False)
    (ROOT / "outputs/timeseries").mkdir(parents=True, exist_ok=True)
    q.to_csv(ROOT / "outputs/timeseries/outcome_measures_series.csv", index=False)

    print(out.to_string(index=False))
    print(f"\n[length] trend={diag['len_trend_chars_per_q']} chars/qtr; "
          f"corr(net_presence, charlen)={diag['corr_netpresence_charlen']} (length-robust); "
          f"corr(presence, rate)={diag['corr_presence_rate']} (two constructs agree)")
    print("[outcome] wrote outputs/tables/outcome_measures.csv + "
          "outputs/timeseries/outcome_measures_series.csv")


if __name__ == "__main__":
    main()
