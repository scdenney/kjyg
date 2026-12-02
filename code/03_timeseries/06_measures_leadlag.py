# -*- coding: utf-8 -*-
"""The three-measure lead-lag table, ALL on the same NET construct (reform minus retrench),
so the figure, the headline LP, and every row of the table compare like-for-like.

  M0  hand lexicon        net density = mean distinct reform-anchor terms/article
                          minus the retrench-marker analogue (the PRIMARY series; = Fig 1).
  M1  LLM-expanded lexicon  same, with the grounded expansion anchors added.
  M2  LLM classifier       net_reform = reform_share - retrench_share (EXAONE-32B).

Each is standardized and run through the same forward Jorda LP of policy intensity onto
discourse at h=3 (era FE + trend + lagged discourse, HAC SE), with the reverse min p.
Writes outputs/tables/measures_leadlag.csv.

  uv run --with statsmodels --with pandas --with numpy --with pyarrow \
    python code/03_timeseries/06_measures_leadlag.py
"""
import csv, hashlib, re
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
despace = lambda s: re.sub(r"\s+", "", str(s))

def terms(path, role=None, group=None):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    out = [despace(r["term_ko"]) for r in rows
           if (role is None or r.get("role") == role) and (group is None or r.get("concept_group") == group)]
    return [t for t in out if t]

def density(term_list):
    df = pd.read_parquet(ROOT / "data/corpus/kjyg.parquet", columns=["title", "year_issue", "content"])
    df["id"] = [hashlib.sha1(f"{t}||{y}".encode()).hexdigest()[:16] for t, y in zip(df.title, df.year_issue)]
    df = df.drop_duplicates("id", keep="first")   # as in the density series
    df["hay"] = (df.title.fillna("") + df.content.fillna("")).map(despace)
    df["d"] = df.hay.map(lambda h: sum(1 for a in term_list if a in h))
    df["year"] = df.year_issue.str.split("-").str[0].astype(int)
    df["q"] = df.year_issue.str.split("-").str[1].astype(int)
    return df.groupby(["year", "q"], as_index=False).d.mean().rename(columns={"d": "D"})

def net_series(reform_terms, retrench_terms):
    r = density(reform_terms).rename(columns={"D": "R"})
    rt = density(retrench_terms).rename(columns={"D": "RT"})
    m = r.merge(rt, on=["year", "q"], how="outer").fillna(0.0)
    m["D"] = m.R - m.RT
    return m[["year", "q", "D"]]

def lp_table(series_q, label, anchors_n):
    pol = pd.read_csv(ROOT / "codebook/policy_timeline.csv")
    pol = pol[(pol.arm == "domestic_reform") & (pol.direction == "reform")].copy()   # reform-direction headline
    pol["year"] = pol.date.str[:4].astype(int)
    pol["mm"] = pd.to_numeric(pol.date.str[5:7], errors="coerce").fillna(6).astype(int)
    pol["q"] = (pol.mm - 1) // 3 + 1
    pol["intensity"] = pd.to_numeric(pol.intensity, errors="coerce").fillna(1)
    polq = pol.groupby(["year", "q"], as_index=False).intensity.sum().rename(columns={"intensity": "P"})
    grid = pd.DataFrame([(y, qq) for y in range(1987, 2021) for qq in (1, 2, 3, 4)], columns=["year", "q"])
    p = grid.merge(series_q, on=["year", "q"], how="left").merge(polq, on=["year", "q"], how="left")
    p["P"] = p.P.fillna(0.0); p = p.sort_values(["year", "q"]).reset_index(drop=True)
    p["trend"] = np.arange(len(p)); p["kji"] = ((p.year >= 1995) & (p.year <= 2011)).astype(int)
    p["kju"] = (p.year >= 2012).astype(int)
    raw = p.D.copy()
    p["D"] = (p.D - p.D.mean()) / p.D.std(); p["Dlag"] = p.D.shift(1)
    def lp(y, x, hmax=4):
        res = []
        for h in range(hmax + 1):
            d = p.copy(); d["yh"] = d[y].shift(-h)
            d = d.dropna(subset=["yh", x, "Dlag", "trend"])
            m = sm.OLS(d.yh, sm.add_constant(d[[x, "Dlag", "trend", "kji", "kju"]])).fit(
                cov_type="HAC", cov_kwds={"maxlags": max(1, h)})
            res.append((h, m.params[x], m.pvalues[x]))
        return res
    fwd = lp("D", "P"); rev = lp("P", "D")
    b3, p3 = next((b, pv) for h, b, pv in fwd if h == 3)
    revmin = min(pv for _, _, pv in rev)
    kju = raw[p.year >= 2012].mean(); founding = raw[p.year <= 2002].mean()
    return {"measure": label, "anchors": anchors_n, "beta_h3": round(b3, 3), "p_h3": round(p3, 4),
            "reverse_min_p": round(revmin, 3), "kju_founding_ratio": round(kju / founding, 2) if founding else ""}

reform0 = terms(ROOT / "codebook/seed_terms.csv", role="anchor")                 # canonical lexicon (39 hand + 1 LLM-validated; 2026-07-27 revision)
reform1 = reform0 + terms(ROOT / "codebook/seed_terms.csv", role="adjacent")     # canonical + validated reform-adjacent tier (robustness)
retr = terms(ROOT / "codebook/seed_terms.csv", group="retrench_marker")
print(f"reform anchors M0={len(reform0)} M1(canonical+adjacent)={len(reform1)} | retrench markers={len(retr)}")

rows = []
rows.append(lp_table(net_series(reform0, retr), "M0 canonical lexicon (net)", len(reform0)))
rows.append(lp_table(net_series(reform1, retr), "M1 reform-adjacent (net)", len(reform1)))
# M2 classifier net from the precomputed quarterly series
s = pd.read_csv(ROOT / "outputs/timeseries/quarterly_series.csv")
m2 = s[["year", "quarter", "net_reform"]].rename(columns={"quarter": "q", "net_reform": "D"}).dropna()
rows.append(lp_table(m2, "M2 EXAONE-32B classifier (net)", "LLM"))

out = pd.DataFrame(rows)
out.to_csv(ROOT / "outputs/tables/measures_leadlag.csv", index=False)
print(out.to_string(index=False))
