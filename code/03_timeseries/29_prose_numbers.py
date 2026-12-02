# -*- coding: utf-8 -*-
"""Numbers the paper states in prose that no other script writes to a file.

The tables and figures come from their own scripts. A handful of numbers appear only in sentences
(a window re-estimated without one measure, an era mean, a correlation, a count of articles). This
script computes each from the corpus and the committed outputs with the headline specification and
writes outputs/tables/prose_numbers.csv: one row per number, with where the paper uses it. It
asserts the headline coefficient first, so a drifted input fails here instead of passing silently.

    uv run --python 3.12 --no-project --with-requirements requirements.txt python code/03_timeseries/29_prose_numbers.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "outputs/tables"
ROWS: list[dict] = []


def add(item: str, value, where: str) -> None:
    ROWS.append({"item": item, "value": value, "used_in": where})


def era(y: int) -> str:
    return "KIS" if y <= 1994 else ("KJI" if y <= 2011 else "KJU")


def policy(drop: str | None = None) -> pd.DataFrame:
    pol = pd.read_csv(ROOT / "codebook/policy_timeline.csv")
    pol = pol[(pol.arm == "domestic_reform") & (pol.direction == "reform")].copy()
    if drop:
        pol = pol[~pol.date.str.startswith(drop)]
    pol["year"] = pol.date.str[:4].astype(int)
    pol["q"] = (pd.to_numeric(pol.date.str[5:7], errors="coerce").fillna(6).astype(int) - 1) // 3 + 1
    pol["intensity"] = pd.to_numeric(pol.intensity, errors="coerce").fillna(1)
    return pol.groupby(["year", "q"], as_index=False).intensity.sum().rename(columns={"intensity": "P"})


def panel(series: pd.DataFrame, drop: str | None = None) -> pd.DataFrame:
    grid = pd.DataFrame([(y, q) for y in range(1987, 2021) for q in (1, 2, 3, 4)], columns=["year", "q"])
    p = grid.merge(series, on=["year", "q"], how="left").merge(policy(drop), on=["year", "q"], how="left")
    p["P"] = p.P.fillna(0.0)
    p = p.sort_values(["year", "q"]).reset_index(drop=True)
    p["trend"] = np.arange(len(p))
    p["kji"] = ((p.year >= 1995) & (p.year <= 2011)).astype(int)
    p["kju"] = (p.year >= 2012).astype(int)
    p["D"] = (p.D - p.D.mean()) / p.D.std()
    p["Dlag"] = p.D.shift(1)
    return p


def lp3(p: pd.DataFrame, mask=None, cov: str = "HAC"):
    d = p.copy() if mask is None else p[mask].copy()
    d["yh"] = d.D.shift(-3)
    d = d.dropna(subset=["yh", "P", "Dlag", "trend"])
    d["kis"] = 1 - d.kji - d.kju
    present = [e for e in ("kis", "kji", "kju") if d[e].any()]
    X = sm.add_constant(d[["P", "Dlag", "trend"] + present[1:]])
    kw = {"cov_type": "HAC", "cov_kwds": {"maxlags": 3}} if cov == "HAC" else {"cov_type": cov}
    m = sm.OLS(d.yh, X).fit(**kw)
    return float(m.params["P"]), float(m.pvalues["P"])


def main() -> None:
    qs = pd.read_csv(ROOT / "outputs/timeseries/quarterly_series.csv")
    count = qs[["year", "quarter", "net_density"]].rename(columns={"quarter": "q", "net_density": "D"})

    # ---- guard: the headline coefficient
    p = panel(count)
    b, _ = lp3(p)
    committed = pd.read_csv(T / "robust_horizons.csv").set_index("h").beta[3]
    assert abs(b - committed) < 1e-4, (b, committed)        # the file is rounded to five decimals

    # ---- SI S6: windows
    p2 = panel(count, drop="2002-07")
    b, pv = lp3(p2, (p2.year >= 1995) & (p2.year <= 2011))
    add("Kim Jong-il window without the July 2002 measures: beta_3", round(b, 3), "SI S6.1")
    add("Kim Jong-il window without the July 2002 measures: Newey-West p", round(pv, 3), "SI S6.1")
    _, pv = lp3(p, p.year >= 2003, cov="HC3")
    add("Window from 2003: HC3 p", round(pv, 3), "SI S6.1")

    # ---- SI S5: the opening vocabulary with one term added
    spec = importlib.util.spec_from_file_location("arms", ROOT / "code/03_timeseries/11_policy_arms.py")
    arms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arms)
    polq, _ = arms.policy_q(["external_opening"], "reform")
    b_open = arms.lp_h3(arms.article_density(arms.terms("external_flag")), polq)
    b_plus = arms.lp_h3(arms.article_density(arms.terms("external_flag") + ["특수경제지대"]), polq)
    b_of = lambda r: float(r[0] if isinstance(r, (tuple, list)) else r["beta_h3"] if isinstance(r, dict) else r)
    add("Opening vocabulary at h=3 (check against policy_arms.csv)", round(b_of(b_open), 3), "SI S5")
    add("Opening vocabulary with 특수경제지대 added: beta_3", round(b_of(b_plus), 3), "SI S5")

    # ---- SI S2 and main text: the count, length, issue size
    add("Quarters in which net density is above zero", int((qs.net_density > 0).sum()), "SI S2.1")
    q_era = qs.year.map(era)
    for col, lab in (("reform_density", "Reform anchors per article"), ("retrench_density", "Retrenchment markers per article"),
                     ("net_density", "Net density")):
        m = qs.groupby(q_era)[col].mean()
        add(f"{lab}, mean of quarterly values (Kim Il-sung / Kim Jong-il / Kim Jong-un)",
            " / ".join(f"{m[e]:.2f}" for e in ("KIS", "KJI", "KJU")), "main 5.1; SI S2.1")
    add("Reform anchors per article, Kim Jong-un mean over the mean to 2002", round(
        qs[qs.year >= 2012].reform_density.mean() / qs[qs.year <= 2002].reform_density.mean(), 2), "SI Table S14 note")

    c = pd.read_parquet(ROOT / "data/corpus/kjyg.parquet", columns=["title", "year_issue", "content"])
    c["id"] = [hashlib.sha1(f"{t}||{y}".encode()).hexdigest()[:16] for t, y in zip(c.title, c.year_issue)]
    c = c.drop_duplicates("id")
    c["year"] = c.year_issue.str[:4].astype(int)
    c["quarter"] = c.year_issue.str[5:].astype(int)
    body = c.content.fillna("").str.replace(r"\s+", "", regex=True)
    hay = c.title.fillna("").str.replace(r"\s+", "", regex=True) + body
    c["chars"] = body.str.len()
    m = c.groupby(c.year.map(era)).chars.mean()
    add("Mean article length in characters without whitespace (Kim Il-sung / Kim Jong-un)",
        f"{m['KIS']:.0f} / {m['KJU']:.0f}", "SI S2.1")
    ql = c.groupby(["year", "quarter"]).chars.mean().reset_index().merge(qs[["year", "quarter", "net_density"]])
    add("Correlation of the count with mean article length, quarterly", round(ql.chars.corr(ql.net_density), 3), "SI S2.1")
    t = np.arange(len(ql))
    res = lambda v: v - np.polyval(np.polyfit(t, v, 1), t)
    add("The same with both series linearly detrended", round(float(np.corrcoef(res(ql.chars), res(ql.net_density))[0, 1]), 3), "SI S2.1")
    per_issue = c.groupby("year_issue").size()
    yr = per_issue.index.str[:4].astype(int)
    add("Articles per issue, 1987-1994 (min to max)", f"{per_issue[yr <= 1994].min()} to {per_issue[yr <= 1994].max()}", "main 3")
    add("Articles per issue, 2010-2019 (mean)", round(float(per_issue[(yr >= 2010) & (yr <= 2019)].mean()), 1), "main 3")

    # ---- lexicon terms that occur
    seeds = pd.read_csv(ROOT / "codebook/seed_terms.csv")
    occurs = lambda terms: sum(hay.str.contains(re.sub(r"\s+", "", w), regex=False).any() for w in terms)
    add("Anchors that occur in at least one article (of 40)", occurs(seeds[seeds.role == "anchor"].term_ko), "main 4.1")
    add("Retrenchment markers that occur (of 10)", occurs(
        seeds[(seeds.role == "marker") & (seeds.concept_group == "retrench_marker")].term_ko), "main 4.1; SI S2.1")
    earned = c[hay.str.contains("번수입", regex=False)].year_issue
    add("Issues with earned income (번수입) up to 2002-4", ", ".join(sorted(earned[earned <= "2002-4"].unique())), "main 3, 5.6")
    raw = c.title.fillna("") + " " + c.content.fillna("")
    slogan = c[raw.str.contains(r"우리\s*식의?\s*경제관리방법", regex=True)].year_issue
    add("Articles with the our-style slogan, 2014-4 to 2020 (with or without 의)", int((slogan >= "2014-4").sum()), "main 5.6; SI S8")

    # ---- SI S4.8: the classifier
    add("Correlation of the classifier's reform share with the count, quarterly", round(qs.reform_share.corr(qs.net_density), 3), "SI S4.8")
    g = qs.groupby(q_era)
    cm = g.n_reform.sum() / g.n_labelled.sum()
    add("Share of articles the classifier labels reform (Kim Il-sung / Kim Jong-il / Kim Jong-un)",
        " / ".join(f"{cm[e]:.2f}" for e in ("KIS", "KJI", "KJU")), "SI S4, the classifier series")
    for col, lab in (("net_reform", "classifier net series"), ("reform_share", "classifier reform share")):
        b, pv = lp3(panel(qs[["year", "quarter", col]].rename(columns={"quarter": "q", col: "D"}).dropna()))
        add(f"beta_3 and Newey-West p, {lab}", f"{b:+.3f}, {pv:.3f}", "SI S4.8")

    # ---- SI S9: prescription by era, over articles
    fa = pd.read_parquet(T / "function_articles.parquet")
    fa["kju"] = fa.year_issue.str[:4].astype(int) >= 2012
    for coder, g in fa.groupby("coder"):
        m = g.groupby("kju").p_prescribe.mean()
        add(f"Mean probability of prescribing over articles, {coder} (under Kim Jong-un / earlier)", f"{m[True]:.2f} / {m[False]:.2f}", "SI S9")

    out = pd.DataFrame(ROWS)
    out.to_csv(T / "prose_numbers.csv", index=False)
    pd.set_option("display.width", 220, "display.max_colwidth", 110)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
