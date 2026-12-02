# -*- coding: utf-8 -*-
"""Stage 5 / 05 -- what the discourse that follows a measure does: composition and timing.

Turns the passage-level function probabilities into (a) article-level scores, (b) quarterly
function series run through the paper's own local projection, and (c) event-time composition
against pre-event and baseline writing. Everything is estimated three ways where two coders exist:
`jev` (primary), `vllm` (secondary), and `agree` (mean probability on passages where the two
coders' 0.5-labels agree for that code). No human coding enters.

Article score = mean probability over the article's passages (a passage-weighted composition
within the article); quarterly series = article-weighted mean over the quarter's articles.
"Reform-intense" articles are those with >= 2 distinct canonical anchors and net > 0, the Stage-4
pool rule, computed here with the same substring rule as 15_robustness.py.

Event time follows 12_event_study.py: the nine domestic-marketization reform events collapse to
eight distinct event quarters. Bins: pre (tau -4..-1), post_1_2, post_3_4, post_5_8; baseline =
quarters outside every [-4, +8] window. Standard errors are article-cluster bootstraps (overlapping
windows are noted, not corrected). Leave-one-event-out repeats post_3_4 minus baseline.

Writes outputs/tables/function_articles.parquet (article x coder scores) and
    function_lp.csv        beta_h, p for h=0..8, per code x coder (headline controls, HAC)
    function_ri.csv        randomization p for beta_3 per code x coder (random placement)
    function_eventtime.csv mean p per code x bin x subset x coder, with bootstrap SE
    function_loo.csv       post_3_4 - baseline per code x coder, dropping each event in turn
    function_by_event.csv  post_3_4 mean p per event x code x coder

    uv run --no-project --with pandas --with pyarrow --with numpy --with statsmodels \
        python code/05_function_coding/05_estimate.py
"""
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
FN = ROOT / "outputs/function"
TAB = ROOT / "outputs/tables"
CODES = ["justify", "define", "prescribe", "mobilize", "other"]
RNG = np.random.default_rng(20260923)
N_BOOT, N_PERM = 500, 1000
despace = lambda s: re.sub(r"\s+", "", str(s))  # noqa: E731

# ---- the policy series and estimator, kept identical to code/03_timeseries/15_robustness.py ----
GRID = pd.DataFrame([(y, q) for y in range(1987, 2021) for q in (1, 2, 3, 4)], columns=["year", "quarter"])
YEAR = GRID.year.to_numpy()
KJI = ((YEAR >= 1995) & (YEAR <= 2011)).astype(float)
KJU = (YEAR >= 2012).astype(float)
TREND = np.arange(len(GRID), dtype=float)
POL = pd.read_csv(ROOT / "codebook/policy_timeline.csv")
POL = POL[(POL.arm == "domestic_reform") & (POL.direction == "reform")].copy().reset_index(drop=True)
POL["intensity"] = pd.to_numeric(POL.intensity, errors="coerce").fillna(1)
POL["year"] = POL.date.str[:4].astype(int)
POL["month"] = pd.to_numeric(POL.date.str[5:7], errors="coerce")
POL["q"] = (POL.month.fillna(6).astype(int) - 1) // 3 + 1
POL["t"] = (POL.year - 1987) * 4 + POL.q - 1
POL = POL[POL.year >= 1987]


def policy(pol=POL):
    s = pol.groupby("t").intensity.sum()
    return s.reindex(range(len(GRID)), fill_value=0).astype(float).to_numpy()


def lp(D, P, h=3):
    z = (D - np.nanmean(D)) / np.nanstd(D, ddof=1)
    df = pd.DataFrame({"yh": pd.Series(z).shift(-h), "P": P, "zl1": pd.Series(z).shift(1),
                       "trend": TREND, "kji": KJI, "kju": KJU}).dropna()
    return sm.OLS(df.yh, sm.add_constant(df.drop(columns="yh"))).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, h)})


# ---- articles, reform-intensity flag, coder scores -------------------------------------------
def load():
    c = pd.read_parquet(ROOT / "data/corpus/kjyg.parquet", columns=["title", "year_issue", "content"])
    c["id"] = [hashlib.sha1(f"{t}||{y}".encode()).hexdigest()[:16] for t, y in zip(c.title, c.year_issue)]
    c = c.drop_duplicates("id").reset_index(drop=True)
    seeds = pd.read_csv(ROOT / "codebook/seed_terms.csv")
    anchors = [despace(t) for t in seeds[seeds.role == "anchor"].term_ko]
    markers = [despace(t) for t in seeds[(seeds.role == "marker") & (seeds.concept_group == "retrench_marker")].term_ko]
    hay = [despace(t) + despace(x) for t, x in zip(c.title, c.content.fillna(""))]
    c["rd"] = [sum(a in h for a in anchors) for h in hay]
    c["net"] = c.rd - [sum(m in h for m in markers) for h in hay]
    c["reform_intense"] = (c.rd >= 2) & (c.net > 0)
    c["year"] = c.year_issue.str[:4].astype(int); c["quarter"] = c.year_issue.str[5:].astype(int)
    c["t"] = (c.year - 1987) * 4 + c.quarter - 1
    art = c[["id", "year_issue", "year", "quarter", "t", "reform_intense", "rd", "net"]]

    scores = {}
    for name in ("jev", "vllm"):
        f = FN / f"{name}_scores.parquet"
        if f.exists():
            scores[name] = pd.read_parquet(f, columns=["passage_id", "id"] + [f"p_{k}" for k in CODES])
    if not scores:
        raise SystemExit("no score files yet")
    if len(scores) == 2:
        m = scores["jev"].merge(scores["vllm"], on=["passage_id", "id"], suffixes=("_j", "_v"))
        ag = m[["passage_id", "id"]].copy()
        for k in CODES:
            same = (m[f"p_{k}_j"] >= .5) == (m[f"p_{k}_v"] >= .5)
            ag[f"p_{k}"] = np.where(same, (m[f"p_{k}_j"] + m[f"p_{k}_v"]) / 2, np.nan)
        scores["agree"] = ag
    arts = []
    for name, s in scores.items():
        a = s.groupby("id")[[f"p_{k}" for k in CODES]].mean().reset_index()
        a["coder"] = name
        arts.append(a)
    arts = pd.concat(arts).merge(art, on="id")
    arts.to_parquet(TAB / "function_articles.parquet", index=False)
    return arts


# ---- (b) quarterly series and the local projection ---------------------------------------------
def timing(arts):
    """LP h=0..8 per code x coder, with HAC p, randomization p at every horizon (the same 1,000
    random placements of the observed policy values reused across horizons and codes), and Holm
    over the nine horizons for both."""
    from statsmodels.stats.multitest import multipletests
    P0 = policy()
    obs = P0[P0 > 0]; valid = np.arange(1, len(GRID) - 3)
    placements = []
    for _ in range(N_PERM):
        Pp = np.zeros(len(GRID)); Pp[RNG.choice(valid, size=len(obs), replace=False)] = RNG.permutation(obs)
        placements.append(Pp)
    rows, ri = [], []
    for coder, g in arts.groupby("coder"):
        q = g.groupby("t")[[f"p_{k}" for k in CODES]].mean()
        for k in CODES:
            D = q[f"p_{k}"].reindex(range(len(GRID))).to_numpy()
            rr = []
            for h in range(9):
                m = lp(D, P0, h)
                d = np.array([lp(D, Pp, h).params.P for Pp in placements])
                rr.append({"coder": coder, "code": k, "h": h, "beta": m.params.P, "se": m.bse.P, "p": m.pvalues.P,
                           "p_ri_two_sided": (1 + (np.abs(d) >= abs(m.params.P)).sum()) / (1 + N_PERM),
                           "p_ri_one_sided": (1 + (d >= m.params.P).sum()) / (1 + N_PERM), "n": int(m.nobs)})
            rr = pd.DataFrame(rr)
            rr["p_holm"] = multipletests(rr.p, method="holm")[1]
            rr["p_ri_holm"] = multipletests(rr.p_ri_two_sided, method="holm")[1]
            rows.append(rr)
            r3 = rr[rr.h == 3].iloc[0]
            ri.append({"coder": coder, "code": k, "beta_3": r3.beta, "p_hac": r3.p,
                       "p_ri_one_sided": r3.p_ri_one_sided, "p_ri_two_sided": r3.p_ri_two_sided, "draws": N_PERM})
    pd.concat(rows).round(5).to_csv(TAB / "function_lp.csv", index=False)
    pd.DataFrame(ri).round(5).to_csv(TAB / "function_ri.csv", index=False)
    print(pd.DataFrame(ri).round(3).to_string(index=False))


# ---- (c) event-time composition -----------------------------------------------------------------
BINS = {"pre_-4_-1": range(-4, 0), "post_1_2": range(1, 3), "post_3_4": range(3, 5), "post_5_8": range(5, 9)}


def event_time(arts):
    ev_t = sorted(set(POL.t))                                   # eight distinct event quarters
    in_window = set(t + d for t in ev_t for d in range(-4, 9))
    out, loo, byev, xs = [], [], [], []
    arts = arts.copy()
    arts["era"] = np.where(arts.year <= 1994, "KIS", np.where(arts.year <= 2011, "KJI", "KJU"))
    for coder, g in arts.groupby("coder"):
        # cross-section: composition by reform intensity x era (article-bootstrap SE)
        for (era, ri), gg in g.groupby(["era", "reform_intense"]):
            for k in CODES:
                v = gg[f"p_{k}"].dropna().to_numpy()
                bs = [RNG.choice(v, len(v)).mean() for _ in range(N_BOOT)] if len(v) >= 5 else [np.nan]
                xs.append({"coder": coder, "era": era, "reform_intense": ri, "code": k, "n_articles": len(v),
                           "mean": v.mean() if len(v) else np.nan, "se": float(np.std(bs))})
        # era-adjusted scores: subtract the same-era baseline mean, so the event-time comparison is
        # not driven by the eras the event windows happen to fall in
        g_adj = g.copy()
        base_all = g[~g.t.isin(in_window)]
        for k in CODES:
            era_base = base_all.groupby("era")[f"p_{k}"].mean()
            g_adj[f"p_{k}"] = g[f"p_{k}"] - g.era.map(era_base)
        for subset, gg in [("all", g), ("reform_intense", g[g.reform_intense]),
                           ("all_era_adj", g_adj), ("reform_intense_era_adj", g_adj[g_adj.reform_intense])]:
            base = gg[~gg.t.isin(in_window)]
            for k in CODES:
                col = f"p_{k}"
                def mean_se(df):
                    v = df[col].dropna().to_numpy()
                    if len(v) < 5:
                        return np.nan, np.nan, len(v)
                    bs = [RNG.choice(v, len(v)).mean() for _ in range(N_BOOT)]
                    return v.mean(), float(np.std(bs)), len(v)
                m0, s0, n0 = mean_se(base)
                out.append({"coder": coder, "subset": subset, "code": k, "bin": "baseline", "mean": m0, "se": s0, "n_articles": n0})
                for b, offs in BINS.items():
                    ts = set(t + d for t in ev_t for d in offs)
                    m1, s1, n1 = mean_se(gg[gg.t.isin(ts)])
                    out.append({"coder": coder, "subset": subset, "code": k, "bin": b, "mean": m1, "se": s1,
                                "n_articles": n1, "diff_vs_baseline": m1 - m0,
                                "diff_se": np.sqrt(np.nansum([s1 ** 2, s0 ** 2]))})
                if subset == "all":
                    for e in ev_t:
                        ts = set(e + d for d in BINS["post_3_4"])
                        m1, s1, n1 = mean_se(gg[gg.t.isin(ts)])
                        byev.append({"coder": coder, "code": k, "event_t": e, "event_q": f"{1987 + e // 4}-{e % 4 + 1}",
                                     "post_3_4_mean": m1, "se": s1, "n_articles": n1, "diff_vs_baseline": m1 - m0})
                        rest = [t for t in ev_t if t != e]
                        ts = set(t + d for t in rest for d in BINS["post_3_4"])
                        m1, _, _ = mean_se(gg[gg.t.isin(ts)])
                        loo.append({"coder": coder, "code": k, "dropped_event_q": f"{1987 + e // 4}-{e % 4 + 1}",
                                    "post_3_4_minus_baseline": m1 - m0})
    pd.DataFrame(out).round(4).to_csv(TAB / "function_eventtime.csv", index=False)
    pd.DataFrame(loo).round(4).to_csv(TAB / "function_loo.csv", index=False)
    pd.DataFrame(byev).round(4).to_csv(TAB / "function_by_event.csv", index=False)
    pd.DataFrame(xs).round(4).to_csv(TAB / "function_crosssection.csv", index=False)
    d = pd.DataFrame(out)
    print(d[(d.subset == "all")].pivot_table(index=["coder", "code"], columns="bin", values="mean").round(3).to_string())


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    arts = load()
    print(f"[estimate] {arts.id.nunique():,} articles x coders {sorted(arts.coder.unique())}; "
          f"reform-intense {arts[arts.coder == arts.coder.iloc[0]].reform_intense.mean():.2f}")
    timing(arts)
    event_time(arts)


if __name__ == "__main__":
    main()
