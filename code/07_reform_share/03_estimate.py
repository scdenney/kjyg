# -*- coding: utf-8 -*-
"""Stage 7 / 03 -- the reform-share series: agreement with the lexicon, and the timing test.

Article score = mean P(passage discusses reform) over the article's passages (the share of the
article about reform, with a true zero); quarterly series = article-weighted mean (primary) and
pooled share = sum of P over the quarter's passages / passage count (secondary). 00_design.md
fixes the analyses:

1. Agreement: article Spearman rho with the distinct reform-anchor count and the net count
   (overall, within era); quarterly r with reform_density and net_density (levels, within era);
   mean share by Stage 1 label; between coders: passage r, article rho, quarterly r.
2. Timing: the paper's local projection (copied from code/03_timeseries/15_robustness.py via
   code/05_function_coding/05_estimate.py) on each standardized series, h=0..8, HAC p,
   randomization p from 1,000 random placements of the observed policy values (reused across
   horizons and series, as in 05_estimate.py), Holm over the nine horizons, and the reverse
   projection (policy at t+h on the series at t, h=0..4, as in 10_outcome_measures.py) as its
   minimum p. The lexical series go through the same code for comparison; the copy is checked
   against the committed headline beta_3.
3. Length: within-era correlation of the article share with log length.

Writes outputs/reform_share/{articles.parquet,quarterly.csv,agreement.csv,timing.csv},
       outputs/figures/17_reform_share.{pdf,png}, paper/tables/reform_share.tex

    uv run --no-project --with pandas --with pyarrow --with numpy --with scipy --with statsmodels \
        --with matplotlib python code/07_reform_share/03_estimate.py
"""
import hashlib
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RS = ROOT / "outputs/reform_share"
TEX = ROOT / "paper/tables"
RNG = np.random.default_rng(20260930)
N_PERM = 1000
CODERS = {"jev": ("Jev", "jev_passages.parquet"), "qwen": ("Qwen3.6", "qwen_passages.parquet"),
          "gemma": ("Gemma 4", "gemma_passages.parquet")}
despace = lambda s: re.sub(r"\s+", "", str(s))  # noqa: E731

# ---- policy series and estimator, identical to code/05_function_coding/05_estimate.py ----------
GRID = pd.DataFrame([(y, q) for y in range(1987, 2021) for q in (1, 2, 3, 4)], columns=["year", "quarter"])
YEAR = GRID.year.to_numpy()
KJI = ((YEAR >= 1995) & (YEAR <= 2011)).astype(float)
KJU = (YEAR >= 2012).astype(float)
ERA = np.where(YEAR <= 1994, "KIS", np.where(YEAR <= 2011, "KJI", "KJU"))
TREND = np.arange(len(GRID), dtype=float)
POL = pd.read_csv(ROOT / "codebook/policy_timeline.csv")
POL = POL[(POL.arm == "domestic_reform") & (POL.direction == "reform")].copy().reset_index(drop=True)
POL["intensity"] = pd.to_numeric(POL.intensity, errors="coerce").fillna(1)
POL["year"] = POL.date.str[:4].astype(int)
POL["month"] = pd.to_numeric(POL.date.str[5:7], errors="coerce")
POL["q"] = (POL.month.fillna(6).astype(int) - 1) // 3 + 1
POL["t"] = (POL.year - 1987) * 4 + POL.q - 1
POL = POL[POL.year >= 1987]
P = POL.groupby("t").intensity.sum().reindex(range(len(GRID)), fill_value=0).astype(float).to_numpy()


def std(D):
    return (D - np.nanmean(D)) / np.nanstd(D, ddof=1)


def lp(D, P, h=3):
    z = std(D)
    df = pd.DataFrame({"yh": pd.Series(z).shift(-h), "P": P, "zl1": pd.Series(z).shift(1),
                       "trend": TREND, "kji": KJI, "kju": KJU}).dropna()
    return sm.OLS(df.yh, sm.add_constant(df.drop(columns="yh"))).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, h)})


def reverse_min_p(D, P):
    """Policy at t+h on the (standardized) series at t, h=0..4, as 10_outcome_measures.lp_h3."""
    z = pd.Series(std(D))
    ps = []
    for h in range(5):
        df = pd.DataFrame({"yh": pd.Series(P).shift(-h), "D": z, "Dlag": z.shift(1),
                           "trend": TREND, "kji": KJI, "kju": KJU}).dropna()
        m = sm.OLS(df.yh, sm.add_constant(df.drop(columns="yh"))).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, h)})
        ps.append(m.pvalues.D)
    return min(ps)


def era_demean(v):
    v = pd.Series(v)
    return (v - v.groupby(ERA).transform("mean")).to_numpy()


def quarterly(x: pd.Series, t: pd.Series) -> np.ndarray:
    return x.groupby(t).mean().reindex(range(len(GRID))).to_numpy()


def corr(a, b):
    ok = ~np.isnan(a) & ~np.isnan(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def placements():
    obs = P[P > 0]
    valid = np.arange(1, len(GRID) - 3)
    out = []
    for _ in range(N_PERM):
        Pp = np.zeros(len(GRID))
        Pp[RNG.choice(valid, size=len(obs), replace=False)] = RNG.permutation(obs)
        out.append(Pp)
    return out


def main():
    c = pd.read_parquet(ROOT / "data/corpus/kjyg.parquet", columns=["title", "year_issue", "content"])
    c["id"] = [hashlib.sha1(f"{t}||{y}".encode()).hexdigest()[:16] for t, y in zip(c.title, c.year_issue)]
    c = c.drop_duplicates("id").reset_index(drop=True)
    seeds = pd.read_csv(ROOT / "codebook/seed_terms.csv")
    anchors = [despace(t) for t in seeds[seeds.role == "anchor"].term_ko]
    markers = [despace(t) for t in seeds[(seeds.role == "marker") & (seeds.concept_group == "retrench_marker")].term_ko]
    hay = [despace(t) + despace(x) for t, x in zip(c.title, c.content.fillna(""))]
    c["rd"] = [sum(a in h for a in anchors) for h in hay]
    c["net"] = c.rd - [sum(m in h for m in markers) for h in hay]
    c["t"] = (c.year_issue.str[:4].astype(int) - 1987) * 4 + c.year_issue.str[5:].astype(int) - 1
    c["era"] = np.where(c.year_issue.str[:4].astype(int) <= 1994, "KIS",
                        np.where(c.year_issue.str[:4].astype(int) <= 2011, "KJI", "KJU"))
    c["loglen"] = np.log(c.content.fillna("").str.len().clip(lower=1))
    lab = pd.read_json(ROOT / "outputs/classification/labels.jsonl", lines=True)
    lab = lab[~lab.empty_content.astype(bool) & lab.reform_class.isin(["reform", "neither", "retrench"])]
    c = c.merge(lab[["id", "reform_class"]].drop_duplicates("id"), on="id", how="left")

    qs = pd.read_csv(ROOT / "outputs/timeseries/quarterly_series.csv").sort_values(["year", "quarter"])
    ND, RD = qs.net_density.to_numpy(float), qs.reform_density.to_numpy(float)
    committed = pd.read_csv(ROOT / "outputs/tables/robust_horizons.csv").set_index("h").beta[3]
    assert abs(lp(ND, P).params.P - committed) < 5e-5, "LP copy does not reproduce the committed headline"
    assert np.allclose(quarterly(c.net, c.t), ND, equal_nan=True), "recomputed net != quarterly_series"

    passages = pd.read_parquet(ROOT / "data/processed/function/passages.parquet", columns=["passage_id", "id", "chars"])
    coders, pas = [], {}
    for k, (_, f) in CODERS.items():
        if (RS / f).exists():
            d = pd.read_parquet(RS / f, columns=["passage_id", "id", "p_reform"])
            d = d[d.passage_id.isin(passages.passage_id)].drop_duplicates("passage_id")
            pas[k] = d
            coders.append(k)
    if not coders:
        raise SystemExit("no passage scores yet")
    arts = c[["id", "t", "era", "rd", "net", "loglen", "reform_class"]].copy()
    Q = pd.DataFrame({"year": GRID.year, "quarter": GRID.quarter, "net_density": ND, "reform_density": RD})
    for k in coders:
        n_exp = passages.groupby("id").size()
        a = pas[k].groupby("id").p_reform.agg(["mean", "sum", "size"])
        miss = (a["size"] != n_exp.reindex(a.index)).sum()
        print(f"[share] {k}: {len(pas[k]):,} passages, {len(a):,} articles ({miss} articles missing passages)")
        arts[f"share_{k}"] = arts.id.map(a["mean"])
        Q[f"share_{k}"] = quarterly(arts[f"share_{k}"], arts.t)
        pp = pas[k].merge(arts[["id", "t"]], on="id")
        Q[f"pooled_{k}"] = pp.groupby("t").p_reform.mean().reindex(range(len(GRID))).to_numpy()
    arts.to_parquet(RS / "articles.parquet", index=False)
    Q.to_csv(RS / "quarterly.csv", index=False)

    # ---- 1. agreement ----
    ag = []
    for k in coders:
        s = arts.dropna(subset=[f"share_{k}"])
        for lex in ("rd", "net"):
            ag.append({"coder": k, "metric": f"rho_article_{lex}", "value": spearmanr(s[f"share_{k}"], s[lex]).statistic, "n": len(s)})
            for e, g in s.groupby("era"):
                ag.append({"coder": k, "metric": f"rho_article_{lex}_{e}", "value": spearmanr(g[f"share_{k}"], g[lex]).statistic, "n": len(g)})
        for name, L_ in (("reform", RD), ("net", ND)):
            for col in (f"share_{k}", f"pooled_{k}"):
                tag = "share" if col.startswith("share") else "pooled"
                ag.append({"coder": k, "metric": f"r_quarter_{tag}_{name}", "value": corr(Q[col].to_numpy(), L_), "n": 136})
                ag.append({"coder": k, "metric": f"r_quarter_{tag}_{name}_within_era",
                           "value": corr(era_demean(Q[col].to_numpy()), era_demean(L_)), "n": 136})
        for lbl, g in s.dropna(subset=["reform_class"]).groupby("reform_class"):
            ag.append({"coder": k, "metric": f"mean_share_{lbl}", "value": g[f"share_{k}"].mean(), "n": len(g)})
        for e, g in s.groupby("era"):
            ag.append({"coder": k, "metric": f"r_loglen_{e}", "value": np.corrcoef(g[f"share_{k}"], g.loglen)[0, 1], "n": len(g)})
        ag.append({"coder": k, "metric": "mean_passage_p", "value": pas[k].p_reform.mean(), "n": len(pas[k])})
    for i, k1 in enumerate(coders):                        # between coders, every pair
        for k2 in coders[i + 1:]:
            tag = f"{k1}_{k2}"
            m = pas[k1].merge(pas[k2], on=["passage_id", "id"], suffixes=("_1", "_2"))
            ag.append({"coder": tag, "metric": "r_passage", "value": np.corrcoef(m.p_reform_1, m.p_reform_2)[0, 1], "n": len(m)})
            s = arts.dropna(subset=[f"share_{k1}", f"share_{k2}"])
            ag.append({"coder": tag, "metric": "rho_article", "value": spearmanr(s[f"share_{k1}"], s[f"share_{k2}"]).statistic, "n": len(s)})
            a1, a2 = Q[f"share_{k1}"].to_numpy(), Q[f"share_{k2}"].to_numpy()
            ag.append({"coder": tag, "metric": "r_quarter", "value": corr(a1, a2), "n": 136})
            ag.append({"coder": tag, "metric": "r_quarter_within_era", "value": corr(era_demean(a1), era_demean(a2)), "n": 136})
    AG = pd.DataFrame(ag)
    AG.to_csv(RS / "agreement.csv", index=False)

    # ---- 2. timing ----
    pl = placements()
    series = [("net_density", ND), ("reform_density", RD)]
    for k in coders:
        series += [(f"share_{k}", Q[f"share_{k}"].to_numpy()), (f"pooled_{k}", Q[f"pooled_{k}"].to_numpy())]
    rows = []
    for name, D in series:
        rr = []
        rev = reverse_min_p(D, P)
        for h in range(9):
            m = lp(D, P, h)
            d = np.array([lp(D, Pp, h).params.P for Pp in pl])
            rr.append({"series": name, "h": h, "beta": m.params.P, "se": m.bse.P, "p": m.pvalues.P,
                       "p_ri_one_sided": (1 + (d >= m.params.P).sum()) / (1 + N_PERM),
                       "p_ri_two_sided": (1 + (np.abs(d) >= abs(m.params.P)).sum()) / (1 + N_PERM),
                       "reverse_min_p": rev, "n": int(m.nobs)})
        rr = pd.DataFrame(rr)
        rr["p_holm"] = multipletests(rr.p, method="holm")[1]
        rr["p_ri_holm"] = multipletests(rr.p_ri_two_sided, method="holm")[1]
        rows.append(rr)
    TM = pd.concat(rows)
    TM.to_csv(RS / "timing.csv", index=False)
    with pd.option_context("display.width", 180, "display.max_rows", 200):
        print(AG.round(3).to_string(index=False))
        print(TM[TM.h == 3].round(4).to_string(index=False))
    figure(Q, TM, coders)
    table(AG, TM, coders)


def figure(Q, TM, coders):
    x = Q.year + (Q.quarter - 1) / 4
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    for b in (1995, 2012):
        a1.axvline(b, color="grey", lw=0.4)
    a1.axhline(0, color="#333333", lw=0.6)
    styles = {"net_density": ("#1a1a1a", "Lexical net density", 1.6),
              "share_jev": ("#2e5e5b", "Reform share of passages, Jev", 1.3),
              "share_qwen": ("firebrick", "Reform share of passages, Qwen3.6", 1.0),
              "share_gemma": ("#7a5195", "Reform share of passages, Gemma 4", 1.0)}
    for col in ["net_density"] + [f"share_{k}" for k in coders]:
        c_, lab, lw = styles[col]
        a1.plot(x, std(Q[col].to_numpy()), color=c_, lw=lw, label=lab, alpha=0.9)
    a1.set_ylabel("SD units"); a1.set_xlim(1987, 2021); a1.legend(frameon=False, fontsize=8, loc="upper left")
    a1.set_title("A. Quarterly series, standardized", fontsize=10, loc="left")
    a2.axhline(0, color="#333333", lw=0.6)
    offs = [("net_density", -0.24)] + [(f"share_{k}", -0.08 + 0.16 * i) for i, k in enumerate(coders)]
    for s, off in offs:
        d = TM[TM.series == s]
        a2.errorbar(d.h + off, d.beta, yerr=1.96 * d.se, fmt="o", ms=3.5, color=styles[s][0], lw=1, capsize=0)
    a2.axvspan(2.6, 3.4, color="0.85", alpha=0.5, zorder=0)
    a2.set_xlabel("horizon h (quarters)"); a2.set_ylabel(r"$\beta_h$ (SD per unit policy)")
    a2.set_title("B. Local projection", fontsize=10, loc="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"outputs/figures/17_reform_share.{ext}", dpi=150)
    print("[share] figure -> outputs/figures/17_reform_share.{pdf,png}")


def num(v, d=2):
    return "--" if pd.isna(v) else f"{v:.{d}f}".replace("-", "$-$")


def pv(v):
    return "$<$0.001" if v < 0.001 else f"{v:.3f}"


def table(AG, TM, coders):
    get = lambda k, m: AG[(AG.coder == k) & (AG.metric == m)].value.iloc[0]  # noqa: E731
    t3 = TM[TM.h == 3].set_index("series")
    cols = ["net_density"] + [f"share_{k}" for k in coders]
    head = "Net density & " + " & ".join(f"{CODERS[k][0]} share" for k in coders)
    rows = [("Local projection $\\beta_{h=3}$ (SD)", [f"{num(t3.beta[s])} ({num(t3.se[s])})" for s in cols]),
            ("\\quad Newey--West $p$", [pv(t3.p[s]) for s in cols]),
            ("\\quad randomization $p$, one-sided", [pv(t3.p_ri_one_sided[s]) for s in cols]),
            ("\\quad Holm over $h=0$--8 (Newey--West)", [pv(t3.p_holm[s]) for s in cols]),
            ("Reverse projection, min.\\ $p$ ($h=0$--4)", [num(t3.reverse_min_p[s]) for s in cols])]
    pooled = [f"pooled_{k}" for k in coders]
    rows.append(("Pooled share: $\\beta_{h=3}$ ($p$)", ["--"] + [f"{num(t3.beta[s])} ({pv(t3.p[s])})" for s in pooled]))
    rows += [("Quarterly $r$, net density (within era)", ["--"] + [f"{num(get(k, 'r_quarter_share_net'))} ({num(get(k, 'r_quarter_share_net_within_era'))})" for k in coders]),
             ("Quarterly $r$, reform density (within era)", ["--"] + [f"{num(get(k, 'r_quarter_share_reform'))} ({num(get(k, 'r_quarter_share_reform_within_era'))})" for k in coders]),
             ("Article $\\rho$, distinct reform anchors", ["--"] + [num(get(k, "rho_article_rd")) for k in coders]),
             ("Mean share, Stage~1 reform/neither/retrench", ["--"] + [
                 f"{get(k, 'mean_share_reform'):.2f} / {get(k, 'mean_share_neither'):.2f} / {get(k, 'mean_share_retrench'):.2f}" for k in coders])]
    body = "\n".join(f"{a} & {' & '.join(b)} \\\\" for a, b in rows)
    note = ""
    pairs_ = [(k1, k2) for i, k1 in enumerate(coders) for k2 in coders[i + 1:]]
    if pairs_:
        note = "\\midrule\n" + "".join(
            f"{CODERS[k1][0]}--{CODERS[k2][0]} (passage / article / quarter) & -- & "
            f"\\multicolumn{{{len(cols) - 1}}}{{c}}{{{num(get(f'{k1}_{k2}', 'r_passage'))} / {num(get(f'{k1}_{k2}', 'rho_article'))} / "
            f"{num(get(f'{k1}_{k2}', 'r_quarter'))}}} \\\\\n" for k1, k2 in pairs_)
    (TEX / "reform_share.tex").write_text(
        f"\\begin{{tabular}}{{l{'c' * len(cols)}}}\n\\toprule\n & {head} \\\\\n\\midrule\n{body}\n{note}\\bottomrule\n\\end{{tabular}}\n",
        encoding="utf-8")
    print("[share] table -> paper/tables/reform_share.tex")


if __name__ == "__main__":
    main()
