# -*- coding: utf-8 -*-
"""Stage 6 / 05 -- does the pairwise discussion scale agree with the lexical count? (00_design.md)

1. Articles: Spearman rho of the score against the distinct reform-anchor count and the net count
   (anchors - markers), overall, within era, and after partialling log length and era out of both
   ranks; mean score by Stage 1 EXAONE label.
2. Quarters: Pearson r of the quarterly article-weighted mean score against the reform-only
   lexical density and net_density, in levels and within era (both series demeaned by era).
   Benchmark: the two coders' own quarterly correlation (bt_diagnostics.csv).
3. The lexicon's known weak spot: anchor-carrying articles whose title names a capitalist or
   bourgeois target; their score percentile among anchor-carrying articles, and net_density with
   them dropped.
4. Timing (computed, not used as a timing test; see 00_design.md "Scope of this stage"): the headline local projection (copied from
   code/03_timeseries/15_robustness.py via code/05_function_coding/05_estimate.py) on the
   standardized quarterly score, h=0..8, and at h=3 with 20 draws of theta ~ N(theta_hat, se^2)
   combined by Rubin's rules. The copy is checked against the committed headline beta_3
   (outputs/tables/robust_horizons.csv).
6. Length: within-era correlation of the score, and of the anchor count, with log length.

Exploratory (added after the pre-specified Jev results, labelled as such): the same agreement
statistics against a count that also includes the reform-adjacent tier -> exploratory.csv.

Writes outputs/pairwise/validity.csv, lp.csv, labels.csv, quarterly.csv, critique.csv, exploratory.csv,
       outputs/figures/15_pairwise.{pdf,png},
       paper/tables/pairwise_validity.tex, paper/tables/pairwise_quality.tex

    uv run --no-project --with pandas --with pyarrow --with numpy --with scipy --with statsmodels \
        --with matplotlib python code/06_pairwise/05_validate.py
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
from scipy.stats import rankdata, spearmanr, t as tdist  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PW = ROOT / "outputs/pairwise"
TEX = ROOT / "paper/tables"
RNG = np.random.default_rng(20260930)
N_DRAWS = 20
CODERS = {"jev": "Jev", "qwen": "Qwen3.6"}
CRITIQUE = re.compile(r"자본주의|제국주의|부르죠아")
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


def lp(D, P, h=3):
    z = (D - np.nanmean(D)) / np.nanstd(D, ddof=1)
    df = pd.DataFrame({"yh": pd.Series(z).shift(-h), "P": P, "zl1": pd.Series(z).shift(1),
                       "trend": TREND, "kji": KJI, "kju": KJU}).dropna()
    return sm.OLS(df.yh, sm.add_constant(df.drop(columns="yh"))).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, h)})


def era_demean(v):
    v = pd.Series(v)
    return (v - v.groupby(ERA).transform("mean")).to_numpy()


def quarterly(x: pd.Series, t: pd.Series) -> np.ndarray:
    return x.groupby(t).mean().reindex(range(len(GRID))).to_numpy()


def corr(a, b):
    ok = ~np.isnan(a) & ~np.isnan(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]), int(ok.sum())


def partial_spearman(a, b, Z):
    ra, rb = rankdata(a), rankdata(b)
    X = sm.add_constant(Z)
    ea, eb = sm.OLS(ra, X).fit().resid, sm.OLS(rb, X).fit().resid
    return float(np.corrcoef(ea, eb)[0, 1])


def main():
    # ---- articles: lexical counts (the 05_estimate.py recipe) and Stage 1 labels ----
    c = pd.read_parquet(ROOT / "data/corpus/kjyg.parquet", columns=["title", "year_issue", "content"])
    c["id"] = [hashlib.sha1(f"{t}||{y}".encode()).hexdigest()[:16] for t, y in zip(c.title, c.year_issue)]
    c = c.drop_duplicates("id").reset_index(drop=True)
    seeds = pd.read_csv(ROOT / "codebook/seed_terms.csv")
    anchors = [despace(t) for t in seeds[seeds.role == "anchor"].term_ko]
    markers = [despace(t) for t in seeds[(seeds.role == "marker") & (seeds.concept_group == "retrench_marker")].term_ko]
    hay = [despace(t) + despace(x) for t, x in zip(c.title, c.content.fillna(""))]
    adjacent = [despace(t) for t in seeds[seeds.role == "adjacent"].term_ko]
    c["rd"] = [sum(a in h for a in anchors) for h in hay]
    c["rd_adj"] = [sum(a in h for a in anchors + adjacent) for h in hay]
    c["net"] = c.rd - [sum(m in h for m in markers) for h in hay]
    c["t"] = (c.year_issue.str[:4].astype(int) - 1987) * 4 + c.year_issue.str[5:].astype(int) - 1
    arts = pd.read_parquet(ROOT / "data/processed/pairwise/articles.parquet")
    arts = arts.merge(c[["id", "rd", "rd_adj", "net"]], on="id", how="left")
    arts["loglen"] = np.log(arts.chars_full)
    lab = pd.read_json(ROOT / "outputs/classification/labels.jsonl", lines=True)
    lab = lab[~lab.empty_content.astype(bool) & lab.reform_class.isin(["reform", "neither", "retrench"])]
    arts = arts.merge(lab[["id", "reform_class"]].drop_duplicates("id"), on="id", how="left")

    sc = pd.read_parquet(PW / "bt_scores.parquet")
    coders = [k for k in CODERS if ((sc.coder == k) & (sc.variant == "main")).any()]
    for k in coders:
        s = sc[(sc.coder == k) & (sc.variant == "main")].set_index("id")
        arts[f"theta_{k}"] = arts.id.map(s.theta)
        arts[f"se_{k}"] = arts.id.map(s.se)

    qs = pd.read_csv(ROOT / "outputs/timeseries/quarterly_series.csv").sort_values(["year", "quarter"])
    ND, RD = qs.net_density.to_numpy(float), qs.reform_density.to_numpy(float)
    committed = pd.read_csv(ROOT / "outputs/tables/robust_horizons.csv").set_index("h").beta[3]
    b0 = lp(ND, P).params.P
    assert abs(b0 - committed) < 5e-5, f"LP copy gives {b0:.5f}, committed headline {committed:.5f}"
    print(f"[validate] headline net_density beta_3 = {b0:+.4f} (matches robust_horizons.csv)")

    val, lps, labs = [], [], []
    Q = pd.DataFrame({"year": GRID.year, "quarter": GRID.quarter, "net_density": ND, "reform_density": RD})
    Zera = pd.get_dummies(arts.era, drop_first=True).astype(float)
    for k in coders:
        th = arts[f"theta_{k}"]
        D = quarterly(th, arts.t)
        Q[f"theta_{k}"] = D
        for lex, L_ in (("reform", RD), ("net", ND)):
            r, n = corr(D, L_)
            val.append({"coder": k, "metric": f"r_quarter_{lex}_levels", "value": r, "n": n})
            r, n = corr(era_demean(D), era_demean(L_))
            val.append({"coder": k, "metric": f"r_quarter_{lex}_within_era", "value": r, "n": n})
        for lex, col in (("reform", "rd"), ("net", "net")):
            val.append({"coder": k, "metric": f"rho_article_{lex}", "value": spearmanr(th, arts[col]).statistic, "n": len(arts)})
            for e, g in arts.groupby("era"):
                val.append({"coder": k, "metric": f"rho_article_{lex}_{e}",
                            "value": spearmanr(g[f"theta_{k}"], g[col]).statistic, "n": len(g)})
            val.append({"coder": k, "metric": f"rho_article_{lex}_partial_len_era",
                        "value": partial_spearman(th, arts[col], pd.concat([arts.loglen, Zera], axis=1)), "n": len(arts)})
        for e, g in arts.groupby("era"):
            val.append({"coder": k, "metric": f"r_loglen_{e}", "value": np.corrcoef(g[f"theta_{k}"], g.loglen)[0, 1], "n": len(g)})
        for lbl, g in arts.dropna(subset=["reform_class"]).groupby("reform_class"):
            labs.append({"coder": k, "label": lbl, "mean_theta": g[f"theta_{k}"].mean(),
                         "se": g[f"theta_{k}"].std(ddof=1) / np.sqrt(len(g)), "n": len(g)})
        for h in range(0, 9):
            m = lp(D, P, h)
            lps.append({"series": k, "h": h, "beta": m.params.P, "se": m.bse.P, "p": m.pvalues.P, "n": int(m.nobs)})
        bs, vs = [], []                                    # h=3 with score uncertainty (Rubin's rules)
        for _ in range(N_DRAWS):
            dth = pd.Series(RNG.normal(th, arts[f"se_{k}"]), index=arts.index)
            m = lp(quarterly(dth, arts.t), P, 3)
            bs.append(m.params.P); vs.append(m.bse.P ** 2)
        qbar, W, B = np.mean(bs), np.mean(vs), np.var(bs, ddof=1)
        T = W + (1 + 1 / N_DRAWS) * B
        dfr = (N_DRAWS - 1) * (1 + W / ((1 + 1 / N_DRAWS) * B)) ** 2
        lps.append({"series": f"{k}_draws", "h": 3, "beta": qbar, "se": np.sqrt(T),
                    "p": 2 * tdist.sf(abs(qbar / np.sqrt(T)), dfr), "n": N_DRAWS})
    for e, g in arts.groupby("era"):
        val.append({"coder": "lexicon", "metric": f"r_loglen_{e}", "value": np.corrcoef(g.rd, g.loglen)[0, 1], "n": len(g)})
    for name, L_ in (("net_density", ND), ("reform_density", RD)):
        for h in range(0, 9):
            m = lp(L_, P, h)
            lps.append({"series": name, "h": h, "beta": m.params.P, "se": m.bse.P, "p": m.pvalues.P, "n": int(m.nobs)})
    if len(coders) == 2:
        r, n = corr(Q.theta_jev.to_numpy(), Q.theta_qwen.to_numpy())
        val.append({"coder": "both", "metric": "r_quarter_jev_qwen", "value": r, "n": n})
        r, n = corr(era_demean(Q.theta_jev.to_numpy()), era_demean(Q.theta_qwen.to_numpy()))
        val.append({"coder": "both", "metric": "r_quarter_jev_qwen_within_era", "value": r, "n": n})
        val.append({"coder": "both", "metric": "rho_article_jev_qwen",
                    "value": spearmanr(arts.theta_jev, arts.theta_qwen).statistic, "n": len(arts)})

    # ---- 3. the lexicon's known weak spot: anchors in critiques of capitalism ----
    crit_rows = []
    anch = arts[arts.rd > 0]
    is_crit = anch.title.str.contains(CRITIQUE)
    for k in coders:
        pct = anch[f"theta_{k}"].rank(pct=True)
        crit_rows.append({"coder": k, "n_critique": int(is_crit.sum()), "n_anchor_articles": len(anch),
                          "median_pct_critique": pct[is_crit].median(), "median_pct_other": pct[~is_crit].median()})
    assert np.allclose(quarterly(c.net, c.t), ND, equal_nan=True), "recomputed net != quarterly_series"
    q_nd = c[~c.id.isin(anch.id[is_crit])]
    ND_drop = quarterly(q_nd.net, q_nd.t)
    m_drop = lp(ND_drop, P, 3)
    for r_ in crit_rows:
        r_["net_density_r_with_dropped"] = corr(ND, ND_drop)[0]
        r_["beta3_net_density_dropped"] = m_drop.params.P
        r_["p_net_density_dropped"] = m_drop.pvalues.P
    CR = pd.DataFrame(crit_rows)

    # ---- exploratory (added after the pre-specified Jev results; 00_design.md "Exploratory") ----
    # The co-author review (2026-07-27) moved 16 terms naming planned-economy machinery (독립채산제
    # etc.) from the anchors to a reform-adjacent tier; the pairwise question draws no such line.
    # Does counting that tier too bring the lexicon closer to the judged scale?
    ex = []
    RDA = quarterly(c.rd_adj, c.t)
    for lex, col, L_ in (("anchors", "rd", RD), ("anchors_plus_adjacent", "rd_adj", RDA)):
        m = lp(L_, P, 3)
        row = {"lexicon": lex, "beta3": m.params.P, "p": m.pvalues.P}
        for k in coders:
            T = Q[f"theta_{k}"].to_numpy()
            row[f"rho_article_{k}"] = spearmanr(arts[f"theta_{k}"], arts[col]).statistic
            row[f"r_quarter_{k}"] = corr(T, L_)[0]
            row[f"r_quarter_within_era_{k}"] = corr(era_demean(T), era_demean(L_))[0]
        ex.append(row)
    EX = pd.DataFrame(ex)
    EX.to_csv(PW / "exploratory.csv", index=False)

    V, L, LB = pd.DataFrame(val), pd.DataFrame(lps), pd.DataFrame(labs)
    V.to_csv(PW / "validity.csv", index=False)
    L.to_csv(PW / "lp.csv", index=False)
    LB.to_csv(PW / "labels.csv", index=False)
    Q.to_csv(PW / "quarterly.csv", index=False)
    CR.to_csv(PW / "critique.csv", index=False)
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(V.round(3).to_string(index=False)); print(LB.round(3).to_string(index=False))
        print(L[L.h == 3].round(4).to_string(index=False)); print(CR.round(3).to_string(index=False))
        print("exploratory:"); print(EX.round(3).to_string(index=False))
    diag = pd.read_csv(PW / "bt_diagnostics.csv")
    figure(Q, L, coders)
    tables(V, L, LB, diag, CR, coders)


def figure(Q, L, coders):
    x = Q.year + (Q.quarter - 1) / 4
    z = lambda v: (v - np.nanmean(v)) / np.nanstd(v, ddof=1)  # noqa: E731
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    for b in (1995, 2012):
        a1.axvline(b, color="grey", lw=0.4)
    a1.axhline(0, color="#333333", lw=0.6)
    styles = {"net_density": ("#1a1a1a", "Lexical net density", 1.6),
              "theta_jev": ("#2e5e5b", "Pairwise scale, Jev", 1.3),
              "theta_qwen": ("firebrick", "Pairwise scale, Qwen3.6", 1.0)}
    for col in ["net_density"] + [f"theta_{k}" for k in coders]:
        c_, lab, lw = styles[col]
        a1.plot(x, z(Q[col].to_numpy()), color=c_, lw=lw, label=lab, alpha=0.9)
    a1.set_ylabel("SD units"); a1.set_xlim(1987, 2021); a1.legend(frameon=False, fontsize=8, loc="upper left")
    a1.set_title("A. Quarterly series, standardized", fontsize=10, loc="left")
    a2.axhline(0, color="#333333", lw=0.6)
    series = [("net_density", "#1a1a1a", -0.2)] + [(k, styles[f"theta_{k}"][0], 0.0 if k == "jev" else 0.2) for k in coders]
    for s, c_, off in series:
        d = L[L.series == s]
        a2.errorbar(d.h + off, d.beta, yerr=1.96 * d.se, fmt="o", ms=3.5, color=c_, lw=1, capsize=0)
    a2.axvspan(2.6, 3.4, color="0.85", alpha=0.5, zorder=0)
    a2.set_xlabel("horizon h (quarters)"); a2.set_ylabel(r"$\beta_h$ (SD per unit policy)")
    a2.set_title("B. Local projection", fontsize=10, loc="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"outputs/figures/15_pairwise.{ext}", dpi=150)
    print("[validate] figure -> outputs/figures/15_pairwise.{pdf,png}")


def num(v, d=2):
    if pd.isna(v):
        return "--"
    v = 0.0 if abs(v) < 0.5 * 10 ** -d else v          # no "-0.000"
    return f"{v:.{d}f}".replace("-", "$-$")


def tables(V, L, LB, diag, CR, coders):
    get = lambda k, m: V[(V.coder == k) & (V.metric == m)].value.iloc[0]  # noqa: E731
    dg = lambda k, m, c="value": diag[(diag.coder == k) & (diag.metric == m)][c].iloc[0]  # noqa: E731
    head = " & ".join(CODERS[k] for k in coders)
    rows = [("\\emph{Articles}: Spearman $\\rho$ with distinct reform anchors", [num(get(k, "rho_article_reform")) for k in coders])]
    for e, name in (("KIS", "Kim Il-sung era"), ("KJI", "Kim Jong-il era"), ("KJU", "Kim Jong-un era")):
        rows.append((f"\\quad {name}", [num(get(k, f"rho_article_reform_{e}")) for k in coders]))
    rows += [("\\quad partialling log length and era", [num(get(k, "rho_article_reform_partial_len_era")) for k in coders]),
             ("Spearman $\\rho$ with the net count (anchors $-$ markers)", [num(get(k, "rho_article_net")) for k in coders])]
    for lbl in ("reform", "neither", "retrench"):
        rows.append((f"Mean score, Stage~1 label \\emph{{{lbl}}}",
                     [num(LB[(LB.coder == k) & (LB.label == lbl)].mean_theta.iloc[0]) for k in coders]))
    rows += [("\\emph{Quarters}: $r$ with reform density, levels", [num(get(k, "r_quarter_reform_levels")) for k in coders]),
             ("\\quad within era", [num(get(k, "r_quarter_reform_within_era")) for k in coders]),
             ("$r$ with net density (headline series), levels", [num(get(k, "r_quarter_net_levels")) for k in coders]),
             ("\\quad within era", [num(get(k, "r_quarter_net_within_era")) for k in coders])]
    body = "\n".join(f"{a} & {' & '.join(b)} \\\\" for a, b in rows)
    note = ""
    if len(coders) == 2:
        note = ("\\midrule\n"
                f"Between coders: article $\\rho$ & \\multicolumn{{2}}{{c}}{{{num(get('both', 'rho_article_jev_qwen'))}}} \\\\\n"
                f"\\quad quarterly $r$ (within era) & \\multicolumn{{2}}{{c}}{{{num(get('both', 'r_quarter_jev_qwen'))} ({num(get('both', 'r_quarter_jev_qwen_within_era'))})}} \\\\\n")
    (TEX / "pairwise_validity.tex").write_text(
        f"\\begin{{tabular}}{{l{'c' * len(coders)}}}\n\\toprule\n & {head} \\\\\n\\midrule\n{body}\n{note}\\bottomrule\n\\end{{tabular}}\n",
        encoding="utf-8")

    def pct(v):
        return "--" if pd.isna(v) else f"{100 * v:.1f}\\%"
    q = [("Held-out pairs predicted (accuracy)", [f"{pct(dg(k, 'heldout_accuracy'))} [{pct(dg(k, 'heldout_accuracy', 'lo'))}, {pct(dg(k, 'heldout_accuracy', 'hi'))}]" for k in coders]),
         ("\\quad calibration (ICI, graded judgment)", [num(dg(k, "heldout_ici"), 3) for k in coders]),
         ("\\quad test pairs", [f"{int(dg(k, 'heldout_accuracy', 'n')):,}" for k in coders])]
    if len(coders) == 2:
        q.append(("Other coder's held-out judgments predicted", [pct(dg("jev", "heldout_vs_qwen_accuracy")), pct(dg("qwen", "heldout_vs_jev_accuracy"))]))
    q += [("Position bias $b$ (first slot)", [num(dg(k, "bias_b"), 3) for k in coders]),
          ("Winner changes with order", [pct(dg(k, "flip_rate")) for k in coders]),
          ("Transitive triangles", [f"{pct(dg(k, 'transitive_triangles'))} of {int(dg(k, 'transitive_triangles', 'n')):,}" for k in coders]),
          ("Same winner on re-asking (500 pairs)", [pct(dg("jev", "retest_same_winner"))] + ["--"] * (len(coders) - 1)),
          ("Quarterly $r$ with a fit on half the pairs", [num(dg(k, "budget_r_quarter_half"), 3) for k in coders]),
          ("Length coefficient $\\gamma$ (per log-length unit)", [f"{num(dg(k, 'length_gamma'))} [{num(dg(k, 'length_gamma', 'lo'))}, {num(dg(k, 'length_gamma', 'hi'))}]" for k in coders]),
          ("Critique-of-capitalism articles: median percentile", [f"{100 * r.median_pct_critique:.0f} (vs {100 * r.median_pct_other:.0f})" for r in CR.itertuples()]),
          ("Ridge penalty $\\lambda$", [f"{dg(k, 'lambda'):.3g}" for k in coders]),
          ("Judgments in the fit", [f"{int(dg(k, 'observations')):,}" for k in coders])]
    body = "\n".join(f"{a} & {' & '.join(b)} \\\\" for a, b in q)
    (TEX / "pairwise_quality.tex").write_text(
        f"\\begin{{tabular}}{{l{'c' * len(coders)}}}\n\\toprule\n & {head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n",
        encoding="utf-8")
    print("[validate] tables -> paper/tables/pairwise_{validity,quality}.tex")


if __name__ == "__main__":
    main()
