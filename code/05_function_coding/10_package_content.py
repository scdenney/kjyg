# -*- coding: utf-8 -*-
"""Stage 5 / 10 -- what the journal writes in the year after the two broadest packages (2026-11-18).

Design written before this script was run: docs/package_content_2026-11-18.md. Author request
(Steven, November 18): the content analysis should say what the journal is writing about where the
count rises, i.e. in the issues after the July 1 measures of 2002 (event quarter 2002-3) and the 2014
package (2014-2).

Window: h = 1..4 after each package (2002-4..2003-3; 2014-3..2015-2). Baseline: issues of the same
leader's period outside h = 0..4 of all eight domestic event quarters. Year before (words only): h =
-4..-1. Pooled: the two window-minus-baseline differences weighted by the window's articles (passages
for themes).

Three descriptions, from stored outputs only (corpus, lexicon, passage readings, themes, act scores):
  words    the count's window-minus-baseline difference split into the practical-benefit family, the
           package's own terms (codebook/measure_terms.csv, practical benefit excluded), the other
           anchors and the retrenchment markers; per-anchor article shares; issue-by-issue shares
  themes   share of reform passages (mean probability >= 0.5, first version) in each of nine themes
  acts     article means of the act probabilities (Jev, Qwen3.6): all articles and reform-dense ones

Article bootstrap (article-cluster for passages), stratified by group and package, 2,000 draws, seed
20261118, percentile 95% intervals. Intervals hold the stored classifications fixed and treat the
articles of an issue as independent. A description of two windows, not a test.

Writes outputs/function/package_{words,word_terms,word_issues,themes,acts}.csv, rise_{terms,articles,acts,examples}.csv,
and paper/tables/package_{words,themes,acts}.tex and rise_{terms,articles,acts,table2}.tex. The second design
(the reform-term passages of the two peak issues) is described above its functions.

    uv run --python 3.12 --no-project --with-requirements requirements.txt \
        python code/05_function_coding/10_package_content.py
"""
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FN = ROOT / "outputs/function"
N_BOOT, SEED = 2000, 20261118
ACTS = ["justify", "define", "prescribe", "mobilize"]
CODERS = {"jev": "jev_scores.parquet", "qwen": "vllm_scores.parquet"}
SILLI = ["실리", "경제적실리", "실리주의"]
EVENTS = ["1993-4", "1996-2", "1998-3", "2001-4", "2002-3", "2003-1", "2012-2", "2014-2"]
PACKAGES = {"2002": ("2002-3", "KJI", ["2002-07"]), "2014": ("2014-2", "KJU", ["2014", "2014-05-30"])}
despace = lambda s: re.sub(r"\s+", "", str(s))  # noqa: E731
tq = lambda s: (int(s[:4]) - 1987) * 4 + int(s[5:]) - 1  # noqa: E731
lab = lambda t: f"{1987 + t // 4}-{t % 4 + 1}"  # noqa: E731


def pct(b):
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ---- data --------------------------------------------------------------------------------------
def load():
    c = pd.read_parquet(ROOT / "data/corpus/kjyg.parquet", columns=["title", "year_issue", "content"])
    c["id"] = [hashlib.sha1(f"{t}||{y}".encode()).hexdigest()[:16] for t, y in zip(c.title, c.year_issue)]
    c = c.drop_duplicates("id").reset_index(drop=True)
    c["t"] = c.year_issue.map(tq)
    yr = c.year_issue.str[:4].astype(int)
    c["era"] = np.where(yr <= 1994, "KIS", np.where(yr <= 2011, "KJI", "KJU"))
    seeds = pd.read_csv(ROOT / "codebook/seed_terms.csv")
    anchors = [despace(t) for t in seeds[seeds.role == "anchor"].term_ko]
    gloss = dict(zip(anchors, seeds[seeds.role == "anchor"].gloss_en))
    markers = [despace(t) for t in seeds[(seeds.role == "marker") & (seeds.concept_group == "retrench_marker")].term_ko]
    hay = [despace(t) + despace(x) for t, x in zip(c.title, c.content.fillna(""))]
    pres = pd.DataFrame({a: [a in h for h in hay] for a in anchors + markers}, dtype=float)
    assert len(anchors) == 40
    # The count, rebuilt: the quarterly mean of distinct anchors minus distinct markers.
    net = pres[anchors].sum(axis=1) - pres[markers].sum(axis=1)
    q = pd.read_csv(ROOT / "outputs/reform_share/quarterly.csv")
    got = net.groupby(c.t).mean().reindex(range(len(q))).to_numpy()
    assert np.allclose(got, q.net_density.to_numpy(), atol=1e-12), "count does not reproduce"
    c["rd"] = pres[anchors].sum(axis=1).to_numpy()
    c["net"] = net.to_numpy()
    c["reform_dense"] = (c.rd >= 2) & (c.net > 0)
    for k, f in CODERS.items():
        s = pd.read_parquet(FN / f, columns=["id"] + [f"p_{a}" for a in ACTS])
        c = c.merge(s.groupby("id").mean().add_prefix(f"{k}_").reset_index(), on="id", how="left")
    return c, pres, anchors, markers, gloss


def groups(c):
    evt = [tq(e) for e in EVENTS]
    busy = {t + h for t in evt for h in range(5)}
    out = {}
    for k, (ev, era, _) in PACKAGES.items():
        t0 = tq(ev)
        out[k] = {"window": c.t.isin([t0 + h for h in range(1, 5)]).to_numpy(),
                  "before": c.t.isin([t0 + h for h in range(-4, 0)]).to_numpy(),
                  "baseline": ((c.era == era) & ~c.t.isin(busy)).to_numpy(), "t0": t0}
    sizes = {k: (g["window"].sum(), g["baseline"].sum()) for k, g in out.items()}
    assert sizes == {"2002": (83, 993), "2014": (136, 1049)}, sizes
    return out


def own_terms(anchors):
    mt = pd.read_csv(ROOT / "codebook/measure_terms.csv")
    return {k: sorted({despace(t) for t in mt[mt.measure_date.isin(dates)].term_ko} & set(anchors) - set(SILLI))
            for k, (_, _, dates) in PACKAGES.items()}


def contrast(vals, G, rng, keys=("2002", "2014")):
    """Window minus baseline per package and pooled (weights = window size), with bootstrap draws.
    vals: (n_articles, m) array; returns dict package -> (window mean, baseline mean, diff, draws)."""
    res, w = {}, {}
    for k in keys:
        A, B = vals[G[k]["window"]], vals[G[k]["baseline"]]
        ia = rng.integers(0, len(A), size=(N_BOOT, len(A)))
        ib = rng.integers(0, len(B), size=(N_BOOT, len(B)))
        draws = A[ia].mean(1) - B[ib].mean(1)
        res[k] = (A.mean(0), B.mean(0), A.mean(0) - B.mean(0), draws)
        w[k] = len(A)
    tot = sum(w.values())
    res["pooled"] = tuple(sum(w[k] / tot * res[k][i] for k in keys) for i in range(4))
    return res


def rows(res, names, extra):
    out = []
    for pkg, (ma, mb, d, dr) in res.items():
        for j, n in enumerate(names):
            lo, hi = pct(dr[:, j])
            out.append({**extra, "package": pkg, "item": n, "window": ma[j], "baseline": mb[j],
                        "diff": d[j], "lo": lo, "hi": hi})
    return out


# ---- the three descriptions ---------------------------------------------------------------------
def words(c, pres, anchors, markers, gloss, G, rng):
    own = own_terms(anchors)
    print("[words] package terms:", own)
    out, split = [], []
    for k in ("2002", "2014"):
        parts = {"practical_benefit": pres[SILLI].sum(axis=1),
                 "package_terms": pres[own[k]].sum(axis=1),
                 "other_anchors": pres[[a for a in anchors if a not in SILLI + own[k]]].sum(axis=1),
                 "markers": -pres[markers].sum(axis=1)}
        V = np.column_stack(list(parts.values()) + [c.net.to_numpy()])
        assert np.allclose(V[:, :4].sum(1), V[:, 4])
        r = contrast(V, G, rng, keys=(k,))
        split += rows({k: r[k]}, list(parts) + ["count"], {"description": "count_split"})
    # Pooled count split: package_terms differ by package, so pool part by part.
    S = pd.DataFrame(split)
    wts = {k: G[k]["window"].sum() for k in ("2002", "2014")}
    tot = sum(wts.values())
    for item, g in S.groupby("item", sort=False):
        g = g.set_index("package")
        split.append({"description": "count_split", "package": "pooled", "item": item,
                      **{col: sum(wts[k] / tot * g.loc[k, col] for k in wts) for col in ("window", "baseline", "diff")},
                      "lo": np.nan, "hi": np.nan})
    # Per-anchor shares of articles: year before, window, baseline.
    for k in ("2002", "2014"):
        for a in anchors + markers:
            v = pres[a].to_numpy()
            out.append({"package": k, "term": a, "gloss": gloss.get(a, "retrenchment marker"),
                        "part": ("practical_benefit" if a in SILLI else "package_terms" if a in own[k]
                                 else "marker" if a in markers else "other_anchors"),
                        "before": v[G[k]["before"]].mean(), "window": v[G[k]["window"]].mean(),
                        "baseline": v[G[k]["baseline"]].mean()})
    T = pd.DataFrame(out)
    T = T[(T[["before", "window", "baseline"]] > 0).any(axis=1)]
    # Issue by issue, h = -4..8: share of articles with any practical-benefit term, any package term.
    iss = []
    for k in ("2002", "2014"):
        t0 = G[k]["t0"]
        for h in range(-4, 9):
            m = (c.t == t0 + h).to_numpy()
            iss.append({"package": k, "h": h, "issue": lab(t0 + h), "articles": int(m.sum()),
                        "practical_benefit": (pres.loc[m, SILLI].sum(axis=1) > 0).mean(),
                        "package_terms": (pres.loc[m, own[k]].sum(axis=1) > 0).mean(),
                        "count": c.net[m].mean()})
        b = G[k]["baseline"]
        iss.append({"package": k, "h": None, "issue": "baseline", "articles": int(b.sum()),
                    "practical_benefit": (pres.loc[b, SILLI].sum(axis=1) > 0).mean(),
                    "package_terms": (pres.loc[b, own[k]].sum(axis=1) > 0).mean(), "count": c.net[b].mean()})
    return pd.DataFrame(split), T, pd.DataFrame(iss)


def themes(c, G, rng):
    th = pd.read_csv(ROOT / "outputs/reform_content/passage_themes.csv")
    assert len(th) == 2310
    labels = pd.read_csv(ROOT / "code/08_reform_content/theme_labels.csv").set_index("theme").label
    cnt = pd.crosstab(th.id, th.theme).reindex(columns=range(1, 10), fill_value=0)
    M = cnt.reindex(c.id).fillna(0).to_numpy()            # article x theme counts (0 for articles without)
    out = []
    res, w = {}, {}
    for k in ("2002", "2014"):
        A, B = M[G[k]["window"]], M[G[k]["baseline"]]
        A, B = A[A.sum(1) > 0], B[B.sum(1) > 0]            # articles with reform passages
        ia = rng.integers(0, len(A), size=(N_BOOT, len(A)))
        ib = rng.integers(0, len(B), size=(N_BOOT, len(B)))
        sh = lambda X: X.sum(0) / X.sum()  # noqa: E731
        dr = A[ia].sum(1) / A[ia].sum((1, 2))[:, None] - B[ib].sum(1) / B[ib].sum((1, 2))[:, None]
        res[k] = (sh(A), sh(B), sh(A) - sh(B), dr)
        w[k] = A.sum()
        print(f"[themes] {k}: {int(A.sum())} window passages in {len(A)} articles, "
              f"{int(B.sum())} baseline passages in {len(B)} articles")
    assert (w["2002"], w["2014"]) == (76, 83), w
    tot = sum(w.values())
    res["pooled"] = tuple(sum(w[k] / tot * res[k][i] for k in w) for i in range(4))
    out = rows(res, [labels[i] for i in range(1, 10)], {"description": "themes"})
    T = pd.DataFrame(out)
    T["theme"] = T.item.map({v: k for k, v in labels.items()})
    hum = pd.read_csv(ROOT / "outputs/reform_content/themes_human.csv").set_index("theme")
    T = T.join(hum[["coded", "accepted", "sure", "sure_accepted"]], on="theme")
    T.loc[T.package != "pooled", ["window_passages"]] = T.package.map(w)
    return T


def acts(c, G, rng):
    out = []
    for subset in ("all", "reform_dense"):
        keep = np.ones(len(c), bool) if subset == "all" else c.reform_dense.to_numpy()
        Gs = {k: {g: G[k][g] & keep for g in ("window", "baseline")} for k in G}
        cols = [f"{k}_p_{a}" for k in CODERS for a in ACTS]
        V = c[cols].to_numpy()
        ok = ~np.isnan(V).any(1)
        Gs = {k: {g: Gs[k][g] & ok for g in Gs[k]} for k in Gs}
        n = {k: (Gs[k]["window"].sum(), Gs[k]["baseline"].sum()) for k in Gs}
        print(f"[acts] {subset}: articles (window, baseline) {n}")
        res = contrast(V, Gs, rng)
        for r in rows(res, cols, {"subset": subset}):
            coder, _, act = r["item"].partition("_p_")
            out.append({**r, "coder": coder, "act": act,
                        "n_window": sum(v[0] for v in n.values()) if r["package"] == "pooled" else n[r["package"]][0],
                        "n_baseline": sum(v[1] for v in n.values()) if r["package"] == "pooled" else n[r["package"]][1]})
    return pd.DataFrame(out).drop(columns="item")


# ---- SI tables ---------------------------------------------------------------------------------
GLOSS = {"실리": "Practical benefit", "경제적실리": "Economic practical benefit", "실리주의": "Practical-benefit principle",
         "번수입": "Earned income", "번수입지표": "Earned-income indicator", "생활비": "Wages",
         "사회주의분배원칙": "Socialist distribution principle", "경제관리개선": "Improvement of economic management",
         "포전담당책임제": "Field responsibility system", "사회주의기업책임관리제": "Enterprise responsibility management system",
         "우리식경제관리방법": "Our-style method of economic management", "경영권": "Management rights",
         "계획권": "Planning rights", "판매권": "Sales rights"}
TEX = ROOT / "paper/tables"
sg = lambda v, d=2: f"${'+' if v >= 0 else '-'}{abs(v):.{d}f}$"  # noqa: E731
ci = lambda lo, hi, d=2: f"({sg(lo, d)}, {sg(hi, d)})".replace("$, $", ", ")  # noqa: E731


def tex_words(split, terms, anchors):
    own = own_terms(anchors)
    S = split.set_index(["package", "item"])
    names = [("practical_benefit", "Practical benefit (three terms)"), ("package_terms", "The package's own terms"),
             ("other_anchors", "Other anchors"), ("markers", "Retrenchment markers"), ("count", "Count")]
    L = [r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.34\textwidth}cccccc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{After the July 1, 2002 measures} & \multicolumn{3}{c}{After the 2014 package} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r" & First year & Other & Difference & First year & Other & Difference \\", r"\midrule",
         r"\multicolumn{7}{@{}l}{\emph{A. Terms per article (the count)}} \\"]
    for key, lab in names:
        cells = []
        for k in ("2002", "2014"):
            r = S.loc[(k, key)]
            cells += [f"{r.window:.2f}".replace("-", "$-$"), f"{r.baseline:.2f}".replace("-", "$-$"),
                      f"{sg(r['diff'])} {ci(r.lo, r.hi)}"]
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    L += [r"\midrule",
          r"\multicolumn{7}{@{}l}{\emph{B. Share of articles using the term (\%)}} \\",
          r" & Year before & First year & Other & Year before & First year & Other \\",
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}"]
    T = terms.set_index(["package", "term"])
    groups = [("Practical benefit", SILLI), ("Terms of the July 1 measures", own["2002"]),
              ("Terms of the 2014 package", own["2014"])]
    for g, ts in groups:
        L.append(rf"\multicolumn{{7}}{{@{{}}l}}{{{g}}} \\")
        for t in ts:
            cells = []
            for k in ("2002", "2014"):
                r = T.loc[(k, t)] if (k, t) in T.index else None
                cells += ["0", "0", "0"] if r is None else [f"{100 * r.before:.0f}", f"{100 * r.window:.0f}", f"{100 * r.baseline:.0f}"]
            L.append(rf"\quad {GLOSS[t]} (\ko{{{t}}}) & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TEX / "package_words.tex").write_text("\n".join(L) + "\n")


def tex_themes(th):
    P = th[th.package == "pooled"].sort_values("diff", ascending=False)
    by = th[th.package != "pooled"].set_index(["package", "item"])["diff"]
    L = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         r" & First year & Other & Difference & \multicolumn{2}{c}{By package} & Hand coder \\",
         r"\cmidrule(lr){5-6}", r"Theme & (\%) & (\%) & (points) & 2002 & 2014 & accepts \\", r"\midrule"]
    for _, r in P.iterrows():
        acc = "" if pd.isna(r.coded) else f"{int(r.accepted)} of {int(r.coded)}"
        L.append(f"{r['item']} & {100 * r.window:.0f} & {100 * r.baseline:.0f} & "
                 f"{sg(100 * r['diff'], 0)} {ci(100 * r.lo, 100 * r.hi, 0)} & "
                 f"{sg(100 * by[('2002', r['item'])], 0)} & {sg(100 * by[('2014', r['item'])], 0)} & {acc} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TEX / "package_themes.tex").write_text("\n".join(L).replace("$+0$", "$0$").replace("$-0$", "$0$") + "\n")


def tex_acts(ac):
    panels = [("all", "pooled", "A. All articles, both packages"), ("all", "2002", "B. All articles, July 1, 2002 measures"),
              ("all", "2014", "C. All articles, 2014 package"), ("reform_dense", "pooled", "D. Reform-dense articles, both packages"),
              ("reform_dense", "2002", "E. Reform-dense articles, July 1, 2002 measures (exploratory)"),
              ("reform_dense", "2014", "F. Reform-dense articles, 2014 package (exploratory)")]
    L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r" & \multicolumn{2}{c}{Jev} & \multicolumn{2}{c}{Qwen3.6} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Act & Difference & 95\% interval & Difference & 95\% interval \\"]
    for sub, pkg, title in panels:
        d = ac[(ac.subset == sub) & (ac.package == pkg)]
        n = d.iloc[0]
        L += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{title}}} ({int(n.n_window)} against {int(n.n_baseline):,} articles)}} \\"]
        for a in ACTS:
            cells = []
            for k in CODERS:
                r = d[(d.coder == k) & (d.act == a)].iloc[0]
                cells += [sg(r["diff"], 3), ci(r.lo, r.hi, 3)]
            L.append(f"{a.capitalize()} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TEX / "package_acts.tex").write_text("\n".join(L) + "\n")


# ---- second design: the reform-term passages of the two peak issues ------------------------------
# docs/package_content_2026-11-18.md, "Second design". The rise lasts one quarter, so its issues are
# 2003-2 and 2015-1 (h = 3). Unit: a passage containing at least one anchor. Levels first (the share
# of these passages in which each act is present); comparisons are SI material.
SEED2 = 20261119
YES = 0.5


def passage_table(c, anchors):
    p = pd.read_parquet(ROOT / "data/processed/function/passages.parquet", columns=["passage_id", "id", "k", "text"])
    txt = p.text.fillna("").map(despace)
    p["anchors"] = [" ".join(a for a in anchors if a in x) for x in txt]
    p["reform_term"] = p.anchors != ""
    p["pb"] = txt.str.contains("실리")
    for k, f in CODERS.items():
        s = pd.read_parquet(FN / f, columns=["passage_id"] + [f"p_{a}" for a in ACTS])
        p = p.merge(s.rename(columns={f"p_{a}": f"{k}_{a}" for a in ACTS}), on="passage_id", how="left", validate="1:1")
        for a in ACTS:
            p[f"{k}_{a}_yes"] = (p[f"{k}_{a}"] >= YES).astype(float)
    p = p.merge(c[["id", "t", "era", "title", "year_issue"]], on="id", how="inner", validate="m:1")
    assert not p[[f"{k}_{a}" for k in CODERS for a in ACTS]].isna().any().any()
    return p


def rise_sets(P):
    """Passage masks: peak issue, first-year window and same-period baseline issues, per package."""
    evt = [tq(e) for e in EVENTS]
    busy = {t + h for t in evt for h in range(5)}
    S = {}
    for k, (ev, era, _) in PACKAGES.items():
        t0 = tq(ev)
        S[k] = {"peak": (P.t == t0 + 3).to_numpy(), "window": P.t.isin([t0 + h for h in range(1, 5)]).to_numpy(),
                "baseline": ((P.era == era) & ~P.t.isin(busy)).to_numpy(), "t0": t0}
    rt, pb = P.reform_term.to_numpy(), P.pb.to_numpy()
    sizes = {k: (int((S[k]["peak"] & rt).sum()), P[S[k]["peak"] & rt].id.nunique(), P[S[k]["peak"]].id.nunique(),
                 int((S[k]["peak"] & pb).sum()), P[S[k]["peak"] & pb].id.nunique()) for k in S}
    assert sizes == {"2002": (73, 15, 21, 46, 12), "2014": (75, 18, 33, 46, 13)}, sizes
    return S


def rise_terms(c, pres, anchors, gloss, G):
    """Share of articles using each anchor (practical benefit as one family): peak issue, year before,
    first year, other issues of the period. Article-level matching, as in the count."""
    out, own = [], own_terms(anchors)
    fam = {"실리 (family)": (pres[SILLI].sum(axis=1) > 0).to_numpy()}
    fam.update({a: pres[a].to_numpy() > 0 for a in anchors if a not in SILLI})
    for k in ("2002", "2014"):
        peak = (c.t == G[k]["t0"] + 3).to_numpy()
        for term, v in fam.items():
            out.append({"package": k, "term": term, "gloss": "practical benefit (three forms)" if "family" in term else gloss[term],
                        "own_term": term in own[k], "peak_articles": int(v[peak].sum()), "n_peak": int(peak.sum()),
                        "peak": v[peak].mean(), "before": v[G[k]["before"]].mean(), "first_year": v[G[k]["window"]].mean(),
                        "baseline": v[G[k]["baseline"]].mean()})
    T = pd.DataFrame(out)
    used = set(T[T.peak_articles > 0].term)
    return T[T.term.isin(used)].sort_values(["package", "peak"], ascending=[True, False])


def rise_articles(c, pres, anchors, P, S):
    """Every article of the two peak issues that uses an anchor (article-level, as in the count)."""
    out = []
    for k in ("2002", "2014"):
        peak = (c.t == S[k]["t0"] + 3).to_numpy()
        for i in np.flatnonzero(peak & (pres[anchors].sum(axis=1).to_numpy() > 0)):
            q = P[P.id == c.id.iloc[i]]
            r = q[q.reform_term]
            row = {"package": k, "issue": c.year_issue.iloc[i], "id": c.id.iloc[i], "title": c.title.iloc[i],
                   "anchors": " ".join(a for a in anchors if pres[a].iloc[i] > 0), "passages": len(q),
                   "reform_term_passages": len(r), "pb_passages": int(q.pb.sum())}
            for kc in CODERS:
                for a in ACTS:
                    row[f"{kc}_{a}"] = r[f"{kc}_{a}"].mean() if len(r) else np.nan
            out.append(row)
    return pd.DataFrame(out)


def _sums(P, mask, cols):
    g = P.loc[mask].groupby("id")
    return g[cols].sum().to_numpy(), g.size().to_numpy(float)


def rise_acts(P, S, rng):
    """Levels of each act among the reform-term passages of the peak issue (and the first year), with
    two comparisons: (a) reform-term passages in other issues of the period, article clusters resampled
    independently; (b) the other passages of the same issues, the issue's articles resampled jointly."""
    cols = [f"{k}_{a}{m}" for k in CODERS for a in ACTS for m in ("_yes", "")]
    out = []
    for subset in ("reform_term", "pb"):
        sub = P[subset].to_numpy()
        for setname in ("peak", "window"):
            parts = {}
            for k in ("2002", "2014"):
                A = S[k][setname] & sub
                sa, na = _sums(P, A, cols)
                sb, nb = _sums(P, S[k]["baseline"] & sub, cols)
                ia = rng.integers(0, len(na), size=(N_BOOT, len(na)))
                ib = rng.integers(0, len(nb), size=(N_BOOT, len(nb)))
                da = sa[ia].sum(1) / na[ia].sum(1)[:, None]
                db = sb[ib].sum(1) / nb[ib].sum(1)[:, None]
                # (b) the rest of the same issues: joint resampling of the issue's articles
                ids = P.loc[S[k][setname], "id"].drop_duplicates().to_numpy()
                gi = P.loc[S[k][setname]].assign(_s=sub[S[k][setname]])
                s1 = gi[gi._s].groupby("id")[cols].sum().reindex(ids).fillna(0).to_numpy()
                n1 = gi[gi._s].groupby("id").size().reindex(ids).fillna(0).to_numpy(float)
                s0 = gi[~gi._s].groupby("id")[cols].sum().reindex(ids).fillna(0).to_numpy()
                n0 = gi[~gi._s].groupby("id").size().reindex(ids).fillna(0).to_numpy(float)
                ii = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
                dj = s1[ii].sum(1) / n1[ii].sum(1)[:, None] - s0[ii].sum(1) / n0[ii].sum(1)[:, None]
                parts[k] = dict(a=sa.sum(0) / na.sum(), b=sb.sum(0) / nb.sum(), rest=s0.sum(0) / n0.sum(), da=da, db=db, dj=dj,
                                n_a=int(na.sum()), art_a=len(na), n_b=int(nb.sum()), art_b=len(nb), n_rest=int(n0.sum()))
            w = {k: parts[k]["n_a"] for k in parts}
            tot = sum(w.values())
            pool = {key: sum(w[k] / tot * parts[k][key] for k in parts) for key in ("a", "b", "rest", "da", "db", "dj")}
            pool.update({key: sum(parts[k][key] for k in parts) for key in ("n_a", "art_a", "n_b", "art_b", "n_rest")})
            parts["pooled"] = pool
            for pkg, d in parts.items():
                for j, col in enumerate(cols):
                    coder, act = col.split("_")[0], col.split("_")[1]
                    lo_l, hi_l = pct(d["da"][:, j])
                    lo_a, hi_a = pct(d["da"][:, j] - d["db"][:, j])
                    lo_b, hi_b = pct(d["dj"][:, j])
                    out.append({"subset": subset, "set": setname, "package": pkg, "coder": coder, "act": act,
                                "measure": "share" if col.endswith("_yes") else "mean_probability",
                                "level": d["a"][j], "level_lo": lo_l, "level_hi": hi_l,
                                "other_issues": d["b"][j], "diff_other_issues": d["a"][j] - d["b"][j], "lo_a": lo_a, "hi_a": hi_a,
                                "rest_of_issue": d["rest"][j], "diff_rest": d["a"][j] - d["rest"][j], "lo_b": lo_b, "hi_b": hi_b,
                                "passages": d["n_a"], "articles": d["art_a"], "passages_other_issues": d["n_b"],
                                "articles_other_issues": d["art_b"], "passages_rest": d["n_rest"]})
    return pd.DataFrame(out)


def rise_examples(P, S, top=6):
    """For each act, the reform-term passages of the two peak issues with the highest mean probability
    across the two coders (the rule for choosing the quoted examples)."""
    peak = (S["2002"]["peak"] | S["2014"]["peak"]) & P.reform_term.to_numpy()
    Q = P[peak].copy()
    out = []
    for a in ACTS:
        Q["_m"] = Q[[f"{k}_{a}" for k in CODERS]].mean(axis=1)
        for rank, (_, r) in enumerate(Q.sort_values("_m", ascending=False).head(top).iterrows(), 1):
            out.append({"act": a, "rank": rank, "passage_id": r.passage_id, "issue": r.year_issue, "title": r.title,
                        "anchors": r.anchors, **{f"{k}_{x}": r[f"{k}_{x}"] for k in CODERS for x in ACTS}, "text": r.text})
    return pd.DataFrame(out)


# ---- tables of the second design ------------------------------------------------------------------
SHORT = {"실리 (family)": "practical benefit", "실리": "practical benefit", "경제적실리": "practical benefit",
         "실리주의": "practical benefit", "사회주의분배원칙": "socialist distribution principle",
         "물질적자극": "material incentives", "가치법칙": "law of value", "번수입": "earned income",
         "경제관리개선": "improvement of economic management", "무역회사": "trading company",
         "수요와공급": "supply and demand", "가격공간": "price lever", "창의창발성": "creative initiative",
         "국가기업리득금": "state enterprise income levy", "국가기업리익금": "state enterprise profit levy",
         "경제적공간": "economic space", "생활비": "wages", "자체충당금": "self-financed reserve",
         "사회주의기업책임관리제": "enterprise responsibility management system", "자금원천": "source of funds",
         "경영권": "management rights"}
SUBJECTS = ["Economic management and distribution", "Planning, finance and accounting",
            "Industry, construction and agriculture", "Foreign trade", "Science and technology",
            "Prices, commerce and services", "Other"]
pc = lambda v: f"{100 * v:.0f}"  # noqa: E731
pp = lambda v: "$0$" if round(abs(100 * v)) == 0 else f"${'+' if v >= 0 else '-'}{abs(100 * v):.0f}$"  # noqa: E731
ppi = lambda lo, hi: f"({pp(lo)}, {pp(hi)})".replace("$, $", ", ")  # noqa: E731


def tex_rise_terms(T):
    """SI: share of articles using each term in other issues, the year before, the peak issue, the first year."""
    W = T.set_index(["package", "term"])
    order = T.groupby("term").peak.max().sort_values(ascending=False).index
    L = [r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
         r" & \multicolumn{4}{c}{July 1, 2002 measures} & \multicolumn{4}{c}{2014 package} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"Term & Other & Year & Issue & First & Other & Year & Issue & First \\",
         r" & issues & before & 2003-2 & year & issues & before & 2015-1 & year \\", r"\midrule"]
    for t in order:
        cells = []
        for k in ("2002", "2014"):
            r = W.loc[(k, t)]
            cells += [pc(r.baseline), pc(r.before), rf"\textbf{{{pc(r.peak)}}} ({int(r.peak_articles)})", pc(r.first_year)]
        own = r"$^{\dagger}$" if W.loc[("2002", t)].own_term or W.loc[("2014", t)].own_term else ""
        name = "Practical benefit (three forms)" if "family" in t else rf"{SHORT[t].capitalize()} (\ko{{{t}}})"
        L.append(f"{name}{own} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TEX / "rise_terms.tex").write_text("\n".join(L) + "\n")


def tex_rise_articles(A):
    """SI: every article of the two peak issues that uses a reform term, grouped by subject."""
    ti = pd.read_csv(HERE / "rise_titles.csv").set_index("id")
    assert set(ti.index) == set(A.id) and set(ti.subject) <= set(SUBJECTS), "rise_titles.csv does not match the articles"
    esc = lambda x: str(x).replace("&", r"\&").replace("%", r"\%")  # noqa: E731
    head = r"\toprule Title & Reform terms & Passages \\ \midrule"
    L = [r"{\scriptsize\begin{longtable}{@{}>{\raggedright\arraybackslash}p{.60\textwidth}>{\raggedright\arraybackslash}p{.27\textwidth}c@{}}",
         r"\caption{The articles that use a reform term in the two issues}\label{tab:si-rise-articles}\\",
         head, r"\endfirsthead", head, r"\endhead"]
    for k, issue, n in (("2002", "2003-2", 21), ("2014", "2015-1", 33)):
        a = A[A.package == k]
        L.append(rf"\multicolumn{{3}}{{@{{}}l}}{{\textbf{{Issue {issue}}} ({len(a)} of {n} articles)}} \\")
        for sub in SUBJECTS:
            rows = a[a.id.map(ti.subject) == sub]
            if rows.empty:
                continue
            L.append(rf"\multicolumn{{3}}{{@{{}}l}}{{\emph{{{sub}}}}} \\")
            for _, r in rows.sort_values("reform_term_passages", ascending=False).iterrows():
                terms = list(dict.fromkeys(SHORT[t] for t in r.anchors.split()))
                L.append(rf"\quad {esc(ti.title_en[r.id])}\newline \quad \ko{{{esc(r.title)}}} & {', '.join(terms)} & "
                         rf"{int(r.reform_term_passages)} of {int(r.passages)} \\")
        L.append(r"\midrule" if k == "2002" else r"\bottomrule")
    L += [r"\end{longtable}}"]
    (TEX / "rise_articles.tex").write_text("\n".join(L) + "\n")


def tex_rise_acts(R):
    """SI: share of reform-term passages in which each act is present, with the two comparisons."""
    sh = R[R.measure == "share"]
    panels = [("reform_term", "peak", "pooled", "a", "A. The two issues"),
              ("reform_term", "peak", "2002", "a", "B. Issue 2003-2 (exploratory)"),
              ("reform_term", "peak", "2014", "a", "C. Issue 2015-1 (exploratory)"),
              ("pb", "peak", "pooled", "a", "D. Passages that use practical benefit, the two issues"),
              ("reform_term", "window", "pooled", "a", "E. First year after both packages"),
              ("reform_term", "peak", "pooled", "b", "F. The two issues, against their other passages")]
    L = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{Jev} & \multicolumn{3}{c}{Qwen3.6} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Act & Share & Reference & Difference & Share & Reference & Difference \\"]
    for sub, st, pkg, comp, title in panels:
        d = sh[(sh.subset == sub) & (sh.set == st) & (sh.package == pkg)]
        n = d.iloc[0]
        ref = (f"{int(n.passages_other_issues):,} in other issues" if comp == "a" else f"{int(n.passages_rest):,} other passages")
        L += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{title}}} ({int(n.passages)} passages against {ref})}} \\"]
        for a in ACTS:
            cells = []
            for kc in CODERS:
                r = d[(d.coder == kc) & (d.act == a)].iloc[0]
                refv, diff, lo, hi = ((r.other_issues, r.diff_other_issues, r.lo_a, r.hi_a) if comp == "a"
                                      else (r.rest_of_issue, r.diff_rest, r.lo_b, r.hi_b))
                cells += [pc(r.level), pc(refv), f"{pp(diff)} {ppi(lo, hi)}"]
            L.append(f"{a.capitalize()} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TEX / "rise_acts.tex").write_text("\n".join(L) + "\n")


def tex_table2(R, P):
    """Main Table 2: each act with its meaning, the share of the 148 passages and a quoted example.
    The quotations come from rise_quotes.csv and must be exact substrings of the stored passage."""
    q = pd.read_csv(HERE / "rise_quotes.csv").set_index("act")
    lv = R[(R.subset == "reform_term") & (R.set == "peak") & (R.package == "pooled") & (R.measure == "share")]
    L = [r"\begin{tabular}{@{}l >{\raggedright\arraybackslash}p{0.21\textwidth} c >{\raggedright\arraybackslash}p{0.5\textwidth}@{}}",
         r"\toprule", r"Act & What the passage does & Share & Example \\", r"\midrule"]
    for i, a in enumerate(ACTS):
        r = P[P.passage_id == q.passage_id[a]].iloc[0]
        assert despace(q.quote_ko[a]) in despace(r.text), f"{a}: quotation is not in passage {q.passage_id[a]}"
        v = sorted(lv[lv.act == a].level)
        gap = r"\\[4pt]" if i < 3 else r"\\"
        L.append(rf"{a.capitalize()} & {q.meaning[a]} & {pc(v[0])}--{pc(v[1])}\% & ``{q.quote_en[a]}'' ({r.year_issue}) {gap}")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TEX / "rise_table2.tex").write_text("\n".join(L) + "\n")


def rise(c, pres, anchors, gloss, G):
    rng2 = np.random.default_rng(SEED2)
    P = passage_table(c, anchors)
    S = rise_sets(P)
    T = rise_terms(c, pres, anchors, gloss, G)
    A = rise_articles(c, pres, anchors, P, S)
    R = rise_acts(P, S, rng2)
    X = rise_examples(P, S)
    T.to_csv(FN / "rise_terms.csv", index=False)
    A.to_csv(FN / "rise_articles.csv", index=False)
    R.to_csv(FN / "rise_acts.csv", index=False)
    X.to_csv(FN / "rise_examples.csv", index=False)
    tex_rise_terms(T)
    tex_rise_articles(A)
    tex_rise_acts(R)
    tex_table2(R, P)
    print("[rise] wrote outputs/function/rise_{terms,articles,acts,examples}.csv and paper/tables/rise_{terms,articles,acts,table2}.tex")
    return T, A, R, X


def main():
    rng = np.random.default_rng(SEED)
    c, pres, anchors, markers, gloss = load()
    G = groups(c)
    split, terms, issues = words(c, pres, anchors, markers, gloss, G, rng)
    th = themes(c, G, rng)
    ac = acts(c, G, rng)
    split.to_csv(FN / "package_words.csv", index=False)
    terms.to_csv(FN / "package_word_terms.csv", index=False)
    issues.to_csv(FN / "package_word_issues.csv", index=False)
    th.to_csv(FN / "package_themes.csv", index=False)
    ac.to_csv(FN / "package_acts.csv", index=False)
    tex_words(split, terms, anchors)
    tex_themes(th)
    tex_acts(ac)
    print("[package-content] wrote paper/tables/package_{words,themes,acts}.tex")
    with pd.option_context("display.width", 220, "display.max_rows", 400, "display.float_format", "{:.3f}".format):
        print(split.to_string(index=False))
        print(issues.to_string(index=False))
        for k in ("2002", "2014"):
            t = terms[terms.package == k].assign(d=lambda d: d.window - d.baseline).sort_values("d", ascending=False)
            print(t.head(12).to_string(index=False))
            print(t.tail(5).to_string(index=False))
        print(th[th.package == "pooled"].to_string(index=False))
        print(th[th.package != "pooled"][["package", "item", "window", "baseline", "diff", "lo", "hi"]].to_string(index=False))
        print(ac[ac.package == "pooled"].to_string(index=False))
        print(ac[ac.package != "pooled"][["subset", "package", "coder", "act", "window", "baseline", "diff", "lo", "hi"]].to_string(index=False))
    print("[package-content] wrote outputs/function/package_*.csv")
    T, A, R, X = rise(c, pres, anchors, gloss, G)
    with pd.option_context("display.width", 240, "display.max_rows", 400, "display.max_colwidth", 60, "display.float_format", "{:.3f}".format):
        print(T.to_string(index=False))
        print(A.drop(columns=["id"]).to_string(index=False))
        lv = R[(R.subset == "reform_term") & (R.set == "peak")]
        print(lv[["package", "coder", "act", "measure", "level", "other_issues", "diff_other_issues", "lo_a", "hi_a",
                  "rest_of_issue", "diff_rest", "lo_b", "hi_b", "passages", "articles"]].to_string(index=False))
        ot = R[(R.package == "pooled") & (R.measure == "share") & ~((R.subset == "reform_term") & (R.set == "peak"))]
        print(ot[["subset", "set", "coder", "act", "level", "other_issues", "diff_other_issues", "lo_a", "hi_a", "passages"]].to_string(index=False))


if __name__ == "__main__":
    main()
