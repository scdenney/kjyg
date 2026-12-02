# -*- coding: utf-8 -*-
"""Stage 5 / 08 -- what reform writing does, against fairer comparators (POST HOC, 2026-10-01).

Post hoc. Written 2026-10-01 after a pre-submission review of the rewritten paper objected to
main-text Table 3 (05_estimate.py -> function_crosssection.csv), the only evidence separating
transmission of policy from justification after the fact: (1) its comparator is all other writing,
including eulogies, history and critiques of capitalism; (2) it reports no uncertainty; (3) the
act scores might only track anchor vocabulary. Nothing here was planned before those objections.

Gate: the article scores and the reform-intensity flag are rebuilt with a faithful copy of
05_estimate.load() (copied, not imported, because load() rewrites function_articles.parquet) and
must reproduce function_articles.parquet, function_crosssection.csv and the pooled Table 3 numbers
quoted in the main text before anything is estimated.

Comparisons (A minus B, per coder, per act; Jev primary, Qwen3.6 second):
  all_other       reform-intense articles vs all other articles (Table 3, pooled)
  econ_mgmt       vs articles that are not reform-intense and contain >= 2 distinct reform-adjacent
                  terms (seed_terms role == adjacent; despaced substring on title + content, the
                  project's rule)
  retrench        vs articles with >= 1 retrenchment marker (concept_group retrench_marker) and
                  net <= 0; not estimated where n < 30
  within_ri       inside reform-intense articles: Stage 7 reform passages (mean p_reform over Jev,
                  Qwen3.6, Gemma 4 >= 0.5) vs the other passages of the same articles, article fixed
                  effects. With a binary regressor and article FE the OLS gap is the weighted mean
                  of within-article differences, weights n1*n0/n; mean_a and mean_b are the
                  same-weighted group means (so gap = mean_a - mean_b) and n_a, n_b count passages
                  in the articles that have both kinds (n_clusters)
  anchor          among all Stage 7 reform passages (2,310), passages containing >= 1 canonical
                  anchor (despaced substring on the passage text, as 08_reform_content) vs none;
                  passage-weighted means
Two comparisons added beyond the brief (also post hoc), each a stricter form of the one above it:
  within_ri_noanchor  within_ri with every passage that contains a canonical anchor dropped from
                  both sides, so anchor vocabulary cannot drive the reform-vs-other gap (objection 3)
  anchor_within   anchor with article fixed effects (same estimator as within_ri), because anchor-
                  bearing reform passages concentrate in later eras and in particular articles
For the three article comparisons the CSV also carries era = "era_weighted": the era gaps averaged
with the reform-intense articles' era shares as weights (the comparator reweighted to their era mix),
because the comparators' era mix differs from theirs and the act levels differ by era.
Article-level comparisons use article means of passage probabilities (05_estimate.py) and an
article bootstrap stratified by group; passage-level comparisons use an article-cluster bootstrap.
2,000 draws, seed 20261001, percentile 95% intervals; the same draws serve both coders and all acts.
Eras: Kim Il-sung <= 1994, Kim Jong-il 1995-2011, Kim Jong-un >= 2012, pooled (raw), era_weighted.

Writes outputs/function/comparators.csv and paper/tables/function_comparators.tex (pooled, plus the era-weighted
comparator (a) row).

    uv run --no-project --with pandas --with pyarrow --with numpy \
        python code/05_function_coding/08_comparators.py
"""
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FN = ROOT / "outputs/function"
RS = ROOT / "outputs/reform_share"
TAB = ROOT / "outputs/tables"
TEX = ROOT / "paper/tables"
CODES = ["justify", "define", "prescribe", "mobilize", "other"]
CODERS = {"jev": "jev_scores.parquet", "qwen": "vllm_scores.parquet"}       # act coders
SHARE = ("jev", "qwen", "gemma")                                           # Stage 7 reform readers
N_BOOT, SEED, MIN_N = 2000, 20261001, 30
ERAS = ["pooled", "KIS", "KJI", "KJU"]
despace = lambda s: re.sub(r"\s+", "", str(s))  # noqa: E731
era_of = lambda y: np.where(y <= 1994, "KIS", np.where(y <= 2011, "KJI", "KJU"))  # noqa: E731


# ---- articles: faithful copy of 05_estimate.load() (without its write), plus the comparators ----
def articles():
    c = pd.read_parquet(ROOT / "data/corpus/kjyg.parquet", columns=["title", "year_issue", "content"])
    c["id"] = [hashlib.sha1(f"{t}||{y}".encode()).hexdigest()[:16] for t, y in zip(c.title, c.year_issue)]
    c = c.drop_duplicates("id").reset_index(drop=True)
    seeds = pd.read_csv(ROOT / "codebook/seed_terms.csv")
    anchors = [despace(t) for t in seeds[seeds.role == "anchor"].term_ko]
    markers = [despace(t) for t in seeds[(seeds.role == "marker") & (seeds.concept_group == "retrench_marker")].term_ko]
    adjacent = [despace(t) for t in seeds[seeds.role == "adjacent"].term_ko]
    hay = [despace(t) + despace(x) for t, x in zip(c.title, c.content.fillna(""))]
    c["rd"] = [sum(a in h for a in anchors) for h in hay]
    c["n_marker"] = [sum(m in h for m in markers) for h in hay]
    c["n_adj"] = [sum(a in h for a in adjacent) for h in hay]
    c["net"] = c.rd - c.n_marker
    c["reform_intense"] = (c.rd >= 2) & (c.net > 0)
    c["econ_mgmt"] = ~c.reform_intense & (c.n_adj >= 2)
    c["retrench"] = (c.n_marker >= 1) & (c.net <= 0)
    c["year"] = c.year_issue.str[:4].astype(int)
    c["era"] = era_of(c.year)
    art = c[["id", "year", "era", "rd", "net", "n_marker", "n_adj", "reform_intense", "econ_mgmt", "retrench"]]

    scores, wide = {}, art.copy()
    for k, f in CODERS.items():
        s = pd.read_parquet(FN / f, columns=["passage_id", "id"] + [f"p_{a}" for a in CODES])
        scores[k] = s
        a = s.groupby("id")[[f"p_{x}" for x in CODES]].mean()
        wide = wide.merge(a.add_prefix(f"{k}_").reset_index(), on="id", how="left")
    wide = wide.dropna(subset=[f"jev_p_{x}" for x in CODES]).reset_index(drop=True)  # articles with passages
    return wide, scores, anchors


def gate(wide):
    """Reproduce 05_estimate.py's article scores, its cross-section and the main-text pooled numbers."""
    ref = pd.read_parquet(TAB / "function_articles.parquet")
    for k, ref_name in (("jev", "jev"), ("qwen", "vllm")):
        r = ref[ref.coder == ref_name].set_index("id")
        w = wide.set_index("id").loc[r.index]
        assert len(r) == len(wide), f"{k}: {len(r)} reference articles vs {len(wide)}"
        assert (w.reform_intense == r.reform_intense).all(), "reform-intensity flag differs"
        for x in CODES:
            assert np.allclose(w[f"{k}_p_{x}"], r[f"p_{x}"], atol=1e-12), f"{k} {x} article scores differ"
    xs = pd.read_csv(TAB / "function_crosssection.csv")
    for k, ref_name in (("jev", "jev"), ("qwen", "vllm")):
        for (era, ri), g in wide.groupby(["era", "reform_intense"]):
            for x in CODES:
                r = xs[(xs.coder == ref_name) & (xs.era == era) & (xs.reform_intense == ri) & (xs.code == x)].iloc[0]
                assert int(r.n_articles) == len(g) and abs(round(g[f"{k}_p_{x}"].mean(), 4) - r["mean"]) < 1e-9
    paper = {"jev": {"justify": (.75, .66), "define": (.77, .72), "prescribe": (.46, .33), "other": (.04, .07)},
             "qwen": {"justify": (.80, .70), "define": (.66, .59), "prescribe": (.53, .38), "other": (.02, .05)}}
    for k, d in paper.items():
        for x, (ri, oth) in d.items():
            got = (wide.loc[wide.reform_intense, f"{k}_p_{x}"].mean(), wide.loc[~wide.reform_intense, f"{k}_p_{x}"].mean())
            assert (round(got[0], 2), round(got[1], 2)) == (ri, oth), f"pooled {k} {x}: {got} vs paper {ri}, {oth}"
            print(f"[gate] {k:4s} {x:9s} reform-intense {got[0]:.4f}  other {got[1]:.4f}  (paper {ri:.2f} vs {oth:.2f})")


# ---- passages: act scores, Stage 7 reform reading, anchor presence ------------------------------
def passages(wide, scores, anchors):
    p = pd.read_parquet(ROOT / "data/processed/function/passages.parquet", columns=["passage_id", "id", "text"])
    for k in SHARE:
        d = pd.read_parquet(RS / f"{k}_passages.parquet", columns=["passage_id", "p_reform"])
        d = d[d.passage_id.isin(p.passage_id)].drop_duplicates("passage_id")      # as 03_estimate.py
        p = p.merge(d.rename(columns={"p_reform": f"r_{k}"}), on="passage_id", how="left", validate="1:1")
    assert not p[[f"r_{k}" for k in SHARE]].isna().any().any(), "missing reform readings"
    p["reform"] = p[[f"r_{k}" for k in SHARE]].mean(axis=1) >= 0.5
    assert p.reform.sum() == 2310, f"{p.reform.sum()} reform passages, expected 2,310"
    p["any_anchor"] = [any(a in h for a in anchors) for h in map(despace, p.text.fillna(""))]
    for k, s in scores.items():
        p = p.merge(s.drop(columns="id").rename(columns={f"p_{x}": f"{k}_p_{x}" for x in CODES}),
                    on="passage_id", how="left", validate="1:1")
    p = p.merge(wide[["id", "era", "reform_intense"]], on="id", how="left", validate="m:1")
    assert not p[[f"{k}_p_{x}" for k in CODERS for x in CODES] + ["era"]].isna().any().any()
    return p.drop(columns="text")


# ---- estimators --------------------------------------------------------------------------------
def pct(b):
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def between(A, B, rng):
    """Group A minus group B of article means; article bootstrap stratified by group."""
    ia = rng.integers(0, len(A), size=(N_BOOT, len(A)))
    ib = rng.integers(0, len(B), size=(N_BOOT, len(B)))
    out = {}
    for k in CODERS:
        for x in CODES:
            a, b = A[f"{k}_p_{x}"].to_numpy(), B[f"{k}_p_{x}"].to_numpy()
            out[k, x] = (a.mean(), b.mean(), pct(a[ia].mean(1) - b[ib].mean(1)))
    return out


def between_era_weighted(W, comp, rng):
    """Era-weighted pooled gap: era-specific gaps (article bootstrap stratified by group x era)
    averaged with weights n_A,era / n_A, i.e. the comparator reweighted to the reform-intense
    articles' era mix. mean_a is then the raw reform-intense mean."""
    parts = []
    for era in ERAS[1:]:
        E = W[W.era == era]
        A = E[E.reform_intense]
        B = E[~E.reform_intense] if comp == "all_other" else E[E[comp]]
        if len(B) < MIN_N:
            return None
        parts.append((len(A), A, B, rng.integers(0, len(A), size=(N_BOOT, len(A))),
                      rng.integers(0, len(B), size=(N_BOOT, len(B)))))
    wt = np.array([p[0] for p in parts], float) / sum(p[0] for p in parts)
    out = {}
    for k in CODERS:
        for x in CODES:
            c = f"{k}_p_{x}"
            ma = sum(w * A[c].mean() for w, (_, A, _, _, _) in zip(wt, parts))
            mb = sum(w * B[c].mean() for w, (_, _, B, _, _) in zip(wt, parts))
            bs = sum(w * (A[c].to_numpy()[ia].mean(1) - B[c].to_numpy()[ib].mean(1))
                     for w, (_, A, B, ia, ib) in zip(wt, parts))
            out[k, x] = (ma, mb, pct(bs))
    return out, sum(len(p[1]) for p in parts), sum(len(p[2]) for p in parts)


def clustered(P, flag, rng, fe):
    """Passages with flag vs without, clustered by article. fe=False: passage-weighted group means.
    fe=True: article fixed effects, i.e. sum_i w_i (ybar_i1 - ybar_i0) / sum_i w_i, w_i = n1 n0 / n."""
    P = P.assign(_f=flag.astype(int))
    g = P.groupby(["id", "_f"])
    n = g.size().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0)
    ids = n.index
    n0, n1 = n[0].to_numpy(float), n[1].to_numpy(float)
    w = n1 * n0 / np.maximum(n1 + n0, 1)
    idx = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
    out, both = {}, (n0 > 0) & (n1 > 0)
    for k in CODERS:
        for x in CODES:
            s = g[f"{k}_p_{x}"].sum().unstack(fill_value=0).reindex(index=ids, columns=[0, 1], fill_value=0)
            s0, s1 = s[0].to_numpy(), s[1].to_numpy()
            if fe:
                m1 = np.divide(s1, n1, out=np.zeros_like(s1), where=n1 > 0)
                m0 = np.divide(s0, n0, out=np.zeros_like(s0), where=n0 > 0)
                ma, mb = (w * m1).sum() / w.sum(), (w * m0).sum() / w.sum()
                bs = (w[idx] * (m1 - m0)[idx]).sum(1) / w[idx].sum(1)
            else:
                ma, mb = s1.sum() / n1.sum(), s0.sum() / n0.sum()
                bs = s1[idx].sum(1) / n1[idx].sum(1) - s0[idx].sum(1) / n0[idx].sum(1)
            out[k, x] = (ma, mb, pct(bs))
    if fe:
        return out, int(n1[both].sum()), int(n0[both].sum()), int(both.sum())
    return out, int(n1.sum()), int(n0.sum()), len(ids)


def fe_check(P, flag):
    """Explicit within-article demeaning OLS for the pooled within_ri gap (checks the closed form)."""
    d = P.assign(D=flag.astype(float))
    res = {}
    for k in CODERS:
        for x in CODES:
            y = d[f"{k}_p_{x}"] - d.groupby("id")[f"{k}_p_{x}"].transform("mean")
            D = d.D - d.groupby("id").D.transform("mean")
            res[k, x] = float((y * D).sum() / (D * D).sum())
    return res


# ---- main --------------------------------------------------------------------------------------
LABEL = [("all_other", "pooled", "All other articles"), ("econ_mgmt", "pooled", "Economic management"),
         ("econ_mgmt", "era_weighted", "\\quad same era mix"), ("retrench", "pooled", "Retrenchment"),
         ("within_ri", "pooled", "Within reform-intense"), ("within_ri_noanchor", "pooled", "\\quad no anchor"),
         ("anchor", "pooled", "Anchor vs.\\ none"), ("anchor_within", "pooled", "\\quad within article")]


def main():
    wide, scores, anchors = articles()
    gate(wide)
    P = passages(wide, scores, anchors)
    print(f"[data] {len(wide):,} articles; reform-intense {wide.reform_intense.sum()}, econ_mgmt {wide.econ_mgmt.sum()}, "
          f"retrench {wide.retrench.sum()}; {len(P):,} passages, {P.reform.sum():,} reform "
          f"({(P.reform & P.any_anchor).sum():,} with an anchor)")

    rng = np.random.default_rng(SEED)
    rows = []

    def emit(comp, era, res, n_a, n_b, unit, n_cl):
        for (k, x), (ma, mb, (lo, hi)) in res.items():
            rows.append({"coder": k, "comparison": comp, "era": era, "act": x, "n_a": n_a, "n_b": n_b,
                         "mean_a": ma, "mean_b": mb, "gap": ma - mb, "lo": lo, "hi": hi,
                         "unit": unit, "n_clusters": n_cl})

    for comp in ("all_other", "econ_mgmt", "retrench"):
        for era in ERAS:
            W = wide if era == "pooled" else wide[wide.era == era]
            A = W[W.reform_intense]
            B = W[~W.reform_intense] if comp == "all_other" else W[W[comp]]
            if len(B) < MIN_N:
                print(f"[skip] {comp} {era}: n_b = {len(B)} < {MIN_N}")
                rows.append({"coder": "both", "comparison": comp, "era": era, "act": "", "n_a": len(A),
                             "n_b": len(B), "unit": "articles", "n_clusters": len(A) + len(B)})
                continue
            emit(comp, era, between(A, B, rng), len(A), len(B), "articles", len(A) + len(B))
    for era in ERAS:
        Q = P[P.reform_intense] if era == "pooled" else P[P.reform_intense & (P.era == era)]
        res, na, nb, ncl = clustered(Q, Q.reform, rng, fe=True)
        if era == "pooled":
            chk = fe_check(Q, Q.reform)
            assert all(abs((res[key][0] - res[key][1]) - chk[key]) < 1e-10 for key in chk), "FE closed form != OLS"
        emit("within_ri", era, res, na, nb, "passages", ncl)
    for era in ERAS:
        Q = P[P.reform] if era == "pooled" else P[P.reform & (P.era == era)]
        res, na, nb, ncl = clustered(Q, Q.any_anchor, rng, fe=False)
        emit("anchor", era, res, na, nb, "passages", ncl)
    for comp, sel, flag in (("within_ri_noanchor", P.reform_intense & ~P.any_anchor, "reform"),
                            ("anchor_within", P.reform, "any_anchor")):
        for era in ERAS:
            Q = P[sel] if era == "pooled" else P[sel & (P.era == era)]
            res, na, nb, ncl = clustered(Q, Q[flag], rng, fe=True)
            emit(comp, era, res, na, nb, "passages", ncl)
    for comp in ("all_other", "econ_mgmt", "retrench"):          # era-weighted pooled gap
        r = between_era_weighted(wide, comp, rng)
        if r is not None:
            emit(comp, "era_weighted", r[0], r[1], r[2], "articles", r[1] + r[2])

    out = pd.DataFrame(rows)
    num = ["mean_a", "mean_b", "gap", "lo", "hi"]
    out[num] = out[num].astype(float)
    out.round({c: 4 for c in num}).to_csv(FN / "comparators.csv", index=False)
    print(f"[write] {FN / 'comparators.csv'} ({len(out)} rows)")

    # ---- SI table: pooled gaps with intervals, one panel per coder; comparator (a) also with the
    # era-weighted gap ("same era mix"), which the main text quotes. A single "+0.09 [0.07, 0.11]"
    # cell per act is about 800pt wide at 12pt, so each comparison takes two lines: the gap, then
    # its interval, with n (A / B) under the label. Fits the SI text width under \footnotesize. ----
    def fmt(v, plus):                       # two decimals from the unrounded value; no signed zero
        t = f"{v:+.2f}"
        return "0.00" if t[1:] == "0.00" else (t if plus else t.lstrip("+")).replace("-", "$-$")
    body = ""
    for i, (k, name) in enumerate((("jev", "Jev (primary coder)"), ("qwen", "Qwen3.6 (second coder)"))):
        body += ("\\midrule\n" if i else "") + f"\\multicolumn{{6}}{{l}}{{\\emph{{{'AB'[i]}. {name}}}}} \\\\\n"
        for j, (comp, era, lab) in enumerate(LABEL):
            body += "\\addlinespace\n" if j else ""
            d = out[(out.coder.isin([k, "both"])) & (out.comparison == comp) & (out.era == era)]
            first = d.iloc[0]
            ind = "\\quad" if lab.startswith("\\quad") else ""
            nline = f"{ind}\\quad $n$ = {int(first.n_a):,} / {int(first.n_b):,}"
            if first.coder == "both":
                gaps, ints = ["n.e."] * len(CODES), [""] * len(CODES)
            else:
                d = d.set_index("act")
                gaps = [fmt(d.gap[x], True) for x in CODES]
                ints = [f"[{fmt(d.lo[x], False)}, {fmt(d.hi[x], False)}]" for x in CODES]
            body += f"{lab} & " + " & ".join(gaps) + " \\\\\n" + f"{nline} & " + " & ".join(ints) + " \\\\\n"
    tex = ("\\begin{tabular}{lccccc}\n\\toprule\n"
           "Comparison & Justify & Define & Prescribe & Mobilize & Other \\\\\n\\midrule\n"
           + body + "\\bottomrule\n\\end{tabular}\n")
    (TEX / "function_comparators.tex").write_text(tex)
    print(f"[write] {TEX / 'function_comparators.tex'}")
    show = out[(out.era == "pooled") & (out.coder != "both")].copy()
    show["cell"] = show.apply(lambda r: f"{r.gap:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]", axis=1)
    print(show.pivot_table(index=["coder", "comparison"], columns="act", values="cell", aggfunc="first")[CODES].to_string())


if __name__ == "__main__":
    main()
