# -*- coding: utf-8 -*-
"""Stage 8 / 01 -- what the journal's reform writing is about (descriptive only).

Takes the passages that the three Stage 7 coders read as discussing reform in domestic economic
management and describes their subject matter: where they are, which words distinguish them from
the rest of the journal, which policy domains of the reform word list they name, and which themes a
topic model finds in them. No regressions, no p-values, no timing claims.

Definitions (fixed by docs/rewrite_2026-10-01/brief_reform_content.md):
    reform passage      mean p_reform over Jev, Qwen3.6 and Gemma 4 >= 0.5   (definition "main")
    comparison passage  every other passage (mean p_reform < 0.5)
    checks              all three coders >= 0.5 ("all3"); Jev alone >= 0.5 ("jev")
    eras                Kim Il-sung <= 1994, Kim Jong-il 1995-2011, Kim Jong-un >= 2012

Methods kept from the retired Stage 4 (now in text_helpers.py): the eojeol tokenizer, the one-suffix
normalizer and the stoplist from 00_config.py; signed Dunning G2 and the Hardie log ratio from
02_keyness.py; NMF on TF-IDF eojeols (init nndsvda) from 06_topics.py. Anchors are matched as the
project does: whitespace-stripped substring of the whitespace-stripped passage text.

Hand-written inputs in this folder (LLM-drafted, awaiting author validation):
    theme_labels.csv   one plain-English label per theme (checked against the theme's top terms)
    glossary.csv       gloss and McCune-Reischauer for every Korean term shown in a table or figure
    examples.csv       one example passage per theme with an English translation
The script runs without them (labels fall back to "Theme t"); the tables and figure need them.

Outputs: outputs/reform_content/*.csv, outputs/figures/19_reform_content.{pdf,png} (copied to
paper/figures/), paper/tables/reform_content_{keyness,themes}.tex.

    uv run --no-project --with pandas --with pyarrow --with numpy --with scikit-learn \
        --with matplotlib python code/08_reform_content/01_describe.py
"""
from __future__ import annotations

import importlib.util
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHARE = ROOT / "outputs/reform_share"            # the first version of the passage question (question.json)
OUT = ROOT / "outputs/reform_content"
FIG = ROOT / "outputs/figures"
PFIG = ROOT / "paper/figures"
TEX = ROOT / "paper/tables"
sys.path.insert(0, str(ROOT / "code"))


def _cfg():
    spec = importlib.util.spec_from_file_location("cfg00", ROOT / "code/08_reform_content/text_helpers.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


cfg = _cfg()

CODERS = ("jev", "qwen", "gemma")
ALL, ONE = "all3", "jev"                              # the two stricter definitions
ERAS = {"KIS": "Kim Il-sung", "KJI": "Kim Jong-il", "KJU": "Kim Jong-un"}
ERA_SPAN = {"KIS": "1987–94", "KJI": "1995–2011", "KJU": "2012–20"}
DEFS = {"main": "mean of the three coders >= 0.5", "all3": "all three coders >= 0.5", "jev": "Jev alone >= 0.5"}
# Narrower readings of the question, added as further definitions when their scores exist (Stage 7,
# 00_design.md, additions of 2026-11-11). They enter where_by_era, keyness_summary and
# themes_by_definition; the tables and the figure use "main" unless READING says otherwise.
LATER = {"v2": ("v2/qwen_passages.parquet", "second version of the question, Qwen3.6 >= 0.5"),
         "v3": ("v3/qwen_passages.parquet", "first version with the human coder's worked examples, Qwen3.6 >= 0.5")}
EXPECTED_N = 49_546
TOP_KEY, DF_MIN, DF_FRAC = 30, 10, 0.01          # keyness: top 30; doc_freq >= max(10, 1%)
K_GRID, K = range(6, 11), 9                       # K chosen by reading the K_GRID solutions (README)
NMF_MIN_DF, NMF_MAX_DF, TOP_TERMS, SEED = 5, 0.5, 15, 0
GROUPS = cfg.GROUP_ORDER


# --------------------------------------------------------------------------- data
def load() -> pd.DataFrame:
    p = pd.read_parquet(ROOT / "data/processed/function/passages.parquet",
                        columns=["passage_id", "id", "year", "quarter", "title", "text"])
    for k in CODERS:
        d = pd.read_parquet(SHARE / f"{k}_passages.parquet",
                            columns=["passage_id", "p_reform"]).drop_duplicates("passage_id")
        p = p.merge(d.rename(columns={"p_reform": f"p_{k}"}), on="passage_id", how="left", validate="1:1")
    P = p[[f"p_{k}" for k in CODERS]]
    if len(p) != EXPECTED_N or P.isna().any().any():
        raise SystemExit(f"unexpected passage data: {len(p)} rows, {int(P.isna().sum().sum())} missing scores")
    p["p_mean"] = P.mean(axis=1)
    p["main"] = p.p_mean >= 0.5
    p[ALL] = (P >= 0.5).all(axis=1)
    p[ONE] = p[f"p_{ONE}"] >= 0.5
    for k, (f, desc) in LATER.items():
        if (SHARE / f).exists():
            d = pd.read_parquet(SHARE / f, columns=["passage_id", "p_reform"]).drop_duplicates("passage_id")
            p = p.merge(d.rename(columns={"p_reform": f"p_{k}"}), on="passage_id", how="left", validate="1:1")
            assert p[f"p_{k}"].notna().all()
            p[k] = p[f"p_{k}"] >= 0.5
            DEFS[k] = desc
    p["era"] = np.select([p.year <= 1994, p.year <= 2011], ["KIS", "KJI"], "KJU")
    hay = p.text.map(cfg.despace)
    abg = cfg.anchors_by_group()
    for g in GROUPS:
        p[f"g_{g}"] = hay.map(lambda h, ts=abg[g]: any(t in h for t in ts))
    anchors = cfg.anchors_flat()
    p["n_anchors"] = hay.map(lambda h: sum(a in h for a in anchors))
    p["any_anchor"] = p.n_anchors > 0
    for d in DEFS:
        print(f"[load] {d}: {int(p[d].sum()):,} reform passages of {len(p):,}")
    return p


def toks(text: str) -> list[str]:
    return [cfg.normalize(t) for t in cfg.tokenize(text)]


def is_content(t: str) -> bool:
    return len(t) >= 2 and not t.isdigit() and t not in cfg.STOPLIST


def analyzer(text: str) -> list[str]:
    return [t for t in toks(text) if is_content(t)]


# --------------------------------------------------------------------------- 1. where
def where(p: pd.DataFrame) -> None:
    era_rows, year_rows = [], []
    for d in DEFS:
        for e, g in [("all", p), *[(e, p[p.era == e]) for e in ERAS]]:
            art = g.groupby("id")[d].any()
            era_rows.append(dict(definition=d, era=e, n_passages=len(g), n_reform=int(g[d].sum()),
                                 share_reform=g[d].mean(), n_articles=len(art),
                                 n_articles_with_reform=int(art.sum()), share_articles_with_reform=art.mean()))
        for y, g in p.groupby("year"):
            year_rows.append(dict(definition=d, year=y, era=g.era.iloc[0], n_passages=len(g),
                                  n_reform=int(g[d].sum()), share_reform=g[d].mean()))
    pd.DataFrame(era_rows).to_csv(OUT / "where_by_era.csv", index=False)
    pd.DataFrame(year_rows).to_csv(OUT / "where_by_year.csv", index=False)


# --------------------------------------------------------------------------- 2. keyness
def counts(texts) -> tuple[Counter, Counter]:
    tf, df = Counter(), Counter()
    for t in texts:
        ts = toks(t)
        tf.update(ts)
        df.update(set(ts))
    return tf, df


def g2_signed(a, b, c, d):                           # from the retired Stage 4 keyness script
    e1 = c * (a + b) / (c + d)
    e2 = d * (a + b) / (c + d)
    ll = (a * math.log(a / e1) if a else 0.0) + (b * math.log(b / e2) if b else 0.0)
    return (1 if (a / c) > (b / d) else -1) * 2 * ll


def log_ratio(a, b, c, d):                           # from the retired Stage 4 keyness script
    return math.log2(((a + 0.5) / c) / ((b + 0.5) / d))


def lexicon_forms(role: str) -> list[str]:
    """Despaced lexicon terms of one role, each also in its normalized form (the token side is
    normalized, so 창의창발성 must also match the token 창의창발)."""
    terms = [cfg.despace(r["term_ko"]) for r in cfg.load_seeds() if r.get("role") == role]
    return sorted({f for t in terms if t for f in (t, cfg.normalize(t))})


def anchor_flags(term: str, anchors: list[str]) -> tuple[str, str]:
    """(anchor the term contains, anchor the term is part of): the first is an anchor or an
    inflected/compound form of one; the second a fragment of a multi-syllable anchor."""
    contains = next((a for a in anchors if a in term), "")
    part = next((a for a in anchors if term in a and term != a), "")
    return contains, part


def keyness(tgt: pd.Series, ref: pd.Series, scope: str, d: str) -> pd.DataFrame:
    tf, dfq = counts(tgt)
    rtf, _ = counts(ref)
    c, dd = sum(tf.values()), sum(rtf.values())
    min_df = max(DF_MIN, math.ceil(DF_FRAC * len(tgt)))
    anchors, adjacent = lexicon_forms("anchor"), lexicon_forms("adjacent")
    rows = []
    for term, a in tf.items():
        if not is_content(term) or dfq[term] < min_df:
            continue
        b = rtf.get(term, 0)
        anc, part = anchor_flags(term, anchors)
        adj = next((t for t in adjacent if t in term), "")
        rows.append(dict(definition=d, scope=scope, term=term, freq_reform=a, freq_comparison=b,
                         doc_freq_reform=dfq[term], per10k_reform=a / c * 1e4, per10k_comparison=b / dd * 1e4,
                         G2=g2_signed(a, b, c, dd), log_ratio=log_ratio(a, b, c, dd),
                         is_anchor=int(bool(anc)), anchor=anc, part_of_anchor=int(bool(part)),
                         is_adjacent=int(bool(adj) and not anc), adjacent_term=adj,
                         n_reform_passages=len(tgt), n_comparison_passages=len(ref),
                         tokens_reform=c, tokens_comparison=dd, min_doc_freq=min_df))
    out = pd.DataFrame(rows).sort_values("G2", ascending=False).reset_index(drop=True)
    out["rank"] = np.where(out.G2 > 0, np.arange(1, len(out) + 1), np.nan)
    return out


def run_keyness(p: pd.DataFrame, gl: pd.DataFrame) -> pd.DataFrame:
    full, summ = [], []
    jobs = [("main", "all"), *[("main", e) for e in ERAS], (ALL, "all"), (ONE, "all"), *[(k, "all") for k in LATER if k in DEFS]]
    for d, scope in jobs:
        g = p if scope == "all" else p[p.era == scope]
        k = keyness(g.loc[g[d], "text"], g.loc[~g[d], "text"], scope, d)
        full.append(k)
        top = k[k.G2 > 0].head(TOP_KEY)
        summ.append(dict(definition=d, scope=scope, n_reform=int(g[d].sum()), n_comparison=int((~g[d]).sum()),
                         min_doc_freq=int(k.min_doc_freq.iloc[0]), n_candidates=len(k),
                         top30_is_anchor=int(top.is_anchor.sum()),
                         top30_is_or_part_of_anchor=int((top.is_anchor | top.part_of_anchor).sum()),
                         top30_adjacent_tier=int(top.is_adjacent.sum())))
    K_ = pd.concat(full, ignore_index=True)
    top = K_[K_.G2 > 0].groupby(["definition", "scope"], sort=False).head(TOP_KEY)
    main_all = set(top[(top.definition == "main") & (top.scope == "all")].term)
    S = pd.DataFrame(summ)
    S["top30_shared_with_main_overall"] = [len(main_all & set(top[(top.definition == r.definition)
                                           & (top.scope == r.scope)].term)) for r in S.itertuples()]
    S.to_csv(OUT / "keyness_summary.csv", index=False)
    top = top.merge(gl, left_on="term", right_on="term_ko", how="left").drop(columns="term_ko")
    top.to_csv(OUT / "keyness_top30.csv", index=False)
    K_[K_.definition == "main"].to_csv(OUT / "keyness_all_main.csv", index=False)
    return top


# --------------------------------------------------------------------------- 3. groups
def groups(p: pd.DataFrame) -> None:
    rows = []
    for d in DEFS:
        for sset, mask in (("reform", p[d]), ("comparison", ~p[d])):
            for e in ["all", *ERAS]:
                g = p[mask & ((p.era == e) | (e == "all"))]
                for grp in [*GROUPS, "any_anchor", "no_anchor"]:
                    hit = (~g.any_anchor) if grp == "no_anchor" else g[grp if grp == "any_anchor" else f"g_{grp}"]
                    rows.append(dict(definition=d, passages=sset, era=e, group=grp,
                                     label=cfg.GROUP_LABELS.get(grp, grp.replace("_", " ")),
                                     n_passages=len(g), n_with=int(hit.sum()), share=hit.mean()))
    pd.DataFrame(rows).to_csv(OUT / "anchor_groups.csv", index=False)
    seeds = pd.DataFrame(cfg.load_seeds())
    seeds = seeds[seeds.role == "anchor"]
    hay = p.text.map(cfg.despace)
    rows = []
    for r in seeds.itertuples():
        a = cfg.despace(r.term_ko)
        hit = hay.str.contains(a, regex=False)
        row = dict(anchor=r.term_ko, gloss_en=r.gloss_en, concept_group=r.concept_group,
                   n_reform=int((hit & p.main).sum()), share_reform=(hit & p.main).sum() / p.main.sum(),
                   n_comparison=int((hit & ~p.main).sum()))
        for e in ERAS:
            m = p.main & (p.era == e)
            row[f"share_reform_{e}"] = (hit & m).sum() / m.sum()
        rows.append(row)
    pd.DataFrame(rows).sort_values("n_reform", ascending=False).to_csv(OUT / "anchor_terms.csv", index=False)


# --------------------------------------------------------------------------- 4. themes
def fit_nmf(X, k):
    nmf = NMF(n_components=k, init="nndsvda", random_state=SEED, max_iter=1000)
    return nmf, nmf.fit_transform(X)


def assign(W: np.ndarray) -> np.ndarray:
    return np.where(W.sum(axis=1) > 0, W.argmax(axis=1) + 1, 0)       # 0 = no vocabulary left


def themes(p: pd.DataFrame, gl: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    R = p[p.main].reset_index(drop=True)
    vec = TfidfVectorizer(analyzer=analyzer, min_df=NMF_MIN_DF, max_df=NMF_MAX_DF)
    X = vec.fit_transform(R.text)
    vocab = vec.get_feature_names_out()
    print(f"[themes] {X.shape[0]:,} reform passages x {X.shape[1]:,} terms "
          f"(min_df={NMF_MIN_DF}, max_df={NMF_MAX_DF})")
    grid = []
    for k in K_GRID:
        nmf, W = fit_nmf(X, k)
        lab = assign(W)
        for t in range(k):
            idx = nmf.components_[t].argsort()[::-1][:TOP_TERMS]
            grid.append(dict(k=k, theme=t + 1, n=int((lab == t + 1).sum()), share=(lab == t + 1).mean(),
                             recon_err=nmf.reconstruction_err_, top_terms=" | ".join(vocab[idx])))
    pd.DataFrame(grid).to_csv(OUT / "nmf_grid.csv", index=False)

    nmf, W = fit_nmf(X, K)
    R["theme"] = assign(W)
    for t in range(K):
        R[f"w{t + 1}"] = W[:, t]
    labels = load_labels()
    rows, tops = [], []
    for t in range(K):
        idx = nmf.components_[t].argsort()[::-1][:TOP_TERMS]
        terms = list(vocab[idx])
        lab = labels.get(t + 1)
        if lab is not None and lab["top5"] != " | ".join(terms[:5]):
            raise SystemExit(f"theme {t + 1}: top terms changed ({' | '.join(terms[:5])}); relabel")
        row = dict(theme=t + 1, label=lab["label"] if lab else f"Theme {t + 1}",
                   label_source=lab["source"] if lab else "", label_note=lab["note"] if lab else "",
                   n=int((R.theme == t + 1).sum()),
                   share=(R.theme == t + 1).mean(), n_articles=R.id[R.theme == t + 1].nunique(),
                   first_year=R.year[R.theme == t + 1].min(), last_year=R.year[R.theme == t + 1].max(),
                   share_no_anchor=(~R.any_anchor[R.theme == t + 1]).mean(), top_terms=" | ".join(terms),
                   top_weights=" | ".join(f"{nmf.components_[t][i]:.3f}" for i in idx))
        for e in ERAS:
            m = R.era == e
            row[f"share_{e}"] = (R.theme[m] == t + 1).mean()
            row[f"n_{e}"] = int((R.theme[m] == t + 1).sum())
        rows.append(row)
        for rank, i in enumerate(np.argsort(W[:, t])[::-1][:3], 1):
            tops.append(dict(theme=t + 1, rank=rank, passage_id=R.passage_id[i], year=R.year[i],
                             title=R.title[i], weight=W[i, t], text=R.text[i]))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "themes.csv", index=False)
    pd.DataFrame(tops).to_csv(OUT / "theme_top_passages.csv", index=False)
    terms = pd.DataFrame([dict(theme=r.theme, rank=i + 1, term=w) for r in T.itertuples()
                          for i, w in enumerate(r.top_terms.split(" | "))])
    terms.merge(gl, left_on="term", right_on="term_ko", how="left").drop(columns="term_ko").to_csv(
        OUT / "theme_terms.csv", index=False)
    keep = ["passage_id", "id", "year", "quarter", "era", *[f"p_{k}" for k in CODERS], "p_mean", "theme",
            *[f"w{t + 1}" for t in range(K)]]
    R[keep].to_csv(OUT / "passage_themes.csv", index=False)
    print(f"[themes] k={K}; unassigned passages: {int((R.theme == 0).sum())}")

    # the same themes on the two alternative passage sets: passages in the main set keep their
    # fitted weights; the others are projected onto the fitted themes.
    fitted = dict(zip(R.passage_id, R.theme))
    rob = []
    for d in DEFS:
        S = p[p[d]].copy()
        new = ~S.passage_id.isin(fitted)
        th = S.passage_id.map(fitted)
        if new.any():
            th[new] = assign(nmf.transform(vec.transform(S.text[new])))
        S["theme"] = th.astype(int)
        for e in ["all", *ERAS]:
            g = S if e == "all" else S[S.era == e]
            for t in range(K + 1):
                rob.append(dict(definition=d, era=e, theme=t, n_set=len(g), n_projected=int(new[g.index].sum()),
                                n=int((g.theme == t).sum()), share=(g.theme == t).mean()))
    pd.DataFrame(rob).to_csv(OUT / "themes_by_definition.csv", index=False)
    return T, R


def load_labels() -> dict:
    f = HERE / "theme_labels.csv"
    if not f.exists():
        return {}
    L = pd.read_csv(f)
    if len(L) != K:
        raise SystemExit(f"{f.name} has {len(L)} rows for k={K}")
    return {r.theme: dict(label=r.label, top5=r.top5, source=r.source, note=r.note) for r in L.itertuples()}


def examples(R: pd.DataFrame) -> None:
    f = HERE / "examples.csv"
    if not f.exists():
        return
    E = pd.read_csv(f)
    txt = R.set_index("passage_id")
    bad = E[~E.passage_id.isin(txt.index)]
    if len(bad):
        raise SystemExit(f"examples.csv: not reform passages: {list(bad.passage_id)}")
    E["assigned_theme"] = E.passage_id.map(txt.theme)
    E["weight"] = [txt.loc[r.passage_id, f"w{r.theme}"] for r in E.itertuples()]
    E["year"], E["quarter"] = E.passage_id.map(txt.year), E.passage_id.map(txt.quarter)
    E["title"], E["text_ko"] = E.passage_id.map(txt.title), E.passage_id.map(txt.text)
    E["p_mean"] = E.passage_id.map(txt.p_mean)
    E[["theme", "passage_id", "assigned_theme", "weight", "year", "quarter", "title", "p_mean", "text_ko",
       "translation_en", "source", "note"]].to_csv(OUT / "theme_examples.csv", index=False)


# --------------------------------------------------------------------------- outputs
def load_glossary() -> pd.DataFrame:
    f = HERE / "glossary.csv"
    if not f.exists():
        return pd.DataFrame(columns=["term_ko", "mr", "gloss_en", "gloss_source"])
    g = pd.read_csv(f).rename(columns={"source": "gloss_source"})
    if g.term_ko.duplicated().any():
        raise SystemExit(f"glossary.csv duplicates: {list(g.term_ko[g.term_ko.duplicated()])}")
    return g


def pct_label(v: float, small: str = r"$<$1") -> str:
    """Whole percent; a share above zero that rounds to 0 is shown as <1."""
    return small if 0 < v < 0.5 else f"{v:.0f}"


def tex_escape(s: str) -> str:
    return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def tables(top: pd.DataFrame, T: pd.DataFrame, gl: pd.DataFrame) -> None:
    g = gl.set_index("term_ko")
    k = top[(top.definition == "main") & (top.scope == "all")].head(15)
    if k.gloss_en.isna().any():
        print(f"[tables] keyness: missing glosses for {list(k.term[k.gloss_en.isna()])}; table not written")
    else:
        L = [r"\begin{tabular}{@{}r>{\raggedright\arraybackslash}p{0.15\textwidth}>{\raggedright\arraybackslash}p{0.21\textwidth}>{\raggedright\arraybackslash}p{0.27\textwidth}rrl@{}}", r"\toprule",
             r" & \ko{한글} & McCune--Reischauer & English & $G^2$ & Log ratio & Word list \\", r"\midrule"]
        for r in k.itertuples():
            L.append(rf"{int(r.rank)} & \ko{{{r.term}}} & \textit{{{tex_escape(r.mr)}}} & {tex_escape(r.gloss_en)} & "
                     rf"{r.G2:,.0f} & {r.log_ratio:.2f} & {'anchor' if r.is_anchor else 'adjacent' if r.is_adjacent else ''} \\")
        L += [r"\bottomrule", r"\end{tabular}"]
        (TEX / "reform_content_keyness.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    n_show = 5
    shown = [w for r in T.itertuples() for w in r.top_terms.split(" | ")[:n_show]]
    missing = [w for w in shown if w not in g.index]
    if missing or not T.label_source.astype(bool).all():
        print(f"[tables] themes: missing labels or glosses {missing}; table not written")
        return
    L = [r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.2\textwidth}>{\raggedright\arraybackslash}p{0.44\textwidth}rrrr@{}}", r"\toprule",
         r"& & \multicolumn{4}{c}{Share of reform passages (\%)} \\", r"\cmidrule(l){3-6}",
         r"Theme & Top terms & All & " + " & ".join(
             r"\begin{tabular}[b]{@{}c@{}}" + ERAS[e].replace(" ", r"\\") + r"\end{tabular}" for e in ERAS)
         + r" \\", r"\midrule"]
    for r in T.sort_values("share", ascending=False).itertuples():
        terms = "; ".join(rf"{tex_escape(g.loc[w, 'gloss_en'])} (\ko{{{w}}})" for w in r.top_terms.split(" | ")[:n_show])
        pct = " & ".join(pct_label(100 * v) for v in (r.share, r.share_KIS, r.share_KJI, r.share_KJU))
        L.append(rf"{tex_escape(r.label)} & {terms} & {pct} \\")
    W = pd.read_csv(OUT / "where_by_era.csv").query("definition == 'main'").set_index("era").n_reform
    L += [r"\midrule", rf"Reform passages & & {W['all']:,} & {W['KIS']:,} & {W['KJI']:,} & {W['KJU']:,} \\",
          r"\bottomrule", r"\end{tabular}"]
    (TEX / "reform_content_themes.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def figure(T: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    import figstyle
    figstyle.apply()
    W = pd.read_csv(OUT / "where_by_era.csv").query("definition == 'main'").set_index("era").n_reform
    T = T.sort_values("share", ascending=True)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 0.36 * K + 1.1), sharey=True, sharex=True)
    xmax = 100 * T[[f"share_{e}" for e in ERAS]].to_numpy().max()
    for ax, e in zip(axes, ERAS):
        v = 100 * T[f"share_{e}"].to_numpy()
        y = np.arange(len(T))
        ax.barh(y, v, color="#0A8A9E", height=0.62)
        for yi, vi in zip(y, v):
            ax.text(vi + 0.6, yi, pct_label(vi, "<1"), va="center", fontsize=8, color="#1a1a1a")
        ax.set_title(f"{ERAS[e]}, {ERA_SPAN[e]}\n{W[e]:,} reform passages", fontsize=9, fontweight="normal")
        ax.set_xlim(0, xmax * 1.18)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(np.arange(len(T)), T.label)
    axes[1].set_xlabel("Share of the era's reform passages assigned to each theme (%)")
    fig.tight_layout(w_pad=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"19_reform_content.{ext}", bbox_inches="tight")
        shutil.copy(FIG / f"19_reform_content.{ext}", PFIG / f"19_reform_content.{ext}")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gl = load_glossary()
    p = load()
    where(p)
    top = run_keyness(p, gl)
    groups(p)
    T, R = themes(p, gl)
    examples(R)
    tables(top, T, gl)
    if T.label_source.astype(bool).all():
        figure(T)
    else:
        print("[figure] no theme labels yet; figure not drawn")
    print(f"[done] wrote {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
