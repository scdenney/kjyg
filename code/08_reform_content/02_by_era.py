# -*- coding: utf-8 -*-
"""Stage 8 / 02 -- how the journal's reform writing changes by era (descriptive, 2026-10-07).

Post hoc, prompted by the authors' expectation that reform talk becomes broad under Kim Jong-un.
Uses 01_describe.py's passage data, reform-passage definition (mean of the three coders >= 0.5),
tokenizer, keyness and the nine themes it fitted (outputs/reform_content/passage_themes.csv).

1. era_keyness.csv     each era's reform passages against the reform passages of the other two
                       eras (signed Dunning G2): what is distinctive about reform writing in that era
2. era_periods.csv     by period (1987-94, 1995-2001, 2002-11, 2012-15, 2016-20): reform passages
                       and their share of all passages; share containing any anchor, a 실리-family
                       term, an enterprise-system name; distinct anchors used; theme shares
Also paper/tables/reform_content_eras.tex (top terms by era, with glosses) and
reform_content_periods.tex (the period table).

    uv run --no-project --with pandas --with pyarrow --with numpy --with scikit-learn \
        --with matplotlib python code/08_reform_content/02_by_era.py
"""
import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("describe", HERE / "01_describe.py")
M = importlib.util.module_from_spec(_s)
_s.loader.exec_module(M)
ROOT, OUT, TEX, cfg = M.ROOT, M.OUT, M.TEX, M.cfg
TOP = 12
PERIODS = [("1987--94", 1987, 1994), ("1995--2001", 1995, 2001), ("2002--11", 2002, 2011),
           ("2012--15", 2012, 2015), ("2016--20", 2016, 2020)]
SILLI = ["실리", "경제적실리", "실리주의"]
EXCLUDE = {"실마리어"}   # the "keywords:" label printed atop later articles, not content
SYSTEMS = ["사회주의기업책임관리제", "우리식경제관리방법", "포전담당책임제", "분조관리제"]
SKIP_GROUP = "Leaders, honorifics and set phrases"   # forms of address, not reform content; left out of the table (2026-10-07)
DISPLAY_GLOSS = {   # shorter glosses for the table only; era_keyness.csv keeps the full LLM-drafted glosses
    "대안": "Taean work system", "거래수입금": "turnover revenue", "군협동농장경영위원회단위": "county cooperative-farm management committee",
    "기업체": "business unit", "자체충당금": "self-financed reserve", "경영권": "management rights", "련합기업소": "combined enterprise"}


def main():
    p = M.load()
    R = p[p.main].copy()
    hay = R.text.map(cfg.despace)
    R["silli"] = hay.map(lambda h: any(t in h for t in SILLI))
    R["system"] = hay.map(lambda h: any(t in h for t in SYSTEMS))
    th = pd.read_csv(OUT / "passage_themes.csv", usecols=["passage_id", "theme"])
    R = R.merge(th, on="passage_id", how="left", validate="1:1")
    assert R.theme.notna().all(), "passage_themes.csv does not cover the reform passages"
    labels = pd.read_csv(HERE / "theme_labels.csv").set_index("theme").label

    # ---- 1. era against the other eras, reform passages only ----
    K = []
    for e in M.ERAS:
        k = M.keyness(R.loc[R.era == e, "text"], R.loc[R.era != e, "text"], e, "era_vs_other_eras")
        K.append(k[(k.G2 > 0) & ~k.term.isin(EXCLUDE)].head(40))
    K = pd.concat(K, ignore_index=True)
    gl = M.load_glossary()
    K = K.merge(gl, left_on="term", right_on="term_ko", how="left").drop(columns="term_ko")
    K.to_csv(OUT / "era_keyness.csv", index=False)

    # ---- 2. periods ----
    anchors = cfg.anchors_flat()
    rows = []
    for lab, lo, hi in PERIODS:
        g = p[p.year.between(lo, hi)]
        r = R[R.year.between(lo, hi)]
        used = {a for a in anchors if r.text.map(cfg.despace).str.contains(a, regex=False).any()}
        row = {"period": lab, "passages": len(g), "reform_passages": len(r), "reform_share": len(r) / len(g),
               "with_anchor": r.any_anchor.mean(), "with_silli": r.silli.mean(), "with_system_name": r.system.mean(),
               "anchors_used": len(used)}
        for t, l in labels.items():
            row[f"theme_{t}"] = (r.theme == t).mean()
        rows.append(row)
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "era_periods.csv", index=False)

    # ---- table: top terms by era ----
    missing = K.groupby("scope").head(TOP)
    missing = missing[missing.gloss_en.isna()].term.tolist()
    if missing:
        print("[era] missing glosses:", missing)
        return
    G = pd.read_csv(HERE / "era_term_groups.csv").set_index("term")
    top = K.groupby("scope").head(TOP)
    unmapped = sorted(set(top.term) - set(G.index))
    assert not unmapped, f"era_term_groups.csv lacks {unmapped}"
    order = [g for g in dict.fromkeys(G.group) if g != SKIP_GROUP]
    cells = {}
    for e in M.ERAS:
        k = top[top.scope == e].set_index("term")
        for t in k.index:
            if G.group[t] == SKIP_GROUP:
                continue
            m = G.merge_into.get(t)
            if pd.notna(m) and m in k.index:   # a plural shown under its singular
                continue
            head = m if pd.notna(m) else t
            gloss = DISPLAY_GLOSS.get(head) or re.sub(r"\s*\((.*?)\)", r", \1", str(k.gloss_en[t]).replace(" (cost)", ""))
            cells.setdefault((G.group[t], e), []).append(f"{M.tex_escape(gloss)} \\mbox{{(\\ko{{{head}}})}}")
    L = ["\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{0.13\\textwidth}>{\\raggedright\\arraybackslash}p{0.272\\textwidth}>{\\raggedright\\arraybackslash}p{0.272\\textwidth}>{\\raggedright\\arraybackslash}p{0.272\\textwidth}@{}}",
         "\\toprule",
         " & " + " & ".join(M.ERAS[e] for e in M.ERAS) + " \\\\",
         " & " + " & ".join(f"{M.ERA_SPAN[e].replace('–', '--')}, {int((R.era == e).sum()):,} passages" for e in M.ERAS) + " \\\\",
         "\\midrule"]
    rows_out = [g + " & " + " & ".join(" \\newline ".join(cells.get((g, e), ["--"])) for e in M.ERAS) + " \\\\"
                for g in order if any((g, e) in cells for e in M.ERAS)]
    L += [r + "\n\\addlinespace[5pt]" for r in rows_out[:-1]] + rows_out[-1:]
    L += ["\\bottomrule", "\\end{tabular}"]
    (TEX / "reform_content_eras.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    rowsT = [("Reform passages", lambda r: f"{int(r.reform_passages):,}"),
             ("Share of all passages", lambda r: f"{100 * r.reform_share:.1f}\\%"),
             ("With any anchor", lambda r: f"{100 * r.with_anchor:.0f}\\%"),
             ("With a practical-benefit (\\ko{실리}) term", lambda r: f"{100 * r.with_silli:.0f}\\%"),
             ("With an enterprise- or farm-system name", lambda r: f"{100 * r.with_system_name:.0f}\\%"),
             ("Distinct anchors used", lambda r: f"{int(r.anchors_used)}")]
    rowsT += [(M.tex_escape(l), (lambda r, t=t: f"{100 * getattr(r, f'theme_{t}'):.0f}\\%")) for t, l in labels.items()]
    L2 = ["\\begin{tabular}{@{}l" + "c" * len(P) + "@{}}", "\\toprule", " & " + " & ".join(P.period) + " \\\\", "\\midrule"]
    for i, (name, f) in enumerate(rowsT):
        if i == 6:
            L2 += ["\\addlinespace", f"\\multicolumn{{{len(P) + 1}}}{{l}}{{\\emph{{Share of reform passages by theme}}}} \\\\"]
        L2.append(name + " & " + " & ".join(f(r) for r in P.itertuples()) + " \\\\")
    L2 += ["\\bottomrule", "\\end{tabular}"]
    (TEX / "reform_content_periods.tex").write_text("\n".join(L2) + "\n", encoding="utf-8")
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(K.groupby("scope").head(TOP)[["scope", "term", "G2", "per10k_reform", "per10k_comparison", "gloss_en"]].to_string(index=False))
        print(P.T.to_string())


if __name__ == "__main__":
    main()
