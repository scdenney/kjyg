# -*- coding: utf-8 -*-
"""Stage 3 / 22 -- main-text tables for word and event dependence (2026-10-07).

Reads the outputs of 19_word_dependence.py (outputs/tables/term_*.csv) and
code/07_reform_share/07_dependence.py (outputs/reform_share/dep_*.csv); writes
paper/tables/word_dependence.tex and paper/tables/event_dependence.tex (main text) and the SI tables
si_anchors.tex, si_concentration.tex, si_matched.tex, si_policy_checks.tex, si_ri.tex, si_joint_sens.tex,
si_share_variants.tex and si_era_breadth.tex. No estimation.

    uv run --no-project --with pandas python code/03_timeseries/22_dependence_tables.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T, RS, TEX = ROOT / "outputs/tables", ROOT / "outputs/reform_share", ROOT / "paper/tables"


def pv(v):
    return "$<$0.001" if v < 0.001 else f"{v:.3f}"


def num(v, d=2):
    return f"{v:+.{d}f}".replace("-", "$-$")


def words():
    S = pd.read_csv(T / "term_series.csv")
    R = pd.read_csv(T / "term_ri.csv")
    R = R[R.scheme == "random placement"]
    M = pd.read_csv(T / "term_matched.csv")
    rows = [("net", "Count (40 anchors, net of markers)"),
            ("silli_family", "Practical-benefit family only"),
            ("net_no_silli", "Count without the practical-benefit family"),
            ("reform_only", "Reform anchors only (no markers)"),
            ("denested", "Anchors nested in another anchor dropped"),
            ("balanced", "Each anchor weighted equally"),
            ("balanced_no_silli", "Each anchor weighted equally, without that family"),
            ("no_window", "Anchors first noted in 2002--05 article lists dropped"),
            ("no_measure_name", "Anchors that name a measure dropped")]
    lines = ["\\multicolumn{5}{l}{\\emph{A. Variants of the count}} \\\\"]
    for key, lab in rows:
        b3 = S[(S.series == key) & (S.h == 3)].beta.iloc[0]
        r = R[R.series == key].set_index("window")
        lines.append(f"\\quad {lab} & {num(b3)} & {int(r.at_h['h=0-8'])} & {pv(r.p['h=1-4'])} & {pv(r.p['h=0-8'])} \\\\")
    lines += ["\\addlinespace", "\\multicolumn{5}{l}{\\emph{B. A measure's own terms against other anchors (after minus before)}} \\\\",
              " & Difference & & Random terms & Random quarters \\\\"]
    for v, lab in (("all anchors", "All anchors"), ("without the 실리 family", "Without the practical-benefit family")):
        r = M[(M.variant == v) & (M.event_quarter == "all (mean)")].iloc[0]
        lines.append(f"\\quad {lab} ({int(r.n_matched)} matched pairs) & {num(r.did)} & & {pv(r.p_random_terms)} & {pv(r.p_random_quarters)} \\\\")
    body = "\n".join(lines)
    (TEX / "word_dependence.tex").write_text(
        "\\begin{tabular}{lcccc}\n\\toprule\n"
        " & $\\beta_3$ & Peak $h$ & \\multicolumn{2}{c}{Randomization $p$, largest rise} \\\\\n"
        "\\cmidrule(lr){4-5}\n & & & First year & Two years \\\\\n"
        "\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def events():
    K = pd.read_csv(RS / "dep_jackknife.csv")
    R = pd.read_csv(RS / "dep_ri.csv")
    R = R[(R.window == "h=0-8") & (R.scheme == "random placement (1,000)")].set_index("series")
    J = pd.read_csv(RS / "joint.csv")
    j = J[(J.share == "mean3") & (J.scheme == "random placement") & (J.statistic == "J_order")].iloc[0]
    C = pd.read_csv(T / "policy_checks.csv").query("policy == 'committed'").set_index("series")
    R1 = pd.read_csv(RS / "dep_ri.csv")
    R1 = R1[(R1.window == "h=1-4") & (R1.scheme == "random placement (1,000)")].set_index("series")
    lines = [f"None & {num(C.beta_3['count'])} & {pv(R1.p['count'])} & {pv(R.p['count'])} & {num(C.beta_5['mean share'])} & {pv(R.p['mean3'])} & {num(j.observed)} & {pv(j.p)} \\\\", "\\addlinespace"]
    for r in K.itertuples():
        lines.append(f"{r.dropped_quarter} & {num(r.count_beta3)} & {pv(r.count_p_first_year)} & {pv(r.count_p_all)} & {num(r.mean3_beta5)} & {pv(r.mean3_p_all)} & "
                     f"{num(r.joint_J_order)} & {pv(r.joint_p)} \\\\")
    body = "\n".join(lines)
    (TEX / "event_dependence.tex").write_text(
        "\\begin{tabular}{lccccccc}\n\\toprule\n"
        "Event quarter & \\multicolumn{3}{c}{Count} & \\multicolumn{2}{c}{Mean passage share} & \\multicolumn{2}{c}{Joint test} \\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
        "removed & $\\beta_3$ & $p$, first year & $p$, two years & $\\beta_5$ & $p$, two years & Margin & $p$ \\\\\n"
        "\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


HEAD_ANCH = r"""{\scriptsize
\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.36\textwidth}lp{0.12\textwidth}rccc@{}}
\caption{The anchors: seed source, matched measure, and how the coders read them. ``Seed source'' is the year of the article or article list in which the term was first noted (-- for secondary literature, the expert review, or LLM discovery). ``Own measure'' is the measure whose own vocabulary the term is listed as in \texttt{codebook/measure\_terms.csv}, written before the matched test was run. The last three columns are the coders' mean probability that a passage containing the term discusses reform; ``Passages'' counts those passages.}\label{tab:si-anchors}\\
\toprule Anchor (Korean) & Seed source & Own measure & Passages & Jev & Qwen & Gemma \\ \midrule
\endfirsthead
\toprule Anchor (Korean) & Seed source & Own measure & Passages & Jev & Qwen & Gemma \\ \midrule
\endhead
"""
TAIL_ANCH = r"""\bottomrule
\end{longtable}}"""


def tab(name, cols, header, lines):
    (TEX / name).write_text("\\begin{tabular}{" + cols + "}\n\\toprule\n" + header + " \\\\\n\\midrule\n"
                            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def si():
    import re as _re
    seeds = pd.read_csv(ROOT / "codebook/seed_terms.csv")
    seeds = seeds[seeds.role == "anchor"]
    prov = pd.read_csv(ROOT / "codebook/anchor_provenance.csv")
    mt = pd.read_csv(ROOT / "codebook/measure_terms.csv")
    P = pd.read_csv(T / "term_precision.csv")
    ds = lambda x: _re.sub(r"\s+", "", str(x))  # noqa: E731
    GL = {ds(t): str(g).split(" (")[0].split(";")[0].split(" /")[0] for t, g in zip(seeds.term_ko, seeds.gloss_en)}
    GL.update({"실리": "practical benefit", "실리주의": "practical-benefit-ism"})   # the paper's terms
    lines = []
    for r in seeds.itertuples():
        a = ds(r.term_ko)
        pr = prov[prov.term_ko.map(ds) == a].iloc[0]
        pc = P[P.anchor == a].iloc[0]
        meas = ", ".join(sorted(set(mt[mt.term_ko.map(ds) == a].measure_date.str[:7])))
        src = str(pr.source_years) if pd.notna(pr.source_years) else "--"
        lines.append(f"{r.gloss_en.replace('&', 'and')} (\\ko{{{r.term_ko}}}) & {src.replace(';', ', ')} & {meas or '--'} & {int(pc.passages)} & "
                     f"{pc.mean_p_jev:.2f} & {pc.mean_p_qwen:.2f} & {pc.mean_p_gemma:.2f} \\\\" if pc.passages else
                     f"{r.gloss_en.replace('&', 'and')} (\\ko{{{r.term_ko}}}) & {src.replace(';', ', ')} & {meas or '--'} & 0 & -- & -- & -- \\\\")
    (TEX / "si_anchors.tex").write_text(HEAD_ANCH + "\n".join(lines) + "\n" + TAIL_ANCH + "\n", encoding="utf-8")

    C = pd.read_csv(T / "term_concentration.csv")
    def vlab(v):
        if v.startswith("drop top 0"):
            return "None"
        if v.startswith("drop top"):
            k, terms = v[len("drop top "):].split(": ")
            return f"Top {k}: " + ("" if k == "1" else "+ ") + f"{GL.get(terms.split(', ')[-1], '')} (\\ko{{{terms.split(', ')[-1]}}})"
        return "Group: " + v[len("drop group "):].replace("_", " ")
    lines = [f"{vlab(r.variant)} & {num(r.beta_3)} & {pv(r.p_3)} & "
             f"{num(r.beta_5)} & {pv(r.p_5)} & {r.at_h} & {pv(r.p_first_year)} & {pv(r.p_all_horizon)} \\\\" for r in C.itertuples()]
    tab("si_concentration.tex", "@{}lccccccc@{}", " & & & & & & \\multicolumn{2}{c}{Randomization $p$} \\\\\n\\cmidrule(lr){7-8}\nDropped & $\\beta_3$ & $p$ & $\\beta_5$ & $p$ & Peak $h$ & First year & Two years", lines)

    M = pd.read_csv(T / "term_matched.csv")
    KO = "practical-benefit"
    lines = [f"{r.variant.replace('실리', KO)} & {r.event_quarter} & {r.n_matched} & {num(r.did)} & "
             + (f"{pv(r.p_random_terms)} & {pv(r.p_random_quarters)}" if pd.notna(r.p_random_terms) else "-- & --") + " \\\\" for r in M.itertuples()]
    tab("si_matched.tex", "@{}llcccc@{}", "Anchors & Event quarter & Matched & Difference & $p$, random terms & $p$, random quarters", lines)

    Q = pd.read_csv(T / "policy_checks.csv")
    lines = [f"{r.policy} & {r.series} & {num(r.beta_3)} & {num(r.beta_5)} & {r.at_h} & {pv(r.p_first_year)} & {pv(r.p_all_horizon)} \\\\" for r in Q.itertuples()]
    tab("si_policy_checks.tex", "@{}llccccc@{}", " & & & & & \\multicolumn{2}{c}{Randomization $p$} \\\\\n\\cmidrule(lr){6-7}\nPolicy series & Discourse series & $\\beta_3$ & $\\beta_5$ & Peak $h$ & First year & Two years", lines)

    R0 = pd.read_csv(RS / "dep_ri.csv")
    R, RF = R0[R0.window == "h=0-8"], R0[R0.window == "h=1-4"]
    lab = {"count": "Count", "share_jev": "Share, Jev", "share_qwen": "Share, Qwen3.6", "share_gemma": "Share, Gemma 4",
           "mean3": "Share, mean of three", "mean_jev_qwen": "Share, mean of Jev and Qwen3.6", "pairwise_jev": "Pairwise, Jev",
           "pairwise_qwen": "Pairwise, Qwen3.6", "trimmed_jev": "Trimmed share, Jev", "trimmed_qwen": "Trimmed share, Qwen3.6",
           "trimmed_gemma": "Trimmed share, Gemma 4", "median_jev": "Median share, Jev", "median_qwen": "Median share, Qwen3.6",
           "median_gemma": "Median share, Gemma 4"}
    lines = []
    for key, name in lab.items():
        g = R[R.series == key].set_index("scheme")
        a, b, c = g.loc["random placement (1,000)"], g.loc["random placement (10,000)"], g.loc["circular shift"]
        f = RF[RF.series == key].set_index("scheme")
        lines.append(f"{name} & {pv(f.p['random placement (1,000)'])} & {pv(f.p['circular shift'])} & {int(a.at_h)} & {a.max_t:.2f} & {pv(a.p)} & {pv(b.p)} ({b.mc_se:.3f}) & {pv(c.p)} \\\\")
    tab("si_ri.tex", "@{}lcccccccc@{}", " & \\multicolumn{2}{c}{First year, $h=1$--4} & \\multicolumn{5}{c}{Two years, $h=0$--8} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-8}\nSeries & 1,000 & Shifts & Peak $h$ & Largest $t$ & 1,000 & 10,000 (MC SE) & Shifts", lines)

    J = pd.read_csv(RS / "dep_joint.csv")
    J = J[(J.share == "mean3") & (J.statistic == "J_order")]
    lines = []
    for (v, sc), g in J.groupby(["variant", "scale"], sort=False):
        g = g.set_index("scheme")
        lines.append(f"{v} & {sc} & {g.observed.iloc[0]:.2f} & {pv(g.p['random placement (1,000)'])} & {pv(g.p['random placement (10,000)'])} & {pv(g.p['circular shift'])} \\\\")
    tab("si_joint_sens.tex", "@{}llcccc@{}", "Variant & Scale & Observed & 1,000 & 10,000 & Shifts", lines)

    V = pd.read_csv(RS / "dep_variants.csv")
    W = V.pivot(index="series", columns="h", values="beta")
    lines = [f"{lab[k]} & " + " & ".join(num(W.loc[k, h]) for h in range(9)) + " \\\\" for k in lab if k in W.index]
    tab("si_share_variants.tex", "@{}l" + "c" * 9 + "@{}", "Series & " + " & ".join(f"$h={h}$" for h in range(9)), lines)

    B = pd.read_csv(T / "era_breadth.csv")
    L = B[(B.block == "level") & B.group.str.startswith("period")]
    lines = [f"{r.group.replace('period: ', '')} & {r.anchors_per_article:.2f} & {r.non_silli_per_article:.2f} & {100 * r.silli_share_of_hits:.0f}\\% & "
             f"{r.anchors_in_issue:.1f} & {r.non_silli_anchors_in_issue:.1f} \\\\" for r in L.itertuples()]
    S = B[B.block == "split"]
    lines += ["\\addlinespace", "\\multicolumn{6}{l}{\\emph{$\\beta_3$, measures before 2012 and from 2012 entered together}} \\\\",
              " & \\multicolumn{2}{c}{Before 2012} & \\multicolumn{3}{c}{From 2012} \\\\"]
    for g, name in (("net", "Count"), ("net_no_silli", "Count without the practical-benefit family"), ("mean_share", "Mean passage share")):
        r = S[(S.group == g) & (S.tau == 3)].iloc[0]
        lines.append(f"{name} & \\multicolumn{{2}}{{c}}{{{num(r.beta_pre2012)} ({pv(r.p_pre2012)})}} & \\multicolumn{{3}}{{c}}{{{num(r.beta_2012on)} ({pv(r.p_2012on)})}} \\\\")
    tab("si_era_breadth.tex", "@{}lccccc@{}", " & \\multicolumn{2}{c}{Per article} & & \\multicolumn{2}{c}{Per issue} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){5-6}\nPeriod & Anchors & Other anchors & Practical-benefit share & Anchors & Other anchors", lines)


def si_era():
    P = pd.read_csv(T / "era_split.csv")
    R = pd.read_csv(T / "era_split_ri.csv")
    D = pd.read_csv(T / "era_split_decomp.csv")
    lab = {"count": "Count", "silli": "Practical-benefit family", "count_no_silli": "Count without practical benefit",
           "balanced_no_silli": "Equal weights, without practical benefit", "share": "Passage share (mean of three)"}
    lines = []
    for w in P.window.unique():
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{w}}}}} \\\\")
        for k, name in lab.items():
            g = P[(P.window == w) & (P.series == k)].set_index("h")
            r = R[(R.window == w) & (R.series == k)].iloc[0]
            cell = lambda h: f"{num(g.beta[h])} ({pv(g.p[h])})"  # noqa: E731
            lines.append(f"\\quad {name} & {cell(1)} & {cell(3)} & {cell(5)} & {int(r.at_h)} & {pv(r.p_first_year)} & {pv(r.p)} \\\\")
        d = D[(D.window == w) & (D.h == 3)].set_index("part").contribution
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\quad $\\beta_3$ of the count, split by term: practical-benefit family {num(d['실리 family'])}, other anchors {num(d['other anchors'])}, markers {num(d['retrenchment markers'])}}} \\\\")
        lines.append("\\addlinespace")
    tab("si_era_split.tex", "@{}lcccccc@{}", " & & & & & \\multicolumn{2}{c}{Randomization $p$} \\\\\n\\cmidrule(lr){6-7}\n & $\\beta_1$ & $\\beta_3$ & $\\beta_5$ & Peak $h$ & First year & Two years", lines[:-1])


def opening():
    """SI table for the external-opening fall (outputs of 24_opening_dip.py; post hoc)."""
    P = pd.read_csv(T / "opening_dip_path.csv")
    R = pd.read_csv(T / "opening_dip_ri.csv").set_index(["statistic", "scheme"]).p
    J = pd.read_csv(T / "opening_dip_jackknife.csv")
    Jt = pd.read_csv(T / "opening_dip_joint.csv")
    W = pd.read_csv(T / "opening_dip_terms.csv")
    lines = ["\\multicolumn{4}{l}{\\emph{A. Opening vocabulary on opening measures ($h<0$: before a measure)}} \\\\"]
    for r in P.itertuples():
        lines.append(f"\\quad $h={r.h}$ & {num(r.beta)} & [{num(r.ci_lo)}, {num(r.ci_hi)}] & {pv(r.p_hac)} \\\\")
    rp, cs = "random placement", "circular shift"
    one = J[J.dropped.str.match(r"\d")]
    jt = Jt[(Jt.spec == "opening + domestic") & (Jt.h == 3) & (Jt.regressor == "P_open")].iloc[0]
    grp = W[W.term == "(group total)"].set_index("group").contribution_beta3
    rows = [("Randomization $p$, largest fall over $h=0$--$8$ (placements; shifts)", f"{pv(R[('largest fall t, h=0-8', rp)])}; {pv(R[('largest fall t, h=0-8', cs)])}"),
            ("Randomization $p$, $\\beta_3$ two-sided (placements; shifts)", f"{pv(R[('beta_3 (|beta|)', rp)])}; {pv(R[('beta_3 (|beta|)', cs)])}"),
            ("Randomization $p$, largest rise before a measure (placements)", pv(R[("largest pre-measure rise t, k=1-4", rp)])),
            ("$\\beta_3$ with each event quarter dropped", f"{num(one.beta.min())} to {num(one.beta.max())}"),
            ("$\\beta_3$ with 2002-3 and 2014-2 (shared with domestic measures) dropped", f"{num(J[J.dropped == 'both shared quarters'].beta.iloc[0])}"),
            ("$\\beta_3$ estimated together with the domestic measures (randomization $p$)", f"{num(jt.beta)} ({pv(jt.p_ri_two_sided_beta3)})"),
            ("Part of $\\beta_3$ from joint-venture and investment terms; zone terms", f"{num(grp['joint venture / foreign investment'])}; {num(grp['zones'])}")]
    lines += ["\\addlinespace", "\\multicolumn{4}{l}{\\emph{B. Randomization and other checks}} \\\\"]
    lines += [f"\\multicolumn{{3}}{{l}}{{\\quad {a}}} & {b} \\\\" for a, b in rows]
    tab("si_opening.tex", "@{}lccc@{}", " & $\\beta_h$ & 95\\% interval & Newey--West $p$", lines)


if __name__ == "__main__":
    words()
    events()
    si()
    si_era()
    opening()
    print("[tables] paper/tables/word_dependence.tex, event_dependence.tex")
