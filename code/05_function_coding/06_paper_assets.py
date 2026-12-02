# -*- coding: utf-8 -*-
"""Stage 5 / 06 -- paper assets for the rhetorical-function section (replaces the cue-lexicon 6.3).

Reads the tables 04_agreement.py and 05_estimate.py write and produces
    outputs/figures/09_function_profile.{pdf,png}   SI figure: the mix of acts in event time, Jev filled
                                                    and Qwen3.6 hollow
    outputs/figures/16_function_lp.{pdf,png}        LP coefficient paths h=0..8 per code (primary coder)
    paper/tables/function_lp.tex                    beta_3 (HAC p, randomization p) per code x coder
    paper/tables/function_agreement.tex             r, kappa, agreement per code (all eras)

Numbers in the paper come from these files only; nothing is typed by hand.

    uv run --no-project --with pandas --with pyarrow --with numpy --with matplotlib \
        python code/05_function_coding/06_paper_assets.py
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import figstyle  # noqa: E402

figstyle.apply()
TAB, FIG, PT = ROOT / "outputs/tables", ROOT / "outputs/figures", ROOT / "paper/tables"
CODES = ["justify", "define", "prescribe", "mobilize", "other"]
LABEL = {"justify": "justify", "define": "define", "prescribe": "prescribe", "mobilize": "mobilize", "other": "other"}
BINS = ["pre_-4_-1", "post_1_2", "post_3_4", "post_5_8"]
BINLAB = {"pre_-4_-1": "−4 to −1", "post_1_2": "+1 to +2", "post_3_4": "+3 to +4", "post_5_8": "+5 to +8"}
CODER_LAB = {"jev": "Jev", "vllm": "Qwen3.6", "agree": "agreement set"}


def _p(x):
    return "$<$0.001" if x < 0.0005 else f"{x:.3f}"


def _b(x):
    return f"${x:+.2f}$"


def write(name, body):
    (PT / name).write_text(body, encoding="utf-8")
    print("wrote", PT / name)


def main():
    et = pd.read_csv(TAB / "function_eventtime.csv")
    lp = pd.read_csv(TAB / "function_lp.csv")
    ri = pd.read_csv(TAB / "function_ri.csv")
    coders = [c for c in ("jev", "vllm") if c in set(et.coder)]
    primary = coders[0]

    # ---- SI figure: the mix of acts in event time, both full-corpus coders ---------------------------
    # (Agreement between the coders is in the SI tables, so the figure draws the result only.)
    COL = {"jev": "firebrick", "vllm": "#6f6f6f"}
    d = et[et.subset == "all_era_adj"]          # scores demeaned by same-era baseline
    fig, axes = plt.subplots(1, 4, figsize=(8.8, 3.3), sharey=True)
    for i, (ax, code) in enumerate(zip(axes, CODES[:4])):
        for j, coder in enumerate(coders):
            g = d[(d.coder == coder) & (d.code == code)].set_index("bin")
            base = g.loc["baseline", "mean"]
            x = np.arange(len(BINS)) + (j - 0.5 * (len(coders) - 1)) * 0.18
            y = g.loc[BINS, "mean"].to_numpy() - base
            se = g.loc[BINS, "diff_se"].to_numpy()
            kw = dict(color=COL[coder], zorder=3) if coder == primary else dict(color=COL[coder], mfc="white", zorder=2)
            ax.errorbar(x, y, yerr=1.96 * se, fmt="o", ms=4.5, lw=1.1, capsize=2, label=CODER_LAB[coder], **kw)
        ax.axhline(0, color="grey", lw=.8, ls="--"); ax.set_ylim(-0.10, 0.10)
        ax.set_xticks(range(len(BINS))); ax.set_xticklabels([BINLAB[b] for b in BINS], fontsize=8, rotation=35, ha="right")
        ax.set_title(LABEL[code], fontsize=10.5)
        if i == 0:
            ax.set_ylabel("difference from same-era\nbaseline (probability)", fontsize=9)
            ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.supxlabel("quarters from the measure", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "09_function_profile.pdf"); fig.savefig(FIG / "09_function_profile.png", dpi=150)
    print("[assets] wrote outputs/figures/09_function_profile.{pdf,png}")

    # ---- Figure: LP coefficient paths, primary coder -----------------------------------------------
    g = lp[lp.coder == primary]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), sharey=True)
    for ax, code in zip(axes, CODES[:4]):
        h = g[g.code == code].sort_values("h")
        ax.fill_between(h.h, h.beta - 1.96 * h.se, h.beta + 1.96 * h.se, color="firebrick", alpha=.15, lw=0)
        ax.plot(h.h, h.beta, "o-", color="firebrick", ms=4, lw=1.3)
        ax.axhline(0, color="grey", lw=.8, ls="--"); ax.axvspan(0.5, 4.5, color="grey", alpha=.08, lw=0)
        ax.set_title(LABEL[code], fontsize=10); ax.set_xlabel("quarters after the measure ($h$)")
    axes[0].set_ylabel(r"$\beta_h$ (SD of the function share)")
    fig.tight_layout()
    fig.savefig(FIG / "16_function_lp.pdf"); fig.savefig(FIG / "16_function_lp.png", dpi=150)
    print("[assets] wrote outputs/figures/16_function_lp.{pdf,png}")

    # ---- Tables ------------------------------------------------------------------------------------
    rows = ""
    for code in CODES:
        for coder in coders:
            r = ri[(ri.coder == coder) & (ri.code == code)].iloc[0]
            rows += f"{LABEL[code] if coder == coders[0] else ''} & {CODER_LAB[coder]} & {_b(r.beta_3)} & {_p(r.p_hac)} & {_p(r.p_ri_two_sided)} \\\\\n"
    write("function_lp.tex", r"""\begin{tabular}{llccc}
\toprule
Function & Coder & $\beta_3$ & Newey--West $p$ & randomization $p$ \\
\midrule
%s\bottomrule
\end{tabular}""" % rows)

    # every horizon, every coder: beta, HAC p, randomization p (two-sided) and its Holm over horizons
    rows = ""
    for coder in coders:
        for code in CODES[:4]:
            g = lp[(lp.coder == coder) & (lp.code == code)].sort_values("h")
            cells = " & ".join(f"{_b(r.beta)}" + (r"$^{\dagger}$" if r.p_ri_two_sided < 0.05 else "") for r in g.itertuples())
            rows += f"{CODER_LAB[coder] if code == CODES[0] else ''} & {LABEL[code]} & {cells} \\\\\n"
            ph = " & ".join(f"{r.p_ri_two_sided:.2f}" for r in g.itertuples())
            rows += f" & \\quad randomization $p$ & {ph} \\\\\n"
        rows += r"\addlinespace" + "\n"
    write("function_lp_all.tex", r"""{\small
\resizebox{\textwidth}{!}{%%
\begin{tabular}{ll*{9}{c}}
\toprule
Coder & Function & $h=0$ & 1 & 2 & 3 & 4 & 5 & 6 & 7 & 8 \\
\midrule
%s\bottomrule
\end{tabular}}}""" % rows)

    f_se = TAB / "function_sample_eventtime.csv"
    if f_se.exists():
        se = pd.read_csv(f_se)
        cod = [c for c in ("jev", "vllm", "sonnet") if c in set(se.coder)]
        rows = ""
        for code in CODES[:4]:
            cells = []
            for c in cod:
                for w in ("pre_-4_-1", "post_1_4"):
                    r = se[(se.coder == c) & (se.code == code) & (se.window == w)].iloc[0]
                    cells.append(f"${r.diff_vs_baseline:+.3f}$ ({r.se:.3f})")
            rows += f"{LABEL[code]} & " + " & ".join(cells) + " \\\\\n"
        head = " & ".join(r"\multicolumn{2}{c}{%s}" % {"jev": "Jev", "vllm": "Qwen3.6", "sonnet": "Sonnet"}[c] for c in cod)
        sub = " & ".join(r"$\tau$ $-4..-1$ & $+1..+4$" for _ in cod)
        write("function_sample_eventtime.tex", r"""{\small
\resizebox{\textwidth}{!}{%%
\begin{tabular}{l%s}
\toprule
& %s \\
Function & %s \\
\midrule
%s\bottomrule
\end{tabular}}}""" % ("c" * (2 * len(cod)), head, sub, rows))

    f_adj = TAB / "function_adjudication.csv"
    if f_adj.exists():
        adj = pd.read_csv(f_adj).set_index("code")
        rows = "".join(f"{LABEL[c]} & {int(adj.loc[c, 'n_split_at_0.5'])} & {adj.loc[c, 'r_sonnet_jev']:.2f} & {adj.loc[c, 'r_sonnet_vllm']:.2f} & "
                       f"{adj.loc[c, 'mean_jev']:.2f} & {adj.loc[c, 'mean_vllm']:.2f} & {adj.loc[c, 'mean_sonnet']:.2f} \\\\\n" for c in CODES[:4])
        write("function_adjudication.tex", r"""\begin{tabular}{lcccccc}
\toprule
& Passages split & \multicolumn{2}{c}{Correlation of Sonnet with} & \multicolumn{3}{c}{Mean probability} \\
Function & at 0.5 & Jev & Qwen3.6 & Jev & Qwen3.6 & Sonnet \\
\midrule
%s\bottomrule
\end{tabular}""" % rows)

    # cross-section: composition by reform intensity and era (primary coder; the second coder's
    # table, function_crosssection_qwen.tex, goes to the SI)
    def xsec(who, fname):
        x = pd.read_csv(TAB / "function_crosssection.csv"); x = x[x.coder == who]
        if x.empty:
            return
        rows = ""
        for code in CODES:
            cells = []
            for era in ("KIS", "KJI", "KJU"):
                for ri in (False, True):
                    r = x[(x.era == era) & (x.reform_intense == ri) & (x.code == code)].iloc[0]
                    cells.append(f"{r['mean']:.2f}")
            rows += f"{LABEL[code]} & " + " & ".join(cells) + " \\\\\n"
        n = {(e, ri): int(x[(x.era == e) & (x.reform_intense == ri) & (x.code == "justify")].n_articles.iloc[0]) for e in ("KIS", "KJI", "KJU") for ri in (False, True)}
        write(fname, r"""\begin{tabular}{lcccccc}
\toprule
& \multicolumn{2}{c}{Kim Il-sung} & \multicolumn{2}{c}{Kim Jong-il} & \multicolumn{2}{c}{Kim Jong-un} \\
Function & other & reform-intense & other & reform-intense & other & reform-intense \\
\midrule
%s\midrule
Articles & %d & %d & %d & %d & %d & %d \\
\bottomrule
\end{tabular}""" % (rows, n[("KIS", False)], n[("KIS", True)], n[("KJI", False)], n[("KJI", True)], n[("KJU", False)], n[("KJU", True)]))
    xsec(primary, "function_crosssection.tex")
    xsec("vllm", "function_crosssection_qwen.tex")

    # the five questions as asked (SI table)
    q = json.loads((Path(__file__).resolve().parent / "codebook_questions.json").read_text(encoding="utf-8"))["questions"]
    def esc(s):   # LaTeX-escape and wrap Hangul runs in \ko{} (CJKutf8 needs the environment)
        s = s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("...", r"\dots{}")
        return re.sub(r"[가-힣][가-힣 /·,]*[가-힣]|[가-힣]", lambda m: r"\ko{" + m.group(0) + "}", s)
    rows = "".join(f"\\emph{{{k}}} & {esc(v['instructions'])} \\\\ \\addlinespace\n" for k, v in q.items())
    write("function_questions.tex", r"""{\small
\begin{tabular}{p{0.10\textwidth}p{0.82\textwidth}}
\toprule
Code & Question put to each coder (answered yes/no with a probability) \\
\midrule
%s\bottomrule
\end{tabular}}""" % rows)

    f = TAB / "function_agreement.csv"
    if f.exists():
        ag = pd.read_csv(f); ag = ag[ag.scope == "all"]
        PAIR = {"jev-vllm": "Jev--Qwen3.6", "jev-sonnet": "Jev--Sonnet", "vllm-sonnet": "Qwen3.6--Sonnet"}
        rows = ""
        for pair in [p for p in PAIR if p in set(ag.pair)]:
            g = ag[ag.pair == pair].set_index("code")
            for code in CODES:
                r = g.loc[code]
                rows += (f"{PAIR[pair] if code == CODES[0] else ''} & {LABEL[code]} & {int(r.n):,} & {r.r:.2f} & "
                         f"{r['kappa_0.5']:.2f} & {r['agreement_0.5']:.2f} & {r.share_a:.2f} & {r.share_b:.2f} \\\\\n")
            rows += r"\addlinespace" + "\n"
        write("function_agreement.tex", r"""\resizebox{\textwidth}{!}{%%
\begin{tabular}{llcccccc}
\toprule
Coders & Function & Passages & $r$ & $\kappa$ & Agreement & Share (first) & Share (second) \\
\midrule
%s\bottomrule
\end{tabular}}""" % rows)


if __name__ == "__main__":
    main()
