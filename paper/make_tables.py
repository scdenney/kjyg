# -*- coding: utf-8 -*-
"""Emit LaTeX tables for the paper from the pipeline result files.
Run from the project root:  python paper/make_tables.py
"""
import json
import re
from pathlib import Path
import pandas as pd

def _pf(p):
    """p-value display: avoid the impossible '0.000'."""
    return "$<$0.001" if float(p) < 0.0005 else f"{float(p):.3f}"


ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "paper" / "tables"
T.mkdir(parents=True, exist_ok=True)


def write(name, body):
    (T / name).write_text(body, encoding="utf-8")
    print("wrote", T / name)


def _tex(x): return str(x).replace("_", r"\_")   # underscores are math in LaTeX text mode


# ---- Table (SI): the full reform-discourse lexicon, EN / M-R / Hangul / source ----
import csv as _csv
_seed = list(_csv.DictReader(open(ROOT / "codebook/seed_terms.csv", encoding="utf-8")))
_romap = {}
_romf = ROOT / "codebook/romanization.csv"
if _romf.exists():
    _romap = {r["term_ko"]: r["mr"] for r in _csv.DictReader(open(_romf, encoding="utf-8"))}
def _texesc(s):
    return ((s or "").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
            .replace("(~profit)", r"($\sim$profit)").replace('"our-style"', r"``our-style''"))
def _src(r): return r"LLM$^{\dagger}$" if "LLM-discovered" in (r.get("notes") or "") else "hand"
# the paper's own renderings where the codebook gloss gives two
_DISPLAY_GLOSS = {"실리": "practical benefit", "실리주의": "practical-benefit-ism", "번수입": "earned income"}
def _lexrows(rows):
    out = ""
    for r in sorted(rows, key=lambda x: (x["concept_group"], x["term_ko"])):
        out += f"{_texesc(_DISPLAY_GLOSS.get(r['term_ko'], r['gloss_en']))} & \\textit{{{_romap.get(r['term_ko'],'')}}} & \\ko{{{r['term_ko']}}} & {_src(r)} \\\\\n"
    return out
_anchors = [r for r in _seed if r["role"] == "anchor"]
_retr    = [r for r in _seed if r["role"] == "marker" and r["concept_group"] == "retrench_marker"]
_adj     = [r for r in _seed if r["role"] == "adjacent"]
_seen = set()
_anch_u = [r for r in _anchors if not (r["term_ko"] in _seen or _seen.add(r["term_ko"]))]  # drop the 가치법칙 dup
_lexbody = (
    r"\multicolumn{4}{l}{\textbf{Reform anchors --- the canonical lexicon (%d terms)}}\\" % len(_anch_u) + "\n"
    + _lexrows(_anch_u)
    + r"\midrule\multicolumn{4}{l}{\textbf{Retrenchment markers (%d terms)}}\\" % len(_retr) + "\n"
    + _lexrows(_retr)
    + r"\midrule\multicolumn{4}{l}{\textbf{Reform-adjacent --- robustness tier only, not in the canonical measure (%d terms)}}\\" % len(_adj) + "\n"
    + _lexrows(_adj))
write("lexicon.tex", r"""{\scriptsize
\begin{longtable}{@{}p{0.34\textwidth}p{0.27\textwidth}p{0.21\textwidth}c@{}}
\caption{The full reform-discourse lexicon. The canonical \emph{net} measure counts distinct reform
anchors minus retrenchment markers per article; the reform-adjacent tier defines the economic-management
comparator (\cref{rep:acts-timing}).}\label{tab:rep-lexicon}\\
\toprule
English & McCune--Reischauer & \ko{한글} & Source \\
\midrule
\endfirsthead
\toprule English & McCune--Reischauer & \ko{한글} & Source \\ \midrule
\endhead
%s\bottomrule
\end{longtable}}
\par\smallskip{\footnotesize Source: ``hand'' = author-curated; ``LLM$^{\dagger}$'' = surfaced by LLM
term-discovery and admitted \emph{only} after term-by-term validation against the reform definition
(2026-06-27; two independent judges plus an adversarial arbiter, burden-of-proof on inclusion, corpus-usage
evidence). Of 32 gate-passing LLM candidates, 3 were promoted to canonical anchors, 11 to the
reform-adjacent robustness tier, and 18 rejected as not-reform (orthodox ownership / ideology / sciencism /
bare-sector). A subsequent co-author expert review (2026-07-27) reclassified sixteen further anchors as
reform-adjacent (institutional machinery of the planned economy, not reform proper), moved \ko{유일가격} to
the retrenchment markers, and dropped \ko{종자}, fixing the canonical lexicon at its present composition.
McCune--Reischauer romanization is author-verifiable.}""" % _lexbody)

# ---- Table: reform-vocabulary salience by decade (tab:density / tab:si-density) ----
# Article-weighted decade means of the one-sided reform-anchor density, from the committed
# density series (previously a hand-maintained orphan; generated here since 2026-07-27).
_ds = pd.read_csv(ROOT / "outputs/timeseries/density_series.csv")
_dec = (_ds["year"] // 10) * 10
_lab = {1980: "1987--89", 1990: "1990s", 2000: "2000s", 2010: "2010s", 2020: "2020"}   # partial decades by their years
def _wm(col):
    return (_ds[col] * _ds["n_articles"]).groupby(_dec).sum() / _ds["n_articles"].groupby(_dec).sum()
_r, _t, _n = _wm("reform_density"), _wm("retrench_density"), _wm("net_density")
_drows = "\n".join(f"{_lab[d]} & {_r[d]:.2f} & {_t[d]:.2f} & {_n[d]:.2f} \\\\" for d in sorted(_r.index))
write("density_decade.tex", r"""\begin{tabular}{lccc}
\toprule
& Reform & Retrenchment & Net \\
\midrule
%s
\bottomrule
\end{tabular}""" % _drows)

# ---- Table: the lead-lag result, CO-PRIMARY measures + LLM robustness (all NET) ----
# Two co-primary lexical operationalizations that AGREE -- breadth (distinct reform-anchor
# presence per article; length-robust) and intensity (pooled length-normalized reform-token
# rate; the dictionary-methods standard) -- with the LLM measures as robustness. All NET
# (reform minus retrench). Breadth/intensity from outcome_measures.csv; M1/M2 from measures_leadlag.csv.
om = ROOT / "outputs/tables/outcome_measures.csv"
mlf = ROOT / "outputs/tables/measures_leadlag.csv"
if om.exists() and mlf.exists():
    o = pd.read_csv(om); ml = pd.read_csv(mlf)
    def _st(p): return "$^{**}$" if p < .01 else ("$^{*}$" if p < .05 else "")
    def _row(name, b, p, rev, ratio):
        rev = "---" if rev is None or pd.isna(rev) else f"{float(rev):.2f}"
        rat = "---" if ratio in (None, "") or pd.isna(ratio) else f"{float(ratio):.2f}"
        return f"{name} & ${b:+.2f}${_st(p)} & {_pf(p)} & {rev} & {rat} \\\\\n"
    def _o(col):
        r = o[o.column == col]
        return r.iloc[0] if len(r) else None
    def _m(key):
        return next((r for r in ml.itertuples() if key in r.measure), None)
    rm0 = _m("M0"); ratio = rm0.kju_founding_ratio if rm0 is not None else None
    br = _o("net_presence"); it = _o("net_rate")
    mrows = r"\multicolumn{5}{l}{\emph{The count and a check --- transparent lexicon, two operationalizations that agree}}\\" + "\n"
    if br is not None:
        mrows += _row("Breadth: net reform-vocabulary presence", br.beta_h3, br.p_h3, br.reverse_min_p, ratio)
    if it is not None:
        mrows += _row("Intensity: net length-normalized rate", it.beta_h3, it.p_h3, it.reverse_min_p, None)
    mrows += r"\midrule \multicolumn{5}{l}{\emph{Robustness --- a wider, deliberately liberal lexicon}}\\" + "\n"
    r = _m("M1")
    if r is not None:
        mrows += _row("Reform-adjacent lexicon (net)", r.beta_h3, r.p_h3, r.reverse_min_p, r.kju_founding_ratio)
    write("measures_leadlag.tex", r"""\begin{tabular}{lcccc}
\toprule
Measure & $\beta_{h=3}$ & $p$ & rev.\ min $p$ ($h{=}0$--$4$) & KJU/pre-2003 (net) \\
\midrule
%s\bottomrule
\end{tabular}""" % mrows)

# ---- Table (SI): operationalization / length robustness battery ----
if om.exists():
    o = pd.read_csv(om)
    def _stp(p): return "$^{**}$" if p < .01 else ("$^{*}$" if p < .05 else "")
    abat = [("net_presence",  "Breadth: distinct presence / article (the count)"),
            ("net_rate",       "Intensity: pooled length-normalized rate (check)"),
            ("net_rate_pa",    "Per-article mean rate (mean-of-ratios)"),
            ("net_freq",       "Raw token frequency / article")]
    arows = ""
    for col, lab in abat:
        r = o[o.column == col]
        if len(r):
            r = r.iloc[0]
            arows += f"{lab} & ${r.beta_h3:+.2f}${_stp(r.p_h3)} & {_pf(r.p_h3)} & {r.reverse_min_p:.2f} \\\\\n"
    write("measures_appendix.tex", r"""\begin{tabular}{lccc}
\toprule
Operationalization & $\beta_{h=3}$ & $p$ & rev.\ min $p$ \\
\midrule
%s\bottomrule
\end{tabular}""" % arows)

# (The graded LLM-intensity arm was retired 2026-06-27: it is a near-duplicate of the EXAONE-32B
# classifier null -- correlates 0.98 with the discrete label -- so it is folded into the classifier
# discussion as a single clause rather than a standalone table, to avoid over-reporting null LLM arms.)

# ---- Table (SI): lead-lag by era -- the result is NOT a founding-era artifact ----
elf = ROOT / "outputs/tables/leadlag_by_era.csv"
if elf.exists():
    el = pd.read_csv(elf)
    def _stp(p): return "$^{**}$" if p < .01 else ("$^{*}$" if p < .05 else "")
    erows = "\n".join(
        f"{r.sample} & ${r.beta_h3:+.2f}${_stp(r.p_h3)} & {_pf(r.p_h3)} & {int(r.n_quarters)} & {int(r.n_events)} \\\\"
        for r in el.itertuples())
    write("leadlag_by_era.tex", r"""\begin{tabular}{lcccc}
\toprule
Sample & $\beta_{h=3}$ & $p$ & Quarters & Events \\
\midrule
%s
\bottomrule
\end{tabular}""" % erows)

# ---- Table (SI): symmetry -- reform vs retrenchment direction ----
syf = ROOT / "outputs/tables/symmetry_leadlag.csv"
if syf.exists():
    sy = pd.read_csv(syf)
    def _sst(p): return "$^{**}$" if p < .01 else ("$^{*}$" if p < .05 else "")
    srows = "\n".join(
        f"{r.row} & ${r.beta:+.2f}${_sst(r.p)} & {_pf(r.p)} & {int(r.n)} \\\\"
        for r in sy.itertuples())
    write("symmetry_leadlag.tex", r"""\begin{tabular}{lccc}
\toprule
Direction ($h=3$) & $\beta_{h=3}$ & $p$ & $n$ \\
\midrule
%s
\bottomrule
\end{tabular}""" % srows)

# ---- Table: the three-way POLICY-ARM asymmetry (which kind of policy gets legitimated) ----
arf = ROOT / "outputs/tables/policy_arms.csv"
if arf.exists():
    ar = pd.read_csv(arf)
    def _ast(p): return "$^{**}$" if p < .01 else ("$^{*}$" if p < .05 else "")
    arows = "\n".join(
        f"{r.policy_arm} & {r.discourse} & {int(r.n_events)} & ${r.beta_h3:+.2f}${_ast(r.p_h3)} & {_pf(r.p_h3)} \\\\"
        for r in ar.itertuples())
    write("policy_arms.tex", r"""\begin{tabular}{llccc}
\toprule
Policy type & Matched discourse & Events & $\beta_{h=3}$ & $p$ \\
\midrule
%s
\bottomrule
\end{tabular}""" % arows)

# ---- Table (SI): why the omnibus Granger is null but the LP is not (decomposition) ----
gdf = ROOT / "outputs/tables/granger_decomp.csv"
if gdf.exists():
    gd = pd.read_csv(gdf)
    def _gst(p): return "$^{**}$" if p < .01 else ("$^{*}$" if p < .05 else "")
    grows = "\n".join(f"{r.spec} & {r.test} & {_pf(r.p)}{_gst(r.p)} \\\\" for r in gd.itertuples())
    write("granger_decomp.tex", r"""\begin{tabular}{llc}
\toprule
Specification & Test & $p$ \\
\midrule
%s
\bottomrule
\end{tabular}""" % grows)

# ---- Table: numbered policy events (the Figure 1 key, explained in prose) ----
pef = ROOT / "outputs/tables/policy_events_numbered.csv"
if pef.exists():
    pe = pd.read_csv(pef)
    # small markers (the figures are larger at table font size); \scriptscriptstyle keeps them subtle
    _SYM = {"Reform": r"{\scriptsize$\bullet$}", "Retrenchment": r"{\scriptsize$\circ$}",
            "External opening": r"{\scriptsize$\blacktriangle$}"}
    def _circ(n, d):  # intensity as stacked markers matching the figure
        return _SYM.get(d, r"{\scriptsize$\circ$}") * int(n)
    _TYPE = {"Reform": "Dom.\\ reform", "Retrenchment": "Retrench", "External opening": "Ext.\\ opening"}
    # labels whose explanatory tail carries the meaning (cutting at " (" or ":" left too little)
    _LABEL = {6: "New sub-workteam (punjo) management system",
              7: "Constitution revision (expanded personal property)",
              23: "Field-responsibility (pojon) system in farming"}

    def _short(s, n=58, no=None):  # one-line label per row (full detail is in the replication timeline)
        s = _LABEL.get(no) or str(s).split(":")[0].split(" (")[0].strip()   # drop the explanatory tail
        s = s.replace("Kim Jong Il", "Kim Jong-il")
        s = re.sub(r"'([^']+)'", r"``\1''", s)
        if len(s) > n:
            s = s[:n].rsplit(" ", 1)[0] + "\\,\\ldots"
        return s.replace("&", chr(92) + "&")
    erows = "\n".join(
        f"{r.no} & {r.date} & {_TYPE.get(r.dir, r.dir)} & {_circ(r.intensity, r.dir)} & {_short(r.event, no=r.no)} \\\\"
        for r in pe.itertuples())
    # tabular ONLY -- the title + note are placed BELOW the table via \figcap in main.tex
    write("policy_events.tex", r"""{\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{cll c p{0.46\textwidth}}
\toprule
\# & Date & Type & Int. & Event \\
\midrule
%s
\bottomrule
\end{tabular}}""" % erows)

# ---- Table: local projections (the strengthened legitimation result) ----
lpf = ROOT / "outputs/tables/lp_legitimation.csv"
if lpf.exists():
    lp = pd.read_csv(lpf)
    fwd = lp[lp.pair == "aggregate: policy -> net reform discourse"]
    rev = lp[lp.pair.str.contains("reverse")]
    def stars(p): return "$^{**}$" if p < .01 else ("$^{*}$" if p < .05 else "")
    rows = ""
    for h in range(0, 9):
        f = fwd[fwd.h == h].iloc[0]; r = rev[rev.h == h].iloc[0]
        fb, rb = (0.0 if abs(x) < 0.005 else x for x in (f.beta, r.beta))   # no "-0.00"
        rows += (f"{h} & ${fb:+.2f}${stars(f.p)} & {_pf(f.p)} & "
                 f"${rb:+.2f}${stars(r.p)} & {_pf(r.p)} \\\\\n")
    write("local_projection.tex", r"""\begin{tabular}{lcccc}
\toprule
& \multicolumn{2}{c}{Policy $\rightarrow$ discourse} & \multicolumn{2}{c}{Discourse $\rightarrow$ policy} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
$h$ (quarters) & $\beta_h$ (SD per scope unit) & $p$ & $\rho_h$ (scope units per SD) & $p$ \\
\midrule
%s\bottomrule
\end{tabular}""" % rows)
    print("LP forward h=3:", fwd[fwd.h==3][["beta","p"]].values.tolist(),
          "| reverse min p:", round(rev.p.min(), 3))



# =====================================================================================
# SI tables added 2026-09-23 (corpus v2 and the robustness audit). All read pipeline outputs:
# outputs/tables/ocr_accuracy.csv (code/01b_ocr/score_final.py) and robust_*.csv
# (code/03_timeseries/15_robustness.py).
# =====================================================================================
def _pct(x): return f"{100 * float(x):.2f}\\%"
def _b(x): return f"${float(x):+.2f}$"

f = ROOT / "outputs/tables/ocr_accuracy.csv"
if f.exists():
    a = pd.read_csv(f)
    lab = {"random": "Two random pages (a035 p.\\,1; 1995-4 p.\\,54)",
           "development": "Four development pages (hard scans)"}
    rows = "".join(f"{lab[r.set]} & {int(r.chars):,} & {_pct(r.cer_raw)} & {_pct(r.cer_rules)} & {_pct(r.cer_fixes)} \\\\\n"
                   for r in a.itertuples())
    write("ocr_accuracy.tex", r"""\begin{tabular}{lcccc}
\toprule
Reference pages & Characters & Raw OCR & $+$ rules, look-alikes & $+$ reviewed fixes \\
\midrule
%s\bottomrule
\end{tabular}""" % rows)

f = ROOT / "outputs/tables/robust_spec.csv"
fr = ROOT / "outputs/tables/robust_ri.csv"
if f.exists() and fr.exists():
    sp = pd.read_csv(f); ri = pd.read_csv(fr)
    heads = {"headline": "Headline", "coding": "Policy coding", "controls": "Controls",
             "errors": "Standard errors", "lexicon": "Lexicon", "corpus": "Corpus composition"}
    rows = ""
    for g_, lab in heads.items():
        sub = sp[sp.group == g_]
        if not len(sub):
            continue
        rows += r"\multicolumn{4}{l}{\emph{%s}}\\" % lab + "\n"
        for r in sub.itertuples():
            v = r.variant.replace("&", r"\&").replace("HAC", "Newey--West")
            v = re.sub(r"([\uac00-\ud7a3]+)", r"\\ko{\1}", v)
            rows += f"\\quad {v} & {_b(r.beta)} & {float(r.se):.3f} & {_pf(r.p)} \\\\\n"
    rows += r"\multicolumn{4}{l}{\emph{Randomization inference (headline $\hat\beta_3$; %d random placements, %d circular shifts)}}\\" % (
        int(ri[ri.scheme == "random placement"].draws.iloc[0]), int(ri[ri.scheme == "circular shift"].draws.iloc[0])) + "\n"
    for r in ri.itertuples():
        tst = (r.test.replace("beta_3", r"$\beta_3$").replace("|t|", r"$|t|$")
               .replace("max t ", r"max $t$ ").replace("(h=1-4)", r"$(h=1$--$4)$").replace("(h=0-8)", r"$(h=0$--$8)$"))
        rows += f"\\quad {r.scheme}: {tst} & & & {float(r.p):.3f} \\\\\n"
    write("robustness.tex", r"""{\small
\begin{tabular}{lccc}
\toprule
Variant (forward projection, $h=3$) & $\beta_3$ & SE & $p$ \\
\midrule
%s\bottomrule
\end{tabular}}""" % rows)

f = ROOT / "outputs/tables/robust_dategrid.csv"
if f.exists():
    dg = pd.read_csv(f)
    c14 = [c for c in dg.columns if c.startswith("q_2014")][0]
    c96 = [c for c in dg.columns if c.startswith("q_1996")][0]
    rows = ""
    for q in (1, 2, 3, 4):
        sub = dg[dg[c14] == q]
        d = sub[sub[c96] == 2].iloc[0]
        rows += (f"Q{q}{' (default)' if q == 2 else ''} & {_b(d.beta)} & {_pf(d.p)} & "
                 f"{_b(sub.beta.min())} to {_b(sub.beta.max())} & {_pf(sub.p.min())}--{_pf(sub.p.max())} \\\\\n")
    write("dategrid.tex", r"""\begin{tabular}{lcccc}
\toprule
& \multicolumn{2}{c}{1996 event at default Q2} & \multicolumn{2}{c}{1996 event in any quarter} \\
Undated 2014 event in & $\beta_3$ & $p$ & $\beta_3$ range & $p$ range \\
\midrule
%s\bottomrule
\end{tabular}""" % rows)

f = ROOT / "outputs/tables/robust_horizons.csv"
f6 = ROOT / "outputs/tables/robust_h6.csv"
if f.exists() and f6.exists():
    hz = pd.read_csv(f)
    rows = "".join(f"{int(r.h)} & {_b(r.beta)} & {_pf(r.p)} & {_pf(r.p_holm)} & {_pf(r.p_bh)} \\\\\n" for r in hz.itertuples())
    write("horizons.tex", r"""\begin{tabular}{ccccc}
\toprule
$h$ & $\beta_h$ & $p$ & Holm $p$ & BH $q$ \\
\midrule
%s\bottomrule
\end{tabular}""" % rows)
    h6 = pd.read_csv(f6)
    rows = "".join(f"{r.variant.replace('P_{t+3}', '$P_{t+3}$')} & {_b(r.beta)} & {_pf(r.p)} \\\\\n" for r in h6.itertuples())
    write("h6_diagnostics.tex", r"""\begin{tabular}{lcc}
\toprule
Diagnostic & $\beta$ & $p$ \\
\midrule
%s\bottomrule
\end{tabular}""" % rows)

f = ROOT / "outputs/tables/robust_pretrend.csv"
if f.exists():
    pt = pd.read_csv(f)
    pre = pt[pt.direction.str.startswith("pre-trend")].sort_values("h")
    rev = pt[pt.direction.str.startswith("reverse")].sort_values("h")
    rows = r"\multicolumn{3}{l}{\emph{Pre-trend: discourse $k$ quarters before the measure on $P_t$}}\\" + "\n"
    rows += "".join(f"$h={int(r.h)}$ & {_b(r.beta)} & {_pf(r.p)} \\\\\n" for r in pre.itertuples())
    rows += r"\multicolumn{3}{l}{\emph{Reverse: policy $h$ quarters ahead on discourse (the specification of \cref{tab:si-lp})}}\\" + "\n"
    rows += "".join(f"$h={int(r.h)}$ & {_b(r.beta)} & {_pf(r.p)} \\\\\n" for r in rev.itertuples())
    write("pretrend_reverse.tex", r"""\begin{tabular}{lcc}
\toprule
Horizon & $\beta$ & $p$ \\
\midrule
%s\bottomrule
\end{tabular}""" % rows)

# Compact main-text and submission-SI views of the stored outputs (2026-11-13).
from make_revision_tables import build as build_revision_tables
build_revision_tables()
