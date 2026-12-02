"""Compact publication tables from stored results; no estimation or coder calls.

Called by make_tables.py. Extended tables retain their original generators.
"""
from pathlib import Path
import re
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'paper/tables'

def write(name, lines):
    (T / name).write_text('\n'.join(lines) + '\n')

def build():
    d = pd.read_csv(ROOT / 'outputs/function/comparators.csv')
    d = d[(d.comparison == 'econ_mgmt') & (d.era == 'era_weighted')]
    L = [r'\begin{tabular}{@{}lcccc@{}}', r'\toprule',
         r'Act & Reform-dense & Comparator & Difference & 95\% interval \\']
    for coder, label in [('jev','Jev'),('qwen','Qwen3.6')]:
        L += [r'\midrule', rf'\multicolumn{{5}}{{l}}{{\emph{{{label}}}}} \\']
        for act,label in [('justify','Justify'),('define','Define'),('prescribe','Prescribe'),('mobilize','Mobilize')]:
            r = d[(d.coder == coder) & (d.act == act)].iloc[0]
            assert r.n_a == 628 and r.n_b == 449
            L.append(f'{label} & {r.mean_a:.2f} & {r.mean_b:.2f} & ${r.gap:+.3f}$ & $[{r.lo:.3f}, {r.hi:.3f}]$ '+r'\\')
    write('function_main.tex',L+[r'\bottomrule',r'\end{tabular}'])
    # Preserve all 50 terms contributing to the count. The adjacent tier and provenance are in replication.tex.
    s=pd.read_csv(ROOT/'codebook/seed_terms.csv').fillna('')
    L=[r'{\small\begin{longtable}{@{}p{.56\textwidth}p{.38\textwidth}@{}}',
       r'\caption{The canonical lexicon}\label{tab:si-lexicon}\\',r'\toprule English & Korean \\ \midrule',
       r'\endfirsthead',r'\toprule English & Korean \\ \midrule',r'\endhead']
    for role,label in [('anchor','Reform anchors (40)'),('marker','Retrenchment markers (10)')]:
        g=s[s.role==role]
        if role=='marker': g=g[g.concept_group=='retrench_marker']
        g=g.drop_duplicates('term_ko')
        assert len(g)==(40 if role=='anchor' else 10)
        L.append(rf'\multicolumn{{2}}{{l}}{{\emph{{{label}}}}} \\')
        for r in g.itertuples():
            en={'실리':'practical benefit','실리주의':'practical-benefit-ism','번수입':'earned income'}.get(r.term_ko,r.gloss_en)
            en=en.replace('&',r'\&').replace('_',r'\_').replace('(~profit)',r'($\sim$profit)').replace('"our-style"',r"``our-style''")
            L.append(f'{en} & \\ko{{{r.term_ko}}} '+r'\\')
        L.append(r'\midrule' if role=='anchor' else r'\bottomrule')
    write('lexicon_core.tex',L+[r'\end{longtable}}'])
    # Keep the full RI table in the extended material; this extract preserves the five primary series.
    src=(T/'si_ri.tex').read_text().splitlines()
    rows=[x for x in src if any(x.startswith(a+' &') for a in ['Count','Share, Jev','Share, Qwen3.6','Share, Gemma 4','Share, mean of three'])]
    assert len(rows)==5
    write('ri_core.tex',[r'\begin{tabular}{@{}lcccc@{}}',r'\toprule',r' & \multicolumn{2}{c}{First year} & \multicolumn{2}{c}{Two years} \\',r'Series & Placement & Shifts & Placement & Shifts \\',r'\midrule']+[
        ' & '.join([p[0],p[1],p[2],p[5],p[7].replace(r'\\','').strip()])+r' \\' for x in rows for p in [[z.strip() for z in x.split('&')]]
    ]+[r'\bottomrule',r'\end{tabular}'])
    # Compact sensitivity table (2026-11-18: one inference standard). Each row reports beta_3 and the
    # paper's own test, the largest first-year rise with the variant's policy values placed at random
    # (15_robustness.py section 7). The headline row uses the committed draws of the main test.
    v=pd.read_csv(ROOT/'outputs/tables/robust_spec_ri.csv')
    fy=pd.read_csv(ROOT/'outputs/tables/first_year.csv')
    p_head=fy[(fy.series=='count')&(fy.scheme=='random placement')&(fy.window=='h=1-4')].p.iloc[0]
    lab={'headline (scope-weighted, HAC)':'Headline (scope-weighted)','policy coded as event count':'Policy coded as number of measures',
         'policy coded binary (any event)':'Policy coded binary (any measure)','same-quarter events collapsed to max scope':'Same-quarter measures collapsed to maximum scope',
         'no linear trend':'No linear trend','no era fixed effects':'No era indicators','no lagged discourse':'No lagged count',
         'HC3 standard errors':'HC3 errors in the $t$ statistic','exclude OCR rows (97)':'Without the 97 transcribed articles',
         'exclude all 2026 supplement rows (181)':'Without all 181 supplement articles'}
    assert list(v.variant)==list(lab)
    rows=[]
    for r in v.itertuples():
        p=p_head if r.variant.startswith('headline') else r.p_ri_first_year
        rows.append(f"{lab[r.variant]} & ${r.beta:+.2f}$ & {p:.3f} "+r'\\')
    write('robustness_core.tex',[r'\begin{tabular}{@{}lcc@{}}',r'\toprule',r'Variant & $\beta_3$ & First-year randomization $p$ \\',r'\midrule']+rows+[r'\bottomrule',r'\end{tabular}'])
    # Year-only dates (2026-11-18): beta_3 and the first-year randomization p for each placement.
    # Take the 1996-quarter p range from the common-seed grid before displaying the headline p at (2, 2).
    g=pd.read_csv(ROOT/'outputs/tables/robust_dategrid_ri.csv')
    c14=[c for c in g.columns if c.startswith('q_2014')][0]; c96=[c for c in g.columns if c.startswith('q_1996')][0]
    rows=[]
    for q in (1,2,3,4):
        sub=g[g[c14]==q]; d=sub[sub[c96]==2].iloc[0]
        pd_=p_head if q==2 else d.p_ri_first_year
        rows.append(f"Q{q}{' (default)' if q==2 else ''} & ${d.beta:+.2f}$ & {pd_:.3f} & ${sub.beta.min():+.2f}$ to ${sub.beta.max():+.2f}$ & {sub.p_ri_first_year.min():.3f}--{sub.p_ri_first_year.max():.3f} "+r'\\')
    write('dategrid.tex',[r'\begin{tabular}{lcccc}',r'\toprule',r'& \multicolumn{2}{c}{1996 measure at default Q2} & \multicolumn{2}{c}{1996 measure in any quarter} \\',
        r'Undated 2014 measure in & $\beta_3$ & $p$ & $\beta_3$ range & $p$ range \\',r'\midrule']+rows+[r'\bottomrule',r'\end{tabular}'])

if __name__=='__main__': build()
