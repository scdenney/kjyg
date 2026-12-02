# -*- coding: utf-8 -*-
"""Robustness: is the policy->discourse lead-lag a founding-era artifact?

Re-estimates the h=3 forward local projection of policy onto the PRIMARY discourse series
(net lexical density -- the same series Figure 1 plots and 02/04 regress) on era-restricted
subsamples. If the effect holds within the Kim Jong-un era alone, it is not carried by the
founding-era lexicon level. Writes outputs/tables/leadlag_by_era.csv.

  uv run --with statsmodels --with pandas --with numpy --with pyarrow \
    python code/03_timeseries/05_leadlag_by_era.py
"""
import csv, re
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
import sys as _sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figstyle  # noqa: E402
figstyle.apply()  # EB Garamond serif + roc-style minimal theme

ROOT = Path(__file__).resolve().parents[2]

def panel(series_col):
    s = pd.read_csv(ROOT / "outputs/timeseries/quarterly_series.csv")
    q = s[["year", "quarter", series_col]].rename(columns={"quarter": "q", series_col: "D"}).dropna()
    pol = pd.read_csv(ROOT / "codebook/policy_timeline.csv")
    pol = pol[(pol.arm == "domestic_reform") & (pol.direction == "reform")].copy()   # reform-direction headline
    pol["year"] = pol.date.str[:4].astype(int)
    pol["mm"] = pd.to_numeric(pol.date.str[5:7], errors="coerce").fillna(6).astype(int)
    pol["q"] = (pol.mm - 1) // 3 + 1
    pol["intensity"] = pd.to_numeric(pol.intensity, errors="coerce").fillna(1)
    polq = pol.groupby(["year", "q"], as_index=False).intensity.sum().rename(columns={"intensity": "P"})
    grid = pd.DataFrame([(y, qq) for y in range(1987, 2021) for qq in (1, 2, 3, 4)], columns=["year", "q"])
    p = grid.merge(q, on=["year", "q"], how="left").merge(polq, on=["year", "q"], how="left")
    p["P"] = p.P.fillna(0.0); p = p.sort_values(["year", "q"]).reset_index(drop=True)
    p["trend"] = np.arange(len(p))
    p["kji"] = ((p.year >= 1995) & (p.year <= 2011)).astype(int); p["kju"] = (p.year >= 2012).astype(int)
    p["D"] = (p.D - p.D.mean()) / p.D.std(); p["Dlag"] = p.D.shift(1)
    return p

def lp_h3(p, mask=None, fe=True):
    d = p.copy() if mask is None else p[mask].copy()
    d["yh"] = d.D.shift(-3); d = d.dropna(subset=["yh", "P", "Dlag", "trend"])
    # Era fixed effects for the eras present in the window, one dropped as the baseline. (Until
    # 2026-09-23 the dummies entered only when BOTH kji and kju varied, so the pre-2012 window lost
    # its KIS/KJI control and the 2003-2020 window was rank-deficient; see corpus_v2 audit.)
    d["kis"] = 1 - d.kji - d.kju
    present = [e for e in ("kis", "kji", "kju") if d[e].any()]
    cols = ["P", "Dlag", "trend"] + (present[1:] if fe else [])
    m = sm.OLS(d.yh, sm.add_constant(d[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return round(m.params["P"], 3), round(m.pvalues["P"], 3), int(m.nobs), float(m.bse["P"])

# in-corpus reform-event YEARS, to report the EVENT count (not just quarter count) per subsample
_pol = pd.read_csv(ROOT / "codebook/policy_timeline.csv")
_pol = _pol[(_pol.arm == "domestic_reform") & (_pol.direction == "reform")].copy()
_eyr = _pol.date.str[:4].astype(int)
_eyr = _eyr[_eyr >= 1987]
def _nev(lo=1987, hi=2020): return int(((_eyr >= lo) & (_eyr <= hi)).sum())

p = panel("net_density")
rows = []
for lab, mask, fe, ev in [("All eras (1987\u20132020)", None, True, _nev()),
                          ("Since 2003 (2003\u20132020)", p.year >= 2003, True, _nev(2003)),
                          ("Kim Jong-un only (2012\u20132020)", p.year >= 2012, False, _nev(2012)),
                          ("Kim Jong-il only (1995\u20132011)", (p.year >= 1995) & (p.year <= 2011), False, _nev(1995, 2011)),
                          ("Before Kim Jong-un (1987\u20132011)", p.year <= 2011, True, _nev(1987, 2011))]:
    b, pv, n, se = lp_h3(p, mask, fe)
    rows.append({"sample": lab, "beta_h3": b, "p_h3": pv, "n_quarters": n, "n_events": ev,
                 "lo": round(b - 1.96 * se, 3), "hi": round(b + 1.96 * se, 3)})
out = pd.DataFrame(rows)
(ROOT / "outputs/tables").mkdir(parents=True, exist_ok=True)
out.to_csv(ROOT / "outputs/tables/leadlag_by_era.csv", index=False)
print(out.to_string(index=False))

# ---- forest plot: the legitimation response holds in EVERY era (corroborates Fig 2) ----
# A clean robustness figure -- the h=3 reform-policy->discourse coefficient with 95% CIs across
# era-restricted subsamples. All point estimates are positive; the windows from 2003 and from 2012
# exclude zero. Before 2012 the estimate rests on the July 2002 measures (negative without them). This is the honest corroboration (vs. the underpowered omnibus VAR/IRF).
fig, ax = plt.subplots(figsize=(7.4, 5.0))
ys = list(range(len(out)))[::-1]                       # top row = first (All eras)
for y, r in zip(ys, out.itertuples()):
    sig = r.lo > 0 or r.hi < 0
    col = "firebrick" if sig else "grey"
    ax.plot([r.lo, r.hi], [y, y], "-", color=col, lw=1.6, zorder=2)
    ax.plot(r.beta_h3, y, "o", color=col, ms=8, zorder=3)
    p_lab = "Newey–West $p$$<$0.001" if r.p_h3 < 0.0005 else f"Newey–West $p$={r.p_h3:.3f}"
    ax.text(r.hi + 0.02, y, f"  $\\beta$={r.beta_h3:+.2f}, {p_lab} "
            f"({r.n_quarters} qtrs, {r.n_events} measures)",
            va="center", fontsize=8.0, color="black")
ax.axvline(0, color="grey", lw=.9, ls="--")
ax.set_yticks(ys); ax.set_yticklabels([r.sample for r in out.itertuples()], fontsize=9)
ax.set_xlim(-0.1, 1.5)
ax.set_xlabel(r"$\beta_{h=3}$: discourse response to domestic marketization (SD per unit of scope), Newey–West 95% interval")
# title carried by the LaTeX \figcap (house style); no baked-in plot title
fig.tight_layout()
fig.savefig(ROOT / "outputs/figures/06_era_forest.pdf"); fig.savefig(ROOT / "outputs/figures/06_era_forest.png", dpi=150)
print("[forest] wrote outputs/figures/06_era_forest.{pdf,png}")
