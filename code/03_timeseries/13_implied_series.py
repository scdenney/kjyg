# -*- coding: utf-8 -*-
"""The estimated LP response mapped back into calendar time (main-text implied-component figure).

The local projection (04_legitimation.py) and the calendar-time Figure 1 can seem to sit
oddly together: beta_3 = +0.30 SD per unit of scope is sharp and robust, yet no bump is obvious in the raw
series after each marked measure. This script reconciles the two views DESCRIPTIVELY, by
replaying the committed coefficient path over the observed policy sequence:

    c_hat[t] = sum_{h=0..8} beta_hat[h] * P_reform[t-h]

the LP-implied policy component of net reform discourse, in the same SD units as the
plotted series. It is a deterministic transform of estimates already reported -- NOT a new
regression, NOT a fitted value (the LP conditions on lagged discourse, era, and trend, so
c_hat is a first-order implied deviation from a no-event counterfactual), and NOT a
forecast. No confidence band is drawn: the nine horizon coefficients come from nine
separate HAC regressions with no committed joint covariance; single-coefficient inference
lives in Figure 2 / the LP table. Full path h = 0..8, nulls and the negative
beta_8 included -- zeroing "insignificant" horizons would be a forking-paths move.

Reads committed artifacts ONLY (and self-validates against them: it refits the h=3 LP cell
and asserts equality with the committed beta_3 before drawing anything):
  outputs/timeseries/quarterly_series.csv   (the Figure-1 series; gaps stay gaps)
  outputs/tables/lp_legitimation.csv        (the committed LP path)
  codebook/policy_timeline.csv              (domestic_reform arm, reform direction)
Writes:
  outputs/figures/10_implied_series.{pdf,png}   (two-panel variant; not placed in the paper)
  outputs/figures/11_implied_main.{pdf,png}     (talk/backup variant: the component alone)
  outputs/figures/12_implied_overlay.{pdf,png}  (overlay variant; not placed -- main-text Figure 4 is 11_implied_main)
  outputs/tables/implied_series.csv

  uv run --with pandas --with numpy --with statsmodels --with matplotlib \
    python code/03_timeseries/13_implied_series.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import sys as _sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figstyle  # noqa: E402
figstyle.apply()  # EB Garamond serif + roc-style minimal theme

ROOT = Path(__file__).resolve().parents[2]
HMAX = 8

# ---- observed series: exactly the Figure-1 / LP series --------------------------------
s = pd.read_csv(ROOT / "outputs/timeseries/quarterly_series.csv").sort_values(
    ["year", "quarter"]).reset_index(drop=True)
s["z"] = (s.net_density - s.net_density.mean()) / s.net_density.std()

# article-weighted ~1-year (+/- 2 quarter) moving average, as drawn in Figure 1
# (03_figures.R roll_wmean): pools the denominator so thin founding-era quarters
# cannot swing the trend line. Display smoother only; nothing is interpolated.
def roll_wmean(qd, val, w, halfwin=0.55):
    out = np.full(len(qd), np.nan)
    for i in range(len(qd)):
        sel = (np.abs(qd - qd[i]) <= halfwin) & np.isfinite(val) & np.isfinite(w)
        if sel.any():
            out[i] = np.average(val[sel], weights=w[sel])
    return out

s["z_roll"] = roll_wmean(s.qdate.to_numpy(), s.z.to_numpy(), s.n_articles.to_numpy())

# ---- policy: the HEADLINE regressor, reconstructed with the exact 04_legitimation.py
# ---- filter (domestic_reform arm, reform direction; year-only dates -> Q2; quarterly
# ---- intensity SUM, so the two 2014 measures stack). NOT policy_intensity_sum, which
# ---- pools arms and directions.
pol = pd.read_csv(ROOT / "codebook/policy_timeline.csv")
pol = pol[(pol.arm == "domestic_reform") & (pol.direction == "reform")].copy()
pol["year"] = pol.date.str[:4].astype(int)
pol["mm"] = pd.to_numeric(pol.date.str[5:7], errors="coerce").fillna(6).astype(int)
pol["quarter"] = (pol.mm - 1) // 3 + 1
pol["intensity"] = pd.to_numeric(pol.intensity, errors="coerce").fillna(1)
pq = pol.groupby(["year", "quarter"], as_index=False).intensity.sum().rename(
    columns={"intensity": "P_reform"})
d = s.merge(pq, on=["year", "quarter"], how="left")
d["P_reform"] = d.P_reform.fillna(0.0)
print(f"[implied] {len(pol)} reform-direction domestic events in "
      f"{int((d.P_reform > 0).sum())} event-quarters; grid {len(d)} quarters, "
      f"{int(d.z.notna().sum())} observed")

# ---- committed LP path + self-validation against it ------------------------------------
lp = pd.read_csv(ROOT / "outputs/tables/lp_legitimation.csv")
agg = lp[lp.pair == "aggregate: policy -> net reform discourse"].sort_values("h")
beta = agg.beta.to_numpy()
assert len(beta) == HMAX + 1

# refit the h=3 cell on the panel built here; it must equal the committed value, which
# proves the replay runs on estimation-identical data handling.
v = d.copy()
v["leader"] = np.where(v.year <= 1994, "KIS", np.where(v.year <= 2011, "KJI", "KJU"))
v["trend"] = np.arange(len(v))
v["yh"] = v.z.shift(-3)
v["ylag"] = v.z.shift(1)
m3 = smf.ols("yh ~ P_reform + ylag + C(leader) + trend",
             data=v.dropna(subset=["yh", "P_reform", "ylag"])).fit(
    cov_type="HAC", cov_kwds={"maxlags": 3})
b3_committed = float(agg.loc[agg.h == 3, "beta"].iloc[0])
assert abs(m3.params["P_reform"] - b3_committed) < 1e-8, (
    f"refit beta_3 {m3.params['P_reform']:.10f} != committed {b3_committed:.10f}; "
    "panel construction has drifted from 04_legitimation.py -- do not trust the replay")
print(f"[implied] validation: refit beta_3 = {m3.params['P_reform']:+.4f} == committed (OK)")

# ---- the replay: c_hat[t] = sum_h beta[h] * P_reform[t-h]; and its h=3 core ------------
P = d.P_reform.to_numpy()
comp = np.zeros(len(d))
for h in range(HMAX + 1):
    comp[h:] += beta[h] * P[: len(P) - h if h else None]
d["comp_lp"] = comp
d["comp_h3"] = np.concatenate([np.zeros(3), b3_committed * P[:-3]])

obs = d.z.notna()
share = d.comp_lp[obs].var() / d.z[obs].var()
r = d.comp_lp[obs].corr(d.z[obs])
own_w = np.nanmean([s.n_articles[max(0, i - 2):i + 3].sum() and
                    s.n_articles[i] / s.n_articles[max(0, i - 2):i + 3].sum()
                    for i in range(2, len(s) - 2)])
print(f"[implied] sd(c_hat) = {d.comp_lp[obs].std():.3f} vs sd(z) = 1.000 "
      f"(variance share {share:.1%}); corr(c_hat, z) = {r:+.3f}")
print(f"[implied] peaks: " + "; ".join(
    f"{int(row.year)}-Q{int(row.quarter)} {row.comp_lp:+.2f}"
    for row in d.nlargest(3, "comp_lp").itertuples()))
print(f"[implied] Figure-1 MA dilution: own-quarter weight ~{own_w:.2f} "
      f"(a one-quarter +0.95 SD spike moves the plotted MA line ~{0.95 * own_w:+.2f})")

# console-only cross-check (NOT plotted, NOT cited in the SI): a one-equation
# distributed-lag analogue gives a nearly identical component, so the replay is not an
# artifact of stitching nine separate regressions.
for h in range(HMAX + 1):
    v[f"P{h}"] = v.P_reform.shift(h).fillna(0)
mdl = smf.ols("z ~ " + " + ".join(f"P{h}" for h in range(HMAX + 1)) +
              " + C(leader) + trend", data=v.dropna(subset=["z"])).fit()
comp_dl = sum(mdl.params[f"P{h}"] * v[f"P{h}"] for h in range(HMAX + 1))
print(f"[implied] cross-check: distributed-lag component corr = "
      f"{comp_dl[obs].corr(d.comp_lp[obs]):+.3f} (diagnostic only)")

# ---- figure ----------------------------------------------------------------------------
B_KJI, B_KJU = 1995.0, 2012.0                      # era cut-points, as in Figure 1
xr = (float(d.qdate.min()) - 0.35, float(d.qdate.max()) + 0.35)
miss_x = d.loc[~d.observed.astype(bool), "qdate"].to_numpy()
ev = d[d.P_reform > 0]

yloA = float(min(d.z.min(), -1)) - 0.35
yhiA = float(max(d.z.max(), 1)) + 0.85            # headroom for the era-label row

fig, (axA, axB) = plt.subplots(
    2, 1, sharex=True, figsize=(9, 6.2),
    gridspec_kw={"height_ratios": [2.6, 1.7], "hspace": 0.10})

for ax in (axA, axB):
    ylo, yhi = (yloA, yhiA) if ax is axA else (-1.0, 1.95)
    ax.axvspan(B_KJI, B_KJU, color="0.85", alpha=0.40, zorder=0)
    for b in (B_KJI, B_KJU):
        ax.axvline(b, color="grey", lw=0.4)
    ax.axhline(0, color="#333333", lw=0.6)
    ax.set_ylim(ylo, yhi)
    ax.set_xlim(*xr)
    # the nine domestic-marketization measures (line weight ~ quarterly intensity)
    for row in ev.itertuples():
        ax.axvline(row.qdate, color="firebrick", alpha=0.30,
                   lw=0.5 + 0.28 * row.P_reform, zorder=1)

# Panel A: the Figure-1 view, with the implied component overlaid at the same scale
for x in miss_x:
    axA.axvline(x, ls=":", color="0.75", lw=0.8)
axA.axhspan(-1, 1, color="steelblue", alpha=0.07, zorder=0)
for yy in (-1, 1):
    axA.axhline(yy, color="steelblue", lw=0.25, ls=":")
h_pts = axA.scatter(d.qdate, d.z, s=6 + 34 * (d.n_articles / d.n_articles.max()),
                    color="0.55", alpha=0.5, lw=0, zorder=2,
                    label="Quarterly value (sized by articles per quarter)")
(h_ma,) = axA.plot(d.qdate, d.z_roll, color="#36648b", lw=1.5, zorder=3,
                   label="Article-weighted 1-yr moving average")
(h_c,) = axA.plot(d.qdate, d.comp_lp, color="firebrick", lw=1.1, alpha=0.9, zorder=4,
                  label=r"Estimated policy component $\hat{c}_t$")
for lab, xm in [("Kim Il-sung", (xr[0] + B_KJI) / 2), ("Kim Jong-il", (B_KJI + B_KJU) / 2),
                ("Kim Jong-un", (B_KJU + xr[1]) / 2)]:
    axA.text(xm, yhiA - 0.38, lab, ha="center", fontsize=8.2, style="italic", color="#333333")
axA.set_ylabel("Net reform density\n(SD from mean)")
axA.text(0.006, 0.985, "A", transform=axA.transAxes, fontweight="bold",
         fontsize=10, va="top")

# Panel B: the component magnified, with its identified h=3 core isolated
axB.fill_between(d.qdate, 0, d.comp_lp, color="firebrick", alpha=0.14, zorder=1)
axB.plot(d.qdate, d.comp_lp, color="firebrick", lw=1.3, zorder=3)
nz = d[d.comp_h3.abs() > 1e-9]
axB.vlines(nz.qdate, 0, nz.comp_h3, color="#1a1a1a", lw=1.5, zorder=4)
axB.annotate("2001–03\nmeasures", xy=(2003.4, 1.60), xytext=(2005.6, 1.52),
             fontsize=8, color="#333333", ha="left", va="center",
             arrowprops=dict(arrowstyle="-", color="0.5", lw=0.7))
axB.annotate("2012–14\nmeasures", xy=(2015.1, 1.59), xytext=(2017.2, 1.52),
             fontsize=8, color="#333333", ha="left", va="center",
             arrowprops=dict(arrowstyle="-", color="0.5", lw=0.7))
# the delay, read directly: event line -> its h=3 stem, three quarters right
axB.annotate("", xy=(1999.35, 0.38), xytext=(1998.62, 0.38),
             arrowprops=dict(arrowstyle="->", color="0.35", lw=0.9))
axB.text(1998.98, 0.46, "3 quarters", fontsize=7.5, color="0.35", ha="center")
axB.set_ylabel("Estimated policy\ncomponent (SD)")
axB.set_xlabel("")
axB.set_xticks(range(1990, 2021, 5))
axB.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(1))
axB.text(0.006, 0.975, "B", transform=axB.transAxes, fontweight="bold",
         fontsize=10, va="top")
(h_h3,) = [plt.Line2D([], [], color="#1a1a1a", lw=1.5)]
h_ev = plt.Line2D([], [], color="firebrick", alpha=0.35, lw=1.6)
fig.legend(handles=[h_pts, h_ma, h_c, h_h3, h_ev],
           labels=["Quarterly value (dot size = articles per quarter)",
                   "1-year moving average (article-weighted)",
                   "Estimated policy component",
                   "Peak response (three quarters after a measure)",
                   "Domestic-marketization measure (width = scope)"],
           loc="lower center", ncol=3, fontsize=9, frameon=False,
           bbox_to_anchor=(0.5, -0.005))
fig.subplots_adjust(left=0.095, right=0.985, top=0.975, bottom=0.16, hspace=0.10)
for ext in ("pdf", "png"):
    fig.savefig(ROOT / f"outputs/figures/10_implied_series.{ext}", dpi=150)
plt.close(fig)

# ---- main-text variant: the predicted three-quarter response, stems only ---------------
# One stem per measure at tau+3, height = beta_3 * scope. The full-path line proved
# unreadable on stage and in print (author call, 2026-08-03): the wiggles are just the
# beta path repeating at each measure, and every question they invite (h=6 echo, negative
# dips) is answered elsewhere. The stems carry the one claim this figure exists to make.
fig, axM = plt.subplots(figsize=(7.6, 4.0))
axM.axvspan(B_KJI, B_KJU, color="0.85", alpha=0.40, zorder=0)
for b in (B_KJI, B_KJU):
    axM.axvline(b, color="grey", lw=0.4)
axM.axhline(0, color="#333333", lw=0.6)
axM.set_xlim(*xr)
axM.set_ylim(0, 1.95)
for row in ev.itertuples():
    axM.axvline(row.qdate, color="firebrick", alpha=0.30,
                lw=0.5 + 0.28 * row.P_reform, zorder=1)
axM.vlines(nz.qdate, 0, nz.comp_h3, color="firebrick", lw=2.6, zorder=4)
for lab, xm in [("Kim Il-sung", (xr[0] + B_KJI) / 2), ("Kim Jong-il", (B_KJI + B_KJU) / 2),
                ("Kim Jong-un", (B_KJU + xr[1]) / 2)]:
    axM.text(xm, 1.82, lab, ha="center", fontsize=7.8, style="italic", color="#333333")
p1 = nz[(nz.qdate >= 2001) & (nz.qdate <= 2006)].nlargest(1, "comp_h3").iloc[0]
pg = nz[(nz.qdate >= 2003.5) & (nz.qdate <= 2004.6)].nlargest(1, "comp_h3").iloc[0]
p2 = nz[(nz.qdate >= 2012) & (nz.qdate <= 2018)].nlargest(1, "comp_h3").iloc[0]
axM.annotate("response to the\nJuly 1 measures (2002)", xy=(p1.qdate, p1.comp_h3),
             xytext=(2005.4, 1.06), fontsize=8, color="#333333", ha="left", va="center",
             arrowprops=dict(arrowstyle="-", color="0.5", lw=0.7))
axM.annotate("response to the general\nmarkets legalization (2003)", xy=(pg.qdate, pg.comp_h3),
             xytext=(2005.4, 0.52), fontsize=8, color="#333333", ha="left", va="center",
             arrowprops=dict(arrowstyle="-", color="0.5", lw=0.7))
axM.annotate("the two 2014 measures (May 30 and\nfield responsibility), responses added",
             xy=(p2.qdate, p2.comp_h3),
             xytext=(2007.6, 1.62), fontsize=8, color="#333333", ha="left", va="center",
             arrowprops=dict(arrowstyle="-", color="0.5", lw=0.7))
axM.set_ylabel("Predicted response\n(SD of discourse)")
axM.set_xticks(range(1990, 2021, 5))
axM.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(1))
hM_h3 = plt.Line2D([], [], color="firebrick", lw=2.6)
hM_ev = plt.Line2D([], [], color="firebrick", alpha=0.35, lw=1.6)
axM.legend(handles=[hM_h3, hM_ev],
           labels=[r"Predicted response three quarters after each measure ($\hat\beta_3\times$ scope)",
                   "Domestic-marketization measure (width = scope)"],
           loc="upper center", ncol=1, fontsize=10, frameon=False,
           bbox_to_anchor=(0.5, -0.14))
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(ROOT / f"outputs/figures/11_implied_main.{ext}", dpi=150)
plt.close(fig)
print("[implied] wrote outputs/figures/11_implied_main.{pdf,png} (main-text variant)")

# ---- main-text overlay: Panel A standalone (observed series + estimated component) -----
# Same content as Panel A of 10_implied_series, sized for a full-width main-text figure.
fig, axO = plt.subplots(figsize=(9, 4.8))
axO.axvspan(B_KJI, B_KJU, color="0.85", alpha=0.40, zorder=0)
for b in (B_KJI, B_KJU):
    axO.axvline(b, color="grey", lw=0.4)
axO.axhline(0, color="#333333", lw=0.6)
axO.set_xlim(*xr)
axO.set_ylim(yloA, yhiA)
for row in ev.itertuples():
    axO.axvline(row.qdate, color="firebrick", alpha=0.30,
                lw=0.5 + 0.28 * row.P_reform, zorder=1)
for x in miss_x:
    axO.axvline(x, ls=":", color="0.75", lw=0.8)
axO.axhspan(-1, 1, color="steelblue", alpha=0.07, zorder=0)
for yy in (-1, 1):
    axO.axhline(yy, color="steelblue", lw=0.25, ls=":")
hO_pts = axO.scatter(d.qdate, d.z, s=6 + 34 * (d.n_articles / d.n_articles.max()),
                     color="0.55", alpha=0.5, lw=0, zorder=2)
(hO_ma,) = axO.plot(d.qdate, d.z_roll, color="#36648b", lw=1.5, zorder=3)
(hO_c,) = axO.plot(d.qdate, d.comp_lp, color="firebrick", lw=1.1, alpha=0.9, zorder=4)
for lab, xm in [("Kim Il-sung", (xr[0] + B_KJI) / 2), ("Kim Jong-il", (B_KJI + B_KJU) / 2),
                ("Kim Jong-un", (B_KJU + xr[1]) / 2)]:
    axO.text(xm, yhiA - 0.38, lab, ha="center", fontsize=8.2, style="italic", color="#333333")
axO.set_ylabel("Net reform density\n(SD from mean)")
axO.set_xticks(range(1990, 2021, 5))
axO.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(1))
hO_ev = plt.Line2D([], [], color="firebrick", alpha=0.35, lw=1.6)
axO.legend(handles=[hO_pts, hO_ma, hO_c, hO_ev],
           labels=["Quarterly value (dot size = articles per quarter)",
                   "1-year moving average (article-weighted)",
                   "Estimated policy component",
                   "Domestic-marketization measure (width = scope)"],
           loc="upper center", ncol=2, fontsize=9, frameon=False,
           bbox_to_anchor=(0.5, -0.10))
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(ROOT / f"outputs/figures/12_implied_overlay.{ext}", dpi=150)
plt.close(fig)
print("[implied] wrote outputs/figures/12_implied_overlay.{pdf,png} (overlay variant, not placed)")

out = d[["year_issue", "year", "quarter", "qdate", "observed", "n_articles",
         "z", "z_roll", "P_reform", "comp_lp", "comp_h3"]]
out.to_csv(ROOT / "outputs/tables/implied_series.csv", index=False)
print("[implied] wrote outputs/figures/10_implied_series.{pdf,png} + "
      "outputs/tables/implied_series.csv")
