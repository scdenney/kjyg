# -*- coding: utf-8 -*-
"""Main-text Figure 3: the forward local projection from four quarters before a measure to eight after.

Added 2026-11-05 (author call: one plain figure for the timing result). The forward path at
h=0..8 is read from outputs/tables/lp_legitimation.csv (04_legitimation.py). The four pre-measure
coefficients re-estimate the pre-trend specification of 15_robustness.py (section 6: z_{t-k} on
P_t with z_{t-k-1} as the lag, the headline controls, Newey--West errors) with the same code,
because robust_pretrend.csv stores no standard errors. Both halves are asserted against the
committed tables before anything is drawn.

Redrawn 2026-11-11 (author call). The figure shows the t statistic of each coefficient, not the
coefficient with its band: the rise at h=3 differs from the other horizons in precision more than
in size, and the band did not show that. A first draft also drew the value that the largest
first-year statistic reaches in 5 percent of random placements; the author found that line and its
label unclear and took it off the same day. The randomization result is in the text, and the note
under the figure says that the bars rest on Newey--West errors, which are probably too small here.

Redrawn 2026-11-18 (author request: one inference standard). The figure returns to the
coefficient, in SD per unit of scope, with 95% intervals set by random re-dating of the measures
(outputs/tables/ri_intervals.csv, 31_ri_intervals.py): beta_h +/- c_h * SE_h, with c_h the 95th
percentile of |t_h| over the 1,000 random placements. Newey--West errors only scale the interval.
An interval excludes zero when random re-dating rarely produces an estimate that far from zero.

Writes outputs/figures/25_lp_path.{pdf,png} and outputs/tables/lp_path.csv.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figstyle  # noqa: E402

figstyle.apply()
INK, RED, SHADE, GREY = "#1a1a1a", "#a61c1c", "#f3dcdc", "#8a8a8a"

GRID = pd.DataFrame([(y, q) for y in range(1987, 2021) for q in (1, 2, 3, 4)], columns=["year", "quarter"])
YEAR = GRID.year.to_numpy()
KJI = ((YEAR >= 1995) & (YEAR <= 2011)).astype(float)
KJU = (YEAR >= 2012).astype(float)
TREND = np.arange(len(GRID), dtype=float)

qs = pd.read_csv(ROOT / "outputs/timeseries/quarterly_series.csv").sort_values(["year", "quarter"])
D = GRID.merge(qs[["year", "quarter", "net_density"]], how="left").net_density.to_numpy()

pol = pd.read_csv(ROOT / "codebook/policy_timeline.csv")
pol = pol[(pol.arm == "domestic_reform") & (pol.direction == "reform")].copy()
pol["intensity"] = pd.to_numeric(pol.intensity, errors="coerce").fillna(1)
pol["year"] = pol.date.str[:4].astype(int)
pol["q"] = (pd.to_numeric(pol.date.str[5:7], errors="coerce").fillna(6).astype(int) - 1) // 3 + 1
pol["t"] = (pol.year - 1987) * 4 + pol.q - 1
P = pol.groupby("t").intensity.sum().reindex(range(len(GRID)), fill_value=0).astype(float).to_numpy()


def lp(h):
    """The estimator of 15_robustness.py (headline controls; Newey-West with max(1,h) lags, so one lag before a measure)."""
    z = (D - np.nanmean(D)) / np.nanstd(D, ddof=1)
    df = pd.DataFrame({"yh": pd.Series(z).shift(-h), "P": P, "zl1": pd.Series(z).shift(1 + max(0, -h)),
                       "trend": TREND, "kji": KJI, "kju": KJU}).dropna()
    X = sm.add_constant(df.drop(columns="yh"))
    return sm.OLS(df.yh, X).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, h)})


# pre-measure horizons, checked against robust_pretrend.csv
pre = pd.read_csv(ROOT / "outputs/tables/robust_pretrend.csv")
pre = pre[pre.direction.str.startswith("pre-trend")].set_index("h")
rows = []
for k in (1, 2, 3, 4):
    m = lp(-k)
    assert abs(m.params.P - pre.loc[-k, "beta"]) < 1e-9, (k, m.params.P, pre.loc[-k, "beta"])
    ci = m.conf_int().loc["P"]
    rows.append({"h": -k, "beta": m.params.P, "se": m.bse.P, "lo": ci[0], "hi": ci[1], "p": m.pvalues.P})
# post-measure horizons, from the committed table
fwd = pd.read_csv(ROOT / "outputs/tables/lp_legitimation.csv")
fwd = fwd[fwd.pair == "aggregate: policy -> net reform discourse"].sort_values("h")
assert len(fwd) == 9 and abs(fwd.set_index("h").loc[3, "beta"] - 0.298) < 5e-4
for _, r in fwd.iterrows():
    rows.append({"h": int(r.h), "beta": r.beta, "se": r.se, "lo": r.lo, "hi": r.hi, "p": r.p})
path = pd.DataFrame(rows).sort_values("h").reset_index(drop=True)
path["t"] = path.beta / path.se

ri = pd.read_csv(ROOT / "outputs/tables/ri_intervals.csv")
ri = ri[ri.series == "count"].set_index("h")
assert np.allclose(ri.beta.reindex(path.h).to_numpy(), path.beta.to_numpy(), atol=1e-9)
path["lo_ri"], path["hi_ri"] = ri.lo.reindex(path.h).to_numpy(), ri.hi.reindex(path.h).to_numpy()
path.to_csv(ROOT / "outputs/tables/lp_path.csv", index=False)
pk = path[path.h == 3].iloc[0]

fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.axvspan(0.5, 4.5, color=SHADE, lw=0, zorder=0)
ax.axhline(0, color="#9a9a9a", lw=0.8, zorder=1)
ax.axvline(0, color="#6b6b6b", lw=0.9, ls=(0, (3, 2.5)), zorder=1)
for _, r in path.iterrows():
    col = RED if r.h == 3 else GREY
    ax.plot([r.h, r.h], [r.lo_ri, r.hi_ri], color=col, lw=1.6, solid_capstyle="round", zorder=2)
    ax.scatter([r.h], [r.beta], s=34, color=col, zorder=3)
ymax = path.hi_ri.max() + 0.24
ax.annotate(f"Three quarters after a measure the count\nis {pk.beta:.2f} SD higher for each point of scope",
            xy=(3.15, pk.beta), xytext=(4.45, path.hi_ri.max() + 0.05), fontsize=8.5, color=RED, va="bottom", linespacing=1.35,
            arrowprops=dict(arrowstyle="-", color=RED, lw=0.6))
ax.text(-0.12, ymax, "quarter of\nthe measure", color="#6b6b6b", fontsize=8.5, ha="right", va="top", linespacing=1.2)
ax.text(2.5, ymax, "the first year after it", color="#6b6b6b", fontsize=8.5, ha="center", va="top")
ax.set_xticks(range(-4, 9))
ax.set_xticklabels([f"{h:+d}".replace("-", "−") if h else "0" for h in range(-4, 9)])
ax.set_xlim(-4.5, 8.5)
ax.set_ylim(path.lo_ri.min() - 0.05, ymax + 0.02)
ax.set_xlabel("Quarters before ($-$) and after ($+$) a domestic marketization measure", fontsize=9)
ax.set_ylabel("Change in the count\n(SD per point of scope)", fontsize=9)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
ax.tick_params(length=2.5, labelsize=8.5)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(ROOT / f"outputs/figures/25_lp_path.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)
print("[lp-path] wrote outputs/figures/25_lp_path.{pdf,png} and outputs/tables/lp_path.csv")
print(path.round(3).to_string(index=False))
