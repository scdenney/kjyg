# -*- coding: utf-8 -*-
"""Stage 7 / 30: the two broadest packages against the six narrower event quarters (added 2026-11-11).

The pooled rise at h=3 (+0.30 SD per unit of scope) rests on 2002-3 and 2014-2 (07_dependence.py).
This script asks the question the other way round: how large is the rise after those two event
quarters, and is there any after the other six? The two are the event quarters that contain a
measure scored 3 for scope, the highest score: the July 1 measures of 2002 and the May 30 measures
of 2014. The split was made after the per-event paths were seen (12_event_study.py), so this is
description, not a test planned in advance, and the scope scores are the authors' judgment.

  1. One projection per horizon with two policy series, broad and narrow (same controls and
     Newey-West errors as 03_estimate.lp): the coefficient per unit of scope for each, and the same
     with event-quarter indicators (SD per event quarter).
  2. Each series alone through 03_estimate.lp, with randomization inference on 1,000 fresh
     placements of its own values: the largest first-year rise (h=1..4) and the largest over two
     years (h=0..8), by the t statistic as in 25_first_year.py and, beside it, by the coefficient.
     Two event quarters are too few for this test to say much, which the output shows.
  3. Per event quarter: the count three quarters later, less the level that the controls alone
     predict (the projection without a policy series), and the spread of the same quantity in the
     quarters without a measure.

Writes outputs/tables/packages.csv, packages_events.csv, paper/tables/si_packages.tex and main-text
Figure 5, outputs/figures/26_packages.{pdf,png} (the per-event values of step 3).

    uv run --python 3.12 --no-project --with-requirements requirements.txt python code/03_timeseries/30_packages.py
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import figstyle  # noqa: E402
_s = importlib.util.spec_from_file_location("est", ROOT / "code/07_reform_share/03_estimate.py")
E = importlib.util.module_from_spec(_s)
_s.loader.exec_module(E)
RNG = np.random.default_rng(20261111)
N = 1000
WINDOWS = {"first year": slice(1, 5), "two years": slice(0, 9)}
LEADER = {"KIS": "Kim Il-sung", "KJI": "Kim Jong-il", "KJU": "Kim Jong-un"}


def series():
    """The domestic series split by whether the event quarter holds a measure scored 3 for scope."""
    top = E.POL.groupby("t").intensity.max()
    broad_q = sorted(int(t) for t in top.index[top == E.POL.intensity.max()])
    broad = np.zeros_like(E.P)
    broad[broad_q] = E.P[broad_q]
    return broad, E.P - broad, broad_q


def joint(D, cols, h):
    z = E.std(D)
    df = pd.DataFrame({"yh": pd.Series(z).shift(-h), **cols, "zl1": pd.Series(z).shift(1),
                       "trend": E.TREND, "kji": E.KJI, "kju": E.KJU}).dropna()
    return sm.OLS(df.yh, sm.add_constant(df.drop(columns="yh"))).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, h)})


def paths(D, P):
    """The t statistic and the coefficient at h=0..8."""
    fits = [E.lp(D, P, h) for h in range(9)]
    return np.array([m.tvalues.P for m in fits]), np.array([m.params.P for m in fits])


def place(obs):
    valid = np.arange(1, len(E.GRID) - 3)
    out = []
    for _ in range(N):
        Pp = np.zeros(len(E.GRID))
        Pp[RNG.choice(valid, size=len(obs), replace=False)] = RNG.permutation(obs)
        out.append(Pp)
    return out


# the label of each event quarter in Figure 5 (the measures of main-text Table 1)
NAMES = {"1993-4": "Plenum admits plan failure, readjustment (1993)", "1996-2": "New sub-workteam system in farming (1996)",
         "1998-3": "Constitution revision (1998)", "2001-4": "October 3 directive (2001)",
         "2002-3": "July 1 measures (2002)", "2003-1": "General markets legalized (2003)",
         "2012-2": "June 28 measures (2012)", "2014-2": "May 30 measures and field responsibility (2014)"}


def figure(EV: pd.DataFrame, other: pd.Series) -> None:
    """Main-text Figure 5: the count three quarters after each event quarter, relative to the expected level.

    The top row (added 2026-11-18) marks the same quantity in each of the quarters without a measure,
    so the reader sees how far the count strays from its expected level when nothing was adopted."""
    figstyle.apply()
    ink, red, grey, mute = "#1a1a1a", "#a61c1c", "#8a8a8a", "#6b6b6b"
    assert set(EV.event) == set(NAMES), "an event quarter has no label"
    ev = EV.iloc[::-1].reset_index(drop=True)                    # earliest at the top
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    top = len(ev) + 0.1
    ax.scatter(other.to_numpy(), [top] * len(other), marker="|", s=60, lw=0.7, color=grey, zorder=3)
    ax.text(-2.3, top, f"Quarters without a domestic measure ({len(other)})", ha="right", va="center", fontsize=8.5, color=mute)
    ax.axhline(len(ev) - 0.45, color="#d0d0d0", lw=0.6, zorder=0)
    ax.axvline(0, color="#9a9a9a", lw=0.8, zorder=1)
    for i, r in ev.iterrows():
        col, v = (red if r.broad else grey), r.above_expected_h3
        ax.barh(i, v, height=0.55, color=col, zorder=3)
        ax.text(-2.3, i, NAMES[r.event], ha="right", va="center", fontsize=8.5, color=ink if r.broad else "#3a3a3a")
        ax.text(v + (0.05 if v >= 0 else -0.05), i, f"{v:+.1f}".replace("-", "−"), ha="left" if v >= 0 else "right", va="center",
                fontsize=8.5, color=col)
        n = int(r.scope)                                          # one dot per point of scope; a gap between two measures
        ax.scatter([2.8 + 0.11 * k + (0.08 if k >= 3 else 0) for k in range(n)], [i] * n, s=16, color=col, zorder=3, clip_on=False)
    ax.text(2.76, len(ev) - 0.35, "scope", ha="left", va="bottom", fontsize=8.5, color=mute)
    for lab, idx in ev.groupby("leader", sort=False).groups.items():
        lo, hi = min(idx) - 0.32, max(idx) + 0.32
        ax.plot([3.55, 3.55], [lo, hi], color=mute, lw=0.8, clip_on=False)
        ax.text(3.62, (lo + hi) / 2, lab, ha="left", va="center", fontsize=8.5, color=mute, clip_on=False)
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(ev) + 0.5)
    ax.set_xlim(-2.3, 3.5)
    ax.set_xticks([-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2])
    ax.tick_params(length=2.5, labelsize=8.5)
    ax.set_xlabel("The count three quarters after the measure, relative to the expected level (SD)", fontsize=9, x=0.5)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"outputs/figures/26_packages.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("[packages] figure -> outputs/figures/26_packages.{pdf,png}")


def main():
    D = pd.read_csv(E.RS / "quarterly.csv").net_density.to_numpy(float)
    broad, narrow, broad_q = series()
    assert np.allclose(broad + narrow, E.P) and len(broad_q) == 2, broad_q
    parts = {"broad": broad, "narrow": narrow}
    rows = []
    # 1. both series in one projection
    for h in range(9):
        m = joint(D, parts, h)
        for k in parts:
            rows.append({"analysis": "joint, per unit of scope", "series": k, "h": h, "value": m.params[k], "se": m.bse[k], "p": m.pvalues[k], "n": int(m.nobs)})
        if h == 3:
            rows.append({"analysis": "joint, broad minus narrow", "series": "difference", "h": 3, "value": m.params.broad - m.params.narrow,
                         "se": float(m.t_test("broad - narrow = 0").sd.item()), "p": float(m.t_test("broad - narrow = 0").pvalue), "n": int(m.nobs)})
            mi = joint(D, {k: (v > 0).astype(float) for k, v in parts.items()}, 3)
            for k in parts:
                rows.append({"analysis": "joint, per event quarter", "series": k, "h": 3, "value": mi.params[k], "se": mi.bse[k], "p": mi.pvalues[k], "n": int(mi.nobs)})
    # 2. each series alone, with randomization on its own values
    for k, Pk in parts.items():
        m = E.lp(D, Pk, 3)
        rows.append({"analysis": "alone, per unit of scope", "series": k, "h": 3, "value": m.params.P, "se": m.bse.P, "p": m.pvalues.P, "n": int(m.nobs)})
        obs = paths(D, Pk)
        null = [paths(D, Pp) for Pp in place(Pk[Pk > 0])]
        for i, stat in enumerate(("t", "coefficient")):       # the paper's statistic is t; the coefficient is shown beside it
            o_path, d_paths = obs[i], np.array([nl[i] for nl in null])
            for lab, sl in WINDOWS.items():
                o, d = o_path[sl].max(), d_paths[:, sl].max(axis=1)
                rows.append({"analysis": f"alone, largest rise by {stat}, {lab} (randomization)", "series": k,
                             "h": int(np.arange(9)[sl][o_path[sl].argmax()]), "value": o, "se": np.nan,
                             "p": (1 + (d >= o).sum()) / (1 + len(d)), "n": len(d)})
        print(f"[packages] {k}: done")
    R = pd.DataFrame(rows)

    # 3. per event quarter: the count three quarters later, less what the controls alone predict
    z = E.std(D)
    df = pd.DataFrame({"yh": pd.Series(z).shift(-3), "zl1": pd.Series(z).shift(1), "trend": E.TREND, "kji": E.KJI, "kju": E.KJU})
    ok = df.dropna()
    resid = pd.Series(sm.OLS(ok.yh, sm.add_constant(ok.drop(columns="yh"))).fit().resid, index=ok.index)
    # the same quantity in the quarters without a measure: how much the count varies when nothing was adopted
    other = resid.drop(index=[t for t in np.flatnonzero(E.P) if t in resid.index])
    ev = []
    for t in np.flatnonzero(E.P):
        ev.append({"event": f"{E.GRID.year[t]}-{E.GRID.quarter[t]}", "leader": LEADER[E.ERA[t]], "scope": E.P[t], "broad": bool(t in broad_q),
                   "count_h3": z[t + 3], "above_expected_h3": resid[t], "measures": int((E.POL.t == t).sum()),
                   "share_other_quarters_at_or_above": float((other >= resid[t]).mean())})
    EV = pd.DataFrame(ev)
    R = pd.concat([R, pd.DataFrame([{"analysis": "quarters without a measure, SD of the count at h=3 around the expected level", "series": "none",
                                     "h": 3, "value": other.std(ddof=1), "se": np.nan, "p": np.nan, "n": len(other)}])], ignore_index=True)
    R.to_csv(ROOT / "outputs/tables/packages.csv", index=False)
    EV.to_csv(ROOT / "outputs/tables/packages_events.csv", index=False)
    figure(EV, other)

    # SI table
    g = lambda a, k: R[(R.analysis == a) & (R.series == k)].iloc[0]
    pv = lambda x: "$<$0.001" if x < 0.0005 else f"{x:.3f}"
    names = {"broad": "Two broadest packages", "narrow": "Six other event quarters"}
    # 2026-11-18: the Newey--West column is dropped (one inference standard: randomization).
    L = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r" & Per unit & Per event & \multicolumn{3}{c}{Alone: largest first-year rise} \\",
         r"\cmidrule(lr){4-6}",
         r" & of scope, $\beta_3$ & quarter (SD) & at & $p$, by $t$ & $p$, by $\beta$ \\", r"\midrule"]
    for k in parts:
        j = R[(R.analysis == "joint, per unit of scope") & (R.series == k) & (R.h == 3)].iloc[0]
        ft, fc = g("alone, largest rise by t, first year (randomization)", k), g("alone, largest rise by coefficient, first year (randomization)", k)
        assert ft.h == fc.h
        L.append(f"{names[k]} & ${j.value:+.2f}$ & ${g('joint, per event quarter', k).value:+.2f}$ & $h={int(ft.h)}$ & {pv(ft.p)} & {pv(fc.p)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "paper/tables/si_packages.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(R[(R.h == 3) | R.analysis.str.contains("largest")].to_string(index=False))
        print(EV.to_string(index=False))


if __name__ == "__main__":
    main()
