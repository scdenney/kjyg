# -*- coding: utf-8 -*-
"""Stage 3 / 23 -- the timing response before and under Kim Jong-un, by word family (post hoc, 2026-10-07).

Prompted by the authors' qualitative expectation (2026-10-07) that reform talk becomes broad in the
2010s, while earlier it may rest on one watchword (실리). Post hoc; labelled so wherever reported.

Two windows, as the era forest (05_leadlag_by_era.py) builds them: each series is standardized over
1987-2020, then the forward projection is estimated on the quarters of one window, keeping only
quarters whose outcome z_{t+h} also falls in the window.
  before Kim Jong-un  1987-2011, era fixed effect for Kim Jong-il, trend, lagged outcome;
                      measures in 1993-4, 1996-2, 1998-3, 2001-4, 2002-3, 2003-1 (six event quarters)
  Kim Jong-un         2012-2020, trend, lagged outcome; measures in 2012-2 and 2014-2 (two)
Newey--West errors at max(1,h) lags. Randomization inference places the window's own observed policy
values in random quarters of the window (1,000 draws) and takes the largest t over h=0..8 and, as a
second column, over the first year h=1..4.

Series: the count (net); the 실리 family alone; the count without the 실리 family; the equally weighted
index without the 실리 family; the mean of the three coders' passage shares.

Writes outputs/tables/era_split.csv (paths), era_split_ri.csv, era_split_decomp.csv (beta_3 split
exactly by word family within each window), era_split_anchors.csv (each anchor's share of articles
three quarters after the 2002-3 and 2014-2 event quarters, minus its mean over that era),
era_split_jackknife.csv (leave-one-event-quarter-out; added 2026-10-14, see jackknife()), and
outputs/figures/21_era_split.{pdf,png}.

    uv run --no-project --with pandas --with pyarrow --with numpy --with scipy --with statsmodels \
        --with matplotlib python code/03_timeseries/23_era_split.py
"""
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import figstyle  # noqa: E402

_w = importlib.util.spec_from_file_location("words", ROOT / "code/03_timeseries/19_word_dependence.py")
W = importlib.util.module_from_spec(_w)
_w.loader.exec_module(W)
E, NQ, SILLI = W.E, W.NQ, W.SILLI
OUT = ROOT / "outputs/tables"
RNG = np.random.default_rng(20261009)
N_PERM = 1000
T = np.arange(NQ)
WINDOWS = {"Before Kim Jong-un (1987--2011)": (T < 100, True), "Kim Jong-un (2012--2020)": (T >= 100, False)}


def lpw(D, P, h, win, era_fe):
    z = pd.Series(E.std(D))
    inwin = pd.Series(win)
    df = pd.DataFrame({"yh": z.shift(-h), "P": P, "zl1": z.shift(1), "trend": E.TREND})
    if era_fe:
        df["kji"] = E.KJI
    keep = inwin & inwin.shift(-h, fill_value=False)
    df = df[keep].dropna()
    return sm.OLS(df.yh, sm.add_constant(df.drop(columns="yh"))).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, h)})


def placements(P, win):
    obs = P[win & (P > 0)]
    idx = np.where(win)[0]
    valid = idx[1:-3]
    out = []
    for _ in range(N_PERM):
        Pp = np.zeros(NQ)
        Pp[RNG.choice(valid, size=len(obs), replace=False)] = RNG.permutation(obs)
        out.append(Pp)
    return out


def decompose(D, parts, P, h, win, era_fe):
    """Exact split of beta_h by additive parts of D (regressors held at the window's headline values)."""
    z = E.std(D)
    inwin = pd.Series(win)
    df = pd.DataFrame({"yh": pd.Series(z).shift(-h), "P": P, "zl1": pd.Series(z).shift(1), "trend": E.TREND})
    if era_fe:
        df["kji"] = E.KJI
    df = df[inwin & inwin.shift(-h, fill_value=False)].dropna()
    X = sm.add_constant(df.drop(columns=["yh", "P"]))
    r = df.P - X @ np.linalg.lstsq(X, df.P, rcond=None)[0]
    w = r / (r ** 2).sum()
    sd = np.nanstd(D, ddof=1)
    out = {n: float((w * pd.Series(s).shift(-h).loc[w.index]).sum() / sd) for n, s in parts.items()}
    assert abs(sum(out.values()) - lpw(D, P, h, win, era_fe).params.P) < 1e-8
    return out


def main():
    c, pres, anchors, markers, groups = W.load()
    rest = [a for a in anchors if a not in SILLI]
    Q = pd.read_csv(E.RS / "quarterly.csv")
    S = {"count": W.net(pres, anchors, markers),
         "silli": W.quarterly(pres, SILLI),
         "count_no_silli": W.net(pres, rest, markers),
         "balanced_no_silli": W.balanced(pres, rest),
         "share": np.mean([E.std(Q[f"share_{k}"].to_numpy(float)) for k in ("jev", "qwen", "gemma")], axis=0)}
    paths, ris, decs = [], [], []
    for wname, (win, fe) in WINDOWS.items():
        pl = placements(E.P, win)
        for name, D in S.items():
            ts = []
            for h in range(9):
                m = lpw(D, E.P, h, win, fe)
                paths.append({"window": wname, "series": name, "h": h, "beta": m.params.P, "se": m.bse.P, "p": m.pvalues.P, "n": int(m.nobs)})
                ts.append(m.tvalues.P)
            ts = np.array(ts)
            dt = np.array([[lpw(D, Pp, h, win, fe).tvalues.P for h in range(9)] for Pp in pl])
            d, d1 = dt.max(axis=1), dt[:, 1:5].max(axis=1)
            ris.append({"window": wname, "series": name, "max_t": ts.max(), "at_h": int(ts.argmax()),
                        "p": (1 + (d >= ts.max()).sum()) / (1 + len(d)), "draws": len(d),
                        "max_t_first_year": ts[1:5].max(), "at_h_first_year": int(ts[1:5].argmax()) + 1,
                        "p_first_year": (1 + (d1 >= ts[1:5].max()).sum()) / (1 + len(d1))})
            print(f"[era] {wname} / {name}: done")
        parts = {"실리 family": W.quarterly(pres, SILLI), "other anchors": W.quarterly(pres, rest),
                 "retrenchment markers": W.quarterly(pres, markers, -1.0)}
        for h in (3, 5):
            for k, v in decompose(S["count"], parts, E.P, h, win, fe).items():
                decs.append({"window": wname, "h": h, "part": k, "contribution": v})
    iss = pres.groupby("t")[anchors].mean().reindex(range(NQ))
    arows = []
    for tq, lab, era in ((62, "2002-3", (T >= 32) & (T < 100)), (109, "2014-2", T >= 100)):
        d = iss.loc[tq + 3] - iss[era].mean()
        for a, v in d.sort_values(ascending=False).items():
            arows.append({"event_quarter": lab, "anchor": a, "share_tau3": iss.loc[tq + 3, a], "era_mean": iss[era].mean()[a], "difference": v})
    pd.DataFrame(arows).to_csv(OUT / "era_split_anchors.csv", index=False)
    jackknife(S, R_rows=ris)
    P_ = pd.DataFrame(paths)
    R_ = pd.DataFrame(ris)
    P_.to_csv(OUT / "era_split.csv", index=False)
    R_.to_csv(OUT / "era_split_ri.csv", index=False)
    pd.DataFrame(decs).to_csv(OUT / "era_split_decomp.csv", index=False)
    figure(P_)
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(P_[P_.h.isin([1, 3, 5])].pivot_table(index=["window", "series"], columns="h", values=["beta", "p"]).to_string())
        print(R_.to_string(index=False))
        print(pd.DataFrame(decs).to_string(index=False))


def jackknife(S, R_rows):
    """Leave-one-event-quarter-out paths (added 2026-10-14).

    Reason: the 2026-10-14 pre-submission review found that the range "+0.48 to +0.72" (equal weights
    without the practical-benefit family, before Kim Jong-un, h=4) was reported in the paper but existed
    only in docs/rewrite_2026-10-07/first_year/README.md, not in any script or CSV. For each window and
    series, every measure dated to one event quarter of the window is removed from the policy series
    (P set to 0 in that quarter), one quarter at a time, and the projection is re-estimated at the
    horizon of the series' largest first-year t (at_h_first_year in era_split_ri.csv) and at h=3 and
    h=4. Uses no random numbers, so the randomization draws above are unchanged.
    Writes outputs/tables/era_split_jackknife.csv.
    """
    lab = E.GRID.year.astype(str) + "-" + E.GRID.quarter.astype(str)
    rows = []
    for wname, (win, fe) in WINDOWS.items():
        evq = np.where(win & (E.P > 0))[0]
        for name, D in S.items():
            h1 = next(r["at_h_first_year"] for r in R_rows if r["window"] == wname and r["series"] == name)
            for h in sorted({h1, 3, 4}):
                for tq in evq:
                    Pj = E.P.copy()
                    Pj[tq] = 0.0
                    m = lpw(D, Pj, h, win, fe)
                    rows.append({"window": wname, "series": name, "h": h, "dropped_event_quarter": lab[tq],
                                 "beta": m.params.P, "se": m.bse.P, "p_nw": m.pvalues.P, "n": int(m.nobs)})
    pd.DataFrame(rows).to_csv(OUT / "era_split_jackknife.csv", index=False)
    print("[era] jackknife -> outputs/tables/era_split_jackknife.csv")


def figure(P_):
    figstyle.apply()
    import matplotlib.pyplot as plt
    styles = {"silli": ("#b2182b", "Practical-benefit (silli) family", "o"),
              "count_no_silli": ("#1a1a1a", "Other 37 anchors (net of markers)", "s")}   # the passage share is SI-only since 2026-10-07
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
    for ax, (wname, _) in zip(axes, WINDOWS.items()):
        ax.axhline(0, color="#333333", lw=0.7, zorder=1)
        for (key, (col, lab, mk)), off in zip(styles.items(), (-0.12, 0.12)):
            d = P_[(P_.window == wname) & (P_.series == key)].sort_values("h")
            ax.errorbar(d.h + off, d.beta, yerr=1.96 * d.se, fmt=mk, ms=3.8, color=col, lw=1.0, capsize=0, label=lab, zorder=3)
        ax.set_title(wname.replace("--", "–"), fontsize=9)
        ax.set_xticks(range(9))
        ax.set_xlabel("Quarters after a measure ($h$)")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(r"$\beta_h$ (SD per unit of scope)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(h_, l_, loc="upper center", ncol=2, fontsize=7.5, columnspacing=1.2, handletextpad=0.3, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"outputs/figures/21_era_split.{ext}", dpi=150)
        shutil.copy(ROOT / f"outputs/figures/21_era_split.{ext}", ROOT / f"paper/figures/21_era_split.{ext}")
    print("[era] figure -> outputs/figures/21_era_split.{pdf,png}")


if __name__ == "__main__":
    main()
