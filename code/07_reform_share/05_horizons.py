# -*- coding: utf-8 -*-
"""Stage 7 / 05 -- the reform-share response at horizons other than h=3 (00_design.md, "Additions
of 2026-10-01").

Post hoc, specified after timing.csv showed the three share series falling at h=0 and h=4 and
rising at h=5; labelled as such wherever it is reported. It applies to the share series the
diagnostics the paper applies to the lexical h=6 coefficient (code/03_timeseries/15_robustness.py,
section 2), with 03_estimate.py's policy series, estimator and placements unchanged.

1. horizons.csv, block "jackknife"  drop each of the nine measures in turn, h = 0, 3, 4, 5
2. block "cluster"   the 2001-2003 measures and all others entered together, h = 3, 4, 5; their
                     difference; and the projection with the cluster dropped
3. block "lead"      h=5 with the policy series led 2, 3 and 5 quarters as controls (the fifth
                     quarter after 2001-4 is the event quarter 2003-1; the fifth after 2002-3 is
                     the third after 2003-1)
4. block "peak"      randomization p for the largest rise (and largest fall) anywhere in h=0..8:
                     the observed max (min) HAC t over the nine horizons against its distribution
                     over the 1,000 placements, and the same for the window h=1..4
   block "average"   the projection on the series averaged over h=1..4, h=5..8 and h=1..8 (the
                     mean standardized level over those quarters), HAC and randomization p: whether
                     the series runs higher over a stretch of quarters, not at one horizon
   block "difference"  the projection on the difference between the standardized count and each
                     standardized share (count minus share; the difference is not re-standardized,
                     so the coefficient is in SD units of the two series), h = 3, 5 and the h=1..4
                     average, HAC and randomization p: whether the two measures respond differently
5. events_tau.csv    each event quarter, tau = -4..8: the standardized series minus its era mean
6. eventtime.csv     article level: mean share (and anchor count) in event-time windows
                     (-4..-1, 0, 1-2, 3-4, 5-8) minus baseline quarters (outside every [-4, +8]
                     window), within era then averaged over eras; article bootstrap SEs
Also paper/tables/reform_share_horizons.tex and outputs/figures/18_share_horizons.{pdf,png} (the
count and the three shares by horizon; main-text figure).

    uv run --no-project --with pandas --with pyarrow --with numpy --with scipy --with statsmodels \
        --with matplotlib python code/07_reform_share/05_horizons.py
"""
import importlib.util
from pathlib import Path

import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figstyle  # noqa: E402

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("est", HERE / "03_estimate.py")
E = importlib.util.module_from_spec(_s)
_s.loader.exec_module(E)
ROOT, RS, TEX = E.ROOT, E.RS, E.TEX
RNG = np.random.default_rng(20261001)
N_BOOT = 300
NQ = len(E.GRID)
EVENTS = sorted(set(E.POL.t))
NAMES = {"net_density": "Net density", "share_jev": "Jev share", "share_qwen": "Qwen3.6 share",
         "share_gemma": "Gemma 4 share"}
WINDOWS = {"pre (-4..-1)": (-4, -1), "event quarter": (0, 0), "1-2": (1, 2), "3-4": (3, 4), "5-8": (5, 8)}


def policy(pol):
    return pol.groupby("t").intensity.sum().reindex(range(NQ), fill_value=0).astype(float).to_numpy()


def lpx(D, P, h=3, extra=None, standardize=True):
    """E.lp with optional extra regressors (same controls, same HAC lag rule)."""
    z = E.std(D) if standardize else np.asarray(D, float)
    df = pd.DataFrame({"yh": pd.Series(z).shift(-h), "P": P, "zl1": pd.Series(z).shift(1),
                       "trend": E.TREND, "kji": E.KJI, "kju": E.KJU})
    for name, v in (extra or {}).items():
        df[name] = v
    df = df.dropna()
    return sm.OLS(df.yh, sm.add_constant(df.drop(columns="yh"))).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, h)})


def lpa(D, P, lo, hi, standardize=True):
    """The projection on the mean of z over t+lo..t+hi (same controls; HAC lags = hi)."""
    z = pd.Series(E.std(D) if standardize else np.asarray(D, float))
    yh = sum(z.shift(-h) for h in range(lo, hi + 1)) / (hi - lo + 1)
    df = pd.DataFrame({"yh": yh, "P": P, "zl1": z.shift(1), "trend": E.TREND, "kji": E.KJI, "kju": E.KJU}).dropna()
    return sm.OLS(df.yh, sm.add_constant(df.drop(columns="yh"))).fit(cov_type="HAC", cov_kwds={"maxlags": hi})


def row(block, series, variant, h, m, var="P"):
    return {"block": block, "series": series, "variant": variant, "h": h, "beta": float(m.params[var]),
            "se": float(m.bse[var]), "p": float(m.pvalues[var]), "n": int(m.nobs)}


def lead(P, k):
    return pd.Series(P).shift(-k).to_numpy()


def main():
    Q = pd.read_csv(RS / "quarterly.csv")
    TM = pd.read_csv(RS / "timing.csv")
    coders = [k for k in ("jev", "qwen", "gemma") if f"share_{k}" in Q.columns]
    series = {"net_density": Q.net_density.to_numpy(float)}
    series.update({f"share_{k}": Q[f"share_{k}"].to_numpy(float) for k in coders})
    series.update({f"pooled_{k}": Q[f"pooled_{k}"].to_numpy(float) for k in coders})
    assert np.allclose(policy(E.POL), E.P), "policy() does not rebuild the committed policy series"
    for name, D in series.items():                           # reproduce timing.csv before reporting
        for h in range(9):
            b = TM[(TM.series == name) & (TM.h == h)].beta.iloc[0]
            assert abs(lpx(D, E.P, h).params.P - b) < 1e-9, f"{name} h={h} does not reproduce timing.csv"
    print("[horizons] timing.csv reproduced for", ", ".join(series))

    rows = []
    # ---- 1. drop-one-measure jackknife ----
    for i in E.POL.index:
        Pd = policy(E.POL.drop(index=i))
        for name, D in series.items():
            for h in (0, 3, 4, 5):
                rows.append(row("jackknife", name, f"drop {E.POL.date[i]}", h, lpx(D, Pd, h)))
    # ---- 2. the 2001-2003 cluster against the other measures ----
    cl = E.POL.year.between(2001, 2003)
    P_cl, P_ot = policy(E.POL[cl]), policy(E.POL[~cl])
    for name, D in series.items():
        for h in (3, 4, 5):
            m = lpx(D, P_cl, h, extra={"P_other": P_ot})
            rows.append(row("cluster", name, "2001-03 cluster", h, m))
            rows.append(row("cluster", name, "other measures", h, m, var="P_other"))
            wt = m.t_test("P - P_other = 0")
            rows.append({"block": "cluster", "series": name, "variant": "cluster minus other", "h": h,
                         "beta": float(wt.effect[0]), "se": float(wt.sd[0][0]), "p": float(wt.pvalue), "n": int(m.nobs)})
            rows.append(row("cluster", name, "drop the cluster", h, lpx(D, P_ot, h)))
    # ---- 3. later measures as controls at h=5 ----
    for name, D in series.items():
        for lab, ks in (("P_{t+2}", (2,)), ("P_{t+3}", (3,)), ("P_{t+5}", (5,)), ("P_{t+2}, P_{t+3}, P_{t+5}", (2, 3, 5))):
            rows.append(row("lead", name, f"control {lab}", 5, lpx(D, E.P, 5, extra={f"L{k}": lead(E.P, k) for k in ks})))
    # ---- 4. randomization p for the largest rise and fall over the horizons ----
    pl = E.placements()                                      # the 1,000 placements of 03_estimate.py
    for name, D in series.items():
        obs = np.array([lpx(D, E.P, h).tvalues.P for h in range(9)])
        dr = np.array([[lpx(D, Pp, h).tvalues.P for h in range(9)] for Pp in pl])
        pv = lambda hits: (1 + hits.sum()) / (1 + len(dr))  # noqa: E731
        for lab, sl in (("h=0-8", slice(0, 9)), ("h=1-4", slice(1, 5))):
            o, d = obs[sl], dr[:, sl]
            rows += [{"block": "peak", "series": name, "variant": f"max t, {lab} (largest rise)", "h": int(np.arange(9)[sl][o.argmax()]),
                      "beta": float(o.max()), "se": np.nan, "p": pv(d.max(axis=1) >= o.max()), "n": len(dr)},
                     {"block": "peak", "series": name, "variant": f"min t, {lab} (largest fall)", "h": int(np.arange(9)[sl][o.argmin()]),
                      "beta": float(o.min()), "se": np.nan, "p": pv(d.min(axis=1) <= o.min()), "n": len(dr)},
                     {"block": "peak", "series": name, "variant": f"max |t|, {lab}", "h": int(np.arange(9)[sl][np.abs(o).argmax()]),
                      "beta": float(np.abs(o).max()), "se": np.nan, "p": pv(np.abs(d).max(axis=1) >= np.abs(o).max()), "n": len(dr)}]
        for lab, (lo, hi) in (("h=1-4", (1, 4)), ("h=5-8", (5, 8)), ("h=1-8", (1, 8))):
            m = lpa(D, E.P, lo, hi)
            dd = np.array([lpa(D, Pp, lo, hi).params.P for Pp in pl])
            rows.append({**row("average", name, f"mean over {lab}", hi, m),
                         "p_ri_one_sided": pv(dd >= m.params.P), "p_ri_two_sided": pv(np.abs(dd) >= abs(m.params.P))})
        print(f"[horizons] peak RI done: {name}")
    # ---- 4b. count minus share: do the two measures respond differently? ----
    pv = lambda hits: (1 + hits.sum()) / (1 + len(pl))  # noqa: E731
    zc = E.std(series["net_density"])
    for k in coders:
        dz = zc - E.std(series[f"share_{k}"])                # difference of standardized series, NOT
        # re-standardized: the coefficient is in SD units of the two component series (the lag control
        # is the lagged difference). p-values are invariant to the scale.
        for lab, fit in (("h=3", lambda P_: lpx(dz, P_, 3, standardize=False)), ("h=5", lambda P_: lpx(dz, P_, 5, standardize=False)),
                         ("mean over h=1-4", lambda P_: lpa(dz, P_, 1, 4, standardize=False))):
            m = fit(E.P)
            dd = np.array([fit(Pp).params.P for Pp in pl])
            rows.append({**row("difference", f"net_density - share_{k}", lab, {"h=3": 3, "h=5": 5}.get(lab, 4), m),
                         "p_ri_one_sided": pv(dd >= m.params.P), "p_ri_two_sided": pv(np.abs(dd) >= abs(m.params.P))})
    H = pd.DataFrame(rows)
    H.to_csv(RS / "horizons.csv", index=False)

    # ---- 5. event by event, tau = -4..8 ----
    ev = []
    for t in EVENTS:
        for tau in range(-4, 9):
            if not 0 <= t + tau < NQ:
                continue
            r = {"event_quarter": f"{int(E.GRID.year[t])}-{int(E.GRID.quarter[t])}", "tau": tau}
            for name in ["net_density"] + [f"share_{k}" for k in coders]:
                z = E.std(series[name])
                r[name] = z[t + tau] - np.nanmean(z[E.ERA == E.ERA[t]])
            ev.append(r)
    EV = pd.DataFrame(ev)
    EV.to_csv(RS / "events_tau.csv", index=False)

    # ---- 6. article level, event-time windows against baseline ----
    arts = pd.read_parquet(RS / "articles.parquet")
    d = np.array([[t - e for e in EVENTS] for t in range(NQ)])           # quarter x event
    member = {w: ((d >= lo) & (d <= hi)).any(axis=1) for w, (lo, hi) in WINDOWS.items()}
    member["baseline"] = ~((d >= -4) & (d <= 8)).any(axis=1)
    cols = ["rd", "net"] + [f"share_{k}" for k in coders]

    def diffs(a):
        out = {}
        for w in WINDOWS:
            per = []
            for era, ae in a.groupby("era"):
                inw, inb = ae[member[w][ae.t.to_numpy()]], ae[member["baseline"][ae.t.to_numpy()]]
                if len(inw) and len(inb):
                    per.append(inw[cols].mean() - inb[cols].mean())
            out[w] = pd.concat(per, axis=1).mean(axis=1)
        return pd.concat(out, axis=1)

    est = diffs(arts)
    idx = np.arange(len(arts))
    boots = np.stack([diffs(arts.iloc[RNG.choice(idx, size=len(idx), replace=True)]).to_numpy() for _ in range(N_BOOT)])
    se = pd.DataFrame(boots.std(axis=0, ddof=1), index=est.index, columns=est.columns)
    sd = arts[cols].std(ddof=1)                               # article-level SD, to read the differences
    et = []
    for c in cols:
        for w in WINDOWS:
            et.append({"measure": c, "window": w, "diff": est.loc[c, w], "se": se.loc[c, w], "diff_in_article_sd": est.loc[c, w] / sd[c],
                       "n_articles": int(member[w][arts.t.to_numpy()].sum())})
    ET = pd.DataFrame(et)
    ET["n_baseline_articles"] = int(member["baseline"][arts.t.to_numpy()].sum())
    ET.to_csv(RS / "eventtime.csv", index=False)

    with pd.option_context("display.width", 220, "display.max_rows", 400, "display.float_format", "{:.3f}".format):
        show = ["net_density"] + [f"share_{k}" for k in coders]
        print(H[H.series.isin(show)].to_string(index=False))
        print(EV.pivot(index="event_quarter", columns="tau", values="share_jev").round(2).to_string())
        print(ET.to_string(index=False))
    table(H, TM, coders)
    figure(TM, coders)


def figure(TM, coders):
    """beta_h, h=0..8, for the count and each coder's share, HAC 95% intervals."""
    figstyle.apply()
    import matplotlib.pyplot as plt
    styles = {"net_density": ("#1a1a1a", "Reform vocabulary (the count)", "o"),
              "share_jev": ("#2e5e5b", "Share of reform passages, Jev", "s"),
              "share_qwen": ("firebrick", "Share of reform passages, Qwen3.6", "^"),
              "share_gemma": ("#7a5195", "Share of reform passages, Gemma 4", "D")}
    cols = ["net_density"] + [f"share_{k}" for k in coders]
    offs = np.linspace(-0.27, 0.27, len(cols))
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.axhline(0, color="#333333", lw=0.7, zorder=1)
    for c, off in zip(cols, offs):
        d = TM[TM.series == c].sort_values("h")
        col, lab, mk = styles[c]
        ax.errorbar(d.h + off, d.beta, yerr=1.96 * d.se, fmt=mk, ms=4.2 if c == "net_density" else 3.6, color=col,
                    lw=1.1, capsize=0, label=lab, zorder=3)
    ax.set_xticks(range(9))
    ax.set_xlabel("Quarters after a domestic marketizing measure (horizon $h$)")
    ax.set_ylabel(r"$\beta_h$ (SD per unit of scope)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8, columnspacing=1.6, handletextpad=0.4)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"outputs/figures/18_share_horizons.{ext}", dpi=150)
    print("[horizons] figure -> outputs/figures/18_share_horizons.{pdf,png}")


def num(v, d=2):
    return "--" if pd.isna(v) else f"{v:+.{d}f}".replace("-", "$-$")


def pv(v):
    return "$<$0.001" if v < 0.001 else f"{v:.3f}"


def table(H, TM, coders):
    cols = ["net_density"] + [f"share_{k}" for k in coders]
    head = " & " + " & ".join(NAMES[c] for c in cols)
    tm = TM.set_index(["series", "h"])
    get = lambda block, variant, h, c: H[(H.block == block) & (H.variant == variant) & (H.h == h) & (H.series == c)].iloc[0]  # noqa: E731
    lines = ["\\multicolumn{%d}{l}{\\emph{A. Forward projection, $\\beta_h$ (Newey--West $p$)}} \\\\" % (len(cols) + 1)]
    for h in range(9):
        lines.append(f"$h={h}$ & " + " & ".join(f"{num(tm.beta[(c, h)])} ({pv(tm.p[(c, h)])})" for c in cols) + " \\\\")
    lines.append("\\midrule\n\\multicolumn{%d}{l}{\\emph{B. Randomization $p$, largest movement over the horizons}} \\\\" % (len(cols) + 1))
    pk = H[H.block == "peak"]
    for lab, var in (("Largest rise, $h=0$--8", "max t, h=0-8 (largest rise)"), ("Largest fall, $h=0$--8", "min t, h=0-8 (largest fall)"),
                     ("Largest rise, $h=1$--4", "max t, h=1-4 (largest rise)")):
        cells = []
        for c in cols:
            r = pk[(pk.series == c) & (pk.variant == var)].iloc[0]
            cells.append(f"{pv(r.p)} ($h={int(r.h)}$)")
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule\n\\multicolumn{%d}{l}{\\emph{C. The $h=5$ coefficient under the $h=6$ diagnostics, $\\beta_5$ (Newey--West $p$)}} \\\\" % (len(cols) + 1))
    cell = lambda r: f"{num(r.beta)} ({pv(r.p)})"  # noqa: E731
    for lab, block, variant in (("2001--03 measures", "cluster", "2001-03 cluster"), ("All other measures", "cluster", "other measures"),
                                ("Difference", "cluster", "cluster minus other"),
                                ("Controlling for $P_{t+2}$, $P_{t+3}$, $P_{t+5}$", "lead", "control P_{t+2}, P_{t+3}, P_{t+5}")):
        lines.append(f"{lab} & " + " & ".join(cell(get(block, variant, 5, c)) for c in cols) + " \\\\")
    jk = H[(H.block == "jackknife") & (H.h == 5)]
    lines.append("Drop one measure, range & " + " & ".join(
        f"{num(jk[jk.series == c].beta.min())} to {num(jk[jk.series == c].beta.max())}" for c in cols) + " \\\\")
    lines.append("\\midrule\n\\multicolumn{%d}{l}{\\emph{D. Count minus share, coefficient (two-sided randomization $p$)}} \\\\" % (len(cols) + 1))
    df = H[H.block == "difference"]
    for lab, var in (("$h=3$", "h=3"), ("Mean over $h=1$--4", "mean over h=1-4"), ("$h=5$", "h=5")):
        cells = ["--"]
        for c in cols[1:]:
            r = df[(df.series == f"net_density - {c}") & (df.variant == var)].iloc[0]
            cells.append(f"{num(r.beta)} ({pv(r.p_ri_two_sided)})")
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    av = H[H.block == "average"]
    lines.append("\\midrule\n\\multicolumn{%d}{l}{\\emph{E. Mean response over a stretch of quarters (one-sided randomization $p$)}} \\\\" % (len(cols) + 1))
    for lab, var in (("$h=1$--4", "mean over h=1-4"), ("$h=5$--8", "mean over h=5-8"), ("$h=1$--8", "mean over h=1-8")):
        cells = []
        for c in cols:
            r = av[(av.series == c) & (av.variant == var)].iloc[0]
            cells.append(f"{num(r.beta)} ({pv(r.p_ri_one_sided)})")
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    (TEX / "reform_share_horizons.tex").write_text(
        f"\\begin{{tabular}}{{l{'c' * len(cols)}}}\n\\toprule\n{head} \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n",
        encoding="utf-8")
    print("[horizons] table -> paper/tables/reform_share_horizons.tex")


if __name__ == "__main__":
    main()
