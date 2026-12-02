# -*- coding: utf-8 -*-
"""SI Figure S2: the count around each domestic marketization measure, in event time.

Centers every event quarter at tau=0 and draws the standardized count from four quarters before to
eight after: one line per event quarter and the average of the eight. The average alone hides which
event quarters carry it (redrawn 2026-11-11): at tau=+3 the count is high after the July 2002
measures and after both event quarters under Kim Jong-un, and not after the other five. The
windows of 2001-4, 2002-3 and 2003-1 overlap, so the quarter 2003-2 appears in three lines (at
tau=+6, +3 and +1).

This is description. The local projection (04_legitimation.py) is the test. Writes
outputs/figures/08_eventstudy.{pdf,png}, outputs/tables/eventstudy_means.csv (the averages, all
eight and the two under Kim Jong-un) and outputs/tables/eventstudy_events.csv (one row per event
quarter: the path, the average of the four quarters before the measure, and the difference at
tau=+3).

  uv run --python 3.12 --no-project --with-requirements requirements.txt python code/03_timeseries/12_event_study.py
"""
from pathlib import Path
import numpy as np, pandas as pd
import sys as _sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figstyle  # noqa: E402
figstyle.apply()  # EB Garamond serif + roc-style minimal theme

ROOT = Path(__file__).resolve().parents[2]
TAUS = list(range(-4, 9))


def load():
    s = pd.read_csv(ROOT / "outputs/timeseries/quarterly_series.csv").sort_values(["year", "quarter"]).reset_index(drop=True)
    s["z"] = (s.net_density - s.net_density.mean()) / s.net_density.std()
    s["t"] = np.arange(len(s))
    pol = pd.read_csv(ROOT / "codebook/policy_timeline.csv")
    pol = pol[(pol.arm == "domestic_reform") & (pol.direction == "reform")].copy()
    pol["year"] = pol.date.str[:4].astype(int)
    pol["mm"] = pd.to_numeric(pol.date.str[5:7], errors="coerce").fillna(6).astype(int)
    pol["q"] = (pol.mm - 1) // 3 + 1

    def tidx(y, q):
        r = s[(s.year == y) & (s.quarter == q)]
        return int(r.t.iloc[0]) if len(r) else None
    allev = [tidx(r.year, r.q) for r in pol.itertuples()]
    kjuev = [tidx(r.year, r.q) for r in pol.itertuples() if r.year >= 2012]
    # one entry per distinct event QUARTER: the two 2014 measures share 2014-2 (with the undated
    # 2014 measure at the mid-year default) and must not be averaged in twice (fixed 2026-09-23)
    return (s, sorted({e for e in allev if e is not None}), sorted({e for e in kjuev if e is not None}))


def estudy(s, events):
    rows = []
    for tau in TAUS:
        v = [s.z.iloc[e + tau] for e in events if 0 <= e + tau < len(s)]
        v = [x for x in v if np.isfinite(x)]
        m = np.mean(v)
        # sample SD; no band from fewer than three event quarters (the Kim Jong-un stratum has two)
        se = np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) >= 3 else np.nan
        rows.append({"tau": tau, "mean_z": m, "se": se, "lo": m - 1.96 * se, "hi": m + 1.96 * se, "n": len(v)})
    return pd.DataFrame(rows)


def by_event(s, events):
    """One row per event quarter: the count at each tau, the pre-measure average and the difference at tau=+3."""
    rows = []
    for e in events:
        r = {"event": f"{int(s.year.iloc[e])}-{int(s.quarter.iloc[e])}", "kim_jong_un": bool(s.year.iloc[e] >= 2012)}
        r.update({f"tau_{tau:+d}": (s.z.iloc[e + tau] if 0 <= e + tau < len(s) else np.nan) for tau in TAUS})
        r["pre_mean"] = np.mean([r[f"tau_{tau:+d}"] for tau in (-4, -3, -2, -1)])
        r["rise_tau3"] = r["tau_+3"] - r["pre_mean"]
        rows.append(r)
    return pd.DataFrame(rows)


# event quarters drawn in color, with the label of each; the others are drawn in gray
NAMED = {"2002-3": ("July 2002 measures (2002-3, Kim Jong-il)", "#a61c1c", "-"),
         "2014-2": ("Measures of 2014 (2014-2, Kim Jong-un)", "steelblue", "-"),
         "2012-2": ("June 2012 measures (2012-2, Kim Jong-un)", "steelblue", (0, (4, 2)))}


def main():
    s, allev, kjuev = load()
    es_all, es_kju = estudy(s, allev), estudy(s, kjuev)
    ev = by_event(s, allev)
    (ROOT / "outputs/tables").mkdir(parents=True, exist_ok=True)
    pd.concat([es_all.assign(sample="all"), es_kju.assign(sample="kju")], ignore_index=True).to_csv(
        ROOT / "outputs/tables/eventstudy_means.csv", index=False)
    ev.to_csv(ROOT / "outputs/tables/eventstudy_events.csv", index=False)
    p3a = es_all[es_all.tau == 3].iloc[0]; p3k = es_kju[es_kju.tau == 3].iloc[0]
    print(f"[event-study] all (n={len(allev)}): tau=+3 mean z = {p3a.mean_z:+.2f} (SE {p3a.se:.2f})")
    print(f"[event-study] KJU (n={len(kjuev)}): tau=+3 mean z = {p3k.mean_z:+.2f} (SE {p3k.se:.2f})")
    print(ev[["event", "kim_jong_un", "pre_mean", "tau_+3", "rise_tau3"]].round(2).to_string(index=False))
    assert set(NAMED) <= set(ev.event)

    cols = [f"tau_{tau:+d}" for tau in TAUS]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.axhline(0, color="grey", lw=.8)
    ax.axvline(0, color="grey", lw=.8, ls=":")
    ax.axvline(3, color="grey", lw=.8, ls=":")
    others = ev[~ev.event.isin(NAMED)]
    for i, r in enumerate(others.itertuples()):
        ax.plot(TAUS, others.loc[r.Index, cols].to_numpy(float), "-", color="#c4c4c4", lw=0.9, zorder=1,
                label=f"The other {len(others)} event quarters" if i == 0 else None)
    for name, (lab, col, ls) in NAMED.items():
        ax.plot(TAUS, ev.loc[ev.event == name, cols].to_numpy(float).ravel(), color=col, ls=ls, marker="o", ms=3.5, lw=1.5,
                label=lab, zorder=3)
    ax.plot(es_all.tau, es_all.mean_z, "-o", color="#1a1a1a", ms=4, lw=2.0, label=f"Average of the {len(allev)} event quarters", zorder=4)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 1.25)                                  # room for the legend above the lines
    ax.text(0.08, ax.get_ylim()[0] + 0.05, "measure", color="#6b6b6b", fontsize=8.5, va="bottom")
    ax.text(3.08, ax.get_ylim()[0] + 0.05, "three quarters after", color="#6b6b6b", fontsize=8.5, va="bottom")
    ax.set_xlabel(r"Quarters before ($-$) and after ($+$) a domestic marketization measure")
    ax.set_ylabel("The count (SD from its mean)")
    ax.set_xticks(TAUS)
    ax.set_xticklabels([f"{t:+d}".replace("-", "−") if t else "0" for t in TAUS])
    h, l = ax.get_legend_handles_labels()
    order = [l.index(x) for x in ([f"Average of the {len(allev)} event quarters"] + [v[0] for v in NAMED.values()] + [f"The other {len(others)} event quarters"])]
    ax.legend([h[i] for i in order], [l[i] for i in order], fontsize=8, loc="upper left", frameon=False, ncol=2, columnspacing=1.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"outputs/figures/08_eventstudy.{ext}", dpi=150)
    plt.close(fig)
    print("[event-study] wrote outputs/figures/08_eventstudy.{pdf,png}, eventstudy_means.csv and eventstudy_events.csv")


if __name__ == "__main__":
    main()
