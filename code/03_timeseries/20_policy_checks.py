# -*- coding: utf-8 -*-
"""Stage 3 / 20 -- policy-timeline choices the paper did not report (post hoc, 2026-10-07).

Written after the 2026-10-07 pre-submission review (C4). For each variant of the domestic policy
series it reports the count's and the mean share's beta_3 and beta_5 and the all-horizon
randomization p (largest HAC t over h=0..8, and over the first year h=1..4, against 1,000
placements of that variant's own values). Same estimator and controls as 03_estimate.py. Changes no committed output.

Variants:
  committed                       the nine measures (03_estimate.P)
  + 2019 constitution             2019 revision codifying the enterprise responsibility system
                                  (robustness_only, scope 1, year-only -> Q2)
  + 1991 New Trade System         coded external opening since 2026-06-27 (DECISIONS.md), scope 2, Q2
  + April 2001 SPA report         Premier Hong Song-nam's report to the SPA framing the 10·3 line
                                  (named in the 10·3 row's note), entered as scope 1 in 2001-2
Also the intensity series, a check (net_rate: pooled net rate of reform vocabulary per 1,000
characters, outputs/timeseries/outcome_measures_series.csv) on the
committed policy series, with the committed 1,000 placements.

Writes outputs/tables/policy_checks.csv.

    uv run --no-project --with pandas --with pyarrow --with numpy --with scipy --with statsmodels --with matplotlib \
        python code/03_timeseries/20_policy_checks.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
_s = importlib.util.spec_from_file_location("est", ROOT / "code/07_reform_share/03_estimate.py")
E = importlib.util.module_from_spec(_s)
_s.loader.exec_module(E)
NQ = len(E.GRID)
RNG = np.random.default_rng(20261008)


def tq(year, q):
    return (year - 1987) * 4 + q - 1


def placements(obs, n=1000):
    valid = np.arange(1, NQ - 3)
    out = []
    for _ in range(n):
        Pp = np.zeros(NQ)
        Pp[RNG.choice(valid, size=len(obs), replace=False)] = RNG.permutation(obs)
        out.append(Pp)
    return out


def all_h(D, P, plist):
    """Largest rise over h=0..8 and over the first year h=1..4, with randomization p for each."""
    t = np.array([E.lp(D, P, h).tvalues.P for h in range(9)])
    dt = np.array([[E.lp(D, Pp, h).tvalues.P for h in range(9)] for Pp in plist])
    d, d1 = dt.max(axis=1), dt[:, 1:5].max(axis=1)
    return t.max(), int(t.argmax()), (1 + (d >= t.max()).sum()) / (1 + len(d)), (1 + (d1 >= t[1:5].max()).sum()) / (1 + len(d1))


def main():
    Q = pd.read_csv(E.RS / "quarterly.csv")
    series = {"count": Q.net_density.to_numpy(float),
              "mean share": np.mean([E.std(Q[f"share_{k}"].to_numpy(float)) for k in ("jev", "qwen", "gemma")], axis=0)}
    I = pd.read_csv(ROOT / "outputs/timeseries/outcome_measures_series.csv")
    intensity = E.GRID.merge(I.rename(columns={"q": "quarter"}), how="left").net_rate.to_numpy(float)

    variants = {"committed": E.P.copy()}
    for name, (t, s) in {"+ 2019 constitution": (tq(2019, 2), 1.0), "+ 1991 New Trade System": (tq(1991, 2), 2.0),
                         "+ April 2001 SPA report": (tq(2001, 2), 1.0)}.items():
        P = E.P.copy()
        P[t] += s
        variants[name] = P
    rows = []
    for vname, P in variants.items():
        plist = E.placements() if vname == "committed" else placements(P[P > 0])
        for sname, D in series.items():
            m3, m5 = E.lp(D, P, 3), E.lp(D, P, 5)
            o, hh, p, p1 = all_h(D, P, plist)
            rows.append({"policy": vname, "series": sname, "beta_3": m3.params.P, "p_3": m3.pvalues.P, "beta_5": m5.params.P,
                         "p_5": m5.pvalues.P, "max_t": o, "at_h": hh, "p_all_horizon": p, "p_first_year": p1})
        print(f"[policy] {vname}: done")
    _s2 = importlib.util.spec_from_file_location("est2", ROOT / "code/07_reform_share/03_estimate.py")
    E2 = importlib.util.module_from_spec(_s2)
    _s2.loader.exec_module(E2)                               # fresh generator: the committed 1,000 placements
    m3, m5 = E.lp(intensity, E.P, 3), E.lp(intensity, E.P, 5)
    o, hh, p, p1 = all_h(intensity, E.P, E2.placements())
    rows.append({"policy": "committed", "series": "intensity", "beta_3": m3.params.P, "p_3": m3.pvalues.P, "beta_5": m5.params.P,
                 "p_5": m5.pvalues.P, "max_t": o, "at_h": hh, "p_all_horizon": p, "p_first_year": p1})
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "outputs/tables/policy_checks.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(R.to_string(index=False))


if __name__ == "__main__":
    main()
