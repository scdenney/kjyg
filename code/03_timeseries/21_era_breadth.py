# -*- coding: utf-8 -*-
"""Stage 3 / 21 -- is reform vocabulary broader in the 2010s than in the 2000s? (post hoc, 2026-10-07)

Prompted by the authors' qualitative read (2026-10-07): under Kim Jong-un reform talk is more active
and spread over many terms; the 2000s may rest on fewer (실리). Descriptive except block 3.

Writes outputs/tables/era_breadth.csv (blocks):
  1 "level"   by period (1987-94, 1995-2001, 2002-11, 2012-20) and era: distinct anchors per article,
              distinct anchors other than the 실리 family per article, the 실리 family's share of all
              anchor hits, distinct anchors in use per issue
  2 "event"   each event quarter, tau = 0..8: the same quantities minus their era mean
  3 "split"   the projection with the policy series split into pre-2012 and 2012-on measures entered
              together, h = 0..8, for the net count, the count without the 실리 family, and the mean share
              (HAC; the 2012-on part rests on two event quarters, so read it as description)

    uv run --no-project --with pandas --with pyarrow --with numpy --with scipy --with statsmodels --with matplotlib \
        python code/03_timeseries/21_era_breadth.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
_w = importlib.util.spec_from_file_location("words", ROOT / "code/03_timeseries/19_word_dependence.py")
W = importlib.util.module_from_spec(_w)
_w.loader.exec_module(W)
E, NQ, SILLI = W.E, W.NQ, W.SILLI
_h = importlib.util.spec_from_file_location("hz", ROOT / "code/07_reform_share/05_horizons.py")
HZ = importlib.util.module_from_spec(_h)
_h.loader.exec_module(HZ)


def period(t):
    y = 1987 + t // 4
    return "1987-94" if y <= 1994 else "1995-2001" if y <= 2001 else "2002-11" if y <= 2011 else "2012-20"


def main():
    c, pres, anchors, markers, groups = W.load()
    rest = [a for a in anchors if a not in SILLI]
    art = pd.DataFrame({"t": pres.t, "all": pres[anchors].sum(axis=1), "rest": pres[rest].sum(axis=1),
                        "silli": pres[SILLI].sum(axis=1)})
    iss = pres.groupby("t")[anchors].max()                   # anchor used anywhere in the issue
    qs = pd.DataFrame({"anchors_per_article": art.groupby("t")["all"].mean(),
                       "non_silli_per_article": art.groupby("t").rest.mean(),
                       "silli_share_of_hits": art.groupby("t").silli.sum() / art.groupby("t")["all"].sum(),
                       "anchors_in_issue": iss.sum(axis=1),
                       "non_silli_anchors_in_issue": iss[rest].sum(axis=1)}).reindex(range(NQ))
    qs["era"] = E.ERA
    qs["period"] = [period(t) for t in range(NQ)]
    rows = []
    for key in ("period", "era"):
        for g, d in qs.groupby(key):
            rows.append({"block": "level", "group": f"{key}: {g}", **d.drop(columns=["era", "period"]).mean().to_dict()})
    era_mean = qs.groupby("era").transform("mean", numeric_only=True)
    dev = qs.drop(columns=["era", "period"]) - era_mean
    for t in sorted(set(E.POL.t)):
        for tau in range(0, 9):
            if t + tau < NQ:
                rows.append({"block": "event", "group": f"{1987 + t // 4}-{t % 4 + 1}", "tau": tau, **dev.loc[t + tau].to_dict()})
    Q = pd.read_csv(E.RS / "quarterly.csv")
    series = {"net": W.net(pres, anchors, markers), "net_no_silli": W.net(pres, rest, markers),
              "mean_share": np.mean([E.std(Q[f"share_{k}"].to_numpy(float)) for k in ("jev", "qwen", "gemma")], axis=0)}
    late = E.POL.year >= 2012
    P_early, P_late = HZ.policy(E.POL[~late]), HZ.policy(E.POL[late])
    for name, D in series.items():
        for h in range(9):
            m = HZ.lpx(D, P_early, h, extra={"P_late": P_late})
            rows.append({"block": "split", "group": name, "tau": h, "beta_pre2012": m.params.P, "p_pre2012": m.pvalues.P,
                         "beta_2012on": m.params.P_late, "p_2012on": m.pvalues.P_late})
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "outputs/tables/era_breadth.csv", index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format, "display.max_rows", 200):
        print(R[R.block == "level"].dropna(axis=1, how="all").to_string(index=False))
        print(R[R.block == "split"].dropna(axis=1, how="all").to_string(index=False))
        ev = R[(R.block == "event") & R.tau.isin([3, 5])].dropna(axis=1, how="all")
        print(ev.to_string(index=False))


if __name__ == "__main__":
    main()
