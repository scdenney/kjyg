# -*- coding: utf-8 -*-
"""Stage 7 / 06 -- the joint test of the order pattern (00_design.md, "Additions of 2026-10-01, joint").

Post hoc: specified on 2026-10-01 after both peaks had been seen (the count at h=3, the share of
reform passages at h=5). It asks how often random timing of the measures produces the observed
pattern in BOTH measures at once: a rise after a measure that is larger than any rise before it.
Every horizon is treated alike; no window is privileged.

For a discourse series D and a policy series P (03_estimate.py's estimator and controls):
  forward t_h : HAC t of beta_h, z_{t+h} on P_t, h = 0..8          (E.lp; maxlags max(1,h))
  lead    u_k : HAC t of z_{t-k} on P_t, controlling z_{t-k-1}, k = 1..4  (the pre-trend spec of
                code/03_timeseries/15_robustness.py, section 6; maxlags 1)
  R = max_{h=1..8} t_h   (largest rise after; h=0, the quarter of the measure, is excluded)
  B = max_{k=1..4} u_k   (largest rise before)
Joint statistics over the count C and the share S:
  J_after = min(R_C, R_S)                    both measures rise after
  J_order = min(R_C - B_C, R_S - B_S)        in both, the margin of the rise after over any rise before
  M_C = R_C - B_C, M_S = R_S - B_S           each series' margin alone (added 2026-10-01 after review)
Note on reading J_order (review, 2026-10-01): its p is the share of draws in which BOTH margins reach
the observed J_order, which is set by the smaller observed margin (the count's). The bare order
(both margins > 0) is common under random timing; `order_freq` reports how common.
The share S is the mean of the three coders' standardized shares (primary); each coder is also
reported. p = (1 + #draws >= observed) / (1 + draws), for the 1,000 random placements of
03_estimate.py (the same draws as timing.csv) and for the 135 circular shifts of the policy series.

Writes outputs/reform_share/joint.csv, joint_paths.csv, paper/tables/reform_share_joint.tex.

    uv run --no-project --with pandas --with pyarrow --with numpy --with scipy --with statsmodels \
        --with matplotlib python code/07_reform_share/06_joint.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("est", HERE / "03_estimate.py")
E = importlib.util.module_from_spec(_s)
_s.loader.exec_module(E)
ROOT, RS, TEX = E.ROOT, E.RS, E.TEX
NQ = len(E.GRID)
CODERS = ("jev", "qwen", "gemma")


def lead_t(D, P, k):
    """z_{t-k} on P_t with z_{t-k-1}, trend and era at t; HAC maxlags 1 (15_robustness.py, lp(h=-k))."""
    z = pd.Series(E.std(D))
    df = pd.DataFrame({"yh": z.shift(k), "P": P, "zl1": z.shift(k + 1),
                       "trend": E.TREND, "kji": E.KJI, "kju": E.KJU}).dropna()
    return sm.OLS(df.yh, sm.add_constant(df.drop(columns="yh"))).fit(cov_type="HAC", cov_kwds={"maxlags": 1})


def paths(D, P):
    fwd = np.array([E.lp(D, P, h).tvalues.P for h in range(9)])
    led = np.array([lead_t(D, P, k).tvalues.P for k in (1, 2, 3, 4)])
    return fwd, led


def stats(fc, lc, fs, ls):
    rc, bc, rs, bs = fc[1:].max(), lc.max(), fs[1:].max(), ls.max()
    return {"R_count": rc, "B_count": bc, "R_share": rs, "B_share": bs,
            "J_after": min(rc, rs), "J_order": min(rc - bc, rs - bs), "M_count": rc - bc, "M_share": rs - bs}


def main():
    Q = pd.read_csv(RS / "quarterly.csv")
    count = Q.net_density.to_numpy(float)
    shares = {k: Q[f"share_{k}"].to_numpy(float) for k in CODERS}
    shares["mean3"] = np.mean([E.std(shares[k]) for k in CODERS], axis=0)

    # reproduce committed numbers before reporting anything
    committed = pd.read_csv(ROOT / "outputs/tables/robust_pretrend.csv")
    for k in (1, 2, 3, 4):
        b = committed[committed.h == -k].beta.iloc[0]
        assert abs(lead_t(count, E.P, k).params.P - b) < 1e-9, f"lead k={k} does not reproduce robust_pretrend.csv"
    TM = pd.read_csv(RS / "timing.csv")
    for h in range(9):
        assert abs(E.lp(count, E.P, h).params.P - TM[(TM.series == "net_density") & (TM.h == h)].beta.iloc[0]) < 1e-9
    print("[joint] reproduced robust_pretrend.csv leads and timing.csv forward path")

    draws = {"random placement": E.placements(), "circular shift": [np.roll(E.P, s) for s in range(1, NQ)]}
    rows, path_rows = [], []
    obs_c = paths(count, E.P)
    for sname, S in shares.items():
        obs_s = paths(S, E.P)
        obs = stats(*obs_c, *obs_s)
        for tag, (f, l) in (("count", obs_c), (f"share_{sname}", obs_s)):
            for h in range(9):
                path_rows.append({"pair": f"count+share_{sname}", "series": tag, "kind": "forward", "h": h, "t": f[h]})
            for k in (1, 2, 3, 4):
                path_rows.append({"pair": f"count+share_{sname}", "series": tag, "kind": "lead", "h": -k, "t": l[k - 1]})
        for scheme, plist in draws.items():
            dist = []
            for Pp in plist:
                dist.append(stats(*paths(count, Pp), *paths(S, Pp)))
            dist = pd.DataFrame(dist)
            n = len(dist)
            for stat in ("J_after", "J_order", "R_count", "R_share", "M_count", "M_share"):
                rows.append({"share": sname, "scheme": scheme, "statistic": stat, "observed": obs[stat],
                             "p": (1 + (dist[stat] >= obs[stat]).sum()) / (1 + n), "draws": n})
            # not a p-value: the share of draws in which both series show a larger rise after than before
            rows.append({"share": sname, "scheme": scheme, "statistic": "order_freq", "observed": float(obs["J_order"] > 0),
                         "p": float((dist["J_order"] > 0).mean()), "draws": n})
            print(f"[joint] {sname} / {scheme}: done")
    J = pd.DataFrame(rows)
    J.to_csv(RS / "joint.csv", index=False)
    pd.DataFrame(path_rows).drop_duplicates(["series", "kind", "h"]).to_csv(RS / "joint_paths.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(J.to_string(index=False))
    table(J)


def table(J):
    lab = {"mean3": "Mean of the three coders", "jev": "Jev", "qwen": "Qwen3.6", "gemma": "Gemma 4"}
    pv = lambda v: "$<$0.001" if v < 0.001 else f"{v:.3f}"  # noqa: E731
    g0 = J[J.share == "mean3"].set_index(["scheme", "statistic"])
    obs = lambda g, s: f"{g.observed[('random placement', s)]:.2f}"  # noqa: E731
    cell = lambda g, s: f"{pv(g.p[('random placement', s)])} & {pv(g.p[('circular shift', s)])}"  # noqa: E731
    lines = ["\\multicolumn{4}{l}{\\emph{Count of reform vocabulary}} \\\\",
             f"\\quad Largest rise after & {obs(g0, 'R_count')} & {cell(g0, 'R_count')} \\\\",
             f"\\quad Margin over largest rise before & {obs(g0, 'M_count')} & {cell(g0, 'M_count')} \\\\"]
    for s in ("mean3", "jev", "qwen", "gemma"):
        g = J[J.share == s].set_index(["scheme", "statistic"])
        fr = lambda sc: f"{100 * g.p[(sc, 'order_freq')]:.0f}\\%"  # noqa: E731
        lines += ["\\addlinespace", f"\\multicolumn{{4}}{{l}}{{\\emph{{Share of reform passages: {lab[s]}}}}} \\\\",
                  f"\\quad Largest rise after & {obs(g, 'R_share')} & {cell(g, 'R_share')} \\\\",
                  f"\\quad Margin over largest rise before & {obs(g, 'M_share')} & {cell(g, 'M_share')} \\\\",
                  f"\\quad Both series: smaller largest rise after & {obs(g, 'J_after')} & {cell(g, 'J_after')} \\\\",
                  f"\\quad Both series: smaller margin & {obs(g, 'J_order')} & {cell(g, 'J_order')} \\\\",
                  f"\\quad Draws with a positive margin in both & -- & {fr('random placement')} & {fr('circular shift')} \\\\"]
    body = "\n".join(lines)
    (TEX / "reform_share_joint.tex").write_text(
        "\\begin{tabular}{lccc}\n\\toprule\n"
        " & Observed ($t$) & Random placement & Circular shift \\\\\n"
        "\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    print("[joint] table -> paper/tables/reform_share_joint.tex")


if __name__ == "__main__":
    main()
