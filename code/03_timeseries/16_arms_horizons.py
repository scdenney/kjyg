# -*- coding: utf-8 -*-
"""The three policy arms at every horizon (post hoc, 2026-10-01).

11_policy_arms.py tests each arm against its own vocabulary at h=3 only. A reviewer's question is
whether an arm that shows no rise at h=3 responds at another horizon, as the passage share does
(code/07_reform_share/05_horizons.py). This script runs each arm's projection at h=0..8 with the
same specification (era FE + trend + lagged outcome, HAC with max(1,h) lags; identical to lp_h3 at
h=3, which it reproduces before reporting) and adds randomization inference: 1,000 random
placements of the arm's own observed quarterly policy values, one-sided p for beta_3 and for the
largest rise (largest HAC t) over h=1..4 and over h=0..8, and for the largest fall over h=0..8.

Writes outputs/tables/policy_arms_horizons.csv and paper/tables/policy_arms_horizons.tex.

    uv run --no-project --with pandas --with numpy --with statsmodels --with pyarrow \
        python code/03_timeseries/16_arms_horizons.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("arms", HERE / "11_policy_arms.py")
A = importlib.util.module_from_spec(_s)
_s.loader.exec_module(A)
ROOT = A.ROOT
RNG = np.random.default_rng(20261001)
N_PERM = 1000
GRID = pd.DataFrame([(y, qq) for y in range(1987, 2021) for qq in (1, 2, 3, 4)], columns=["year", "q"])


def panel(disc, polq):
    p = GRID.merge(disc, on=["year", "q"], how="left").merge(polq, on=["year", "q"], how="left")
    p["P"] = p.P.fillna(0.0)
    p = p.sort_values(["year", "q"]).reset_index(drop=True)
    p["trend"] = np.arange(len(p))
    p["kji"] = ((p.year >= 1995) & (p.year <= 2011)).astype(int)
    p["kju"] = (p.year >= 2012).astype(int)
    d = p["v"]
    p["D"] = (d - d.mean()) / (d.std() or 1.0)
    p["Dlag"] = p["D"].shift(1)
    return p


def lp(p, h, P=None):
    z = p.assign(yh=p["D"].shift(-h), P=p.P if P is None else P).dropna(subset=["yh", "P", "Dlag", "trend"])
    return sm.OLS(z["yh"], sm.add_constant(z[["P", "Dlag", "trend", "kji", "kju"]])).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, h)})


def main():
    committed = pd.read_csv(ROOT / "outputs/tables/policy_arms.csv").set_index("policy_arm")
    arms = [("Domestic marketization reform", ["domestic_reform"], "reform", A.terms("anchor")),
            ("External opening", ["external_opening"], "reform", A.terms("external_flag")),
            ("Retrenchment", ["domestic_reform"], "retrench", A.terms("marker", "retrench_marker"))]
    rows, peaks = [], []
    for label, armset, direction, vocab in arms:
        polq, n = A.policy_q(armset, direction)
        polq = polq[polq.year >= 1987]
        p = panel(A.article_density(vocab), polq)
        m3 = lp(p, 3)
        assert abs(round(m3.params["P"], 3) - committed.beta_h3[label]) < 1e-9, f"{label}: h=3 does not reproduce policy_arms.csv"
        obs = p.P.to_numpy()
        vals, valid = obs[obs > 0], np.arange(1, len(p) - 3)
        fits = [lp(p, h) for h in range(9)]
        t_obs = np.array([m.tvalues["P"] for m in fits])
        draws_t, draws_b3 = [], []
        for _ in range(N_PERM):
            Pp = np.zeros(len(p))
            Pp[RNG.choice(valid, size=len(vals), replace=False)] = RNG.permutation(vals)
            ms = [lp(p, h, P=Pp) for h in range(9)]
            draws_t.append([m.tvalues["P"] for m in ms]); draws_b3.append(ms[3].params["P"])
        dt, db3 = np.array(draws_t), np.array(draws_b3)
        pv = lambda hits: (1 + hits.sum()) / (1 + N_PERM)  # noqa: E731
        for h, m in enumerate(fits):
            rows.append({"policy_arm": label, "n_events": n, "event_quarters": int((obs > 0).sum()), "h": h, "beta": m.params["P"], "se": m.bse["P"], "p_hac": m.pvalues["P"],
                         "p_ri_one_sided_rise": pv(dt[:, h] >= t_obs[h]), "p_ri_two_sided": pv(np.abs(dt[:, h]) >= abs(t_obs[h])), "n": int(m.nobs)})
        peaks.append({"policy_arm": label, "beta3": fits[3].params["P"], "p_ri_beta3_one_sided_rise": pv(db3 >= fits[3].params["P"]),
                      "p_ri_beta3_two_sided": pv(np.abs(db3) >= abs(fits[3].params["P"])),
                      "h_max_rise_1_4": int(1 + t_obs[1:5].argmax()), "p_ri_max_rise_1_4": pv(dt[:, 1:5].max(axis=1) >= t_obs[1:5].max()),
                      "h_max_rise_0_8": int(t_obs.argmax()), "p_ri_max_rise_0_8": pv(dt.max(axis=1) >= t_obs.max()),
                      "h_max_fall_0_8": int(t_obs.argmin()), "p_ri_max_fall_0_8": pv(dt.min(axis=1) <= t_obs.min())})
        print(f"[arms-horizons] {label}: done")
    R, K = pd.DataFrame(rows), pd.DataFrame(peaks)
    R.to_csv(ROOT / "outputs/tables/policy_arms_horizons.csv", index=False)
    K.to_csv(ROOT / "outputs/tables/policy_arms_horizons_ri.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(R.pivot(index="h", columns="policy_arm", values="beta").to_string())
        print(R.pivot(index="h", columns="policy_arm", values="p_hac").to_string())
        print(K.to_string(index=False))
    num = lambda v: f"{v:+.2f}".replace("-", "$-$")  # noqa: E731
    pvf = lambda v: "$<$0.001" if v < 0.001 else f"{v:.3f}"  # noqa: E731
    names = [a[0] for a in arms]
    short = {"Domestic marketization reform": "Domestic marketization", "External opening": "External opening", "Retrenchment": "Retrenchment"}
    # 2026-11-18: Panel A reports the two-sided randomization p at each horizon (one inference standard).
    lines = ["\\multicolumn{4}{l}{\\emph{A. Forward projection of each kind's own vocabulary, $\\beta_h$ (two-sided randomization $p$)}} \\\\"]
    for h in range(9):
        lines.append(f"$h={h}$ & " + " & ".join(f"{num(R[(R.policy_arm == a) & (R.h == h)].beta.iloc[0])} ({pvf(R[(R.policy_arm == a) & (R.h == h)].p_ri_two_sided.iloc[0])})" for a in names) + " \\\\")
    lines.append("\\midrule\n\\multicolumn{4}{l}{\\emph{B. Randomization $p$ (1,000 placements of the kind's own policy values)}} \\\\")
    k = K.set_index("policy_arm")
    lines.append("$\\beta_3$, two-sided & " + " & ".join(pvf(k.p_ri_beta3_two_sided[a]) for a in names) + " \\\\")
    lines.append("Largest rise, $h=1$--4 & " + " & ".join(f"{pvf(k.p_ri_max_rise_1_4[a])} ($h={k.h_max_rise_1_4[a]}$)" for a in names) + " \\\\")
    lines.append("Largest rise, $h=0$--8 & " + " & ".join(f"{pvf(k.p_ri_max_rise_0_8[a])} ($h={k.h_max_rise_0_8[a]}$)" for a in names) + " \\\\")
    lines.append("Largest fall, $h=0$--8 & " + " & ".join(f"{pvf(k.p_ri_max_fall_0_8[a])} ($h={k.h_max_fall_0_8[a]}$)" for a in names) + " \\\\")
    (ROOT / "paper/tables/policy_arms_horizons.tex").write_text(
        "\\begin{tabular}{lccc}\n\\toprule\n & " + " & ".join(short[a] for a in names) + " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    print("[arms-horizons] wrote outputs/tables/policy_arms_horizons{,_ri}.csv and paper/tables/policy_arms_horizons.tex")


if __name__ == "__main__":
    main()
