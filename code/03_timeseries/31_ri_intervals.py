# -*- coding: utf-8 -*-
"""Stage 3 / 31 -- randomization-calibrated intervals for the timing figures (2026-11-18).

Author request, 2026-11-18: one inference standard across the paper. Newey--West errors are too
small with eight event quarters, so intervals drawn from them can exclude zero where randomization
does not. Every timing interval in the main text is therefore set by random re-dating:

    beta_h +/- c_h * SE_h,   c_h = 95th percentile of |t_h| over the random placements,

where t_h is the coefficient over its Newey--West standard error (used only to scale). An interval
excludes zero exactly when the two-sided randomization test at that horizon rejects at 5 percent.
The intervals are pointwise; the paper's tests (largest first-year rise; largest fall over two
years) account for the search over horizons and are unchanged.

Series and draws:
  - the count (net reform density), h=-4..8, on the committed 1,000 placements of
    code/07_reform_share/03_estimate.placements() (the draws of the first-year search);
  - each kind of measure on its own vocabulary, h=-4..8, on the 1,000 placements of
    16_arms_horizons.py, regenerated in the same order from its seed.
Forward horizons use the headline projection; pre-measure horizons the pre-trend specification
(z_{t-k} on P_t with z_{t-k-1} as the lag), as in 28_lp_path.py and 24_opening_dip.py.

Asserts the committed coefficients (lp_path.csv, policy_arms_horizons.csv, opening_dip_path.csv),
the count's first-year p (0.030) and the kinds' two-sided p at h=0..8 before writing.

Writes outputs/tables/ri_intervals.csv.

    uv run --no-project --with pandas --with pyarrow --with numpy --with scipy --with statsmodels \
        python code/03_timeseries/31_ri_intervals.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


E = load("est", ROOT / "code/07_reform_share/03_estimate.py")
AH = load("arms_h", HERE / "16_arms_horizons.py")
HS = range(-4, 9)


def fit(z, P, h, trend, kji, kju):
    """Forward (h>=0): z_{t+h} on P_t with z_{t-1}. Pre-measure (h<0): z_{t-k} on P_t with z_{t-k-1}."""
    z = pd.Series(z)
    lag = 1 if h >= 0 else 1 - h
    df = pd.DataFrame({"yh": z.shift(-h), "P": P, "zl1": z.shift(lag), "trend": trend, "kji": kji, "kju": kju}).dropna()
    return sm.OLS(df.yh, sm.add_constant(df.drop(columns="yh"))).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, h)})


def path(z, P, trend, kji, kju):
    ms = [fit(z, P, h, trend, kji, kju) for h in HS]
    return (np.array([m.params.P for m in ms]), np.array([m.bse.P for m in ms]),
            np.array([m.tvalues.P for m in ms]), np.array([int(m.nobs) for m in ms]))


def rows_for(series, z, P, draws, trend, kji, kju):
    b, se, t, n = path(z, P, trend, kji, kju)
    null = np.array([path(z, Pp, trend, kji, kju)[2] for Pp in draws])
    out = []
    for i, h in enumerate(HS):
        a = np.abs(null[:, i])
        c = float(np.quantile(a, 0.95))
        out.append({"series": series, "h": h, "beta": b[i], "se_nw": se[i], "t": t[i], "c95": c,
                    "lo": b[i] - c * se[i], "hi": b[i] + c * se[i],
                    "p_two": (1 + (a >= abs(t[i])).sum()) / (1 + len(a)),
                    "p_rise": (1 + (null[:, i] >= t[i]).sum()) / (1 + len(a)), "n": n[i], "draws": len(a)})
    return out, null


def main():
    rows = []
    # The count, on the committed placements (first call to E.placements() reproduces them).
    Q = pd.read_csv(E.RS / "quarterly.csv")
    z = E.std(Q.net_density.to_numpy(float))
    draws = E.placements()
    out, null = rows_for("count", z, E.P, draws, E.TREND, E.KJI, E.KJU)
    rows += out
    lp_path = pd.read_csv(ROOT / "outputs/tables/lp_path.csv").set_index("h")
    for r in out:
        assert abs(r["beta"] - lp_path.loc[r["h"], "beta"]) < 1e-9, ("count", r["h"])
    fy = null[:, [HS.index(h) for h in (1, 2, 3, 4)]].max(axis=1)
    t_fy = max(r["t"] for r in out if 1 <= r["h"] <= 4)
    p_fy = (1 + (fy >= t_fy).sum()) / (1 + len(fy))
    assert abs(p_fy - 0.02997) < 1e-4, p_fy
    print(f"[ri-intervals] count: first-year p {p_fy:.3f} reproduces")

    # The three kinds, on 16_arms_horizons.py's placements, regenerated in its order.
    A = AH.A
    committed = pd.read_csv(ROOT / "outputs/tables/policy_arms_horizons.csv")
    rng = np.random.default_rng(20261001)
    arms = [("Domestic marketization reform", ["domestic_reform"], "reform", A.terms("anchor")),
            ("External opening", ["external_opening"], "reform", A.terms("external_flag")),
            ("Retrenchment", ["domestic_reform"], "retrench", A.terms("marker", "retrench_marker"))]
    for label, armset, direction, vocab in arms:
        polq, _ = A.policy_q(armset, direction)
        polq = polq[polq.year >= 1987]
        p = AH.panel(A.article_density(vocab), polq)
        obs = p.P.to_numpy(float)
        vals, valid = obs[obs > 0], np.arange(1, len(p) - 3)
        dr = []
        for _ in range(AH.N_PERM):
            Pp = np.zeros(len(p))
            Pp[rng.choice(valid, size=len(vals), replace=False)] = rng.permutation(vals)
            dr.append(Pp)
        out, _ = rows_for(label, p.D.to_numpy(float), obs, dr, p.trend.to_numpy(float),
                          p.kji.to_numpy(float), p.kju.to_numpy(float))
        c = committed[committed.policy_arm == label].set_index("h")
        for r in out:
            if r["h"] >= 0:
                assert abs(r["beta"] - c.loc[r["h"], "beta"]) < 1e-9, (label, r["h"])
                assert abs(r["p_two"] - c.loc[r["h"], "p_ri_two_sided"]) < 1e-12, (label, r["h"], r["p_two"])
        if label == "External opening":
            od = pd.read_csv(ROOT / "outputs/tables/opening_dip_path.csv").set_index("h")
            for r in out:
                assert abs(r["beta"] - od.loc[r["h"], "beta"]) < 1e-9, ("opening path", r["h"])
        rows += out
        print(f"[ri-intervals] {label}: reproduces committed betas and two-sided p")

    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "outputs/tables/ri_intervals.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(R.to_string(index=False))
    print("[ri-intervals] wrote outputs/tables/ri_intervals.csv")


if __name__ == "__main__":
    main()
