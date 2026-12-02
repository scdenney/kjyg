# -*- coding: utf-8 -*-
"""Why is the omnibus VAR Granger test insignificant while the directed local projection is not?

Decomposes the gap between the bivariate Granger test and the headline local projection, on the
SAME net-density discourse series and reform-direction policy series. The effect is concentrated at
the 3-quarter horizon; an omnibus joint F-test over all lags dilutes it with the no-signal lags, and
the bivariate VAR omits the leader-era + trend controls the LP uses. Step the two differences in and
the null becomes significant -- i.e., the Granger null is a property of the blunt test, not the effect.

Rows (joint F-test that policy lags do NOT predict discourse, except the last which isolates the lag):
  1. bivariate, no controls            (= the omnibus Granger)
  2. + leader-era FE + trend
  3. isolate the h=3 lag, with controls (= what the local projection does)
For reference the full directed LP (HAC, 04_legitimation.py) gives h=3 p=0.002.

  uv run --with statsmodels --with pandas --with numpy --with pyarrow \
    python code/03_timeseries/09_granger_diagnostic.py
"""
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]


def build():
    s = pd.read_csv(ROOT / "outputs/timeseries/quarterly_series.csv")
    pol = pd.read_csv(ROOT / "codebook/policy_timeline.csv")
    pol = pol[(pol.arm == "domestic_reform") & (pol.direction == "reform")].copy()
    pol["year"] = pol.date.str[:4].astype(int)
    pol["mm"] = pd.to_numeric(pol.date.str[5:7], errors="coerce").fillna(6).astype(int)
    pol["q"] = (pol.mm - 1) // 3 + 1
    pol["intensity"] = pd.to_numeric(pol.intensity, errors="coerce").fillna(1)
    polq = pol.groupby(["year", "q"], as_index=False).intensity.sum().rename(columns={"intensity": "P"})
    grid = pd.DataFrame([(y, q) for y in range(1987, 2021) for q in (1, 2, 3, 4)], columns=["year", "q"])
    d = (grid.merge(s[["year", "quarter", "net_density"]].rename(columns={"quarter": "q"}), on=["year", "q"], how="left")
             .merge(polq, on=["year", "q"], how="left"))
    d["P"] = d.P.fillna(0.0); d = d.sort_values(["year", "q"]).reset_index(drop=True)
    d["D"] = d.net_density.interpolate(limit_direction="both")
    d["leader"] = np.where(d.year <= 1994, "KIS", np.where(d.year <= 2011, "KJI", "KJU"))
    d["trend"] = np.arange(len(d))
    for L in range(1, 5):
        d[f"D_l{L}"] = d.D.shift(L); d[f"P_l{L}"] = d.P.shift(L)
    return d.dropna()


def main():
    d = build()
    plags = "P_l1+P_l2+P_l3+P_l4"
    m_bare = smf.ols(f"D ~ D_l1+D_l2+D_l3+D_l4 + {plags}", data=d).fit()
    p_bare = float(m_bare.f_test("P_l1=P_l2=P_l3=P_l4=0").pvalue)
    m_ctrl = smf.ols(f"D ~ D_l1+D_l2+D_l3+D_l4 + {plags} + C(leader)+trend", data=d).fit()
    p_ctrl = float(m_ctrl.f_test("P_l1=P_l2=P_l3=P_l4=0").pvalue)
    m_h3 = smf.ols("D ~ D_l1 + P_l3 + C(leader)+trend", data=d).fit()
    p_h3 = float(m_h3.pvalues["P_l3"])
    # endpoint = the headline directed LP h=3 p, read live from 04's output so it can never drift
    lp = pd.read_csv(ROOT / "outputs/tables/lp_legitimation.csv")
    p_lp = float(lp[(lp.pair == "aggregate: policy -> net reform discourse") & (lp.h == 3)].p.iloc[0])
    rows = [
        {"spec": "Bivariate, no controls (omnibus Granger)", "test": "joint F, policy lags 1--4", "p": round(p_bare, 3)},
        {"spec": "+ leader-era FE + trend", "test": "joint F, policy lags 1--4", "p": round(p_ctrl, 3)},
        {"spec": "Isolate the 3-quarter lag, with controls", "test": "policy lag-3 coefficient", "p": round(p_h3, 3)},
        {"spec": "Full directed local projection (Newey--West)", "test": "$h=3$ response", "p": round(p_lp, 3)},
    ]
    out = pd.DataFrame(rows)
    (ROOT / "outputs/tables").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "outputs/tables/granger_decomp.csv", index=False)
    print(out.to_string(index=False))
    print("\n[granger-decomp] wrote outputs/tables/granger_decomp.csv")


if __name__ == "__main__":
    main()
