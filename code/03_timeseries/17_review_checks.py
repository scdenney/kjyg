# -*- coding: utf-8 -*-
"""Two inference checks raised in the pre-submission review (post hoc, 2026-10-01).

R7. The arms are estimated one at a time (11_policy_arms.py, 16_arms_horizons.py), but the
    domestic-marketization and external-opening series share event quarters. Here every outcome
    is regressed on all three arm series together, with the arms' specification (era dummies,
    trend, lagged outcome; HAC with max(1,h) lags, statsmodels defaults):

        y_{t+h} = a + b_dom P^dom_t + b_open P^open_t + b_ret P^ret_t + g y_{t-1} + era + d t + e

    Outcomes: (i) reform-anchor vocabulary (40 anchors, the domestic arm's outcome), (ii) opening
    vocabulary, (iii) retrenchment markers, (iv) the headline net_density; each standardized over
    the 136 quarters. Also reported: each arm alone (spec "single") and domestic + opening without
    retrenchment ("dom_open", the reviewer's two-arm check). Rows "domestic_minus_opening" are the
    HAC Wald test of b_dom = b_open within the joint model. Randomization inference for b_dom at
    h=3 reuses 16_arms_horizons.py's draws exactly (same seed, same order): the eight observed
    nonzero domestic quarterly scope values are shuffled and placed in eight distinct quarters
    drawn uniformly from positions 1..132 of the 136; the opening and retrenchment series and the
    outcome are held fixed. Before reporting, the script reproduces the committed single-arm
    estimates (policy_arms.csv, policy_arms_horizons.csv, policy_arms_horizons_ri.csv).

R9. The reverse projection of 04_legitimation.py (the one main.tex and SI Table S11 quote):

        P^ref_{t+h} = a + rho_h z_t + g P^ref_{t-1} + era + d t + e,   HAC max(1,h)

    rho_h is in scope units of quarterly policy per SD of net_density; beta_h (forward) in SD of
    net_density per scope unit. "std" columns put both in SD per SD: beta_std = beta * sd(P),
    rho_std = rho / sd(P), with sd(P) the SD of P^ref over the 136 quarters (ddof=1), as z is.
    MDE = (z_.975 + z_.80) * SE = 2.80 * SE (80% power, 5% two-sided). The script first
    reproduces lp_legitimation.csv (forward net and reverse rows, h=0..8).

Writes outputs/tables/review_arms_joint.csv and outputs/tables/review_reverse_ci.csv. Edits no
existing file.

    uv run --no-project --with pandas --with pyarrow --with numpy --with scipy --with statsmodels \
        python code/03_timeseries/17_review_checks.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("arms", HERE / "11_policy_arms.py")
A = importlib.util.module_from_spec(_s)
_s.loader.exec_module(A)
ROOT = A.ROOT
OUT = ROOT / "outputs/tables"
TOL = 1e-6
N_PERM = 1000
SEED = 20261001                     # 16_arms_horizons.py
GRID = pd.DataFrame([(y, qq) for y in range(1987, 2021) for qq in (1, 2, 3, 4)], columns=["year", "q"])
ARMS = {"domestic": (["domestic_reform"], "reform"),
        "opening": (["external_opening"], "reform"),
        "retrenchment": (["domestic_reform"], "retrench")}
ARM_LABEL = {"domestic": "Domestic marketization reform", "opening": "External opening", "retrenchment": "Retrenchment"}
MDE_K = norm.ppf(0.975) + norm.ppf(0.80)


def check(name, got, want, tol=TOL):
    if not abs(got - want) <= tol:
        raise SystemExit(f"[review] REPRODUCTION FAILED: {name}: got {got!r}, committed {want!r}")


# --------------------------------------------------------------------------- panel
def build_panel():
    p = GRID.copy()
    for arm, (armset, direction) in ARMS.items():
        polq, _ = A.policy_q(armset, direction)
        p = p.merge(polq.rename(columns={"P": f"P_{arm}"}), on=["year", "q"], how="left")
        p[f"P_{arm}"] = p[f"P_{arm}"].fillna(0.0)
    vocab = {"reform_vocab": A.terms("anchor"), "opening_vocab": A.terms("external_flag"),
             "retrench_vocab": A.terms("marker", "retrench_marker")}
    for name, v in vocab.items():
        p = p.merge(A.article_density(v).rename(columns={"v": name}), on=["year", "q"], how="left")
    qs = pd.read_csv(ROOT / "outputs/timeseries/quarterly_series.csv")[["year", "quarter", "net_density"]]
    p = p.merge(qs.rename(columns={"quarter": "q"}), on=["year", "q"], how="left")
    p = p.sort_values(["year", "q"]).reset_index(drop=True)
    assert len(p) == 136 and p[list(vocab) + ["net_density"]].notna().all().all()
    p["trend"] = np.arange(len(p))
    p["kji"] = ((p.year >= 1995) & (p.year <= 2011)).astype(int)
    p["kju"] = (p.year >= 2012).astype(int)
    for c in list(vocab) + ["net_density"]:
        p[c + "_z"] = (p[c] - p[c].mean()) / p[c].std()
    return p


def lp(p, y, regs, h, override=None):
    """Arms specification (11_policy_arms.lp_h3 / 16_arms_horizons.lp), any set of policy regressors."""
    d = p.assign(**(override or {}))
    d = d.assign(yh=d[y].shift(-h), ylag=d[y].shift(1)).dropna(subset=["yh", "ylag"])
    X = sm.add_constant(d[regs + ["ylag", "trend", "kji", "kju"]])
    return sm.OLS(d["yh"], X).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, h)})


# --------------------------------------------------------------------------- R7
def placements(p):
    """16_arms_horizons.py's draws, in its order (domestic, opening, retrenchment), same seed."""
    rng = np.random.default_rng(SEED)
    valid = np.arange(1, len(p) - 3)
    out = {}
    for arm in ARMS:
        vals = p[f"P_{arm}"].to_numpy()
        vals = vals[vals > 0]
        draws = []
        for _ in range(N_PERM):
            P = np.zeros(len(p))
            P[rng.choice(valid, size=len(vals), replace=False)] = rng.permutation(vals)
            draws.append(P)
        out[arm] = draws
    return out


def ri(p, y, regs, draws, arm, h=3):
    b_obs = lp(p, y, regs, h).params[f"P_{arm}"]
    db = np.array([lp(p, y, regs, h, override={f"P_{arm}": P}).params[f"P_{arm}"] for P in draws])
    pv = lambda hits: (1 + hits.sum()) / (1 + N_PERM)  # noqa: E731
    return pv(np.abs(db) >= abs(b_obs)), pv(db >= b_obs)


def r7(p):
    own = {"domestic": "reform_vocab_z", "opening": "opening_vocab_z", "retrenchment": "retrench_vocab_z"}
    # reproduce the committed single-arm results
    pa = pd.read_csv(OUT / "policy_arms.csv").set_index("policy_arm")
    ph = pd.read_csv(OUT / "policy_arms_horizons.csv")
    pr = pd.read_csv(OUT / "policy_arms_horizons_ri.csv").set_index("policy_arm")
    for arm, y in own.items():
        lab = ARM_LABEL[arm]
        m3 = lp(p, y, [f"P_{arm}"], 3)
        ci = m3.conf_int().loc[f"P_{arm}"]
        for k, v in {"beta_h3": m3.params[f"P_{arm}"], "p_h3": m3.pvalues[f"P_{arm}"], "lo": ci[0], "hi": ci[1]}.items():
            check(f"policy_arms {lab} {k}", round(float(v), 3), pa.loc[lab, k], tol=1e-9)
        for h in range(9):
            m = lp(p, y, [f"P_{arm}"], h)
            r = ph[(ph.policy_arm == lab) & (ph.h == h)].iloc[0]
            for k, col in (("beta", "params"), ("se", "bse"), ("p_hac", "pvalues")):
                check(f"policy_arms_horizons {lab} h={h} {k}", getattr(m, col)[f"P_{arm}"], r[k])
            check(f"policy_arms_horizons {lab} h={h} n", m.nobs, r["n"])
    draws = placements(p)
    for arm, y in own.items():
        two, one = ri(p, y, [f"P_{arm}"], draws[arm], arm)
        check(f"RI {arm} two-sided", two, pr.loc[ARM_LABEL[arm], "p_ri_beta3_two_sided"])
        check(f"RI {arm} one-sided", one, pr.loc[ARM_LABEL[arm], "p_ri_beta3_one_sided_rise"])
    print("[review] reproduced policy_arms.csv, policy_arms_horizons.csv (27 rows: beta, se, p, n) "
          "and policy_arms_horizons_ri.csv (beta_3 RI, both sides, all three arms)")

    # coinciding event quarters
    ev = {arm: set(map(tuple, p.loc[p[f"P_{arm}"] > 0, ["year", "q"]].to_numpy())) for arm in ARMS}
    for a, b in (("domestic", "opening"), ("domestic", "retrenchment"), ("opening", "retrenchment")):
        both = sorted(ev[a] & ev[b])
        txt = ", ".join(f"{y}-Q{q} ({a} {p.loc[(p.year == y) & (p.q == q), f'P_{a}'].iloc[0]:g}, "
                        f"{b} {p.loc[(p.year == y) & (p.q == q), f'P_{b}'].iloc[0]:g})" for y, q in both)
        print(f"[review] {a} & {b} share {len(both)} quarter(s): {txt or 'none'}")
    print(f"[review] event quarters: " + ", ".join(f"{a} {len(ev[a])}" for a in ARMS)
          + f"; corr(P_dom, P_open) = {np.corrcoef(p.P_domestic, p.P_opening)[0, 1]:.3f}")

    specs = {"single": None, "dom_open": ["domestic", "opening"], "three_arms": list(ARMS)}
    outcomes = {"reform_vocab_z": "reform-anchor vocabulary (40 anchors)", "opening_vocab_z": "opening vocabulary",
                "retrench_vocab_z": "retrenchment markers", "net_density_z": "net reform density (headline)"}
    rows = []
    for y, ylab in outcomes.items():
        for spec, arms in specs.items():
            fits = ([(a, [a]) for a in ARMS] if arms is None else [(None, arms)])
            for _, aset in fits:
                regs = [f"P_{a}" for a in aset]
                for h in range(9):
                    m = lp(p, y, regs, h)
                    ci = m.conf_int()
                    for a in aset:
                        rows.append({"outcome": ylab, "spec": spec, "h": h, "arm": a, "coef": m.params[f"P_{a}"],
                                     "se": m.bse[f"P_{a}"], "p_hac": m.pvalues[f"P_{a}"], "ci_lo": ci.loc[f"P_{a}", 0],
                                     "ci_hi": ci.loc[f"P_{a}", 1], "n": int(m.nobs)})
                    if {"domestic", "opening"} <= set(aset):   # Wald (HAC) test of b_dom = b_open
                        t = m.t_test("P_domestic - P_opening = 0")
                        lo, hi = np.asarray(t.conf_int()).ravel()
                        rows.append({"outcome": ylab, "spec": spec, "h": h, "arm": "domestic_minus_opening",
                                     "coef": float(np.squeeze(t.effect)), "se": float(np.squeeze(t.sd)),
                                     "p_hac": float(np.squeeze(t.pvalue)), "ci_lo": lo, "ci_hi": hi, "n": int(m.nobs)})
                if "domestic" in aset:
                    two, one = ri(p, y, regs, draws["domestic"], "domestic")
                    for r in rows:
                        if r["outcome"] == ylab and r["spec"] == spec and r["h"] == 3 and r["arm"] == "domestic":
                            r["p_ri_two_sided"], r["p_ri_one_sided_rise"] = two, one
    R = pd.DataFrame(rows)
    # the headline: single-arm domestic on net_density reproduces lp_legitimation.csv's beta_3
    hl = R[(R.outcome == outcomes["net_density_z"]) & (R.spec == "single") & (R.arm == "domestic") & (R.h == 3)].iloc[0]
    lpl = pd.read_csv(OUT / "lp_legitimation.csv")
    f3 = lpl[(lpl.pair == "aggregate: policy -> net reform discourse") & (lpl.h == 3)].iloc[0]
    check("headline beta_3 via arms spec", hl.coef, f3.beta)
    check("headline se_3 via arms spec", hl.se, f3.se)
    R.to_csv(OUT / "review_arms_joint.csv", index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(R[(R.h == 3)].drop(columns=["h", "ci_lo", "ci_hi"]).to_string(index=False))
    print("[review] wrote outputs/tables/review_arms_joint.csv")


# --------------------------------------------------------------------------- R9
def r9():
    """04_legitimation.py's forward-net and reverse projections, rebuilt (04 rewrites outputs when imported)."""
    pol = pd.read_csv(ROOT / "codebook/policy_timeline.csv")
    pol = pol[(pol.arm == "domestic_reform") & (pol.direction == "reform")].copy()
    pol["year"] = pol.date.str[:4].astype(int)
    pol["mm"] = pd.to_numeric(pol.date.str[5:7], errors="coerce").fillna(6).astype(int)
    pol["quarter"] = (pol.mm - 1) // 3 + 1
    pol["intensity"] = pd.to_numeric(pol.intensity, errors="coerce").fillna(1)
    pq = pol.groupby(["year", "quarter"], as_index=False).intensity.sum().rename(columns={"intensity": "P_reform"})
    qs = pd.read_csv(ROOT / "outputs/timeseries/quarterly_series.csv")[["year", "quarter", "net_density"]]
    d0 = (GRID.rename(columns={"q": "quarter"}).merge(qs, on=["year", "quarter"], how="left")
          .merge(pq, on=["year", "quarter"], how="left"))
    d0["P_reform"] = d0.P_reform.fillna(0.0)
    d0 = d0.sort_values(["year", "quarter"]).reset_index(drop=True)
    d0["leader"] = np.where(d0.year <= 1994, "KIS", np.where(d0.year <= 2011, "KJI", "KJU"))
    d0["trend"] = np.arange(len(d0))
    d0["D_net_z"] = (d0.net_density - d0.net_density.mean()) / d0.net_density.std()
    sdP = d0.P_reform.std()

    def fit(y, x, h):
        d = d0.assign(yh=d0[y].shift(-h), ylag=d0[y].shift(1)).dropna(subset=["yh", x, "ylag"])
        return smf.ols(f"yh ~ {x} + ylag + C(leader) + trend", data=d).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, h)})

    lpl = pd.read_csv(OUT / "lp_legitimation.csv")
    rows = []
    for direction, y, x, pair in (("forward", "D_net_z", "P_reform", "aggregate: policy -> net reform discourse"),
                                  ("reverse", "P_reform", "D_net_z", "reverse: reform discourse -> policy")):
        for h in range(9):
            m = fit(y, x, h)
            b, se = m.params[x], m.bse[x]
            c = lpl[(lpl.pair == pair) & (lpl.h == h)].iloc[0]
            for k, v in (("beta", b), ("se", se), ("lo", b - 1.96 * se), ("hi", b + 1.96 * se), ("p", m.pvalues[x]), ("n", m.nobs)):
                check(f"lp_legitimation {direction} h={h} {k}", v, c[k])
            scale = sdP if direction == "forward" else 1 / sdP
            rows.append({"direction": direction, "h": h, "coef": b, "se": se, "ci_lo": b - 1.96 * se, "ci_hi": b + 1.96 * se,
                         "p_hac": m.pvalues[x], "n": int(m.nobs), "mde80": MDE_K * se,
                         "units": "SD of net_density per scope unit" if direction == "forward" else "scope units per SD of net_density",
                         "coef_std": b * scale, "se_std": se * scale, "ci_lo_std": (b - 1.96 * se) * scale,
                         "ci_hi_std": (b + 1.96 * se) * scale, "mde80_std": MDE_K * se * scale, "sd_P": sdP})
    print("[review] reproduced lp_legitimation.csv: forward net and reverse, h=0..8 (beta, se, lo, hi, p, n)")
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "review_reverse_ci.csv", index=False)
    print(f"[review] sd(P_reform) over 136 quarters = {sdP:.4f}; MDE multiplier = {MDE_K:.4f}")
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(R.drop(columns=["units", "sd_P"]).to_string(index=False))
    print("[review] wrote outputs/tables/review_reverse_ci.csv")


if __name__ == "__main__":
    r9()
    r7(build_panel())
