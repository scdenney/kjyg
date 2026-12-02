# -*- coding: utf-8 -*-
"""The opening-vocabulary dip after external-opening measures (post hoc, 2026-10-07).

Prompted by co-author interest in the h=3 fall of the opening vocabulary after external-opening
measures (11_policy_arms.py: beta_3 = -0.17, HAC p 0.001; 16_arms_horizons.py: randomization p for
the largest fall over h=0..8 0.157). Nothing here was planned before that result was seen; every
number is post hoc and descriptive of one estimate. Edits no existing file.

Specification: the arms' local projection (era dummies, trend, lagged outcome, HAC max(1,h) lags;
03_estimate.lp, identical to 16_arms_horizons.lp) and, for h=-4..-1, the repo's pre-trend spec
(06_joint.lead_t = 15_robustness.lp(h=-k): z_{t-k} on P_t with z_{t-k-1}). Outcome: the opening
vocabulary (six external_flag terms, distinct terms per article, quarterly mean, 11_policy_arms
matching incl. the 라선 pattern), standardized over 136 quarters. Policy: the opening arm's
quarterly scope (9 event quarters, 10 measures, 1987-2020). The script first reproduces the
committed opening rows of policy_arms_horizons.csv and, with 17_review_checks.placements (the same
draws as 16), its largest-fall randomization p.

Writes outputs/tables/opening_dip_*.csv:
  path.csv          beta_h, HAC CI, p for h=-4..8 (pre-trend and forward), opening arm alone
  ri.csv            randomization p (1,000 placements of the arm's own values; 135 circular shifts)
                    for the largest fall, largest |t| (two-sided) over h=0..8, beta_3, the mean of
                    beta_1..8, and the largest pre-measure rise / |t| over k=1..4
  jackknife.csv     leave-one-event-quarter-out (event zeroed) at h=3 and the largest-fall horizon
  quarters.csv      exact FWL contribution of each event quarter to beta_h, outcome taken relative to
                    its era mean (opening arm h=3, h=-3; domestic arm h=3)
  joint.csv         opening vocabulary on opening + domestic arms jointly, and on opening measures
                    that share no quarter with a domestic measure, h=0..8 (+ RI at h=3)
  terms.csv         exact FWL split of beta_3 by term and term group
  levels.csv        opening vocabulary by era: mean per article, share of articles with any term
  events.csv        per opening event quarter: articles with any opening term at tau=-4..8, and at
                    tau=+3 against the era mean per issue
  titles.csv        titles of articles with an opening term at tau=0..8 of each opening event

    uv run --no-project --with pandas --with pyarrow --with numpy --with scipy --with statsmodels \
        --with matplotlib python code/03_timeseries/24_opening_dip.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


A = _load("arms", HERE / "11_policy_arms.py")
R = _load("review", HERE / "17_review_checks.py")
W = _load("wd", HERE / "19_word_dependence.py")
E, J = W.E, W.J
OUT = ROOT / "outputs/tables"
NQ = len(E.GRID)
H = list(range(9))
K = [1, 2, 3, 4]
N_PERM = 1000
RNG = np.random.default_rng(20261007)
ERA = E.ERA
GROUPS = {"zones": ["경제개발구", "경제특구", "라선"], "joint venture / foreign investment": ["합영", "합작", "외국투자"]}
pv = lambda hits, n: (1 + int(np.sum(hits))) / (1 + n)  # noqa: E731
lab = lambda t: f"{1987 + t // 4}-{t % 4 + 1}"  # noqa: E731


# --------------------------------------------------------------------------- data
def data():
    c, *_ = W.load()                                     # deduplicated corpus with quarter index t
    vocab = A.terms("external_flag")
    hay = [A.despace(t) + A.despace(x) for t, x in zip(c.title, c.content.fillna(""))]
    pres = pd.DataFrame({v: [A.hit(v, h) for h in hay] for v in vocab}, dtype=float)
    pres["t"] = c.t.values
    D = W.quarterly(pres, vocab)
    ref = A.article_density(vocab)
    ref["t"] = (ref.year - 1987) * 4 + ref.q - 1
    assert np.allclose(D, ref.set_index("t").v.reindex(range(NQ)).to_numpy()), "opening density != 11_policy_arms"
    arms = {}
    for arm, (armset, direction) in R.ARMS.items():
        q, _ = A.policy_q(armset, direction)
        q = q[q.year >= 1987]
        arms[arm] = pd.Series(q.P.values, index=(q.year - 1987) * 4 + q.q - 1).reindex(range(NQ), fill_value=0).astype(float).to_numpy()
    return c, pres, vocab, D, arms


def lpX(D, regs, h):
    """Arms spec with any set of policy regressors (dict name -> array); h<0 is the pre-trend spec."""
    z = pd.Series(E.std(D))
    k = max(0, -h)
    df = pd.DataFrame({"yh": z.shift(-h), **regs, "zl1": z.shift(1 + k), "trend": E.TREND, "kji": E.KJI, "kju": E.KJU}).dropna()
    return sm.OLS(df.yh, sm.add_constant(df.drop(columns="yh"))).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, h)})


def fwl(D, regs, var, h, part=None):
    """Exact FWL split of lpX's coefficient on var: beta = sum_t w_t * y_t, y = (part of) D at t+h / sd(D),
    minus its era mean by era of t (w is orthogonal to the constant and both era dummies, so the
    subtraction leaves the sum unchanged and each term reads as 'relative to the era')."""
    z = pd.Series(E.std(D))
    k = max(0, -h)
    df = pd.DataFrame({"yh": z.shift(-h), **regs, "zl1": z.shift(1 + k), "trend": E.TREND, "kji": E.KJI, "kju": E.KJU}).dropna()
    X = sm.add_constant(df.drop(columns=["yh", var]))
    r = df[var] - X @ np.linalg.lstsq(X, df[var], rcond=None)[0]
    w = r / (r ** 2).sum()
    s = pd.Series(D if part is None else part).shift(-h).loc[df.index] / np.nanstd(D, ddof=1)
    y = s - s.groupby(ERA[df.index]).transform("mean")
    return w * y


# --------------------------------------------------------------------------- main
def main():
    c, pres, vocab, D, arms = data()
    Po, Pd = arms["opening"], arms["domestic"]
    ev = np.flatnonzero(Po > 0)
    dv = np.flatnonzero(Pd > 0)
    shared = sorted(set(ev) & set(dv))
    print("[dip] opening event quarters:", [lab(t) for t in ev], " shared with domestic:", [lab(t) for t in shared])

    # reproduce committed opening rows
    ph = pd.read_csv(OUT / "policy_arms_horizons.csv")
    ph = ph[ph.policy_arm == "External opening"].set_index("h")
    for h in H:
        m = E.lp(D, Po, h)
        assert abs(m.params.P - ph.beta[h]) < 1e-9 and abs(m.bse.P - ph.se[h]) < 1e-9, f"h={h} does not reproduce"
        assert abs(lpX(D, {"P": Po}, h).params.P - m.params.P) < 1e-12
    for k in K:
        assert abs(lpX(D, {"P": Po}, -k).params.P - J.lead_t(D, Po, k).params.P) < 1e-12
    pan = pd.DataFrame({f"P_{a}": arms[a] for a in R.ARMS})
    draws = R.placements(pan)["opening"]                  # the 16_arms_horizons.py draws
    shifts = [np.roll(Po, s) for s in range(1, NQ)]

    # 1. path h=-4..8 --------------------------------------------------------------------
    hs = [-k for k in K[::-1]] + H
    rows = []
    for h in hs:
        m = lpX(D, {"P": Po}, h)
        ci = m.conf_int().loc["P"]
        rows.append({"h": h, "spec": "pre-trend" if h < 0 else "forward", "beta": m.params.P, "se": m.bse.P,
                     "ci_lo": ci[0], "ci_hi": ci[1], "t": m.tvalues.P, "p_hac": m.pvalues.P, "n": int(m.nobs)})
    path = pd.DataFrame(rows)
    path.to_csv(OUT / "opening_dip_path.csv", index=False)
    t_obs = path.t.to_numpy()
    b_obs = path.beta.to_numpy()
    fi, li = slice(4, 13), slice(0, 4)                    # forward h=0..8, pre k=4..1

    def stats(t, b):
        f, l = t[fi], t[li]
        return {"largest fall t, h=0-8": f.min(), "largest |t|, h=0-8": np.abs(f).max(),
                "beta_3 (|beta|)": abs(b[4 + 3]), "mean beta h=1-8": b[5:13].mean(),
                "largest pre-measure rise t, k=1-4": l.max(), "largest pre-measure |t|, k=1-4": np.abs(l).max()}

    obs = stats(t_obs, b_obs)
    ri_rows = []
    for scheme, plist in (("random placement", draws), ("circular shift", shifts)):
        S = []
        for Pp in plist:
            ms = [lpX(D, {"P": Pp}, h) for h in hs]
            S.append(stats(np.array([m.tvalues.P for m in ms]), np.array([m.params.P for m in ms])))
        S = pd.DataFrame(S)
        for k, o in obs.items():
            s = S[k].to_numpy()
            if k.startswith("largest fall"):
                p, side = pv(s <= o, len(s)), "one-sided (fall)"
            elif k.startswith("mean beta"):
                p, side = pv(np.abs(s) >= abs(o), len(s)), "two-sided"
            elif "rise" in k:
                p, side = pv(s >= o, len(s)), "one-sided (rise)"
            else:
                p, side = pv(s >= o, len(s)), "two-sided"
            ri_rows.append({"statistic": k, "observed": o, "scheme": scheme, "draws": len(s), "test": side, "p": p})
    RI = pd.DataFrame(ri_rows)
    committed = pd.read_csv(OUT / "policy_arms_horizons_ri.csv").set_index("policy_arm").loc["External opening"]
    got = RI[(RI.scheme == "random placement") & (RI.statistic == "largest fall t, h=0-8")].p.iloc[0]
    assert abs(got - committed.p_ri_max_fall_0_8) < 1e-12, f"largest-fall RI {got} != committed {committed.p_ri_max_fall_0_8}"
    RI.to_csv(OUT / "opening_dip_ri.csv", index=False)
    h_fall = int(np.argmin(t_obs[fi]))

    # 2. jackknife and quarter contributions --------------------------------------------
    jk = []
    for h in sorted({3, h_fall}):
        base = lpX(D, {"P": Po}, h)
        jk.append({"h": h, "dropped": "none", "shares_domestic": "", "beta": base.params.P, "p_hac": base.pvalues.P})
        for t in ev:
            Pj = Po.copy(); Pj[t] = 0
            m = lpX(D, {"P": Pj}, h)
            jk.append({"h": h, "dropped": lab(t), "shares_domestic": t in shared, "beta": m.params.P, "p_hac": m.pvalues.P})
        Pj = Po.copy(); Pj[shared] = 0
        m = lpX(D, {"P": Pj}, h)
        jk.append({"h": h, "dropped": "both shared quarters", "shares_domestic": True, "beta": m.params.P, "p_hac": m.pvalues.P})
    pd.DataFrame(jk).to_csv(OUT / "opening_dip_jackknife.csv", index=False)

    qrows = []
    for arm, P, h in [("opening", Po, 3), ("opening", Po, -3)] + ([("opening", Po, h_fall)] if h_fall != 3 else []) + [("domestic", Pd, 3)]:
        cv = fwl(D, {"P": P}, "P", h)
        assert abs(cv.sum() - lpX(D, {"P": P}, h).params.P) < 1e-9
        for t in np.flatnonzero(P > 0):
            if t in cv.index:
                qrows.append({"arm": arm, "h": h, "quarter": lab(t), "P": P[t], "shares_other_arm": t in shared,
                              "z_at_t+h": E.std(D)[t + h], "contribution": float(cv.loc[t])})
        qrows.append({"arm": arm, "h": h, "quarter": "all other quarters", "P": 0, "shares_other_arm": "", "z_at_t+h": np.nan,
                      "contribution": float(cv[P[cv.index] == 0].sum())})
        qrows.append({"arm": arm, "h": h, "quarter": "total (beta_h)", "P": np.nan, "shares_other_arm": "", "z_at_t+h": np.nan,
                      "contribution": float(cv.sum())})
    pd.DataFrame(qrows).to_csv(OUT / "opening_dip_quarters.csv", index=False)

    # 3. joint with domestic; opening-only quarters ---------------------------------------
    Po_ns, Po_sh = Po.copy(), np.zeros(NQ)
    Po_ns[shared] = 0; Po_sh[shared] = Po[shared]
    specs = {"opening alone": {"P_open": Po},
             "opening + domestic": {"P_open": Po, "P_dom": Pd},
             "non-shared opening alone": {"P_open_nonshared": Po_ns},
             "non-shared opening + shared opening + domestic": {"P_open_nonshared": Po_ns, "P_open_shared": Po_sh, "P_dom": Pd},
             "domestic alone": {"P_dom": Pd}}
    jrows = []
    for name, regs in specs.items():
        for h in H:
            m = lpX(D, regs, h)
            for v in regs:
                ci = m.conf_int().loc[v]
                jrows.append({"spec": name, "h": h, "regressor": v, "beta": m.params[v], "se": m.bse[v],
                              "ci_lo": ci[0], "ci_hi": ci[1], "p_hac": m.pvalues[v], "n": int(m.nobs),
                              "p_ri_two_sided_beta3": np.nan, "p_ri_largest_fall_0_8": np.nan})
    JT = pd.DataFrame(jrows)
    # RI at h=3 (two-sided |beta|) and largest fall over h=0..8, for the opening regressor in the joint
    # specs: the regressor's own nonzero values placed at random (draws for the full arm reuse 16's)
    ns_vals = Po_ns[Po_ns > 0]
    ns_draws = []
    for _ in range(N_PERM):
        Pp = np.zeros(NQ)
        Pp[RNG.choice(np.arange(1, NQ - 3), size=len(ns_vals), replace=False)] = RNG.permutation(ns_vals)
        ns_draws.append(Pp)
    for name, var, plist in (("opening + domestic", "P_open", draws),
                             ("non-shared opening alone", "P_open_nonshared", ns_draws),
                             ("non-shared opening + shared opening + domestic", "P_open_nonshared", ns_draws)):
        regs = specs[name]
        tb = np.array([lpX(D, regs, h).tvalues[var] for h in H])
        b3 = lpX(D, regs, 3).params[var]
        db3, dmin = [], []
        for Pp in plist:
            rr = {**regs, var: Pp}
            ts = [lpX(D, rr, h) for h in H]
            db3.append(ts[3].params[var]); dmin.append(min(m.tvalues[var] for m in ts))
        sel = (JT.spec == name) & (JT.regressor == var)
        JT.loc[sel & (JT.h == 3), "p_ri_two_sided_beta3"] = pv(np.abs(db3) >= abs(b3), len(db3))
        JT.loc[sel & (JT.h == int(tb.argmin())), "p_ri_largest_fall_0_8"] = pv(np.array(dmin) <= tb.min(), len(dmin))
    JT.to_csv(OUT / "opening_dip_joint.csv", index=False)

    # 4. term split of beta_3 -------------------------------------------------------------
    trows, tot = [], 0.0
    for v in vocab:
        cv = fwl(D, {"P": Po}, "P", 3, part=W.quarterly(pres, [v]))
        tot += cv.sum()
        g = next(k for k, vs in GROUPS.items() if v in vs)
        trows.append({"term": v, "group": g, "contribution_beta3": cv.sum(),
                      "from_event_quarters": float(cv[np.isin(cv.index, ev)].sum()),
                      "articles_with_term": int(pres[v].sum())})
    assert abs(tot - E.lp(D, Po, 3).params.P) < 1e-9
    T = pd.DataFrame(trows)
    G = T.groupby("group", as_index=False)[["contribution_beta3", "from_event_quarters", "articles_with_term"]].sum()
    G["term"] = "(group total)"
    pd.concat([T, G], ignore_index=True).to_csv(OUT / "opening_dip_terms.csv", index=False)

    # 5. levels ---------------------------------------------------------------------------
    art = pd.DataFrame({"t": pres.t, "n_terms": pres[vocab].sum(axis=1), "any": pres[vocab].sum(axis=1) > 0})
    art["era"] = ERA[art.t]
    per_q = art.groupby("t").agg(articles=("any", "size"), with_any=("any", "sum"), density=("n_terms", "mean")).reindex(range(NQ))
    per_q["era"] = ERA
    L = art.groupby("era").agg(articles=("any", "size"), with_any=("any", "sum"), mean_terms=("n_terms", "mean"), share_any=("any", "mean"))
    L["mean_with_any_per_issue"] = per_q.groupby("era").with_any.mean()
    L["quarters_with_zero"] = per_q.groupby("era").with_any.apply(lambda s: int((s == 0).sum()))
    L.loc["all"] = [len(art), art["any"].sum(), art.n_terms.mean(), art["any"].mean(), per_q.with_any.mean(), int((per_q.with_any == 0).sum())]
    L.reset_index().to_csv(OUT / "opening_dip_levels.csv", index=False)

    # 6. event-time counts and titles -------------------------------------------------------
    erows, titles = [], []
    for t in ev:
        era = ERA[t]
        em = per_q[per_q.era == era]
        for tau in range(-4, 9):
            if 0 <= t + tau < NQ:
                r = per_q.loc[t + tau]
                erows.append({"event_quarter": lab(t), "shares_domestic": t in shared, "tau": tau, "quarter": lab(t + tau),
                              "articles": int(r.articles), "with_any": int(r.with_any), "density": r.density,
                              "era": era, "era_mean_with_any": em.with_any.mean(), "era_mean_density": em.density.mean()})
        for tau in range(0, 9):
            if t + tau < NQ:
                sub = c[(c.t == t + tau).values & art["any"].values]
                for i, r in sub.iterrows():
                    titles.append({"event_quarter": lab(t), "tau": tau, "year_issue": r.year_issue, "title": r.title,
                                   "terms": " ".join(v for v in vocab if pres.loc[i, v])})
    pd.DataFrame(erows).to_csv(OUT / "opening_dip_events.csv", index=False)
    pd.DataFrame(titles).to_csv(OUT / "opening_dip_titles.csv", index=False)

    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format, "display.max_rows", 200):
        print(path.to_string(index=False)); print(RI.to_string(index=False))
        print(pd.DataFrame(jk).to_string(index=False)); print(pd.DataFrame(qrows).to_string(index=False))
        print(JT.assign(c=JT.spec.str[:22] + "|" + JT.regressor).pivot(index="h", columns="c", values="beta").to_string())
        print(JT.assign(c=JT.spec.str[:22] + "|" + JT.regressor).pivot(index="h", columns="c", values="p_hac").to_string())
        print(JT[JT.p_ri_two_sided_beta3.notna() | JT.p_ri_largest_fall_0_8.notna()].to_string(index=False))
        print(pd.concat([T, G]).to_string(index=False)); print(L.to_string())
        E3 = pd.DataFrame(erows)
        print(E3[E3.tau == 3].to_string(index=False))
        print(E3.pivot(index="event_quarter", columns="tau", values="with_any").to_string())
    print("[dip] wrote outputs/tables/opening_dip_*.csv")


if __name__ == "__main__":
    main()
