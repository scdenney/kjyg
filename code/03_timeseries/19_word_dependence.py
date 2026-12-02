# -*- coding: utf-8 -*-
"""Stage 3 / 19 -- how many words carry the count's response (post hoc, 2026-10-07).

Specified after robust_spec.csv showed the h=3 estimate at +0.06 without the 실리 family and after
the 2026-10-07 pre-submission review; labelled post hoc wherever reported. It uses 03_estimate.py's
policy series, estimator, controls and its 1,000 random placements (the draws behind timing.csv),
plus the 135 circular shifts, so its p-values are on the same footing as the paper's.

All-horizon test: the largest HAC t over h = 0..8, p = (1 + #draws >= observed) / (1 + draws).

Blocks (outputs/tables/term_*.csv):
  term_decomposition.csv  exact split of beta_h (count at h=3 and h=5; mean share at h=5) by anchor
                          family and by quarter of the policy series. Regressors are held at the
                          headline values, so the parts sum to the headline coefficient.
  term_series.csv         beta_h, h = -4..8, for the lexical variants below (leads as in 06_joint.py)
  term_ri.csv             largest-rise randomization p (h=0..8, h=1..8 and the first year h=1..4; both null schemes)
  term_concentration.csv  top-k anchors (by contribution to beta_3) dropped, k = 0..5, and each
                          concept group dropped in turn
  term_matched.csv        measure-matched vocabulary test (codebook/measure_terms.csv, written before
  term_matched_tau.csv    this script was run): stacked anchor x event panel, matched minus unmatched,
                          after (tau 1..8) minus before (tau -4..-1); two nulls
  term_precision.csv      per anchor: passages containing it and the coders' mean P(reform)

Lexical variants (each the quarterly mean per article, as the headline count):
  net            headline: distinct anchors minus distinct retrenchment markers
  silli_family   실리, 경제적실리, 실리주의 only (no markers)
  net_no_silli   net without the 실리 family
  reform_only    anchors only, no markers
  denested       net without anchors that contain another anchor (경제적실리, 실리주의, 번수입지표)
  balanced       each anchor's quarterly article share z-scored, equal-weight mean (anchors only)
  balanced_net   balanced minus the equal-weight mean of the z-scored markers
  balanced_no_silli  balanced without the 실리 family
  no_window      net without anchors seeded from 2001-05 or 2012-16 material (anchor_provenance.csv)
  no_measure_name  net without anchors that name a measure
  no_window_or_name  both dropped

    uv run --no-project --with pandas --with pyarrow --with numpy --with scipy --with statsmodels \
        python code/03_timeseries/19_word_dependence.py
"""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
_s = importlib.util.spec_from_file_location("est", ROOT / "code/07_reform_share/03_estimate.py")
E = importlib.util.module_from_spec(_s)
_s.loader.exec_module(E)
_j = importlib.util.spec_from_file_location("joint", ROOT / "code/07_reform_share/06_joint.py")
J = importlib.util.module_from_spec(_j)
_j.loader.exec_module(J)
OUT = ROOT / "outputs/tables"
NQ = len(E.GRID)
H = range(0, 9)
RNG = np.random.default_rng(20261007)
N_MATCH = 2000
SILLI = ["실리", "경제적실리", "실리주의"]


# --------------------------------------------------------------------------- data
def load():
    c = pd.read_parquet(ROOT / "data/corpus/kjyg.parquet", columns=["title", "year_issue", "content"])
    c["id"] = [hashlib.sha1(f"{t}||{y}".encode()).hexdigest()[:16] for t, y in zip(c.title, c.year_issue)]
    c = c.drop_duplicates("id").reset_index(drop=True)
    c["t"] = (c.year_issue.str[:4].astype(int) - 1987) * 4 + c.year_issue.str[5:].astype(int) - 1
    seeds = pd.read_csv(ROOT / "codebook/seed_terms.csv")
    anchors = [E.despace(t) for t in seeds[seeds.role == "anchor"].term_ko]
    groups = dict(zip(anchors, seeds[seeds.role == "anchor"].concept_group))
    markers = [E.despace(t) for t in seeds[(seeds.role == "marker") & (seeds.concept_group == "retrench_marker")].term_ko]
    hay = [E.despace(t) + E.despace(x) for t, x in zip(c.title, c.content.fillna(""))]
    pres = pd.DataFrame({a: [a in h for h in hay] for a in anchors + markers}, dtype=float)
    pres["t"] = c.t.values
    return c, pres, anchors, markers, groups


def quarterly(pres, terms, sign=1.0):
    """Quarterly mean over articles of sign * (number of the terms present)."""
    if not terms:
        return np.zeros(NQ)
    v = sign * pres[terms].sum(axis=1)
    return v.groupby(pres.t).mean().reindex(range(NQ)).to_numpy()


def net(pres, anchors, markers):
    return quarterly(pres, anchors) + quarterly(pres, markers, -1.0)


def balanced(pres, terms):
    Q = pres.groupby("t")[terms].mean().reindex(range(NQ))
    Q = Q.loc[:, Q.std(ddof=1) > 0]
    return ((Q - Q.mean()) / Q.std(ddof=1)).mean(axis=1).to_numpy()


# --------------------------------------------------------------------------- estimation
def path(D, P):
    fwd = [E.lp(D, P, h) for h in H]
    led = [J.lead_t(D, P, k) for k in (1, 2, 3, 4)]
    return fwd, led


def tmax(D, P, lo=0):
    return max(E.lp(D, P, h).tvalues.P for h in range(lo, 9))


def ri(D, draws):
    """Largest-rise randomization p (h=0..8, h=1..8, and the first year h=1..4) under each null scheme."""
    t = np.array([E.lp(D, E.P, h).tvalues.P for h in H])
    out = {}
    for scheme, plist in draws.items():
        d = np.array([[E.lp(D, Pp, h).tvalues.P for h in H] for Pp in plist])
        for lab, lo, hi in (("h=0-8", 0, 9), ("h=1-8", 1, 9), ("h=1-4", 1, 5)):
            o = t[lo:hi].max()
            out[(scheme, lab)] = (o, int(np.arange(9)[lo:hi][t[lo:hi].argmax()]), (1 + (d[:, lo:hi].max(axis=1) >= o).sum()) / (1 + len(d)))
    return out


def fwl_weights(D, P, h):
    """w such that beta_h = sum_t w_t * y_{t+h} on the headline regression sample (y unstandardized/sd)."""
    z = E.std(D)
    df = pd.DataFrame({"yh": pd.Series(z).shift(-h), "P": P, "zl1": pd.Series(z).shift(1),
                       "trend": E.TREND, "kji": E.KJI, "kju": E.KJU}).dropna()
    X = sm.add_constant(df.drop(columns=["yh", "P"]))
    r = df.P - X @ np.linalg.lstsq(X, df.P, rcond=None)[0]
    w = r / (r ** 2).sum()
    return w, np.nanstd(D, ddof=1)                       # beta = sum_t w_t * D_{t+h} / sd (constant drops: sum w = 0)


def decompose(D, parts, P, h, label):
    """Contribution of each additive part of D (dict name -> quarterly series) to beta_h, by quarter."""
    w, sd = fwl_weights(D, P, h)
    m = E.lp(D, P, h)
    rows, tot = [], 0.0
    evq = {t: E.POL[E.POL.t == t].date.str[:7].str.cat(sep=" + ") for t in sorted(set(E.POL.t))}
    for name, s in parts.items():
        y = pd.Series(s).shift(-h).loc[w.index].to_numpy() / sd
        c = w.to_numpy() * y
        tot += c.sum()
        for t, lab in evq.items():
            rows.append({"outcome": label, "h": h, "part": name, "quarter": lab, "contribution": float(c[w.index == t].sum())})
        rows.append({"outcome": label, "h": h, "part": name, "quarter": "all other quarters",
                     "contribution": float(c[~np.isin(w.index, list(evq))].sum())})
    assert abs(tot - m.params.P) < 1e-8, f"decomposition {tot} != beta {m.params.P}"
    return rows


# --------------------------------------------------------------------------- matched test
def matched_stat(Z, events, matched, anchors, tau_pre=(-4, -1), tau_post=(1, 8)):
    """Matched minus unmatched anchors, mean over events of (mean z after - mean z before)."""
    vals = []
    for e, mset in zip(events, matched):
        pre = Z[[e + k for k in range(tau_pre[0], tau_pre[1] + 1) if 0 <= e + k < NQ]].mean(axis=0)
        post = Z[[e + k for k in range(tau_post[0], tau_post[1] + 1) if 0 <= e + k < NQ]].mean(axis=0)
        d = post - pre
        mi = np.isin(anchors, list(mset))
        vals.append(d[mi].mean() - d[~mi].mean())
    return float(np.mean(vals)), vals


def matched_block(pres, anchors):
    mt = pd.read_csv(ROOT / "codebook/measure_terms.csv")
    mt["term"] = mt.term_ko.map(E.despace)
    pol = E.POL.copy()
    pol["key"] = pol.date.str[:10]
    mt = mt.merge(pol[["key", "t"]].rename(columns={"key": "measure_date"}), on="measure_date", how="left")
    assert mt.t.notna().all(), "measure_terms.csv dates do not match policy_timeline.csv"
    assert mt.term.isin(anchors).all(), "measure_terms.csv names a term that is not an anchor"
    by_q = mt.groupby("t").term.apply(set)                   # union of matched terms per event quarter
    rows, tau_rows = [], []
    for variant, excl in (("all anchors", []), ("without the 실리 family", SILLI)):
        an = [a for a in anchors if a not in excl]
        Zq = pres.groupby("t")[an].mean().reindex(range(NQ))
        Zq = Zq.loc[:, Zq.std(ddof=1) > 0]
        an = list(Zq.columns)
        Z = ((Zq - Zq.mean()) / Zq.std(ddof=1)).to_numpy()
        ev = [int(t) for t in by_q.index if by_q[t] - set(excl)]
        ms = [by_q[t] - set(excl) for t in ev]
        obs, per = matched_stat(Z, ev, ms, an)
        # null 1: same-size random term sets for each event
        d1 = [matched_stat(Z, ev, [set(RNG.choice(an, size=len(m), replace=False)) for m in ms], an)[0] for _ in range(N_MATCH)]
        # null 2: the events (with their matched sets) placed in random quarters with a full window
        valid = np.arange(4, NQ - 8)
        d2 = [matched_stat(Z, list(RNG.choice(valid, size=len(ev), replace=False)), ms, an)[0] for _ in range(N_MATCH)]
        pv = lambda d: (1 + (np.array(d) >= obs).sum()) / (1 + len(d))  # noqa: E731
        rows.append({"variant": variant, "event_quarter": "all (mean)", "n_matched": sum(len(m) for m in ms),
                     "did": obs, "p_random_terms": pv(d1), "p_random_quarters": pv(d2), "draws": N_MATCH})
        for t, m, v in zip(ev, ms, per):
            rows.append({"variant": variant, "event_quarter": f"{1987 + t // 4}-{t % 4 + 1}", "n_matched": len(m),
                         "did": v, "p_random_terms": np.nan, "p_random_quarters": np.nan, "draws": np.nan})
        for tau in range(-4, 9):                             # profile: matched minus unmatched at each tau, minus pre mean
            vs = []
            for e, mset in zip(ev, ms):
                mi = np.isin(an, list(mset))
                pre = Z[[e + k for k in range(-4, 0) if 0 <= e + k]].mean(axis=0)
                if 0 <= e + tau < NQ:
                    d = Z[e + tau] - pre
                    vs.append(d[mi].mean() - d[~mi].mean())
            tau_rows.append({"variant": variant, "tau": tau, "matched_minus_unmatched": float(np.mean(vs)), "events": len(vs)})
    return pd.DataFrame(rows), pd.DataFrame(tau_rows)


# --------------------------------------------------------------------------- precision
def precision(anchors):
    ps = pd.read_parquet(ROOT / "data/processed/function/passages.parquet", columns=["passage_id", "id", "text"])
    coders = []
    for k in ("jev", "qwen", "gemma"):
        f = ROOT / f"outputs/reform_share/{k}_passages.parquet"
        if f.exists():
            s = pd.read_parquet(f, columns=["passage_id", "p_reform"]).drop_duplicates("passage_id")
            ps = ps.merge(s.rename(columns={"p_reform": f"p_{k}"}), on="passage_id", how="left")
            coders.append(k)
    txt = [E.despace(x) for x in ps.text]
    rows = []
    for a in anchors + ["(any anchor)", "(any anchor but the 실리 family)"]:
        if a == "(any anchor)":
            has = np.array([any(b in x for b in anchors) for x in txt])
        elif a.startswith("(any anchor but"):
            has = np.array([any(b in x for b in anchors if b not in SILLI) for x in txt])
        else:
            has = np.array([a in x for x in txt])
        r = {"anchor": a, "passages": int(has.sum())}
        for k in coders:
            v = ps.loc[has, f"p_{k}"].dropna()
            r[f"n_{k}"], r[f"mean_p_{k}"], r[f"share_ge05_{k}"] = len(v), v.mean(), (v >= 0.5).mean()
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- main
def main():
    c, pres, anchors, markers, groups = load()
    Q = pd.read_csv(E.RS / "quarterly.csv")
    D0 = net(pres, anchors, markers)
    assert np.allclose(D0, Q.net_density.to_numpy(float), equal_nan=True), "net count does not reproduce quarterly.csv"
    TM = pd.read_csv(E.RS / "timing.csv")
    assert abs(E.lp(D0, E.P, 3).params.P - TM[(TM.series == "net_density") & (TM.h == 3)].beta.iloc[0]) < 1e-9
    print("[words] net count and beta_3 reproduced")

    prov = pd.read_csv(ROOT / "codebook/anchor_provenance.csv")
    prov["term"] = prov.term_ko.map(E.despace)
    assert set(prov.term) == set(anchors), "anchor_provenance.csv does not list the 40 anchors"
    window = set(prov.term[prov.window_sourced == "yes"])
    names = set(prov.term[prov.names_a_measure == "yes"])
    nested = [b for b in anchors if any(a != b and a in b for a in anchors)]
    rest = [a for a in anchors if a not in SILLI]
    V = {"net": D0,
         "silli_family": quarterly(pres, SILLI),
         "net_no_silli": net(pres, rest, markers),
         "reform_only": quarterly(pres, anchors),
         "denested": net(pres, [a for a in anchors if a not in nested], markers),
         "balanced": balanced(pres, anchors),
         "balanced_net": balanced(pres, anchors) - balanced(pres, markers),
         "balanced_no_silli": balanced(pres, rest),
         "no_window": net(pres, [a for a in anchors if a not in window], markers),
         "no_measure_name": net(pres, [a for a in anchors if a not in names], markers),
         "no_window_or_name": net(pres, [a for a in anchors if a not in window | names], markers)}

    # ---- decomposition ----
    fam = {"실리 family": quarterly(pres, SILLI)}
    for g in sorted(set(groups.values())):
        fam[f"group: {g}"] = quarterly(pres, [a for a in rest if groups[a] == g])
    fam["retrenchment markers"] = quarterly(pres, markers, -1.0)
    dec = decompose(D0, fam, E.P, 3, "count") + decompose(D0, fam, E.P, 5, "count")
    mean3 = np.mean([E.std(Q[f"share_{k}"].to_numpy(float)) for k in ("jev", "qwen", "gemma")], axis=0)
    dec += decompose(mean3, {"mean share": mean3}, E.P, 5, "mean share")
    dec += decompose(mean3, {"mean share": mean3}, E.P, 3, "mean share")
    per_anchor = decompose(D0, {a: quarterly(pres, [a]) for a in anchors} | {"markers": quarterly(pres, markers, -1.0)}, E.P, 3, "count")
    pa = pd.DataFrame(per_anchor).groupby("part").contribution.sum().sort_values(ascending=False)
    pd.DataFrame(dec).to_csv(OUT / "term_decomposition.csv", index=False)
    print("[words] beta_3 by family:\n", pd.DataFrame(dec).query("outcome=='count' and h==3").groupby("part").contribution.sum().round(3))

    # ---- concentration ----
    conc = {}
    top = [a for a in pa.index if a != "markers"]
    for k in range(0, 6):
        conc[f"drop top {k}: " + ", ".join(top[:k])] = net(pres, [a for a in anchors if a not in top[:k]], markers)
    for g in sorted(set(groups.values())):
        conc[f"drop group {g}"] = net(pres, [a for a in anchors if groups[a] != g], markers)

    # ---- paths and randomization ----
    draws = {"random placement": E.placements(), "circular shift": [np.roll(E.P, s) for s in range(1, NQ)]}
    srows, rrows, crows = [], [], []
    for name, D in V.items():
        fwd, led = path(D, E.P)
        for h, m in zip(H, fwd):
            srows.append({"series": name, "h": h, "beta": m.params.P, "se": m.bse.P, "t": m.tvalues.P, "p": m.pvalues.P})
        for k, m in zip((1, 2, 3, 4), led):
            srows.append({"series": name, "h": -k, "beta": m.params.P, "se": m.bse.P, "t": m.tvalues.P, "p": m.pvalues.P})
        for (scheme, lab), (o, hh, p) in ri(D, draws).items():
            rrows.append({"series": name, "scheme": scheme, "window": lab, "max_t": o, "at_h": hh, "p": p})
        print(f"[words] {name}: done")
    for name, D in conc.items():
        r = ri(D, {"random placement": draws["random placement"]})
        m3, m5 = E.lp(D, E.P, 3), E.lp(D, E.P, 5)
        o, hh, p = r[("random placement", "h=0-8")]
        crows.append({"variant": name, "beta_3": m3.params.P, "p_3": m3.pvalues.P, "beta_5": m5.params.P,
                      "p_5": m5.pvalues.P, "max_t": o, "at_h": hh, "p_all_horizon": p,
                      "p_first_year": r[("random placement", "h=1-4")][2]})
    S = pd.DataFrame(srows).sort_values(["series", "h"])
    R = pd.DataFrame(rrows)
    S.to_csv(OUT / "term_series.csv", index=False)
    R.to_csv(OUT / "term_ri.csv", index=False)
    pd.DataFrame(crows).to_csv(OUT / "term_concentration.csv", index=False)

    # ---- matched vocabulary ----
    M, MT = matched_block(pres, anchors)
    M.to_csv(OUT / "term_matched.csv", index=False)
    MT.to_csv(OUT / "term_matched_tau.csv", index=False)

    # ---- precision ----
    P = precision(anchors)
    P.to_csv(OUT / "term_precision.csv", index=False)

    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format, "display.max_rows", 200):
        print(R.to_string(index=False))
        print(pd.DataFrame(crows).to_string(index=False))
        print(M.to_string(index=False))
    print("[words] wrote outputs/tables/term_*.csv")


if __name__ == "__main__":
    main()
