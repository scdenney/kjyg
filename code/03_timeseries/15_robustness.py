"""Robustness battery for the headline h=3 local projection (added 2026-09-23, corpus-v2 audit).

Every number the SI reports about the headline's robustness is produced here, so none is typed
by hand. The headline spec (identical to 04_legitimation.py's aggregate forward projection):

    z_{t+h} = a + b_h P_t + g z_{t-1} + era FE + d t + e,   HAC (Newey-West) with max(1,h) lags

z = net reform density standardized over 1987-2020; P = scope-weighted reform-direction
domestic-marketization events per quarter (year-only dates default to mid-year, i.e. Q2).

Writes outputs/tables/robust_*.csv:
  robust_horizons.csv    b_h, p for h=0..8 with Holm / Bonferroni / Sidak / BH adjustment
  robust_h6.csv          the h=6 diagnostics (drop 2001-10, P_{t+3} control, cluster split)
  robust_ri.csv          randomization inference: random placement and circular shifts
  robust_spec.csv        coding, dating, controls, SEs, lexicon and corpus-composition variants
  robust_dategrid.csv    the 2014 and 1996 year-only events placed in each quarter
  robust_pretrend.csv    forward spec at negative horizons (pre-trend) and the reverse projection
  robust_anchor_loo.csv  leave-one-anchor-out h=3 coefficients

    uv run --python 3.12 --with pandas --with pyarrow --with numpy --with statsmodels \
        python code/03_timeseries/15_robustness.py
"""

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/tables"
RNG = np.random.default_rng(20260923)
N_PERM = 2000
YEARS = range(1987, 2021)
GRID = pd.DataFrame([(y, q) for y in YEARS for q in (1, 2, 3, 4)], columns=["year", "quarter"])
despace = lambda s: re.sub(r"\s+", "", str(s))  # noqa: E731

# --------------------------------------------------------------------------- discourse series
corpus = pd.read_parquet(ROOT / "data/corpus/kjyg.parquet")
corpus["id"] = [hashlib.sha1(f"{t}||{y}".encode()).hexdigest()[:16] for t, y in zip(corpus.title, corpus.year_issue)]
corpus = corpus.drop_duplicates("id", keep="first").reset_index(drop=True)
corpus["hay"] = [despace(t) + despace(c) for t, c in zip(corpus.title, corpus.content.fillna(""))]
seeds = pd.read_csv(ROOT / "codebook/seed_terms.csv")
ANCHORS = [despace(t) for t in seeds[seeds.role == "anchor"].term_ko]
MARKERS = [despace(t) for t in seeds[(seeds.role == "marker") & (seeds.concept_group == "retrench_marker")].term_ko]


def net_density(anchors=ANCHORS, markers=MARKERS, rows=None):
    """Quarterly mean of (distinct anchors - distinct markers) per article, as 04 + 06 compute it."""
    c = corpus if rows is None else corpus[rows]
    net = [sum(a in h for a in anchors) - sum(m in h for m in markers) for h in c.hay]
    q = pd.DataFrame({"year_issue": c.year_issue.values, "net": net}).groupby("year_issue").net.mean()
    q = q.reset_index()
    q["year"] = q.year_issue.str[:4].astype(int)
    q["quarter"] = q.year_issue.str[5:].astype(int)
    return GRID.merge(q[["year", "quarter", "net"]], how="left").net.to_numpy()


# --------------------------------------------------------------------------- policy series
POL = pd.read_csv(ROOT / "codebook/policy_timeline.csv")
POL = POL[(POL.arm == "domestic_reform") & (POL.direction == "reform")].copy().reset_index(drop=True)
POL["intensity"] = pd.to_numeric(POL.intensity, errors="coerce").fillna(1)
POL["year"] = POL.date.str[:4].astype(int)
POL["month"] = pd.to_numeric(POL.date.str[5:7], errors="coerce")
YEAR_ONLY = POL.index[POL.month.isna()].tolist()           # events dated to the year only


def policy(pol=POL, quarter_override=None, coding="scope"):
    p = pol.copy()
    p["q"] = ((p.month.fillna(6).astype(int) - 1) // 3 + 1)
    for idx, q in (quarter_override or {}).items():
        p.loc[idx, "q"] = q
    p["t"] = (p.year - 1987) * 4 + p.q - 1
    if coding == "scope":
        s = p.groupby("t").intensity.sum()
    elif coding == "count":
        s = p.groupby("t").size()
    else:                                                    # binary: any event in the quarter
        s = p.groupby("t").size().clip(upper=1)
    return s.reindex(range(len(GRID)), fill_value=0).astype(float).to_numpy()


# --------------------------------------------------------------------------- estimator
YEAR = GRID.year.to_numpy()
KJI = ((YEAR >= 1995) & (YEAR <= 2011)).astype(float)
KJU = (YEAR >= 2012).astype(float)
TREND = np.arange(len(GRID), dtype=float)


def lp(D, P, h=3, extra=None, trend=True, era=True, lags=1, se="hac", hac_lags=None, rows=None):
    """Coefficient on P (and the fitted model) for z_{t+h} on P_t with the headline controls."""
    z = (D - np.nanmean(D)) / np.nanstd(D, ddof=1)
    df = pd.DataFrame({"yh": pd.Series(z).shift(-h), "P": P})
    for k in range(1, lags + 1):                            # lag(s) of the OUTCOME's own past:
        df[f"zl{k}"] = pd.Series(z).shift(k + max(0, -h))   # z_{t-1} for h>=0, z_{t-k-1} for h=-k
    if trend:
        df["trend"] = TREND
    if era:
        df["kji"], df["kju"] = KJI, KJU
    for name, v in (extra or {}).items():
        df[name] = v
    if rows is not None:
        df = df[rows]
    df = df.dropna()
    X = sm.add_constant(df.drop(columns="yh"))
    if se == "hac":
        m = sm.OLS(df.yh, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags if hac_lags is not None else max(1, h)})
    elif se == "hc3":
        m = sm.OLS(df.yh, X).fit(cov_type="HC3")
    else:
        m = sm.OLS(df.yh, X).fit()
    return m


def row(label, m, var="P", group=""):
    return {"group": group, "variant": label, "beta": round(float(m.params[var]), 4),
            "se": round(float(m.bse[var]), 4), "p": float(m.pvalues[var]), "n": int(m.nobs)}


D0 = net_density()
qs = pd.read_csv(ROOT / "outputs/timeseries/quarterly_series.csv").sort_values(["year", "quarter"])
assert np.allclose(D0, qs.net_density.to_numpy(), equal_nan=True), "recomputed density != quarterly_series"
P0 = policy()
base = lp(D0, P0)
print(f"[robust] headline h=3 beta={base.params.P:+.4f} p={base.pvalues.P:.2g} n={int(base.nobs)}")

# --------------------------------------------------------------------------- 1. horizons
hz = [lp(D0, P0, h=h) for h in range(0, 9)]
hp = np.array([m.pvalues.P for m in hz])
H = pd.DataFrame({"h": range(0, 9), "beta": [m.params.P for m in hz], "p": hp, "n": [int(m.nobs) for m in hz]})
for meth, col in [("holm", "p_holm"), ("bonferroni", "p_bonferroni"), ("sidak", "p_sidak"), ("fdr_bh", "p_bh")]:
    H[col] = multipletests(hp, method=meth)[1]
win = H.h.between(1, 4)
H["p_bonf_window_1_4"] = np.where(win, np.minimum(1, H.p * win.sum()), np.nan)
H.round(5).to_csv(OUT / "robust_horizons.csv", index=False)

# --------------------------------------------------------------------------- 2. the h=6 diagnostics
i2001 = POL.index[POL.date.str.startswith("2001-10")][0]
P_no2001 = policy(POL.drop(index=i2001))
cluster = POL.year.between(2001, 2003)
P_cl, P_ot = policy(POL[cluster]), policy(POL[~cluster])
rows6 = []
for h in (3, 6):
    rows6.append(row(f"drop 2001-10 (h={h})", lp(D0, P_no2001, h=h), group=f"h{h}"))
    m = lp(D0, P_cl, h=h, extra={"P_other": P_ot})
    rows6.append(row(f"2001-03 cluster (h={h})", m, group=f"h{h}"))
    rows6.append(row(f"other events (h={h})", m, var="P_other", group=f"h{h}"))
    wt = m.t_test("P - P_other = 0")
    rows6.append({"group": f"h{h}", "variant": f"cluster minus other (h={h})",
                  "beta": round(float(wt.effect[0]), 4), "se": round(float(wt.sd[0][0]), 4),
                  "p": float(wt.pvalue), "n": int(m.nobs)})
    rows6.append(row(f"drop the cluster (h={h})", lp(D0, P_ot, h=h), group=f"h{h}"))
rows6.append(row("P_{t+3} control (h=6)", lp(D0, P0, h=6, extra={"P_lead3": pd.Series(P0).shift(-3).to_numpy()}), group="h6"))
D_ref = net_density(markers=[])                              # one-sided arm: reform anchors only
for h in (3, 6, 8):
    rows6.append(row(f"reform-only series (h={h})", lp(D_ref, P0, h=h), group="arm"))
    rows6.append(row(f"reform-only series, drop 2001-10 (h={h})", lp(D_ref, P_no2001, h=h), group="arm"))
pd.DataFrame(rows6).to_csv(OUT / "robust_h6.csv", index=False)

# --------------------------------------------------------------------------- 3. randomization inference
obs = P0[P0 > 0]
valid = np.arange(1, len(GRID) - 3)                          # quarters where z_{t-1} and z_{t+3} exist


def stats(P):
    """beta_3, and the max |t| and max signed t over the response window h=1-4."""
    b3 = lp(D0, P).params.P
    ts = [lp(D0, P, h=h).tvalues.P for h in (1, 2, 3, 4)]
    return b3, max(abs(t) for t in ts), max(ts)


b_obs, mt_obs, ms_obs = stats(P0)
draws = {"random placement": [], "circular shift": []}
for _ in range(N_PERM):
    P = np.zeros(len(GRID))
    P[RNG.choice(valid, size=len(obs), replace=False)] = RNG.permutation(obs)
    draws["random placement"].append(stats(P))
for k in range(1, len(GRID)):
    draws["circular shift"].append(stats(np.roll(P0, k)))
ri = []
for scheme, d in draws.items():
    d = np.array(d); n = len(d)
    pv = lambda hits: (1 + hits.sum()) / (1 + n)  # noqa: E731
    ri += [{"scheme": scheme, "test": "beta_3, two-sided", "stat": b_obs, "p": pv(np.abs(d[:, 0]) >= abs(b_obs)), "draws": n},
           {"scheme": scheme, "test": "beta_3, one-sided (positive)", "stat": b_obs, "p": pv(d[:, 0] >= b_obs), "draws": n},
           {"scheme": scheme, "test": "window max |t| (h=1-4), two-sided", "stat": mt_obs, "p": pv(d[:, 1] >= mt_obs), "draws": n},
           {"scheme": scheme, "test": "window max t (h=1-4), one-sided", "stat": ms_obs, "p": pv(d[:, 2] >= ms_obs), "draws": n}]
ri = pd.DataFrame(ri)
ri.to_csv(OUT / "robust_ri.csv", index=False)
print(ri.to_string(index=False))

# --------------------------------------------------------------------------- 4. specification variants
S = [row("headline (scope-weighted, HAC)", base, group="headline")]
S += [row("policy coded as event count", lp(D0, policy(coding="count")), group="coding"),
      row("policy coded binary (any event)", lp(D0, policy(coding="binary")), group="coding")]
two14 = POL.index[POL.date.str.startswith("2014")].tolist()
dedupe = POL.drop(index=[i for i in two14 if POL.loc[i, "intensity"] < POL.loc[two14, "intensity"].max()])
S += [row("same-quarter events collapsed to max scope", lp(D0, policy(dedupe)), group="coding")]
S += [row("no linear trend", lp(D0, P0, trend=False), group="controls"),
      row("no era fixed effects", lp(D0, P0, era=False), group="controls"),
      row("no lagged discourse", lp(D0, P0, lags=0), group="controls"),
      row("two lags of discourse", lp(D0, P0, lags=2), group="controls"),
      row("HAC with 0 lags", lp(D0, P0, hac_lags=0), group="errors"),
      row("HAC with 6 lags", lp(D0, P0, hac_lags=6), group="errors"),
      row("OLS (classical) standard errors", lp(D0, P0, se="ols"), group="errors"),
      row("HC3 standard errors", lp(D0, P0, se="hc3"), group="errors")]
fam = {"the practical-benefit family (실리, 경제적실리, 실리주의)": [a for a in ANCHORS if "실리" in a]}
for name, drop in fam.items():
    S.append(row(f"drop {name}", lp(net_density([a for a in ANCHORS if a not in drop]), P0), group="lexicon"))
S.append(row("drop practical benefit (실리) only", lp(net_density([a for a in ANCHORS if a != "실리"]), P0), group="lexicon"))
supers = [b for b in ANCHORS if any(a != b and a in b for a in ANCHORS)]   # anchors containing another anchor
S.append(row("de-nested anchors (drop " + ", ".join(supers) + ")", lp(net_density([a for a in ANCHORS if a not in supers]), P0), group="lexicon"))
S.append(row("drop the party-leadership marker (당의 령도)", lp(net_density(markers=[m for m in MARKERS if m != "당의령도"]), P0), group="lexicon"))
src = corpus.source.to_numpy()
S += [row("exclude OCR rows (97)", lp(net_density(rows=src != "ocr_2026_09"), P0), group="corpus"),
      row("exclude all 2026 supplement rows (181)", lp(net_density(rows=~np.isin(src, ["ocr_2026_09"]) & ~corpus.year_issue.isin(["2019-4", "2020-3"]).to_numpy()), P0), group="corpus")]
pd.DataFrame(S).to_csv(OUT / "robust_spec.csv", index=False)

# anchor leave-one-out
loo = [{"anchor": a, **{k: v for k, v in row(a, lp(net_density([b for b in ANCHORS if b != a]), P0)).items() if k in ("beta", "se", "p")}} for a in ANCHORS]
pd.DataFrame(loo).sort_values("beta").to_csv(OUT / "robust_anchor_loo.csv", index=False)

# --------------------------------------------------------------------------- 5. date grid
grid_rows = []
labels = {i: POL.loc[i, "date"] + " " + POL.loc[i, "event_ko"][:12] for i in YEAR_ONLY}
for combo in [(qa, qb) for qa in (1, 2, 3, 4) for qb in (1, 2, 3, 4)] if len(YEAR_ONLY) == 2 else [(q,) for q in (1, 2, 3, 4)]:
    ov = dict(zip(YEAR_ONLY, combo))
    m = lp(D0, policy(quarter_override=ov))
    grid_rows.append({**{f"q_{labels[i]}": q for i, q in ov.items()}, "beta": round(float(m.params.P), 4), "p": float(m.pvalues.P)})
pd.DataFrame(grid_rows).to_csv(OUT / "robust_dategrid.csv", index=False)

# --------------------------------------------------------------------------- 6. pre-trend and reverse
pre = []
for k in (1, 2, 3, 4):                                       # discourse k quarters BEFORE the event
    m = lp(D0, P0, h=-k)
    pre.append({"direction": "pre-trend: z_{t-%d} on P_t" % k, "h": -k, "beta": float(m.params.P), "p": float(m.pvalues.P), "n": int(m.nobs)})
lpl = pd.read_csv(OUT / "lp_legitimation.csv")
rev = lpl[lpl.pair.str.startswith("aggregate: net reform discourse -> policy") | lpl.pair.str.contains("discourse -> policy", regex=False)]
for r in rev.itertuples():
    pre.append({"direction": f"reverse ({r.pair})", "h": int(r.h), "beta": float(r.beta), "p": float(r.p), "n": int(r.n)})
pd.DataFrame(pre).to_csv(OUT / "robust_pretrend.csv", index=False)
print("[robust] wrote outputs/tables/robust_*.csv")

# --------------------------------------------------------------------------- 7. randomization p for each variant (2026-11-18)
# Author request, 2026-11-18: one inference standard. Each variant in the SI's compact sensitivity
# table and each placement of the year-only dates gets the paper's own test: the largest t over the
# first year (h=1-4), with the variant's policy values placed at random (1,000 draws, own seed, so
# sections 1-6 and their draws are untouched). The t uses the variant's own errors (HC3 in that row).
RNG7 = np.random.default_rng(20261118)
N7 = 1000


def first_year_p(D, P, **kw):
    vals = P[P > 0]
    t_obs = max(lp(D, P, h=h, **kw).tvalues.P for h in (1, 2, 3, 4))
    hits = 0
    for _ in range(N7):
        Pp = np.zeros(len(GRID))
        Pp[RNG7.choice(valid, size=len(vals), replace=False)] = RNG7.permutation(vals)
        hits += max(lp(D, Pp, h=h, **kw).tvalues.P for h in (1, 2, 3, 4)) >= t_obs
    return t_obs, (1 + hits) / (1 + N7)


V = [("headline (scope-weighted, HAC)", D0, P0, {}),
     ("policy coded as event count", D0, policy(coding="count"), {}),
     ("policy coded binary (any event)", D0, policy(coding="binary"), {}),
     ("same-quarter events collapsed to max scope", D0, policy(dedupe), {}),
     ("no linear trend", D0, P0, {"trend": False}),
     ("no era fixed effects", D0, P0, {"era": False}),
     ("no lagged discourse", D0, P0, {"lags": 0}),
     ("HC3 standard errors", D0, P0, {"se": "hc3"}),
     ("exclude OCR rows (97)", net_density(rows=src != "ocr_2026_09"), P0, {}),
     ("exclude all 2026 supplement rows (181)", net_density(rows=~np.isin(src, ["ocr_2026_09"]) & ~corpus.year_issue.isin(["2019-4", "2020-3"]).to_numpy()), P0, {})]
spec = pd.DataFrame(S).set_index("variant")
R7 = []
for label, D_, P_, kw in V:
    t_obs, p = first_year_p(D_, P_, **kw)
    b = lp(D_, P_, **kw).params.P
    assert abs(round(float(b), 4) - spec.loc[label, "beta"]) < 1e-9, label
    R7.append({"variant": label, "beta": round(float(b), 4), "max_t_1_4": t_obs, "p_ri_first_year": p, "draws": N7})
    print(f"[robust/ri] {label}: first-year p {p:.3f}")
pd.DataFrame(R7).to_csv(OUT / "robust_spec_ri.csv", index=False)
G7 = []
for combo in [(qa, qb) for qa in (1, 2, 3, 4) for qb in (1, 2, 3, 4)] if len(YEAR_ONLY) == 2 else [(q,) for q in (1, 2, 3, 4)]:
    ov = dict(zip(YEAR_ONLY, combo))
    Pg = policy(quarter_override=ov)
    t_obs, p = first_year_p(D0, Pg)
    G7.append({**{f"q_{labels[i]}": q for i, q in ov.items()}, "beta": round(float(lp(D0, Pg).params.P), 4), "max_t_1_4": t_obs, "p_ri_first_year": p, "draws": N7})
pd.DataFrame(G7).to_csv(OUT / "robust_dategrid_ri.csv", index=False)
print("[robust] wrote outputs/tables/robust_spec_ri.csv and robust_dategrid_ri.csv")
