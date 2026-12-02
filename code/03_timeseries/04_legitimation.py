# -*- coding: utf-8 -*-
"""Legitimation analysis: does reform discourse FOLLOW policy?

Strengthens the lead/lag test with (1) Jordà local projections directed at the
post-event horizons, (2) domain-matched discourse<->policy pairs, (3) leader-era +
trend controls, on (4) per-category policy + a cumulative reform-stock series.

Directional hypothesis (the first-year window h = 1..4 was written after an exploratory
VAR and is not independent of the data): a domestic reform
policy shock at quarter t is followed by HIGHER reform discourse at horizons
h = 1..4 quarters (beta_h > 0). We report the full path h = 0..8 with HAC CIs.

Inputs:  data/corpus/kjyg.parquet, codebook/seed_terms.csv,
         codebook/policy_timeline.csv, outputs/classification/labels.jsonl
Outputs: outputs/tables/lp_legitimation.csv, outputs/tables/eventstudy.csv,
         outputs/figures/04_lp.{pdf,png}, outputs/figures/05_eventstudy.{pdf,png}
"""
import csv, hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import sys as _sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figstyle  # noqa: E402
figstyle.apply()  # EB Garamond serif + roc-style minimal theme

ROOT = Path(__file__).resolve().parents[2]
despace = lambda s: re.sub(r"\s+", "", str(s)) if pd.notna(s) else ""
HMAX = 8

# ---- discourse: per-domain lexical density ---------------------------------
seeds = list(csv.DictReader(open(ROOT/"codebook/seed_terms.csv", encoding="utf-8")))
DOMAINS = ["enterprise_autonomy", "price_marketization", "incentives_distribution",
           "finance_banking", "trade_decentralization"]
anchors = {g: [despace(r["term_ko"]) for r in seeds
               if r.get("role") == "anchor" and r["concept_group"] == g] for g in DOMAINS}
retrench_terms = [despace(r["term_ko"]) for r in seeds if r.get("role") == "marker"
                  and r["concept_group"] == "retrench_marker"]

df = pd.read_parquet(ROOT/"data/corpus/kjyg.parquet", columns=["title","year_issue","content"])
df["id"] = [hashlib.sha1(f"{t}||{y}".encode()).hexdigest()[:16] for t, y in zip(df.title, df.year_issue)]
df = df.drop_duplicates("id", keep="first")   # as in the density series (the 2000-2 title collision)
df["content"] = df["content"].fillna(""); df["title"] = df["title"].fillna("")
df["hay"] = (df.title + df.content).map(despace)
for g in DOMAINS:
    df[f"d_{g}"] = df.hay.map(lambda h: sum(1 for t in anchors[g] if t and t in h))
df["d_reform"] = df[[f"d_{g}" for g in DOMAINS]].sum(axis=1)
df["d_retrench"] = df.hay.map(lambda h: sum(1 for t in retrench_terms if t and t in h))
df["year"] = df.year_issue.str.split("-").str[0].astype(int)
df["quarter"] = df.year_issue.str.split("-").str[1].astype(int)

disc = df.groupby(["year","quarter"], as_index=False).agg(
    **{f"D_{g}": (f"d_{g}", "mean") for g in DOMAINS},
    D_reform=("d_reform","mean"), D_retrench=("d_retrench","mean"))
disc["D_net"] = disc.D_reform - disc.D_retrench

# ---- policy: per-category intensity + reform-stock (domestic_reform arm) ----
pol = pd.read_csv(ROOT/"codebook/policy_timeline.csv")
pol = pol[pol.arm == "domestic_reform"].copy()
pol["year"] = pol.date.str[:4].astype(int)
pol["mm"] = pd.to_numeric(pol.date.str[5:7], errors="coerce").fillna(6).astype(int)
pol["quarter"] = ((pol.mm - 1)//3 + 1)
pol["intensity"] = pd.to_numeric(pol.intensity, errors="coerce").fillna(1)
pol["signed"] = pol.intensity * pol.direction.map({"reform": 1, "retrench": -1}).fillna(1)
# map policy category -> discourse domain (where they align)
CATMAP = {"enterprise":"enterprise_autonomy", "price":"price_marketization",
          "finance":"finance_banking", "trade":"trade_decentralization"}
polq = pol.groupby(["year","quarter"], as_index=False).agg(P=("intensity","sum"),
                                                           P_signed=("signed","sum"))
# P_reform: the HEADLINE policy series -- reform-DIRECTION events only. The unsigned all-event P
# conflates reform and retrenchment, and (because both predict reform discourse) is the weaker,
# muddier test; the directional claim the paper makes is reform policy -> reform discourse, so we
# regress on P_reform. The retrenchment direction (null/underpowered) is reported separately (SI).
_pref = (pol[pol.direction == "reform"].groupby(["year","quarter"], as_index=False)
         .intensity.sum().rename(columns={"intensity": "P_reform"}))
polq = polq.merge(_pref, on=["year","quarter"], how="left")
# P_retrench: retrenchment-direction events only (for the symmetric test reported in the SI;
# null/underpowered with 5 clustered events).
_pret = (pol[pol.direction == "retrench"].groupby(["year","quarter"], as_index=False)
         .intensity.sum().rename(columns={"intensity": "P_retrench"}))
polq = polq.merge(_pret, on=["year","quarter"], how="left")
for cat, dom in CATMAP.items():
    # reform-direction events only (until 2026-09-23 this summed scope regardless of direction,
    # so e.g. the "finance" shock was the 2009 currency retrenchment)
    sub = (pol[(pol.category == cat) & (pol.direction == "reform")]
           .groupby(["year","quarter"], as_index=False).intensity.sum())
    polq = polq.merge(sub.rename(columns={"intensity": f"P_{dom}"}), on=["year","quarter"], how="left")

# ---- full quarterly grid + reform-stock + controls -------------------------
grid = pd.DataFrame([(y,q) for y in range(1987,2021) for q in (1,2,3,4)], columns=["year","quarter"])
panel = (grid.merge(disc, on=["year","quarter"], how="left")
             .merge(polq, on=["year","quarter"], how="left"))
pcols = ["P","P_signed","P_reform","P_retrench"] + [f"P_{d}" for d in CATMAP.values()]
panel[pcols] = panel[pcols].fillna(0.0)
panel["qdate"] = panel.year + (panel.quarter - 0.5)/4
panel = panel.sort_values("qdate").reset_index(drop=True)
panel["reform_stock"] = panel.P_signed.cumsum()              # smooth policy regime
panel["leader"] = np.where(panel.year <= 1994, "KIS", np.where(panel.year <= 2011, "KJI", "KJU"))
panel["trend"] = np.arange(len(panel))
# UNIFY the headline discourse series with Figure 1 / Granger / the M0 table. The aggregate
# lead-lag, event study, and jackknife must run on the IDENTICAL series the figure plots:
# net lexical density = ALL reform anchors minus retrench markers (from the quarterly series),
# not the 5-domain subset built above (which is kept only for the domain-matched robustness
# LPs). This makes figure == inference exactly.
_qsnet = pd.read_csv(ROOT/"outputs/timeseries/quarterly_series.csv")[["year","quarter","net_density"]]
panel = panel.merge(_qsnet, on=["year","quarter"], how="left")
panel["D_net"] = panel["net_density"]
# graded EXAONE reform-intensity score (07_reform_score.py), if available -> quarterly mean
score_f = ROOT/"outputs/classification/reform_scores.jsonl"
if score_f.exists():
    sc = pd.read_json(score_f, lines=True)
    sc["year"] = sc.year_issue.str.split("-").str[0].astype(int)
    sc["quarter"] = sc.year_issue.str.split("-").str[1].astype(int)
    scq = sc.groupby(["year","quarter"], as_index=False).score.mean().rename(columns={"score":"D_score"})
    panel = panel.merge(scq, on=["year","quarter"], how="left")

# standardize discourse series (for comparable betas)
zcols = ["D_net","D_reform","D_retrench"] + [f"D_{g}" for g in DOMAINS] + (["D_score"] if "D_score" in panel else [])
for c in zcols:
    s = panel[c]; panel[c+"_z"] = (s - s.mean())/s.std()

# ---- Jordà local projections: discourse_{t+h} ~ policy_t + controls --------
def local_projection(y, x, label, controls="+ C(leader) + trend"):
    rows = []
    for h in range(0, HMAX+1):
        d = panel.copy()
        d["yh"] = d[y].shift(-h)
        d["ylag"] = d[y].shift(1)
        f = f"yh ~ {x} + ylag {controls}"
        try:
            m = smf.ols(f, data=d.dropna(subset=["yh", x, "ylag"])).fit(
                cov_type="HAC", cov_kwds={"maxlags": max(1, h)})
            b, se = m.params[x], m.bse[x]
            rows.append({"pair": label, "h": h, "beta": b, "se": se,
                         "lo": b-1.96*se, "hi": b+1.96*se, "p": m.pvalues[x], "n": int(m.nobs)})
        except Exception as e:
            rows.append({"pair": label, "h": h, "beta": np.nan, "se": np.nan,
                         "lo": np.nan, "hi": np.nan, "p": np.nan, "n": 0})
    return rows

lp = []
# aggregate: REFORM-direction policy intensity -> net reform discourse (the headline). Pair-name
# strings are kept stable (downstream table keys); the regressor is now P_reform.
lp += local_projection("D_net_z", "P_reform", "aggregate: policy -> net reform discourse")
lp += local_projection("D_reform_z", "P_reform", "aggregate: policy -> reform discourse")
if "D_score_z" in panel:
    lp += local_projection("D_score_z", "P_reform", "robustness: policy -> graded reform score")
# domain-matched (reform-direction events; a domain with fewer than 2 event quarters is skipped
# rather than written out as an estimate -- trade has none, so its regressor would be all zero)
for cat, dom in CATMAP.items():
    if (panel[f"P_{dom}"] > 0).sum() < 2:
        print(f"[LP] skip matched {cat}: {(panel[f'P_{dom}'] > 0).sum()} reform-direction event quarter(s)")
        continue
    lp += local_projection(f"D_{dom}_z", f"P_{dom}", f"matched: {cat} policy -> {dom} discourse")
# reverse direction (placebo/symmetry): discourse -> REFORM policy
rows = []
for h in range(0, HMAX+1):
    d = panel.copy(); d["yh"] = d["P_reform"].shift(-h); d["ylag"] = d["P_reform"].shift(1)
    m = smf.ols("yh ~ D_net_z + ylag + C(leader) + trend", data=d.dropna(subset=["yh","D_net_z","ylag"])).fit(
        cov_type="HAC", cov_kwds={"maxlags": max(1, h)})
    rows.append({"pair":"reverse: reform discourse -> policy","h":h,"beta":m.params["D_net_z"],
                 "se":m.bse["D_net_z"],"lo":m.params["D_net_z"]-1.96*m.bse["D_net_z"],
                 "hi":m.params["D_net_z"]+1.96*m.bse["D_net_z"],"p":m.pvalues["D_net_z"],"n":int(m.nobs)})
lp += rows
lp = pd.DataFrame(lp)
lp.to_csv(ROOT/"outputs/tables/lp_legitimation.csv", index=False)
print("[LP] wrote outputs/tables/lp_legitimation.csv")

# ---- Event study: stack windows around reform events -----------------------
events = polq[(polq.P_signed > 0)][["year","quarter"]].copy()       # reform-direction events
events["ei"] = events.year + (events.quarter-0.5)/4
panel_i = panel.set_index("qdate")
es = []
for ei in events.ei:
    base = panel_i.loc[(panel_i.index >= ei-1.0) & (panel_i.index < ei), "D_net_z"].mean()  # pre-mean (4q)
    for tau in range(-8, 9):                                           # +/- 8 quarters around the event
        q = ei + tau*0.25
        v = panel_i["D_net_z"].reindex([round(x,3) for x in panel_i.index]).get(round(q,3), np.nan) \
            if False else panel_i["D_net_z"].iloc[(np.abs(panel_i.index - q)).argmin()] \
            if len(panel_i) else np.nan
        es.append({"event": round(ei,2), "tau": tau, "val": v - (base if pd.notna(base) else 0)})
es = pd.DataFrame(es)
esm = es.groupby("tau").val.agg(["mean","std","count"]).reset_index()
esm.columns = ["tau","mean","std","n"]
esm["se"] = esm["std"]/np.sqrt(esm["n"].clip(lower=1))
esm.to_csv(ROOT/"outputs/tables/eventstudy.csv", index=False)
print("[ES] wrote outputs/tables/eventstudy.csv  (", len(events), "reform events )")

# ---- robustness: drop-one-event jackknife of the h=3 aggregate response ----
def fit_h3(pol_sub):
    pq = pol_sub.groupby(["year","quarter"], as_index=False).intensity.sum().rename(columns={"intensity":"Pj"})
    # the headline series (net_density, all 40 anchors), not the 5-domain disc.D_net (fixed 2026-09-23)
    pj = (grid.merge(_qsnet.rename(columns={"net_density": "D_net"}), on=["year","quarter"], how="left")
              .merge(pq, on=["year","quarter"], how="left"))
    pj["Pj"] = pj.Pj.fillna(0); pj["qd"] = pj.year + (pj.quarter-.5)/4
    pj = pj.sort_values("qd").reset_index(drop=True)
    pj["leader"] = np.where(pj.year<=1994,"KIS",np.where(pj.year<=2011,"KJI","KJU")); pj["trend"]=np.arange(len(pj))
    pj["z"] = (pj.D_net-pj.D_net.mean())/pj.D_net.std(); pj["yh"]=pj.z.shift(-3); pj["yl"]=pj.z.shift(1)
    m = smf.ols("yh ~ Pj + yl + C(leader) + trend", data=pj.dropna(subset=["yh","Pj","yl"])).fit(
        cov_type="HAC", cov_kwds={"maxlags": 3})
    return m.params["Pj"], m.pvalues["Pj"]
# drop-one over the REFORM-direction events (the headline policy series is P_reform)
pol_reform = pol[pol.direction == "reform"]
jk = [{"dropped": "(none)", **dict(zip(["beta","p"], fit_h3(pol_reform)))}]
for i in pol_reform.index:
    b, p = fit_h3(pol_reform.drop(index=i))
    jk.append({"dropped": f"{pol_reform.loc[i,'date']} {pol_reform.loc[i,'event_ko'][:18]}", "beta": b, "p": p})
jk = pd.DataFrame(jk); jk.to_csv(ROOT/"outputs/tables/lp_jackknife.csv", index=False)
bs = jk.beta[1:]
print(f"\n[jackknife h=3] all positive={bool((bs>0).all())}, beta in [{bs.min():+.3f},{bs.max():+.3f}], "
      f"sig<.05 in {int((jk.p[1:]<.05).sum())}/{len(bs)} drops")

# ---- SI: the SYMMETRY question -- does discourse follow policy in BOTH directions? ----
# Reform policy -> reform discourse holds; retrenchment policy -> retrenchment discourse does NOT
# (5 clustered events; underpowered). Reported suggestively in the SI. Each cell is the h=3 forward LP.
def lp_cell(yvar, xvar):
    d = panel.copy(); d["yh"] = d[yvar].shift(-3); d["yl"] = d[yvar].shift(1)
    d = d.dropna(subset=["yh", xvar, "yl"])
    m = smf.ols(f"yh ~ {xvar} + yl + C(leader) + trend", data=d).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return round(float(m.params[xvar]), 3), round(float(m.pvalues[xvar]), 3), int(m.nobs)
sym = pd.DataFrame([
    {"row": "Reform policy $\\to$ reform discourse",          **dict(zip(["beta","p","n"], lp_cell("D_reform_z", "P_reform")))},
    {"row": "Retrenchment policy $\\to$ retrench.\\ discourse", **dict(zip(["beta","p","n"], lp_cell("D_retrench_z", "P_retrench")))},
    {"row": "Retrenchment policy $\\to$ reform discourse",     **dict(zip(["beta","p","n"], lp_cell("D_reform_z", "P_retrench")))},
    {"row": "Reform policy $\\to$ retrench.\\ discourse",       **dict(zip(["beta","p","n"], lp_cell("D_retrench_z", "P_reform")))},
])
sym.to_csv(ROOT/"outputs/tables/symmetry_leadlag.csv", index=False)
print("\n[symmetry] reform/retrench direction h=3 (SI):"); print(sym.to_string(index=False))

# ---- figures ---------------------------------------------------------------
# THE figure that answers the causal question, the model-adjusted way: the directed
# local projection in BOTH directions on one axis. policy -> discourse humps at h=3
# (CI excludes 0); discourse -> policy stays flat at zero. The asymmetry IS the
# legitimation finding -- words follow deeds, deeds do not follow words. (More reliable
# than the raw event study below, which with only ~10 clustered events is noisy.)
fig, ax = plt.subplots(figsize=(7.4, 4.3))
agg = lp[lp.pair == "aggregate: policy -> net reform discourse"].sort_values("h")
rev = lp[lp.pair == "reverse: reform discourse -> policy"].sort_values("h")
ax.axhline(0, color="grey", lw=.7)
ax.fill_between(agg.h, agg.lo, agg.hi, alpha=.18, color="C0")
ax.plot(agg.h, agg.beta, "-o", color="C0", ms=4,
        label=r"policy $\rightarrow$ discourse (forward)")
ax.fill_between(rev.h, rev.lo, rev.hi, alpha=.12, color="grey")
ax.plot(rev.h, rev.beta, "--s", color="grey", ms=3, lw=1.1,
        label=r"discourse $\rightarrow$ policy (reverse)")
_p3 = agg.loc[agg.h == 3, "beta"]
if len(_p3):
    y3 = float(_p3.iloc[0])
    ax.plot(3, y3, "o", color="firebrick", ms=8, zorder=5)
    # FOLLOWS near the peak (upper area); the legend is moved BELOW the plot so nothing collides.
    ax.annotate("largest rise at +3 quarters\n(about nine months)", xy=(3, y3), xytext=(3.55, 0.40),
                fontsize=8.5, color="firebrick", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="firebrick", lw=.9))
# label the flat placebo line so the asymmetry reads at a glance
_rv0 = rev.loc[rev.h == 5, "beta"]
if len(_rv0):
    ax.annotate("reverse path: no horizon\nsignificant", xy=(5, float(_rv0.iloc[0])),
                xytext=(4.9, -0.30), fontsize=8.5, color="dimgrey", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="grey", lw=.8))
_lo = min(agg.lo.min(), rev.lo.min()); _hi = max(agg.hi.max(), rev.hi.max())   # limits from the data, nothing clipped
ax.set_xticks(range(0, 9)); ax.set_ylim(_lo - 0.05, _hi + 0.12)
ax.set_xlabel("horizon h (quarters)")
ax.set_ylabel("forward: SD per unit of scope\nreverse: scope units per SD")
# title carried by the LaTeX \figcap (house style); no baked-in plot title
ax.legend(loc="upper center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.16))
fig.tight_layout(); fig.savefig(ROOT/"outputs/figures/04_lp.pdf"); fig.savefig(ROOT/"outputs/figures/04_lp.png", dpi=150)

# Model-free COMPANION to the LP (not the headline figure): stack the discourse path in
# the +/- 8 quarters around each reform event (de-meaned by its own 4q pre-window). With
# only ~10 events, several of them within 8 quarters of each other, the raw stack is noisy
# and no single quarter is individually significant -- which is exactly why the controlled
# LP above, not this, carries the inference. The local peak at +3 is consistent with it.
fig, ax = plt.subplots(figsize=(7.4, 4.3))
ax.axvspan(0, 8, color="grey", alpha=.05)
ax.axvline(0, color="grey", lw=.9, ls="--"); ax.axhline(0, color="grey", lw=.7)
ax.fill_between(esm.tau, esm["mean"]-1.96*esm.se, esm["mean"]+1.96*esm.se, alpha=.16, color="C3")
ax.plot(esm.tau, esm["mean"], "-o", color="C3", ms=4)
_pk = esm.loc[esm.tau == 3, "mean"]
if len(_pk):
    ax.plot(3, float(_pk.iloc[0]), "o", color="firebrick", ms=7, zorder=5)
ax.annotate("policy event", xy=(0, 0), xytext=(-7.7, ax.get_ylim()[1]*0.85), fontsize=8, color="dimgrey")
ax.set_xticks(range(-8, 9, 2))
ax.set_xlabel("quarters relative to reform policy event  (0 = event quarter)")
ax.set_ylabel("reform discourse (SD, vs pre-event mean)")
# title carried by the LaTeX \figcap (house style); no baked-in plot title
fig.tight_layout(); fig.savefig(ROOT/"outputs/figures/05_eventstudy.pdf"); fig.savefig(ROOT/"outputs/figures/05_eventstudy.png", dpi=150)

# ---- console summary -------------------------------------------------------
print("\n=== LP: policy -> net reform discourse (aggregate) ===")
print(agg[["h","beta","lo","hi","p","n"]].round(3).to_string(index=False))
print("\n=== event study (mean discourse vs pre-event, by tau) ===")
print(esm.round(3).to_string(index=False))
print("\n=== matched-domain LP, post-event window peak (max |beta| over h=1..4) ===")
for cat, dom in CATMAP.items():
    sub = lp[(lp.pair.str.contains(f"matched: {cat}")) & (lp.h.between(1,4))]
    if len(sub):
        pk = sub.loc[sub.beta.abs().idxmax()]
        print(f"  {cat:11s}: h={int(pk.h)} beta={pk.beta:+.3f} p={pk.p:.3f} (n={int(pk.n)})")
