# ==============================================================================
# 14_vocab_split.py -- the reform vocabulary, split by age
#
# WHAT IT DOES
#   Splits the 40 canonical reform anchors into the vocabulary the journal used
#   before 2012 and the vocabulary that enters under Kim Jong-un, then (a) counts
#   the new terms year by year and (b) renders main-text Figure 2: the outcome
#   series with the nine marketizing measures and the estimated-response markers
#   (Panel A), and the same measure split by vocabulary age (Panel B). Panel B is
#   the reconciliation a specialist reader needs: the old market vocabulary eases,
#   the two new enterprise terms arrive after the 2012-14 measures, the level holds.
#
#   The split is data-driven, not hand-picked: an anchor counts as new when it has
#   at least three article occurrences and either first appears in 2012 or later,
#   or has at least 80 percent of its occurrences after 2011. Exactly two qualify:
#   사회주의기업책임관리제 (first 2015) and 우리식경제관리방법 (first 2014).
#
# INPUTS
#   data/corpus/kjyg.parquet                     (immutable corpus)
#   codebook/seed_terms.csv                      (role == "anchor", the canonical 40; revised 2026-07-27)
#   outputs/timeseries/quarterly_series.csv      (the committed outcome series)
#   outputs/tables/policy_events_numbered.csv    (the dated events, from 03_figures.R)
#
# OUTPUTS
#   outputs/tables/vocab_split.csv               one row per year: counts and shares
#   outputs/figures/12_measure_views.{pdf,png}   main-text Figure 2 (one panel, two averages)
#   outputs/figures/13_vocab_split.{pdf,png}     SI: the vocabulary split
#   outputs/figures/14_llm_share.{pdf,png}       SI: the LLM classifier share (descriptive)
#
# HOW TO RUN
#   uv run --with pandas --with pyarrow --with matplotlib python code/03_timeseries/14_vocab_split.py
# ==============================================================================
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import figstyle  # noqa: E402
figstyle.apply()
import matplotlib.pyplot as plt  # noqa: E402

corpus = pd.read_parquet(ROOT / "data/corpus/kjyg.parquet")
# the count's rule (01_classify/04_keyword_baseline.py): one record per (title, issue), terms
# matched on title plus body with whitespace removed
corpus = corpus.drop_duplicates(["title", "year_issue"]).reset_index(drop=True)
corpus["year"] = corpus["year_issue"].str.slice(0, 4).astype(int)
stripped = (corpus["title"].fillna("") + corpus["content"].fillna("")).str.replace(r"\s+", "", regex=True)

seeds = pd.read_csv(ROOT / "codebook/seed_terms.csv")
anchors = seeds.loc[seeds.role == "anchor", "term_ko"].str.replace(r"\s+", "", regex=True).tolist()
assert len(anchors) == 40, f"expected the canonical 40 anchors (2026-07-27 revision), got {len(anchors)}"

pres = pd.DataFrame({a: stripped.str.contains(a, regex=False) for a in anchors})

new_vocab = []
for a in anchors:
    yrs = corpus.loc[pres[a], "year"]
    if len(yrs) >= 3 and (yrs.min() >= 2012 or (yrs >= 2012).mean() >= 0.8):
        new_vocab.append(a)
old_vocab = [a for a in anchors if a not in new_vocab]
print(f"[vocab] new-vocabulary anchors ({len(new_vocab)}): {new_vocab}")

corpus["old_distinct"] = pres[old_vocab].sum(axis=1)
corpus["new_distinct"] = pres[new_vocab].sum(axis=1)

rows = []
for y, idx in corpus.groupby("year").groups.items():
    sub = corpus.loc[idx]
    union = pres.loc[idx, new_vocab].any(axis=1)
    row = {"year": int(y), "n_articles": len(idx)}
    for a in new_vocab:
        row[f"n_{a}"] = int(pres.loc[idx, a].sum())
    row["n_new_vocab"] = int(union.sum())
    row["share_new_vocab"] = round(float(union.mean()), 4)
    row["mean_old_distinct"] = round(float(sub["old_distinct"].mean()), 4)
    row["mean_new_distinct"] = round(float(sub["new_distinct"].mean()), 4)
    rows.append(row)
ydf = pd.DataFrame(rows).sort_values("year")
ydf.to_csv(ROOT / "outputs/tables/vocab_split.csv", index=False)
print("[vocab] wrote outputs/tables/vocab_split.csv")

# ---- figures ---------------------------------------------------------------------
# Main-text Figure 2: the outcome on the common scale (Panel A) and the same series
# standardized within each leadership era (Panel B) -- the view the timing test uses,
# since era terms absorb level differences. SI figures: the vocabulary split and the
# LLM classifier share (descriptive only; the classifier never measures discourse).
q = pd.read_csv(ROOT / "outputs/timeseries/quarterly_series.csv").sort_values("qdate")
mu, sd = q.net_density.mean(), q.net_density.std(ddof=0)
q["z"] = (q.net_density - mu) / sd
q["era"] = np.where(q.year <= 1994, "KIS", np.where(q.year <= 2011, "KJI", "KJU"))
q["z_era"] = q.groupby("era").net_density.transform(lambda v: (v - v.mean()) / v.std(ddof=0))

def roll_wmean(qd, val, w, halfwin=0.55):
    out = np.full(len(qd), np.nan)
    for i in range(len(qd)):
        sel = (np.abs(qd - qd[i]) <= halfwin) & np.isfinite(val) & np.isfinite(w)
        if sel.any():
            out[i] = np.sum(val[sel] * w[sel]) / np.sum(w[sel])
    return out

q["z_roll"] = roll_wmean(q.qdate.to_numpy(), q.z.to_numpy(), q.n_articles.to_numpy())
q["z_era_roll"] = roll_wmean(q.qdate.to_numpy(), q.z_era.to_numpy(), q.n_articles.to_numpy())
q["llm_share"] = q.n_reform / q.n_labelled
q["llm_roll"] = roll_wmean(q.qdate.to_numpy(), q.llm_share.to_numpy(), q.n_labelled.to_numpy())
miss_x = q.loc[~q.observed.astype(bool), "qdate"].to_numpy() if "observed" in q else []

ev = pd.read_csv(ROOT / "outputs/tables/policy_events_numbered.csv")
ev = ev[ev.dir == "Reform"].copy()
ev["yr"] = ev.date.astype(str).str[:4].astype(int)
ev["mm"] = pd.to_numeric(ev.date.astype(str).str[5:7], errors="coerce").fillna(6).astype(int)
ev["qdate"] = ev.yr + (((ev.mm - 1) // 3 + 1) - 0.5) / 4

B_KJI, B_KJU = 1995.0, 2012.0

def backdrop(ax, ymin, ymax):
    ax.axvspan(B_KJI, B_KJU, color="0.85", alpha=0.40, zorder=0)
    for b in (B_KJI, B_KJU):
        ax.axvline(b, color="grey", lw=0.4)
    ax.set_xlim(1986.6, 2021.0)
    ax.set_ylim(ymin, ymax)
    ax.axhline(0, color="#333333", lw=0.6)
    for x in miss_x:
        ax.axvline(x, ls=":", color="0.75", lw=0.8)

def events_layer(ax, tri_y):
    for r in ev.itertuples():
        ax.axvline(r.qdate, color="firebrick", alpha=0.25,
                   lw=0.5 + 0.35 * r.intensity, zorder=1)
        ax.plot([r.qdate + 0.75], [tri_y], marker="^", color="#1a1a1a", ms=5,
                clip_on=False, zorder=4)

fig, ax = plt.subplots(figsize=(9, 4.2))
ax.axvspan(B_KJI, B_KJU, color="0.85", alpha=0.40, zorder=0)
for b in (B_KJI, B_KJU):
    ax.axvline(b, color="grey", lw=0.4)
ax.set_xlim(1986.6, 2021.0)
# Data-driven y-limits (never hardcode): pad the observed one-year-average range so the
# line is never clipped, whatever lexicon revision or re-estimation follows.
_pad = 0.08 * (q.z_roll.max() - q.z_roll.min())
_ymin, _ymax = q.z_roll.min() - _pad, q.z_roll.max() + _pad
ax.set_ylim(_ymin, _ymax)
ax.axhline(0, color="#333333", lw=0.6)
for x in miss_x:
    ax.axvline(x, ls=":", color="0.75", lw=0.8)
for r in ev.itertuples():
    ax.axvline(r.qdate, color="firebrick", alpha=0.25,
               lw=0.5 + 0.35 * r.intensity, zorder=1)
ax.plot(q.qdate, q.z_roll, color="#2e5e5b", lw=1.7, zorder=2,
        label="one-year, article-weighted average")
for lab, xm in [("Kim Il-sung", 1991.0), ("Kim Jong-il", 2008.0), ("Kim Jong-un", 2016.5)]:
    ax.text(xm, _ymax - 0.09 * (_ymax - _ymin), lab, ha="center", fontsize=8.2,
            style="italic", color="#333333")
ax.set_ylabel("Net reform density\n(SD from mean)")
fig.subplots_adjust(left=0.095, right=0.985, top=0.965, bottom=0.09)
for ext in ("pdf", "png"):
    fig.savefig(ROOT / f"outputs/figures/12_measure_views.{ext}", dpi=150)
plt.close(fig)
print("[vocab] wrote outputs/figures/12_measure_views.{pdf,png}")

# SI: the vocabulary split (yearly)
fig, ax = plt.subplots(figsize=(9, 3.6))
backdrop(ax, -0.06, 2.15)
ax.plot(ydf.year, ydf.mean_old_distinct, color="0.45", lw=1.8,
        label="vocabulary in use before 2012")
ax.plot(ydf.year, ydf.mean_new_distinct, color="firebrick", lw=1.8,
        label="vocabulary new in 2014 (two terms)")
ax.set_ylabel("Distinct reform terms\nper article".replace("\\n", "\n"))
ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(ROOT / f"outputs/figures/13_vocab_split.{ext}", dpi=150)
plt.close(fig)
print("[vocab] wrote outputs/figures/13_vocab_split.{pdf,png}")

# SI: the LLM classifier arm's reform-class share (descriptive robustness view)
fig, ax = plt.subplots(figsize=(9, 3.6))
backdrop(ax, -0.02, 0.62)
ax.scatter(q.qdate, q.llm_share, s=6 + 30 * (q.n_labelled / q.n_labelled.max()),
           color="0.55", alpha=0.45, lw=0, zorder=2)
ax.plot(q.qdate, q.llm_roll, color="#5b7f5b", lw=1.6, zorder=3)
ax.set_ylabel("Share of articles\ncoded reform (LLM)".replace("\\n", "\n"))
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(ROOT / f"outputs/figures/14_llm_share.{ext}", dpi=150)
plt.close(fig)
print("[vocab] wrote outputs/figures/14_llm_share.{pdf,png}")
print(q.groupby("era")[["z_era"]].mean().round(3).to_string())
