# -*- coding: utf-8 -*-
"""SI exhibit: the path of 실리 ("practical benefit"), issue by issue, 1987-2020.

Share of articles whose title+content contains the substring 실리, per issue-quarter;
also 경제적실리 and 실리주의 (both are substrings-of-실리 cases, so they are subsets).
Post hoc, descriptive. Written 2026-10-01 after a pre-submission review found 실리 in
24-41% of articles in every issue 2001-1..2002-2, before the measures it is said to follow.

Outputs: outputs/tables/sili_path.csv, outputs/figures/20_sili_path.{pdf,png}
(copied to paper/figures/). Run:
  uv run --no-project --with pandas --with pyarrow --with numpy --with matplotlib python code/03_timeseries/18_sili_path.py
"""
import hashlib
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import figstyle  # noqa: E402
figstyle.apply()
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

# Same construction as code/07_reform_share/03_estimate.py main(): id hash, drop_duplicates("id"),
# haystack = despace(title) + despace(content). (lines 117-118 and 124 of that file)
despace = lambda s: re.sub(r"\s+", "", str(s))  # noqa: E731
c = pd.read_parquet(ROOT / "data/corpus/kjyg.parquet", columns=["title", "year_issue", "content"])
c["id"] = [hashlib.sha1(f"{t}||{y}".encode()).hexdigest()[:16] for t, y in zip(c.title, c.year_issue)]
c = c.drop_duplicates("id").reset_index(drop=True)
hay = [despace(t) + despace(x) for t, x in zip(c.title, c.content.fillna(""))]
c["year"] = c.year_issue.str[:4].astype(int)
c["quarter"] = c.year_issue.str[5:].astype(int)
c["sili"] = [("실리" in h) for h in hay]
c["jeok"] = [("경제적실리" in h) for h in hay]
c["juui"] = [("실리주의" in h) for h in hay]

grid = pd.DataFrame([(y, q) for y in range(1987, 2021) for q in (1, 2, 3, 4)], columns=["year", "quarter"])
g = c.groupby(["year", "quarter"]).agg(n_articles=("id", "size"), n_sili=("sili", "sum"),
                                         n_gyeongjejeok_sili=("jeok", "sum"),
                                         n_sili_juui=("juui", "sum")).reset_index()
g = grid.merge(g, on=["year", "quarter"], how="left")
assert g.n_articles.notna().all() and len(g) == 136, "a quarter is missing"
g["share_sili"] = g.n_sili / g.n_articles
g["share_gyeongjejeok_sili"] = g.n_gyeongjejeok_sili / g.n_articles
g["share_sili_juui"] = g.n_sili_juui / g.n_articles
g["qdate"] = g.year + (g.quarter - 0.5) / 4
g["year_issue"] = g.year.astype(str) + "-" + g.quarter.astype(str)
out = g[["year_issue", "year", "quarter", "qdate", "n_articles", "n_sili", "share_sili",
         "n_gyeongjejeok_sili", "share_gyeongjejeok_sili", "n_sili_juui", "share_sili_juui"]].copy()
for k in ("share_sili", "share_gyeongjejeok_sili", "share_sili_juui"):
    out[k] = out[k].round(4)
for k in ("n_articles", "n_sili", "n_gyeongjejeok_sili", "n_sili_juui"):
    out[k] = out[k].astype(int)
out.to_csv(ROOT / "outputs/tables/sili_path.csv", index=False)
print("[sili] wrote outputs/tables/sili_path.csv", len(out), "quarters,", int(out.n_articles.sum()), "articles")

# Measure quarters: the nine domestic marketizing measures, as in main-text Figure 2
# (14_vocab_split.py: policy_events_numbered.csv, dir == Reform; quarter from month, year-only -> June)
# which equal codebook/policy_timeline.csv arm == domestic_reform & direction == reform.
P = pd.read_csv(ROOT / "codebook/policy_timeline.csv")
P = P[(P.arm == "domestic_reform") & (P.direction == "reform")].copy()
P["yr"] = P.date.astype(str).str[:4].astype(int)
P["mm"] = pd.to_numeric(P.date.astype(str).str[5:7], errors="coerce").fillna(6).astype(int)
P["qdate"] = P.yr + (((P.mm - 1) // 3 + 1) - 0.5) / 4
P["intensity"] = pd.to_numeric(P.intensity)
P["yq"] = P.yr.astype(str) + "-" + (((P.mm - 1) // 3) + 1).astype(str)
print("[sili] measure quarters:", list(zip(P.date, P.yq, P.intensity)))

B_KJI, B_KJU = 1995.0, 2012.0
fam = [f.name for f in fm.fontManager.ttflist if f.name in ("Noto Sans CJK KR", "Noto Serif CJK KR")]
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.axvspan(B_KJI, B_KJU, color="0.85", alpha=0.40, zorder=0)
for b in (B_KJI, B_KJU):
    ax.axvline(b, color="grey", lw=0.4)
for r in P.itertuples():
    ax.axvline(r.qdate, color="firebrick", alpha=0.25, lw=0.5 + 0.35 * r.intensity, zorder=1)
ax.plot(g.qdate, g.share_sili, color="#B4503F", lw=1.5, zorder=2)
ax.set_xlim(1986.6, 2021.0)
ax.set_ylim(0, max(0.5, g.share_sili.max() * 1.08))
ax.set_ylabel("Share of articles containing 실리")
if fam:
    ax.yaxis.label.set_fontfamily(fam[0])
ax.set_xlabel("Issue-quarter")
fig.subplots_adjust(left=0.08, right=0.985, top=0.97, bottom=0.14)
for ext in ("pdf", "png"):
    fig.savefig(ROOT / f"outputs/figures/20_sili_path.{ext}", dpi=150)
    shutil.copy(ROOT / f"outputs/figures/20_sili_path.{ext}", ROOT / f"paper/figures/20_sili_path.{ext}")
plt.close(fig)
print("[sili] wrote outputs/figures/20_sili_path.{pdf,png} and copied to paper/figures/")

# Era means: quarter-level mean of quarterly shares, and article-pooled share.
era = np.where(g.year <= 1994, "<=1994", np.where(g.year <= 2011, "1995-2011", ">=2012"))
for e in ("<=1994", "1995-2011", ">=2012"):
    m = era == e
    print(f"[sili] era {e}: mean of quarterly shares {g.share_sili[m].mean():.3f}; "
          f"pooled {g.n_sili[m].sum() / g.n_articles[m].sum():.3f}; n={int(g.n_articles[m].sum())}; quarters={m.sum()}")
for lo, hi in ((1999, 2004), (2011, 2016)):
    s = out[(out.year >= lo) & (out.year <= hi)]
    print(s[["year_issue", "n_articles", "n_sili", "share_sili", "n_gyeongjejeok_sili", "n_sili_juui"]].to_string(index=False))
