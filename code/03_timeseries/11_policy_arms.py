# -*- coding: utf-8 -*-
"""Three-way policy-arm asymmetry: which KIND of economic policy does the journal
legitimate? Each policy type is tested against its MATCHED discourse vocabulary via
the same directed h=3 local projection (era FE + trend + lag, HAC):

  (1) domestic marketization reform  -> reform-anchor discourse      (the headline)
  (2) external opening (SEZ/JV/trade) -> opening discourse           (external_flag vocab)
  (3) retrenchment                    -> retrench-marker discourse

Decision (codebook/DECISIONS.md, 2026-06-27): external opening is INCLUDED as a
first-class tested arm (author: "external opening is fair game"), not excluded. The
finding is the asymmetry: the journal elaborates internal marketization specifically;
external opening and re-centralization draw no comparable positive discourse response
(10 in-corpus opening events, 5 retrenchment events).

Matching (2026-09-24): substring, except 라선, which as a bare substring also matches 올라선
("risen to"), 따라선 and 라선 "spiral"; it counts only the place name (라선경제무역지대, 라선시,
라선지구 ...). Articles are deduplicated on sha1(title||year_issue) as in the density series.

Run:  uv run --with pandas --with numpy --with statsmodels --with pyarrow \
        python code/03_timeseries/11_policy_arms.py
"""
import csv, re
from pathlib import Path
import hashlib
import numpy as np, pandas as pd, statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
despace = lambda s: re.sub(r"\s+", "", str(s))


def terms(role, group=None):
    seeds = list(csv.DictReader(open(ROOT / "codebook/seed_terms.csv", encoding="utf-8")))
    out = [despace(r["term_ko"]) for r in seeds if r.get("role") == role and (group is None or r["concept_group"] == group)]
    return [t for t in out if t]


# terms whose bare substring over-matches, counted by an explicit pattern instead
PATTERNS = {"라선": re.compile(r"(?<![올따딸])라선(?:경제무역|시(?!대)|지구|지대|특별시)")}


def hit(term, hay):
    pat = PATTERNS.get(term)
    return bool(pat.search(hay)) if pat else term in hay


def article_density(vocab):
    df = pd.read_parquet(ROOT / "data/corpus/kjyg.parquet", columns=["title", "year_issue", "content"])
    df["id"] = [hashlib.sha1(f"{t}||{y}".encode()).hexdigest()[:16] for t, y in zip(df.title, df.year_issue)]
    df = df.drop_duplicates("id", keep="first")
    df["content"] = df.content.fillna("")
    df["year"] = df.year_issue.str.split("-").str[0].astype(int)
    df["q"] = df.year_issue.str.split("-").str[1].astype(int)
    R = [{"year": r.year, "q": r.q, "v": sum(1 for a in vocab if hit(a, despace(r.title) + despace(r.content)))}
         for r in df.itertuples(index=False)]
    return pd.DataFrame(R).groupby(["year", "q"], as_index=False).v.mean()


def policy_q(arms, direction):
    pol = pd.read_csv(ROOT / "codebook/policy_timeline.csv")
    pol = pol[(pol.arm.isin(arms)) & (pol.direction == direction)].copy()
    n_events = len(pol[pol.date.str[:4].astype(int) >= 1987])
    pol["year"] = pol.date.str[:4].astype(int)
    pol["mm"] = pd.to_numeric(pol.date.str[5:7], errors="coerce").fillna(6).astype(int)
    pol["q"] = (pol.mm - 1) // 3 + 1
    pol["intensity"] = pd.to_numeric(pol.intensity, errors="coerce").fillna(1)
    return pol.groupby(["year", "q"], as_index=False).intensity.sum().rename(columns={"intensity": "P"}), n_events


def lp_h3(disc, polq):
    grid = pd.DataFrame([(y, qq) for y in range(1987, 2021) for qq in (1, 2, 3, 4)], columns=["year", "q"])
    p = grid.merge(disc, on=["year", "q"], how="left").merge(polq, on=["year", "q"], how="left")
    p["P"] = p.P.fillna(0.0)
    p = p.sort_values(["year", "q"]).reset_index(drop=True)
    p["trend"] = np.arange(len(p))
    p["kji"] = ((p.year >= 1995) & (p.year <= 2011)).astype(int)
    p["kju"] = (p.year >= 2012).astype(int)
    d = p["v"]; p["D"] = (d - d.mean()) / (d.std() or 1.0); p["Dlag"] = p["D"].shift(1)
    p["yh"] = p["D"].shift(-3)
    z = p.dropna(subset=["yh", "P", "Dlag", "trend"])
    m = sm.OLS(z["yh"], sm.add_constant(z[["P", "Dlag", "trend", "kji", "kju"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    ci = m.conf_int().loc["P"]
    return round(m.params["P"], 3), round(m.pvalues["P"], 3), round(float(ci[0]), 3), round(float(ci[1]), 3)


def main():
    arms = [
        ("Domestic marketization reform", "reform-anchor vocabulary", ["domestic_reform"], "reform", terms("anchor")),
        ("External opening", "opening vocabulary", ["external_opening"], "reform", terms("external_flag")),
        ("Retrenchment", "retrench-marker vocabulary", ["domestic_reform"], "retrench", terms("marker", "retrench_marker")),
    ]
    rows = []
    for label, disc_name, armset, direction, vocab in arms:
        disc = article_density(vocab)
        polq, n = policy_q(armset, direction)
        b, p, lo, hi = lp_h3(disc, polq)
        rows.append({"policy_arm": label, "discourse": disc_name, "n_events": n,
                     "beta_h3": b, "p_h3": p, "lo": lo, "hi": hi})
    out = pd.DataFrame(rows)
    (ROOT / "outputs/tables").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "outputs/tables/policy_arms.csv", index=False)
    # sensitivity of the opening arm to its vocabulary: drop each opening term in turn
    ext = terms("external_flag")
    polq, _ = policy_q(["external_opening"], "reform")
    loo = []
    for t in ext:
        b, p, lo, hi = lp_h3(article_density([x for x in ext if x != t]), polq)
        loo.append({"dropped_term": t, "beta_h3": b, "p_h3": p, "lo": lo, "hi": hi})
    pd.DataFrame(loo).to_csv(ROOT / "outputs/tables/policy_arms_opening_loo.csv", index=False)
    print(pd.DataFrame(loo).to_string(index=False))
    print(out.to_string(index=False))
    print("\n[policy-arms] wrote outputs/tables/policy_arms.csv")
    forest(out)


def forest(out):
    """Forest plot of the three-arm asymmetry: only domestic marketization reform's 95%
    CI excludes zero. Visualizes the trifurcation."""
    import sys as _sys
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import figstyle  # noqa: E402
    figstyle.apply()  # EB Garamond serif + roc-style minimal theme
    o = out.iloc[::-1].reset_index(drop=True)        # plot top-to-bottom in table order
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ax.axvline(0, color="grey", lw=0.8, zorder=0)
    for i, r in o.iterrows():
        sig = r.lo > 0 or r.hi < 0
        col = "#1a1a1a" if sig else "#9a9a9a"
        ax.plot([r.lo, r.hi], [i, i], color=col, lw=1.6, solid_capstyle="round", zorder=2)
        ax.scatter([r.beta_h3], [i], s=46, color=col, zorder=3,
                   marker=("o" if "marketization" in r.policy_arm else
                           ("^" if "opening" in r.policy_arm else "s")))
        ax.text(r.hi + 0.03, i, f"$\\beta={r.beta_h3:+.2f}$, "
                f"{int(r.n_events)} events", va="center", ha="left", fontsize=8, color=col)
    ax.set_yticks(range(len(o)))
    ax.set_yticklabels([r.policy_arm for _, r in o.iterrows()], fontsize=9)
    ax.set_ylim(-0.6, len(o) - 0.4)
    ax.set_xlim(-0.45, 0.95)
    ax.set_xlabel("Discourse response at $h=3$ (SD per unit of scope), with 95% HAC CI", fontsize=9)
    # title carried by the LaTeX \figcap (house style); no baked-in plot title
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(left=False)
    fig.tight_layout()
    (ROOT / "outputs/figures").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"outputs/figures/07_arms_forest.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("[policy-arms] wrote outputs/figures/07_arms_forest.{pdf,png}")


if __name__ == "__main__":
    main()
