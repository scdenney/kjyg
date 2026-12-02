# -*- coding: utf-8 -*-
"""Stage 7 / 04 -- what the lexical post-measure rise is made of (00_design.md, "Additions").

Post hoc, specified after the Jev share series showed no h=3 rise; labelled as such wherever it
is reported. Uses 03_estimate.py's policy series, estimator and helpers unchanged.

1. events.csv    each event quarter: series at tau+3 minus its era mean (SD units), for the
                 lexical series and each coder's reform share
2. margins.csv   h=3 projection on the extensive and intensive margins of the lexical count and
                 the coder analogues
3. windows.csv   passage level, post-measure windows (tau 1..4) against baseline quarters
                 (outside every [-4, +8] window), within era then averaged over eras:
                 (i) share of passages carrying an anchor, (ii) mean coder P(reform) among them,
                 (iii) share of passages carrying an anchor but judged not reform (P < 0.5);
                 article-cluster bootstrap SEs
4. anchors.csv   per-anchor change in article presence at tau+3 after 2002-3 and 2014-2
Also paper/tables/reform_share_events.tex and reform_share_windows.tex.

    uv run --no-project --with pandas --with pyarrow --with numpy --with scipy --with statsmodels \
        --with matplotlib python code/07_reform_share/04_decompose.py
"""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("est", HERE / "03_estimate.py")
E = importlib.util.module_from_spec(_s)
_s.loader.exec_module(E)
ROOT, RS, TEX = E.ROOT, E.RS, E.TEX
RNG = np.random.default_rng(20260930)
N_BOOT = 300
EVENTS = sorted(set(E.POL.t))
NAMES = {"jev": "Jev", "qwen": "Qwen3.6", "gemma": "Gemma 4"}


def window_status(t):
    d = np.array([t - e for e in EVENTS])
    if ((d >= 1) & (d <= 4)).any():
        return "post"
    if not ((d >= -4) & (d <= 8)).any():
        return "baseline"
    return "other"


def main():
    c = pd.read_parquet(ROOT / "data/corpus/kjyg.parquet", columns=["title", "year_issue", "content"])
    c["id"] = [hashlib.sha1(f"{t}||{y}".encode()).hexdigest()[:16] for t, y in zip(c.title, c.year_issue)]
    c = c.drop_duplicates("id").reset_index(drop=True)
    seeds = pd.read_csv(ROOT / "codebook/seed_terms.csv")
    anchors = [E.despace(t) for t in seeds[seeds.role == "anchor"].term_ko]
    hay = [E.despace(t) + E.despace(x) for t, x in zip(c.title, c.content.fillna(""))]
    c["t"] = (c.year_issue.str[:4].astype(int) - 1987) * 4 + c.year_issue.str[5:].astype(int) - 1
    c["rd"] = [sum(a in h for a in anchors) for h in hay]
    pres = pd.DataFrame({a: [a in h for h in hay] for a in anchors})

    arts = pd.read_parquet(RS / "articles.parquet")
    coders = [k for k in NAMES if f"share_{k}" in arts.columns]
    Q = pd.read_csv(RS / "quarterly.csv")
    ps = pd.read_parquet(ROOT / "data/processed/function/passages.parquet", columns=["passage_id", "id", "text"])
    for k in coders:
        s = pd.read_parquet(RS / f"{k}_passages.parquet", columns=["passage_id", "p_reform"]).drop_duplicates("passage_id")
        ps = ps.merge(s.rename(columns={"p_reform": f"p_{k}"}), on="passage_id", how="left")
    ps["anchor"] = [any(a in E.despace(x) for a in anchors) for x in ps.text]
    ps = ps.merge(arts[["id", "t", "era"]], on="id")
    ps["win"] = ps.t.map(window_status)

    # ---- 1. event by event ----
    series = {"net_density": Q.net_density.to_numpy(), "reform_density": Q.reform_density.to_numpy()}
    series.update({f"share_{k}": Q[f"share_{k}"].to_numpy() for k in coders})
    ev = []
    for t in EVENTS:
        if t + 3 >= len(E.GRID):
            continue
        era = E.ERA[t]
        row = {"event_quarter": f"{int(E.GRID.year[t])}-{int(E.GRID.quarter[t])}",
               "measures": "; ".join(E.POL[E.POL.t == t].date.astype(str))}
        for name, D in series.items():
            z = E.std(D)
            row[name] = z[t + 3] - np.nanmean(z[E.ERA == era])
        ev.append(row)
    EV = pd.DataFrame(ev)
    EV.to_csv(RS / "events.csv", index=False)

    # ---- 2. margins ----
    g = ps.groupby("id")
    marg = [("lexicon", "any anchor (extensive)", (arts.rd >= 1).astype(float)),
            ("lexicon", "anchors among articles with any (intensive)", arts.rd.where(arts.rd >= 1))]
    for k in coders:
        marg += [(k, "any passage P > 0.5 (extensive)", arts.id.map(g[f"p_{k}"].max() > 0.5).astype(float)),
                 (k, "expected reform passages per article", arts.id.map(g[f"p_{k}"].sum()))]
    mg = []
    for who, what, x in marg:
        ok = x.notna()
        m = E.lp(E.quarterly(x[ok], arts.t[ok]), E.P, 3)
        mg.append({"series": who, "margin": what, "beta3": m.params.P, "se": m.bse.P, "p": m.pvalues.P})
    MG = pd.DataFrame(mg)
    MG.to_csv(RS / "margins.csv", index=False)

    # ---- 3. vocabulary in and out of reform discussion ----
    w = ps[ps.win.isin(["post", "baseline"])].copy()

    def stats(d):
        out = {"i_anchor_share": d.anchor.mean()}
        for k in coders:
            a = d[d.anchor]
            out[f"ii_p_among_anchor_{k}"] = a[f"p_{k}"].mean()
            out[f"iii_anchor_not_reform_{k}"] = (d.anchor & (d[f"p_{k}"] < 0.5)).mean()
        return pd.Series(out)

    def diff(d):
        per = []
        for era, de in d.groupby("era"):
            if de.win.nunique() == 2:
                per.append(stats(de[de.win == "post"]) - stats(de[de.win == "baseline"]))
        return pd.concat(per, axis=1).mean(axis=1)

    est = diff(w)
    ids = {grp: w[w.win == grp].id.unique() for grp in ("post", "baseline")}
    by_id = {i: d for i, d in w.groupby("id")}
    boots = []
    for _ in range(N_BOOT):
        smp = pd.concat([by_id[i] for grp in ids for i in RNG.choice(ids[grp], size=len(ids[grp]), replace=True)])
        boots.append(diff(smp))
    B = pd.concat(boots, axis=1)
    base = pd.concat([stats(de[de.win == "baseline"]) for _, de in w.groupby("era")], axis=1).mean(axis=1)
    WN = pd.DataFrame({"baseline": base, "post_minus_baseline": est, "se": B.std(axis=1, ddof=1)})
    WN["n_post_passages"] = int((w.win == "post").sum())
    WN["n_baseline_passages"] = int((w.win == "baseline").sum())
    WN.to_csv(RS / "windows.csv")

    # ---- 4. anchors behind the two large responses ----
    an = []
    for tq in ("2002-3", "2014-2"):
        y, qq = map(int, tq.split("-"))
        t = (y - 1987) * 4 + qq - 1
        era = E.ERA[t]
        at = pres[c.t == t + 3].mean()
        base_era = pres[pd.Series(E.ERA[c.t.clip(0, len(E.GRID) - 1)]) == era].mean()
        dd = (at - base_era).sort_values(ascending=False)
        for a_, v in dd.head(8).items():
            an.append({"event_quarter": tq, "anchor": a_, "presence_tau3": at[a_], "presence_era": base_era[a_], "change": v})
    AN = pd.DataFrame(an)
    AN.to_csv(RS / "anchors.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(EV.round(2).to_string(index=False)); print(MG.round(3).to_string(index=False))
        print(WN.round(4).to_string()); print(AN.round(3).to_string(index=False))
    tables(EV, WN, coders)


def num(v, d=2):
    return "--" if pd.isna(v) else f"{v:+.{d}f}".replace("-", "$-$")


def tables(EV, WN, coders):
    cols = ["net_density", "reform_density"] + [f"share_{k}" for k in coders]
    head = "Event quarter & Net density & Anchors & " + " & ".join(f"{NAMES[k]} share" for k in coders)
    body = "\n".join(f"{r.event_quarter} & " + " & ".join(num(getattr(r, col)) for col in cols) + " \\\\" for r in EV.itertuples())
    (TEX / "reform_share_events.tex").write_text(
        f"\\begin{{tabular}}{{l{'c' * len(cols)}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n",
        encoding="utf-8")
    rows = [("Passages containing an anchor (share)", "i_anchor_share", 3)]
    for k in coders:
        rows += [(f"Mean P(reform) among them, {NAMES[k]}", f"ii_p_among_anchor_{k}", 3),
                 (f"Containing an anchor but judged not reform, {NAMES[k]}", f"iii_anchor_not_reform_{k}", 3)]
    body = "\n".join(f"{lab} & {WN.baseline[key]:.{d}f} & {num(WN.post_minus_baseline[key], d)} ({WN.se[key]:.{d}f}) \\\\" for lab, key, d in rows)
    (TEX / "reform_share_windows.tex").write_text(
        f"\\begin{{tabular}}{{lcc}}\n\\toprule\n & Baseline & After a measure $-$ baseline (SE) \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n",
        encoding="utf-8")
    print("[decompose] tables -> paper/tables/reform_share_{events,windows}.tex")


if __name__ == "__main__":
    main()
