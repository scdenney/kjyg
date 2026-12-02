# -*- coding: utf-8 -*-
"""Stage 7 / 08: the passage share under the later readings of the question, beside the first.

Question v2 (question_v2.json; design note in 00_design.md, "Additions of 2026-11-11") draws the
line where the human coder and the 2026-07-27 lexicon ruling draw it. This script puts the v2
readings (outputs/reform_share/v2/; Qwen3.6 only, because the cluster's vLLM environment cannot load
Gemma 4) through the same construction and the same tests as the first version, with
03_estimate.py's own functions and placements. The third reading (worked examples from the human
coding, assembled by 09_third_reading.py into outputs/reform_share/v3/) goes through the same code:

  quarterly.csv   the quarterly share per coder (article-weighted mean of passage probabilities)
  timing.csv      the forward projection at h=0..8 (coefficient, Newey-West p), and randomization p
                  for the largest rise in the first year (h=1..4) and over two years (h=0..8),
                  under random placement and circular shifts, per coder, for v2 and, beside it,
                  for the same coder's first version
  agreement.csv   v2 against v1 and against the count: passage and quarterly correlations, article
                  Spearman rho with the anchor count, shares of passages at or above 0.5, overlap
  paper/tables/si_share_v2.tex

Run with --check to apply the same code to the first version's three coders and assert that it
reproduces the committed timing.csv and first_year.csv (nothing is written).

    uv run --python 3.12 --no-project --with-requirements requirements.txt python code/07_reform_share/08_second_version.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_s = importlib.util.spec_from_file_location("est", HERE / "03_estimate.py")
E = importlib.util.module_from_spec(_s)
_s.loader.exec_module(E)
V1, V2, V3, TEX = E.RS, E.RS / "v2", E.RS / "v3", ROOT / "paper/tables"
READINGS = {"v2": (V2, "second version"), "v3": (V3, "worked examples")}
NQ = len(E.GRID)
NAMES = {"jev": "Jev", "qwen": "Qwen3.6", "gemma": "Gemma 4", "mean": "Mean of the coders"}
WINDOWS = {"first year": slice(1, 5), "two years": slice(0, 9)}


def load(d: Path, coders) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Passage table with one probability column per coder, and the article table with shares."""
    arts = pd.read_parquet(V1 / "articles.parquet", columns=["id", "t", "era", "rd", "net"])
    p = pd.read_parquet(ROOT / "data/processed/function/passages.parquet", columns=["passage_id", "id"])
    for k in coders:
        s = pd.read_parquet(d / f"{k}_passages.parquet", columns=["passage_id", "p_reform"]).drop_duplicates("passage_id")
        p = p.merge(s.rename(columns={"p_reform": f"p_{k}"}), on="passage_id", how="left", validate="1:1")
        assert p[f"p_{k}"].notna().all(), f"{d / k}: passages without a score"
        arts[f"share_{k}"] = arts.id.map(p.groupby("id")[f"p_{k}"].mean())
    return p, arts


def quarterly(arts: pd.DataFrame, coders) -> dict[str, np.ndarray]:
    S = {k: E.quarterly(arts[f"share_{k}"], arts.t) for k in coders}
    if len(coders) > 1:
        S["mean"] = np.mean([E.std(S[k]) for k in coders], axis=0)
    return S


def tpath(D, P):
    return np.array([E.lp(D, P, h).tvalues.P for h in range(9)])


def timing(S: dict[str, np.ndarray], nulls: dict[str, list]) -> pd.DataFrame:
    rows = []
    for name, D in S.items():
        fits = [E.lp(D, E.P, h) for h in range(9)]
        obs = np.array([m.tvalues.P for m in fits])
        for h, m in enumerate(fits):
            rows.append({"series": name, "stat": "beta", "h": h, "value": m.params.P, "p": m.pvalues.P, "scheme": "Newey-West"})
        for scheme, plist in nulls.items():
            d = np.array([tpath(D, Pp) for Pp in plist])
            for lab, sl in WINDOWS.items():
                o, null = obs[sl].max(), d[:, sl].max(axis=1)
                rows.append({"series": name, "stat": f"largest rise, {lab}", "h": int(np.arange(9)[sl][obs[sl].argmax()]),
                             "value": o, "p": (1 + (null >= o).sum()) / (1 + len(null)), "scheme": scheme})
        print(f"[v2] {name}: done")
    return pd.DataFrame(rows)


def check(nulls) -> None:
    """The same code on the first version must give the committed numbers."""
    coders = ("jev", "qwen", "gemma")
    _, arts = load(V1, coders)
    S = quarterly(arts, coders)
    T = timing(S, {"random placement": nulls["random placement"]})
    TM = pd.read_csv(V1 / "timing.csv")
    for k in coders:
        ref = TM[(TM.series == f"share_{k}") & (TM.h == 3)].beta.iloc[0]
        got = T[(T.series == k) & (T.stat == "beta") & (T.h == 3)].value.iloc[0]
        assert abs(ref - got) < 1e-9, (k, ref, got)
    FY = pd.read_csv(ROOT / "outputs/tables/first_year.csv")
    for lab, win in (("first year", "h=1-4"), ("two years", "h=0-8")):
        ref = FY[(FY.series == "mean share") & (FY.scheme == "random placement") & (FY.window == win)].p.iloc[0]
        got = T[(T.series == "mean") & (T.stat == f"largest rise, {lab}")].p.iloc[0]
        assert abs(ref - got) < 1e-12, (lab, ref, got)
    print("[v2] check passed: the first version's timing.csv and first_year.csv are reproduced")


def agreement(p2, a2, S2, coders, ver: str) -> pd.DataFrame:
    p1, a1 = load(V1, ("jev", "qwen", "gemma"))
    S1 = quarterly(a1, ("jev", "qwen", "gemma"))
    Q = pd.read_csv(V1 / "quarterly.csv")
    count = Q.net_density.to_numpy(float)
    p1["mean_v1"] = p1[["p_jev", "p_qwen", "p_gemma"]].mean(axis=1)
    p2 = p2.merge(p1[["passage_id", "p_jev", "mean_v1"] + [f"p_{k}" for k in coders]], on="passage_id", suffixes=("", "_v1"))
    p2["mean_v2"] = p2[[f"p_{k}" for k in coders]].mean(axis=1)
    rows = []
    add = lambda item, coder, value: rows.append({"item": item, "coder": coder, "value": value})
    for k in coders:
        add("passages at or above 0.5, v1", k, int((p2[f"p_{k}_v1"] >= 0.5).sum()))
        add(f"passages at or above 0.5, {ver}", k, int((p2[f"p_{k}"] >= 0.5).sum()))
        add(f"passage correlation, {ver} with v1", k, p2[f"p_{k}"].corr(p2[f"p_{k}_v1"]))
        add(f"quarterly correlation of the share, {ver} with v1", k, E.corr(S2[k], S1[k]))
        add(f"quarterly correlation of the {ver} share with the count", k, E.corr(S2[k], count))
        add(f"article Spearman rho, {ver} share with the anchor count", k, spearmanr(a2[f"share_{k}"], a2.rd, nan_policy="omit").statistic)
        add("article Spearman rho, v1 share with the anchor count", k, spearmanr(a1[f"share_{k}"], a1.rd, nan_policy="omit").statistic)
    if len(coders) > 1:
        add(f"passage correlation between the two {ver} coders", "both", p2[f"p_{coders[0]}"].corr(p2[f"p_{coders[1]}"]))
    add("reform passages, v1 (mean of three coders at or above 0.5)", "mean", int((p2.mean_v1 >= 0.5).sum()))
    add(f"reform passages, {ver} (at or above 0.5)", "mean", int((p2.mean_v2 >= 0.5).sum()))
    add(f"{ver} reform passages that are also v1 reform passages", "mean", int(((p2.mean_v2 >= 0.5) & (p2.mean_v1 >= 0.5)).sum()))
    return pd.DataFrame(rows)


def table(T: pd.DataFrame, coders) -> None:
    """Each v2 coder beside the same coder's first version."""
    series = list(coders) + (["mean"] if len(coders) > 1 else [])
    cols = [(v, c) for c in series for v in ("v1", *READINGS) if ((T.version == v) & (T.series == c)).any()]
    sel = lambda c: T[(T.version == c[0]) & (T.series == c[1])]
    b = lambda c, h: sel(c)[(sel(c).stat == "beta") & (sel(c).h == h)].iloc[0]
    r = lambda c, lab, scheme: sel(c)[(sel(c).stat == f"largest rise, {lab}") & (sel(c).scheme == scheme)].iloc[0]
    pv = lambda x: "$<$0.001" if x < 0.0005 else f"{x:.3f}"
    head = {"v1": "first version", **{v: lab for v, (_, lab) in READINGS.items()}}
    L = [r"\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}", r"\toprule",
         " & " + " & ".join(head[c[0]].capitalize() if len(series) == 1 else f"{NAMES[c[1]]}, {head[c[0]]}" for c in cols)
         + r" \\", r"\midrule"]
    for h in (3, 5):
        L.append(rf"$\beta_{h}$ & " + " & ".join(f"${b(c, h).value:+.2f}$" for c in cols) + r" \\")
        L.append(r"\quad Newey--West $p$ & " + " & ".join(pv(b(c, h).p) for c in cols) + r" \\")
    for lab in WINDOWS:
        L.append(rf"Largest rise, {lab}: horizon & " + " & ".join(f"$h={int(r(c, lab, 'random placement').h)}$" for c in cols) + r" \\")
        L.append(r"\quad randomization $p$, placement & " + " & ".join(pv(r(c, lab, "random placement").p) for c in cols) + r" \\")
        L.append(r"\quad randomization $p$, shifts & " + " & ".join(pv(r(c, lab, "circular shift").p) for c in cols) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TEX / "si_share_v2.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("[v2] table -> paper/tables/si_share_v2.tex")


def main() -> None:
    nulls = {"random placement": E.placements(),          # first call: the committed 1,000 placements
             "circular shift": [np.roll(E.P, s) for s in range(1, NQ)]}
    if "--check" in sys.argv:
        return check(nulls)
    coders = ("qwen",)                                     # the one coder that answered the later readings
    _, a1 = load(V1, coders)                               # the same coder under the first version, for comparison
    frames = [timing(quarterly(a1, coders), nulls).assign(version="v1")]
    for ver, (d, _) in READINGS.items():
        if not (d / "qwen_passages.parquet").exists():
            continue
        p2, a2 = load(d, coders)
        S2 = quarterly(a2, coders)
        pd.DataFrame({"year": E.GRID.year, "quarter": E.GRID.quarter, **{f"share_{k}": S2[k] for k in coders}}).to_csv(
            d / "quarterly.csv", index=False)
        a2.to_parquet(d / "articles.parquet", index=False)
        frames.append(timing(S2, nulls).assign(version=ver))
        A = agreement(p2, a2, S2, coders, ver)
        A.to_csv(d / "agreement.csv", index=False)
        pd.concat([frames[0], frames[-1]], ignore_index=True).to_csv(d / "timing.csv", index=False)
        with pd.option_context("display.width", 200, "display.max_colwidth", 80, "display.float_format", "{:.3f}".format):
            print(f"--- {ver}"); print(A.to_string(index=False))
    if len(frames) == 1:
        raise SystemExit("no later reading found")
    T = pd.concat(frames, ignore_index=True)
    table(T, coders)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(T[(T.stat != "beta") | T.h.isin([3, 5])].sort_values(["version", "series"]).to_string(index=False))


if __name__ == "__main__":
    main()
