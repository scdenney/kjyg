# -*- coding: utf-8 -*-
"""Stage 9: score the human coding of the reform question against the model coders.

Reads the coder's sheet (default data/human_coding/kjyg_reform_coding_240.xlsx) and key.csv from
01_sample.py. Model coders: the three v1 coders stored in key.csv and, when
outputs/reform_share/v2/ holds them, the coders of question v2 (code/07_reform_share/question_v2.json;
only Qwen3.6 was run).

The sample is stratified (six cells of 40), so every statistic is weighted to the corpus: a coded
passage counts for cell_n / (coded passages in its cell). Writes to outputs/human_validation/:
- agreement.csv  per coder and scope (all, timing window, leader era): the model's reform share at a 0.5 cut and as a mean
                 probability, the human share, precision, recall, Cohen's kappa and AUC, all
                 weighted, plus the unweighted agreement in the sample;
- shares.csv     the human share and each coder's share with stratified-bootstrap 95% intervals,
                 overall and inside and outside the first year after a domestic measure, and the
                 first-year share minus the share in other quarters;
- bands.csv      the human answers by band of the v1 models' reading, with an exact (Clopper-Pearson)
                 upper bound on the yes rate and what each band contributes to the corpus share.

A caution the files carry with them. The clearly-no band is 91% of the corpus and the coder said
yes to none of its sampled passages. The bootstrap gives such a cell no variance, so the interval
on the human share (and on recall) assumes the band holds no reform passage at all. bands.csv gives
the exact bound for the band, shares.csv a row for the human share with that bound added, and
agreement.csv a recall_floor computed at the bound. Precision does not depend on the band.

Scopes: all coded passages; first year and other quarters; the three leader eras; and the answers the
coder marked sure, or sure or fairly sure (he marked 24 answers as guesses, 29 as fairly sure and 126
as sure; a model cannot be asked to reproduce a guess, so the confident answers are scored on their
own as well, weighted by the confident answers in each cell). The coder answered
the first 180 passages of the randomly ordered sheet and skipped one; the other 61 will not be coded
(author decision, 2026-11-11), so the 179 are the human sample.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "human_validation"
SHEET = ROOT / "data" / "human_coding" / "kjyg_reform_coding_240.xlsx"
V2 = ROOT / "outputs" / "reform_share" / "v2"
V3 = ROOT / "outputs" / "reform_share" / "v3"      # worked examples, cross-fitted: out of fold for every coded passage
CELL = ["band", "first_year"]
N_BOOT, SEED = 4000, 20261111


def load(path: Path) -> tuple[pd.DataFrame, list[str]]:
    key = pd.read_csv(OUT / "key.csv")
    coders = ["p_jev", "p_qwen", "p_gemma", "p_mean"]
    v2 = []
    for c in ["qwen", "gemma"]:
        f = V2 / f"{c}_passages.parquet"
        if f.exists():
            s = pd.read_parquet(f, columns=["passage_id", "p_reform"])
            key = key.merge(s.rename(columns={"p_reform": f"p_{c}_v2"}), on="passage_id", how="left")
            assert key[f"p_{c}_v2"].notna().all(), f"{f} lacks scores for some sampled passages"
            v2.append(f"p_{c}_v2")
    coders += v2
    if len(v2) > 1:
        key["p_mean_v2"] = key[v2].mean(axis=1)
        coders.append("p_mean_v2")
    if (V3 / "qwen_passages.parquet").exists():
        s = pd.read_parquet(V3 / "qwen_passages.parquet", columns=["passage_id", "p_reform"])
        key = key.merge(s.rename(columns={"p_reform": "p_qwen_v3"}), on="passage_id", how="left")
        assert key.p_qwen_v3.notna().all()
        coders.append("p_qwen_v3")
    h = pd.read_excel(path, sheet_name="Coding")[["item", "reform", "confidence", "comment"]]
    d = key.merge(h, on="item")
    d = d[d.reform.isin(["Yes", "No"])].copy()
    d["human"] = (d.reform == "Yes").astype(int)
    year = d.year_issue.str[:4].astype(int)
    d["era"] = np.select([year <= 1994, year <= 2011], ["Kim Il-sung", "Kim Jong-il"], "Kim Jong-un")
    print(f"{len(d)} of {len(key)} passages coded")
    return d, coders


def weights(d: pd.DataFrame) -> np.ndarray:
    """Corpus passages each coded passage stands for. A subset that is itself a sample of every
    cell (all coded, a timing window) is weighted by its own cell counts. A
    domain cut across the cells (an era) carries the full sample's weights in w_fixed."""
    if "w_fixed" in d.columns:
        return d.w_fixed.to_numpy(float)
    return (d.cell_n / d.groupby(CELL).item.transform("size")).to_numpy(float)


def wauc(s: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return float("nan")
    ww = w[pos][:, None] * w[neg][None, :]
    gt = s[pos][:, None] > s[neg][None, :]
    eq = s[pos][:, None] == s[neg][None, :]
    return float((ww * (gt + 0.5 * eq)).sum() / ww.sum())


def cp_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """One-sided Clopper-Pearson upper bound on a binomial rate (bisection on the binomial CDF)."""
    if k >= n:
        return 1.0
    cdf = lambda q: sum(math.comb(n, i) * q ** i * (1 - q) ** (n - i) for i in range(k + 1))
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) > alpha else (lo, mid)
    return hi


def bands(d: pd.DataFrame, total: int) -> pd.DataFrame:
    """Human answers by band of the v1 models' reading, with exact upper bounds."""
    rows = []
    for band, g in d.groupby("band"):
        n_corpus = int(g.drop_duplicates(CELL).cell_n.sum())
        k, n = int(g.human.sum()), len(g)
        w = weights(g)
        rate = float(np.average(g.human, weights=w))
        up = cp_upper(k, n)
        rows.append({"band": band, "corpus_passages": n_corpus, "corpus_share": n_corpus / total,
                     "coded": n, "human_yes": k, "yes_rate_weighted": rate, "yes_rate_upper95": up,
                     "points_of_corpus": rate * n_corpus / total,
                     "points_of_corpus_upper95": up * n_corpus / total})
    return pd.DataFrame(rows)


def stats(d: pd.DataFrame, coder: str) -> dict:
    y, s, w = d.human.to_numpy(), d[coder].to_numpy(float), weights(d)
    b = (s >= 0.5).astype(int)
    W = w.sum()
    tp, fp, fn = (w * b * y).sum(), (w * b * (1 - y)).sum(), (w * (1 - b) * y).sum()
    po = (w * (b == y)).sum() / W
    pb, py = (w * b).sum() / W, (w * y).sum() / W
    pe = pb * py + (1 - pb) * (1 - py)
    no = (d.band == "no").to_numpy()             # human yes the clearly-no band could still hide
    hidden = cp_upper(int(y[no].sum()), int(no.sum())) * w[no].sum() if no.any() else 0.0
    return {"n": len(d), "human_share": py, "model_share": pb, "model_mean_p": (w * s).sum() / W,
            "precision": tp / (tp + fp) if tp + fp else np.nan,
            "recall": tp / (tp + fn) if tp + fn else np.nan,
            "recall_floor": tp / (tp + fn + hidden) if tp + fn + hidden else np.nan,
            "kappa": (po - pe) / (1 - pe) if pe < 1 else np.nan, "auc": wauc(s, y, w),
            "agree_unweighted": float((b == y).mean())}


def boot_shares(d: pd.DataFrame, coders: list[str], scope: str) -> list[dict]:
    """Stratified bootstrap of the weighted shares (cut 0.5) and of model minus human."""
    rng = np.random.default_rng(SEED)
    cols = ["human"] + coders
    groups = [g for _, g in d.groupby(CELL)]

    def est(parts: list[pd.DataFrame]) -> np.ndarray:
        x = pd.concat(parts)
        w = weights(x)
        v = [np.average(x.human, weights=w)] + [np.average((x[c] >= 0.5), weights=w) for c in coders]
        return np.array(v)

    point = est(groups)
    draws = np.array([est([g.iloc[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(N_BOOT)])
    rows = []
    for i, c in enumerate(cols):
        lo, hi = np.percentile(draws[:, i], [2.5, 97.5])
        row = {"scope": scope, "n": len(d), "coder": c.removeprefix("p_"), "share": point[i], "lo": lo, "hi": hi}
        if i:
            dlo, dhi = np.percentile(draws[:, i] - draws[:, 0], [2.5, 97.5])
            row |= {"minus_human": point[i] - point[0], "diff_lo": dlo, "diff_hi": dhi}
        rows.append(row)
    return rows


def boot_contrast(d: pd.DataFrame, coders: list[str]) -> list[dict]:
    """First-year share minus the share in other quarters, human and each coder, same bootstrap."""
    rng = np.random.default_rng(SEED + 1)
    cols = ["human"] + coders
    groups = [g for _, g in d.groupby(CELL)]

    def est(parts: list[pd.DataFrame]) -> np.ndarray:
        x = pd.concat(parts)
        w = weights(x)
        fy = x.first_year.to_numpy(bool)
        v = [x.human.to_numpy(float)] + [(x[c] >= 0.5).to_numpy(float) for c in coders]
        return np.array([np.average(a[fy], weights=w[fy]) - np.average(a[~fy], weights=w[~fy]) for a in v])

    point = est(groups)
    draws = np.array([est([g.iloc[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(N_BOOT)])
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return [{"scope": "first year minus other quarters", "n": len(d), "coder": c.removeprefix("p_"),
             "share": point[i], "lo": lo[i], "hi": hi[i]} for i, c in enumerate(cols)]


LABELS = {"jev": "Jev", "qwen": "Qwen3.6", "gemma": "Gemma 4", "mean": "Mean of the three",
          "qwen_v2": "Qwen3.6", "gemma_v2": "Gemma 4", "mean_v2": "Mean of the two", "qwen_v3": "Qwen3.6"}


def write_table(ag: pd.DataFrame, sh: pd.DataFrame, bd: pd.DataFrame, path: Path) -> None:
    """paper/tables/si_human.tex: each coder against the human answers, weighted to the corpus."""
    a = ag[ag.scope == "all"].set_index("coder")
    u = ag[ag.scope == "sure"].set_index("coder")
    s = sh[sh.scope == "all"].set_index("coder")
    c = sh[sh.scope == "first year minus other quarters"].set_index("coder")
    pct = lambda x: f"{100 * x:.1f}"

    def row(k: str) -> str:
        return (f"\\quad {LABELS[k]} & {pct(s.share[k])} & {a.precision[k]:.2f} & {a.recall[k]:.2f} & {a.kappa[k]:.2f} & "
                f"{u.precision[k]:.2f} & {u.recall[k]:.2f} & {u.kappa[k]:.2f} & ${100 * c.share[k]:+.1f}$ \\\\")

    def block(title: str, keys: list[str]) -> list[str]:
        return [r"\midrule", r"\multicolumn{9}{@{}l}{\emph{" + title + r"}} \\"] + [row(k) for k in keys]

    no = bd[bd.band == "no"].iloc[0]
    n_all, n_sure = int(a.n.iloc[0]), int(u.n.iloc[0])
    L = [r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
         rf" & & \multicolumn{{3}}{{c}}{{All {n_all} answers}} & \multicolumn{{3}}{{c}}{{The {n_sure} marked sure}} & First year \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r" & Share (\%) & Precision & Recall & $\kappa$ & Precision & Recall & $\kappa$ & minus other \\", r"\midrule",
         f"Human coder & {pct(s.share['human'])} & & & & & & & ${100 * c.share['human']:+.1f}$ \\\\",
         f"\\quad 95\\% interval & {pct(s.lo['human'])} to {pct(s.hi['human'])} & & & & & & & "
         f"${100 * c.lo['human']:+.1f}$ to ${100 * c.hi['human']:+.1f}$ \\\\"]
    L += block("First version of the question", ["jev", "qwen", "gemma", "mean"])
    second = [k for k in ("qwen_v2", "gemma_v2", "mean_v2") if k in a.index]
    if second:
        L += block("Second version of the question", second)
    if "qwen_v3" in a.index:
        L += block("First version with the human coder's worked examples, out of fold", ["qwen_v3"])
    L += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[score] table -> {path.relative_to(ROOT)}; coded {n_all}, sure {n_sure}; clearly-no band {int(no.human_yes)} of {int(no.coded)}")


def main(path: Path) -> None:
    d, coders = load(path)
    scopes = {"all": d, "first year": d[d.first_year], "other quarters": d[~d.first_year]}
    scopes |= {"sure or fairly sure": d[d.confidence >= 2], "sure": d[d.confidence == 3]}
    w_full = weights(d)                                   # eras cut across the cells: keep the full sample's weights
    for era in ("Kim Il-sung", "Kim Jong-il", "Kim Jong-un"):
        scopes[era] = d[d.era == era].assign(w_fixed=w_full[(d.era == era).to_numpy()])
    ag = pd.DataFrame([{"scope": k, "coder": c.removeprefix("p_"), **stats(g, c)}
                       for k, g in scopes.items() for c in coders])
    sh = pd.DataFrame([r for k, g in scopes.items() for r in boot_shares(g, coders, k)] + boot_contrast(d, coders))
    total = int(d.drop_duplicates(CELL).cell_n.sum())
    bd = bands(d, total)
    no = bd[bd.band == "no"].iloc[0]
    hum = sh[(sh.scope == "all") & (sh.coder == "human")].iloc[0]
    sh = pd.concat([sh, pd.DataFrame([{
        "scope": "all", "n": len(d), "coder": "human, with the bound on the clearly-no band",
        "share": hum.share, "lo": hum.lo, "hi": hum.hi + no.points_of_corpus_upper95}])], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ag.to_csv(OUT / "agreement.csv", index=False)
    sh.to_csv(OUT / "shares.csv", index=False)
    bd.to_csv(OUT / "bands.csv", index=False)
    write_table(ag, sh, bd, ROOT / "paper" / "tables" / "si_human.tex")
    print(bd.round(4).to_string(index=False))
    pd.set_option("display.width", 200)
    print(ag.round(3).to_string(index=False))
    print(sh.round(3).to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else SHEET)
