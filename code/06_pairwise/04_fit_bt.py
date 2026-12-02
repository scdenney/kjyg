# -*- coding: utf-8 -*-
"""Stage 6 / 04 -- Bradley-Terry scores from the pairwise judgments, and the scale diagnostics.

Model: logit P(article shown first wins) = theta_first - theta_second, one observation per
(pair, order) response with a soft outcome y in [0, 1]. Ridge penalty lambda * |theta|^2 / 2,
lambda chosen by Laplace marginal likelihood over 2^-8..2^8; standard errors from the inverse
penalized Hessian. This is a port of fit_bt_fast() in jev-replication-2026/scripts/paper_lib.R
(M. DiGiuseppe), with the grid extended below its 2^-4 floor, which its own audit found binding.
The design matrix is the +1/-1 incidence of the comparisons, so X'WX is a weighted graph
Laplacian and is assembled directly (n = 3,134, dense Cholesky).

Outcomes:
    jev   y = p_first / (p_first + p_second)  (the Choice with its tie mass renormalized away)
    qwen  y = P("1") / (P("1") + P("2"))      (first-token logprobs)
Variants: jev noul (y = Noul P), jev tiehalf (y = p_first + p_equal / 2), jev hard (Choice winner, ties split at random per row, seed
66502, as prep_bt_hard), jev fwd-only / rev-only, and a length term for each coder
(theta_first - theta_second + gamma * (log len_first - log len_second)). Length is constant within
an article, so gamma is identified only through the ridge prior on theta: it is the association of
score with length across articles, not a within-article test of a length preference.

Diagnostics (00_design.md section 3): held-out prediction on the test pairs from a train-only fit
(accuracy with Agresti-Coull CI; ICI against the graded judgment, and textscale's
hard-winner ICI for reference; Brier), cross-coder prediction,
position bias b = mean(p_first,fwd + p_first,rev - 1)/2, flip rate, transitivity of fully observed
triangles, Jev retest, and a budget curve.

Writes outputs/pairwise/bt_scores.parquet   id, coder, variant, theta, se, lam
       outputs/pairwise/bt_diagnostics.csv  coder, metric, value, lo, hi, n
       outputs/pairwise/bt_budget.csv       coder, share, draw, articles, r_article, r_quarter

    uv run --no-project --with pandas --with pyarrow --with numpy --with scipy --with statsmodels \
        python code/06_pairwise/04_fit_bt.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from statsmodels.nonparametric.smoothers_lowess import lowess

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/pairwise"
OUT = ROOT / "outputs/pairwise"
GRID = 2.0 ** np.arange(-8, 9)
BUDGET_SHARES, BUDGET_DRAWS = (0.125, 0.25, 0.5), 5


# --------------------------------------------------------------------------- the estimator
def fit_bt(i1, i2, y, n, lam=None, x=None, tol=1e-8, maxit=100):
    """Ridge BT on soft outcomes. Returns dict(theta, se, lam, gamma, gamma_se)."""
    i1, i2, y = np.asarray(i1), np.asarray(i2), np.asarray(y, float)
    k = n + (x is not None)
    pen = np.full(k, 1.0)
    if x is not None:
        pen[-1] = 1e-8                       # the length coefficient is effectively unpenalized

    def eta_of(th):
        e = th[i1] - th[i2]
        return e + th[-1] * x if x is not None else e

    def hess(w, lam_):
        H = np.zeros((k, k))
        np.add.at(H, (i1, i1), w); np.add.at(H, (i2, i2), w)
        np.add.at(H, (i1, i2), -w); np.add.at(H, (i2, i1), -w)
        if x is not None:
            np.add.at(H[-1], i1, w * x); np.add.at(H[-1], i2, -w * x)
            H[:n, -1] = H[-1, :n]
            H[-1, -1] = np.sum(w * x * x)
        H[np.diag_indices(k)] += lam_ * pen
        return H

    def grad(r, th, lam_):
        g = np.zeros(k)
        np.add.at(g, i1, r); np.add.at(g, i2, -r)
        if x is not None:
            g[-1] = np.sum(r * x)
        return g - lam_ * pen * th

    def newton(lam_):
        th = np.zeros(k)
        for _ in range(maxit):
            p = 1 / (1 + np.exp(-eta_of(th)))
            w = np.maximum(p * (1 - p), 1e-10)
            step = cho_solve(cho_factor(hess(w, lam_)), grad(y - p, th, lam_))
            th += step
            if np.max(np.abs(step)) < tol:
                break
        p = np.clip(1 / (1 + np.exp(-eta_of(th))), 1e-12, 1 - 1e-12)
        ll = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
        H = hess(np.maximum(p * (1 - p), 1e-10), lam_)
        return th, ll, H

    if lam is None:
        best = None
        for lam_ in GRID:
            th, ll, H = newton(lam_)
            c, _ = cho_factor(H)
            logdet = 2 * np.sum(np.log(np.diag(c)))
            score = ll - 0.5 * lam_ * np.sum(pen * th ** 2) + 0.5 * n * np.log(lam_) - 0.5 * logdet
            if best is None or score > best[0]:
                best = (score, lam_)
        lam = best[1]
    th, _, H = newton(lam)
    se = np.sqrt(np.diag(cho_solve(cho_factor(H), np.eye(k))))
    out = {"theta": th[:n], "se": se[:n], "lam": lam, "gamma": np.nan, "gamma_se": np.nan}
    if x is not None:
        out["gamma"], out["gamma_se"] = th[-1], se[-1]
    return out


# --------------------------------------------------------------------------- data
def load():
    arts = pd.read_parquet(DATA / "articles.parquet")
    pairs = pd.read_parquet(DATA / "pairs.parquet")
    idx = {a: i for i, a in enumerate(arts.id)}
    loglen = np.log(arts.text.str.len().to_numpy())
    rows = {}
    j = pd.read_parquet(OUT / "jev_pairs.parquet")
    den = j.p_first + j.p_second
    j["y"] = np.where(den > 0, j.p_first / den.where(den > 0, 1), 0.5)
    rng = np.random.default_rng(66502)
    tie = rng.integers(0, 2, len(j)).astype(float)
    j["y_hard"] = np.select([j.choice == "first", j.choice == "second"], [1.0, 0.0], tie)
    j["y_noul"] = j.noul
    j["y_tiehalf"] = j.p_first + 0.5 * j.p_equal       # the tie mass counted as half a win
    rows["jev"] = j
    qf = OUT / "qwen_pairs.parquet"
    if qf.exists():
        qd = pd.read_parquet(qf)
        qd = qd[~qd.skipped & qd.p1.notna()].copy()
        qd["y"] = qd.p1
        rows["qwen"] = qd
    for d in rows.values():
        d["i1"] = d.id_first.map(idx)
        d["i2"] = d.id_second.map(idx)
        d["x"] = loglen[d.i1] - loglen[d.i2]
        d["y1"] = np.where(d.order == "fwd", d.y, 1 - d.y)      # P(id1 wins), whatever the order
        d["split"] = d.pair_id.map(pairs.set_index("pair_id").split)
    return arts, pairs, rows


def fit(d, n, col="y", **kw):
    return fit_bt(d.i1.to_numpy(), d.i2.to_numpy(), d[col].to_numpy(), n, **kw)


# --------------------------------------------------------------------------- diagnostics
def agresti_coull(k, n, z=1.96):
    nt = n + z ** 2
    pt = (k + z ** 2 / 2) / nt
    h = z * np.sqrt(pt * (1 - pt) / nt)
    return pt - h, pt + h


def heldout(theta, idx, test):
    """Predict each test pair's pooled judgment (mean y1 over the orders asked)."""
    g = test.groupby("pair_id").agg(id1=("id1", "first"), id2=("id2", "first"), y=("y1", "mean"))
    g = g[np.abs(g.y - 0.5) > 1e-9]
    prob = 1 / (1 + np.exp(-(theta[g.id1.map(idx)] - theta[g.id2.map(idx)])))
    won = (g.y > 0.5).to_numpy()
    correct = int(((prob > 0.5) == won).sum())
    lo, hi = agresti_coull(correct, len(g))
    swap = prob < 0.5
    pf = np.where(swap, 1 - prob, prob)

    def ici(res):
        sm = lowess(res, pf, frac=0.3, return_sorted=True)
        grid = np.arange(0.5, 0.995, 0.005)
        grid = grid[(grid >= sm[0, 0]) & (grid <= sm[-1, 0])]
        return float(np.mean(np.abs(np.interp(grid, sm[:, 0], sm[:, 1]) - grid)))
    # textscale smooths hard winners; the judgments here are graded, so the calibration that
    # matters is against the graded judgment itself (ici). The hard version is kept for reference:
    # a prediction that reproduces a 0.7 judgment exactly still "misses" a hard win.
    ici_soft = ici(np.where(swap, 1 - g.y.to_numpy(), g.y.to_numpy()))
    ici_hard = ici(np.where(swap, 1 - won, won).astype(float))
    brier = float(np.mean((prob - g.y.to_numpy()) ** 2))
    return {"acc": correct / len(g), "lo": lo, "hi": hi, "n": len(g), "ici": ici_soft, "ici_hard": ici_hard,
            "brier": brier}


def position(d):
    """Both-order pairs only: bias b, winner flip rate, fwd-rev correlation, first-slot share."""
    w = d[d.rep == 0].pivot_table(index="pair_id", columns="order", values="y").dropna()
    b = (w.fwd + w.rev - 1) / 2
    y1f, y1r = w.fwd, 1 - w.rev
    dec = (np.abs(y1f - .5) > 1e-9) & (np.abs(y1r - .5) > 1e-9)
    flip = ((y1f > .5) != (y1r > .5))[dec]
    return {"bias_b": (b.mean(), b.mean() - 1.96 * b.std() / np.sqrt(len(b)),
                       b.mean() + 1.96 * b.std() / np.sqrt(len(b)), len(b)),
            "flip_rate": (flip.mean(), np.nan, np.nan, int(dec.sum())),
            "r_fwd_rev": (np.corrcoef(y1f, y1r)[0, 1], np.nan, np.nan, len(w)),
            "first_slot_share": ((d[d.rep == 0].y > .5).mean(), np.nan, np.nan, int((d.rep == 0).sum()))}


def transitivity(d):
    """Share of fully observed triangles whose pooled winners are not a 3-cycle."""
    g = d[d.rep == 0].groupby("pair_id").agg(a=("id1", "first"), b=("id2", "first"), y=("y1", "mean"))
    g = g[np.abs(g.y - .5) > 1e-9]
    beats = {}
    nb = {}
    for a, b, y in zip(g.a, g.b, g.y):
        w, l = (a, b) if y > .5 else (b, a)
        beats[(w, l)] = True
        nb.setdefault(a, set()).add(b); nb.setdefault(b, set()).add(a)
    tri = cyc = 0
    for a in nb:
        for b in nb[a]:
            if b <= a:
                continue
            for c in nb[a] & nb[b]:
                if c <= b:
                    continue
                tri += 1
                ab, bc, ca = (a, b) in beats, (b, c) in beats, (c, a) in beats
                cyc += (ab and bc and ca) or (not ab and not bc and not ca)
    return (1 - cyc / tri if tri else np.nan), tri


def retest(d):
    r = d[d.rep == 1].set_index("pair_id").y
    f = d[(d.rep == 0) & (d.order == "fwd")].set_index("pair_id").y.reindex(r.index)
    dec = (np.abs(r - .5) > 1e-9) & (np.abs(f - .5) > 1e-9)
    return ((r > .5) == (f > .5))[dec].mean(), float(np.mean(np.abs(r - f))), float(np.corrcoef(r, f)[0, 1]), len(r)


def quarterly(theta, arts, keep=None):
    s = pd.Series(theta, index=arts.index)
    if keep is not None:
        s = s[keep]
    return s.groupby(arts.t.loc[s.index]).mean().reindex(range(136))


# --------------------------------------------------------------------------- main
def main():
    arts, pairs, rows = load()
    n = len(arts)
    idx = {a: i for i, a in enumerate(arts.id)}
    scores, diag, budget = [], [], []

    def keep(coder, variant, f):
        scores.append(pd.DataFrame({"id": arts.id, "coder": coder, "variant": variant,
                                    "theta": f["theta"], "se": f["se"], "lam": f["lam"]}))
        print(f"[bt] {coder:4s} {variant:9s} lambda {f['lam']:.4g}" +
              (f"  gamma {f['gamma']:+.3f} (se {f['gamma_se']:.3f})" if not np.isnan(f["gamma"]) else ""), flush=True)
        return f

    def dg(coder, metric, value, lo=np.nan, hi=np.nan, nn=np.nan):
        diag.append({"coder": coder, "metric": metric, "value": value, "lo": lo, "hi": hi, "n": nn})

    main_fits, train_fits = {}, {}
    for coder, d in rows.items():
        fitrows = d[d.rep == 0]
        main_fits[coder] = keep(coder, "main", fit(fitrows, n))
        train_fits[coder] = fit(fitrows[fitrows.split == "train"], n)
        lf = keep(coder, "length", fit(fitrows, n, x=fitrows.x.to_numpy()))
        dg(coder, "length_gamma", lf["gamma"], lf["gamma"] - 1.96 * lf["gamma_se"], lf["gamma"] + 1.96 * lf["gamma_se"])
        dg(coder, "r_main_length", np.corrcoef(main_fits[coder]["theta"], lf["theta"])[0, 1])
        dg(coder, "lambda", main_fits[coder]["lam"])
        dg(coder, "observations", len(fitrows))
        if coder == "jev":
            for v, sub, col in [("noul", fitrows, "y_noul"), ("hard", fitrows, "y_hard"), ("tiehalf", fitrows, "y_tiehalf"),
                                ("fwd", fitrows[fitrows.order == "fwd"], "y"), ("rev", fitrows[fitrows.order == "rev"], "y")]:
                f = keep(coder, v, fit(sub, n, col=col))
                dg(coder, f"r_main_{v}", np.corrcoef(main_fits[coder]["theta"], f["theta"])[0, 1])
        pos = position(d if coder == "jev" else d[d.split == "test"])
        for m, (v, lo, hi, nn) in pos.items():
            dg(coder, m, v, lo, hi, nn)
        t, ntri = transitivity(d)
        dg(coder, "transitive_triangles", t, nn=ntri)
        if coder == "jev":
            same, mad, r, nn = retest(d)
            dg(coder, "retest_same_winner", same, nn=nn)
            dg(coder, "retest_mean_abs_diff", mad, nn=nn)
            dg(coder, "retest_r", r, nn=nn)

    for coder, f in train_fits.items():                      # held-out, own and cross-coder
        for judge, d in rows.items():
            h = heldout(f["theta"], idx, d[(d.split == "test") & (d.rep == 0)])
            tag = "heldout" if judge == coder else f"heldout_vs_{judge}"
            dg(coder, f"{tag}_accuracy", h["acc"], h["lo"], h["hi"], h["n"])
            dg(coder, f"{tag}_ici", h["ici"], nn=h["n"])
            dg(coder, f"{tag}_ici_hard", h["ici_hard"], nn=h["n"])
            dg(coder, f"{tag}_brier", h["brier"], nn=h["n"])

    if len(main_fits) == 2:
        tj, tq = main_fits["jev"]["theta"], main_fits["qwen"]["theta"]
        dg("both", "r_jev_qwen_article", np.corrcoef(tj, tq)[0, 1], nn=n)
        dg("both", "r_jev_qwen_quarter", quarterly(tj, arts).corr(quarterly(tq, arts)), nn=136)

    rng = np.random.default_rng(20260930)
    for coder, d in rows.items():
        fitrows = d[d.rep == 0]
        full_q = quarterly(main_fits[coder]["theta"], arts)
        pids = fitrows.pair_id.unique()
        for share in BUDGET_SHARES:
            for draw in range(BUDGET_DRAWS):
                sel = set(rng.choice(pids, size=round(share * len(pids)), replace=False))
                sub = fitrows[fitrows.pair_id.isin(sel)]
                f = fit(sub, n, lam=main_fits[coder]["lam"])
                seen = np.zeros(n, bool); seen[sub.i1] = True; seen[sub.i2] = True
                budget.append({"coder": coder, "share": share, "draw": draw, "articles": int(seen.sum()),
                               "r_article": np.corrcoef(f["theta"][seen], main_fits[coder]["theta"][seen])[0, 1],
                               "r_quarter": quarterly(f["theta"], arts, seen).corr(full_q)})

    B = pd.DataFrame(budget)
    for coder in rows:
        dg(coder, "budget_r_quarter_half", B[(B.coder == coder) & (B.share == 0.5)].r_quarter.mean(), nn=BUDGET_DRAWS)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(scores).to_parquet(OUT / "bt_scores.parquet", index=False)
    D = pd.DataFrame(diag)
    D.to_csv(OUT / "bt_diagnostics.csv", index=False)
    B.to_csv(OUT / "bt_budget.csv", index=False)
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(D.round(4).to_string(index=False))
        print(B.groupby(["coder", "share"])[["articles", "r_article", "r_quarter"]].mean().round(3))


if __name__ == "__main__":
    main()
