# -*- coding: utf-8 -*-
"""Stage 7 / 07 -- event and window dependence of the timing results (post hoc, 2026-10-07).

Written after the 2026-10-07 pre-submission review. It adds outputs and changes no committed one:
joint.csv, horizons.csv and timing.csv are reproduced (asserted) and left as they are.

Uses 03_estimate.py's policy series, estimator and controls, its 1,000 random placements (the draws
behind timing.csv and joint.csv) extended by 9,000 more from the same generator, and the 135
circular shifts. p = (1 + #draws >= observed) / (1 + draws); Monte Carlo SE sqrt(p(1-p)/draws).

Writes outputs/reform_share/:
  dep_ri.csv         largest-rise randomization p for every series: windows h=0-8, h=1-8 and h=1-4; random
                     placement with 1,000 and 10,000 draws, and circular shifts
  dep_joint.csv      the joint test (06_joint.py) on 1,000 / 10,000 draws and shifts, and its
                     sensitivity: after-window h=0-8; before-window k=1-8; before floored at 0;
                     coefficient scale in place of t; the mean of Jev and Qwen only
  dep_jackknife.csv  each event quarter removed from the policy series in turn (every measure dated
                     to it): count beta_3, share beta_5, all-horizon p for the count and the mean
                     share, and the joint test, on 1,000 fresh placements of the remaining values
  dep_variants.csv   quarterly median and 10%-trimmed mean of the article shares, and the pairwise
                     scores: beta_h, h=0..8
  dep_articles.csv   articles in each issue five quarters after an event quarter

    uv run --no-project --with pandas --with pyarrow --with numpy --with scipy --with statsmodels --with matplotlib \
        python code/07_reform_share/07_dependence.py
"""
import importlib.util
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import trim_mean

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("est", HERE / "03_estimate.py")
E = importlib.util.module_from_spec(_s)
_s.loader.exec_module(E)
_j = importlib.util.spec_from_file_location("joint", HERE / "06_joint.py")
J = importlib.util.module_from_spec(_j)
_j.loader.exec_module(J)
ROOT, RS = E.ROOT, E.RS
NQ = len(E.GRID)
CODERS = ("jev", "qwen", "gemma")
LEADS = 8
RNG = np.random.default_rng(20261007)
SERIES = {}


def fit_paths(P, names=None):
    """Forward t and beta (h=0..8) and lead t and beta (k=1..8) for each series."""
    out = {}
    for name in names or SERIES:
        D = SERIES[name]
        f = [E.lp(D, P, h) for h in range(9)]
        l_ = [J.lead_t(D, P, k) for k in range(1, LEADS + 1)]
        out[name] = (np.array([m.tvalues.P for m in f]), np.array([m.params.P for m in f]),
                     np.array([m.tvalues.P for m in l_]), np.array([m.params.P for m in l_]))
    return out


def run(plist, names=None):
    with Pool(20) as pool:
        res = pool.starmap(fit_paths, [(P, names) for P in plist], chunksize=10)
    return {n: tuple(np.array([r[n][i] for r in res]) for i in range(4)) for n in res[0]}


def pval(d, o):
    d = np.asarray(d)
    p = (1 + (d >= o - 1e-12).sum()) / (1 + len(d))
    return p, np.sqrt(p * (1 - p) / len(d))


def joint_stats(fc, lc, fs, ls, lo=1, k=4, floor=False):
    """06_joint.py's statistics on arrays (draws x horizons); lo = first after-horizon, k = leads."""
    rc, rs = fc[..., lo:].max(axis=-1), fs[..., lo:].max(axis=-1)
    bc, bs = lc[..., :k].max(axis=-1), ls[..., :k].max(axis=-1)
    if floor:
        bc, bs = np.maximum(bc, 0), np.maximum(bs, 0)
    return {"J_after": np.minimum(rc, rs), "J_order": np.minimum(rc - bc, rs - bs), "M_count": rc - bc, "M_share": rs - bs}


def placements(obs, n, rng):
    valid = np.arange(1, NQ - 3)
    out = []
    for _ in range(n):
        Pp = np.zeros(NQ)
        Pp[rng.choice(valid, size=len(obs), replace=False)] = rng.permutation(obs)
        out.append(Pp)
    return out


def main():
    Q = pd.read_csv(RS / "quarterly.csv")
    PW = pd.read_csv(ROOT / "outputs/pairwise/quarterly.csv")
    A = pd.read_parquet(RS / "articles.parquet")
    SERIES["count"] = Q.net_density.to_numpy(float)
    for k in CODERS:
        SERIES[f"share_{k}"] = Q[f"share_{k}"].to_numpy(float)
    SERIES["mean3"] = np.mean([E.std(SERIES[f"share_{k}"]) for k in CODERS], axis=0)
    SERIES["mean_jev_qwen"] = np.mean([E.std(SERIES[f"share_{k}"]) for k in ("jev", "qwen")], axis=0)
    for k in ("jev", "qwen"):
        SERIES[f"pairwise_{k}"] = PW[f"theta_{k}"].to_numpy(float)
    for k in CODERS:
        g = A.groupby("t")[f"share_{k}"]
        assert np.allclose(g.mean().reindex(range(NQ)).to_numpy(), SERIES[f"share_{k}"], equal_nan=True), f"share_{k} mean != quarterly.csv"
        SERIES[f"median_{k}"] = g.median().reindex(range(NQ)).to_numpy()
        # dropna: an article without passages has no share, and one NaN would blank the whole quarter
        SERIES[f"trimmed_{k}"] = g.apply(lambda v: trim_mean(v.dropna(), 0.1)).reindex(range(NQ)).to_numpy()

    # ---- reproduce committed numbers ----
    TM = pd.read_csv(RS / "timing.csv")
    for name, col in (("count", "net_density"), ("share_jev", "share_jev")):
        for h in range(9):
            assert abs(E.lp(SERIES[name], E.P, h).params.P - TM[(TM.series == col) & (TM.h == h)].beta.iloc[0]) < 1e-9
    L = pd.read_csv(ROOT / "outputs/pairwise/lp.csv")
    for k in ("jev", "qwen"):
        for h in range(9):
            r = L[(L.series == k) & (L.h == h)]
            if len(r):
                assert abs(E.lp(SERIES[f"pairwise_{k}"], E.P, h).params.P - r.beta.iloc[0]) < 1e-9, f"pairwise {k} h={h}"
    print("[dep] timing.csv and pairwise lp.csv reproduced")

    obs = fit_paths(E.P)
    pl1000 = E.placements()                                  # the committed 1,000 draws
    E.N_PERM = 9000
    pl10000 = pl1000 + E.placements()                        # the next 9,000 from the same generator
    shifts = [np.roll(E.P, s) for s in range(1, NQ)]
    DR = {"random placement (10,000)": run(pl10000), "circular shift": run(shifts)}
    DR["random placement (1,000)"] = {n: tuple(a[:1000] for a in v) for n, v in DR["random placement (10,000)"].items()}

    # ---- single-series all-horizon p ----
    rows = []
    for name in SERIES:
        ft = obs[name][0]
        for scheme, d in DR.items():
            for lab, lo, hi in (("h=0-8", 0, 9), ("h=1-8", 1, 9), ("h=1-4", 1, 5)):
                o = ft[lo:hi].max()
                p, se = pval(d[name][0][:, lo:hi].max(axis=1), o)
                rows.append({"series": name, "scheme": scheme, "window": lab, "max_t": o,
                             "at_h": int(np.arange(9)[lo:hi][ft[lo:hi].argmax()]), "p": p, "mc_se": se, "draws": len(d[name][0])})
    R = pd.DataFrame(rows)
    R.to_csv(RS / "dep_ri.csv", index=False)

    # ---- joint test and its sensitivity ----
    JC = pd.read_csv(RS / "joint.csv")
    jrows = []
    variants = {"committed (after h=1-8, before k=1-4)": dict(lo=1, k=4),
                "after h=0-8": dict(lo=0, k=4),
                "before k=1-8": dict(lo=1, k=8),
                "before floored at 0": dict(lo=1, k=4, floor=True)}
    for share in ("mean3", "share_jev", "share_qwen", "share_gemma", "mean_jev_qwen"):
        for vname, kw in variants.items():
            for scale, i_f, i_l in (("t", 0, 2), ("coefficient", 1, 3)):
                if scale == "coefficient" and not vname.startswith("committed"):
                    continue
                o = joint_stats(obs["count"][i_f], obs["count"][i_l], obs[share][i_f], obs[share][i_l], **kw)
                for scheme, d in DR.items():
                    ds = joint_stats(d["count"][i_f], d["count"][i_l], d[share][i_f], d[share][i_l], **kw)
                    for stat in ("J_order", "J_after", "M_count", "M_share"):
                        p, se = pval(ds[stat], o[stat])
                        jrows.append({"share": share, "variant": vname, "scale": scale, "scheme": scheme, "statistic": stat,
                                      "observed": float(o[stat]), "p": p, "mc_se": se, "draws": len(ds[stat])})
                    jrows.append({"share": share, "variant": vname, "scale": scale, "scheme": scheme, "statistic": "order_freq",
                                  "observed": float(o["J_order"] > 0), "p": float((ds["J_order"] > 0).mean()), "mc_se": np.nan,
                                  "draws": len(ds["J_order"])})
    JD = pd.DataFrame(jrows)
    key = {"mean3": "mean3", "share_jev": "jev", "share_qwen": "qwen", "share_gemma": "gemma"}
    for r in JD[(JD.variant.str.startswith("committed")) & (JD.scale == "t") & JD.share.isin(key)
                & JD.scheme.isin(["random placement (1,000)", "circular shift"]) & (JD.statistic != "order_freq")].itertuples():
        sc = "random placement" if r.scheme.startswith("random") else "circular shift"
        c = JC[(JC.share == key[r.share]) & (JC.scheme == sc) & (JC.statistic == r.statistic)]
        assert abs(c.p.iloc[0] - r.p) < 1e-12 and abs(c.observed.iloc[0] - r.observed) < 1e-9, f"joint.csv not reproduced: {r}"
    print("[dep] joint.csv reproduced")
    JD.to_csv(RS / "dep_joint.csv", index=False)

    # ---- quarter-wise jackknife ----
    krows = []
    for tq in sorted(set(E.POL.t)):
        Pd = E.P.copy()
        Pd[tq] = 0.0
        lab = f"{1987 + tq // 4}-{tq % 4 + 1}"
        names = ["count", "mean3", "share_jev", "share_qwen", "share_gemma"]
        o = fit_paths(Pd, names)
        d = run(placements(Pd[Pd > 0], 1000, RNG), names)
        r = {"dropped_quarter": lab, "measures": " + ".join(E.POL[E.POL.t == tq].date),
             "count_beta3": E.lp(SERIES["count"], Pd, 3).params.P, "count_p3": E.lp(SERIES["count"], Pd, 3).pvalues.P}
        for s in ("mean3", "share_jev", "share_qwen", "share_gemma"):
            m = E.lp(SERIES[s], Pd, 5)
            r[f"{s}_beta5"], r[f"{s}_p5"] = m.params.P, m.pvalues.P
        for s in ("count", "mean3"):
            ft = o[s][0]
            r[f"{s}_max_t"], r[f"{s}_at_h"] = ft.max(), int(ft.argmax())
            r[f"{s}_p_all"] = pval(d[s][0].max(axis=1), ft.max())[0]
            r[f"{s}_p_first_year"] = pval(d[s][0][:, 1:5].max(axis=1), ft[1:5].max())[0]
        oj = joint_stats(o["count"][0], o["count"][2], o["mean3"][0], o["mean3"][2])
        dj = joint_stats(d["count"][0], d["count"][2], d["mean3"][0], d["mean3"][2])
        r["joint_J_order"], r["joint_p"] = float(oj["J_order"]), pval(dj["J_order"], oj["J_order"])[0]
        krows.append(r)
        print(f"[dep] jackknife {lab}: done")
    pd.DataFrame(krows).to_csv(RS / "dep_jackknife.csv", index=False)

    # ---- distribution variants and pairwise, all horizons ----
    vrows = []
    for name in [n for n in SERIES if n.startswith(("median_", "trimmed_", "pairwise_"))]:
        for h in range(9):
            m = E.lp(SERIES[name], E.P, h)
            vrows.append({"series": name, "h": h, "beta": m.params.P, "se": m.bse.P, "p": m.pvalues.P, "n": int(m.nobs)})
    pd.DataFrame(vrows).to_csv(RS / "dep_variants.csv", index=False)
    n_art = A.groupby("t").size()
    pd.DataFrame([{"event_quarter": f"{1987 + t // 4}-{t % 4 + 1}", "issue_at_h5": f"{1987 + (t + 5) // 4}-{(t + 5) % 4 + 1}",
                   "articles": int(n_art.get(t + 5, 0))} for t in sorted(set(E.POL.t))]).to_csv(RS / "dep_articles.csv", index=False)

    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format, "display.max_rows", 400):
        print(R[R.window == "h=0-8"].to_string(index=False))
        print(JD[(JD.share == "mean3") & (JD.statistic == "J_order")].to_string(index=False))
        print(pd.DataFrame(krows).to_string(index=False))
    print("[dep] wrote outputs/reform_share/dep_*.csv")


if __name__ == "__main__":
    main()
