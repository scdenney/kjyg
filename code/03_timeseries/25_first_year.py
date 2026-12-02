# -*- coding: utf-8 -*-
"""Stage 3 / 25 -- the first-year window and the size of rise random timing produces (post hoc, 2026-10-07).

Written when the authors made the first-year window (h=1..4) the paper's main test (author call,
2026-10-07), with the largest rise over h=0..8 as the stricter check. For the count and the mean of the
three coders' passage shares, on the committed 1,000 random placements (03_estimate.placements()) and
the 135 circular shifts, it reports:
  - the largest Newey--West t over h=1..4 and over h=0..8, and the randomization p of each (one-sided);
  - the 95th percentile of the largest t under each null, i.e. how large a rise random timing alone
    produces in one draw in twenty, against 1.645 for a one-sided normal test at one horizon;
  - the same for the single horizon h=3.
The count's p must reproduce 0.030 (h=1..4) and 0.060 (h=0..8) from outputs/reform_share/horizons.csv.

Writes outputs/tables/first_year.csv, and first_year_null.csv (the count's largest t in each random
placement, h=1..4 and h=0..8; added 2026-10-19 for the histogram in the main-text figure).

    uv run --no-project --with pandas --with pyarrow --with numpy --with scipy --with statsmodels \
        python code/03_timeseries/25_first_year.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
_s = importlib.util.spec_from_file_location("est", ROOT / "code/07_reform_share/03_estimate.py")
E = importlib.util.module_from_spec(_s)
_s.loader.exec_module(E)
NQ = len(E.GRID)
WINDOWS = {"h=1-4": slice(1, 5), "h=0-8": slice(0, 9), "h=3": slice(3, 4)}


def tpath(D, P):
    return np.array([E.lp(D, P, h).tvalues.P for h in range(9)])


def main():
    Q = pd.read_csv(E.RS / "quarterly.csv")
    series = {"count": Q.net_density.to_numpy(float),
              "mean share": np.mean([E.std(Q[f"share_{k}"].to_numpy(float)) for k in ("jev", "qwen", "gemma")], axis=0)}
    nulls = {"random placement": E.placements(), "circular shift": [np.roll(E.P, s) for s in range(1, NQ)]}
    rows, draws = [], []
    for name, D in series.items():
        obs = tpath(D, E.P)
        for scheme, plist in nulls.items():
            d = np.array([tpath(D, Pp) for Pp in plist])
            for lab, sl in WINDOWS.items():
                o, null = obs[sl].max(), d[:, sl].max(axis=1)
                if name == "count" and scheme == "random placement" and lab != "h=3":
                    draws += [{"window": lab, "draw": i, "max_t": v} for i, v in enumerate(null)]
                rows.append({"series": name, "scheme": scheme, "window": lab, "max_t": o,
                             "at_h": int(np.arange(9)[sl][obs[sl].argmax()]),
                             "p": (1 + (null >= o).sum()) / (1 + len(null)),
                             "null_t95": float(np.quantile(null, 0.95)), "draws": len(null)})
        print(f"[first year] {name}: done")
    R = pd.DataFrame(rows)
    H = pd.read_csv(E.RS / "horizons.csv")
    for lab in ("h=1-4", "h=0-8"):
        ref = H[(H.series == "net_density") & (H.variant == f"max t, {lab} (largest rise)")].p.iloc[0]
        got = R[(R.series == "count") & (R.scheme == "random placement") & (R.window == lab)].p.iloc[0]
        assert abs(ref - got) < 1e-12, (lab, ref, got)
    print("[first year] count p reproduces horizons.csv")
    R.to_csv(ROOT / "outputs/tables/first_year.csv", index=False)
    # The null draws behind the count's two tests, for the histogram in the main-text figure (2026-10-19).
    pd.DataFrame(draws).to_csv(ROOT / "outputs/tables/first_year_null.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(R.to_string(index=False))


if __name__ == "__main__":
    main()
