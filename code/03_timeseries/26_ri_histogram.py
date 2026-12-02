# -*- coding: utf-8 -*-
"""Stage 3 / 26 -- what random timing produces: the randomization test as a picture (2026-10-19).

Draws, for the count, the largest Newey--West t over the first year (h=1..4) in each of the 1,000
random placements of the observed policy values, against the observed largest t. The share of
placements at or beyond the observed value is the first-year randomization p (0.030). Added after
co-author review (Peter Ward, comment #19). It was panel B of the main-text projection figure until
2026-11-05 and is now SI Figure S1.

Reads outputs/tables/first_year_null.csv and first_year.csv (25_first_year.py).
Writes outputs/figures/22_ri_histogram.{pdf,png}.

    uv run --no-project --with pandas --with matplotlib python code/03_timeseries/26_ri_histogram.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import figstyle  # noqa: E402

figstyle.apply()
import matplotlib.pyplot as plt  # noqa: E402

BLUE, RED, GREY = "#1f77b4", "#b22222", "#7f7f7f"
CLIP = 8.0


def main():
    null = pd.read_csv(ROOT / "outputs/tables/first_year_null.csv")
    null = null[null.window == "h=1-4"].max_t.to_numpy()
    R = pd.read_csv(ROOT / "outputs/tables/first_year.csv")
    row = R[(R.series == "count") & (R.scheme == "random placement") & (R.window == "h=1-4")].iloc[0]
    obs, p, t95 = row.max_t, row.p, row.null_t95
    assert len(null) == 1000 and abs((1 + (null >= obs).sum()) / 1001 - p) < 1e-12

    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    bins = np.arange(-1.0, CLIP + 0.25, 0.25)
    shown = np.clip(null, bins[0], CLIP)
    n, edges, patches = ax.hist(shown, bins=bins, color=BLUE, alpha=0.45, edgecolor="white", linewidth=0.4)
    # shade the tail at or beyond the observed value (the bin it falls in, lighter)
    for patch, left in zip(patches, edges[:-1]):
        if left + 0.25 > obs:
            patch.set_facecolor(RED)
            patch.set_alpha(0.6 if left >= obs else 0.3)
    top = n.max()
    ax.axvline(obs, color=RED, linewidth=1.6)
    ax.text(obs + 0.1, top * 1.32, f"observed: {obs:.1f}\n{(null >= obs).sum()} of 1,000 placements\nas large or larger (p = {p:.3f})",
            color=RED, fontsize=8.5, va="top", fontweight="bold")
    ax.axvline(t95, color=GREY, linewidth=0.9, linestyle="--")
    ax.text(t95 - 0.1, top * 1.32, f"one placement\nin twenty: {t95:.1f}", color=GREY, fontsize=8, va="top", ha="right")
    ax.axvline(1.645, color=GREY, linewidth=0.9, linestyle=":")
    ax.text(1.645 - 0.1, top * 1.32, "1.65: one-sided test\nat a single horizon", color=GREY, fontsize=8, va="top", ha="right")
    ax.set_xlim(bins[0], CLIP + 0.25)
    ax.set_ylim(0, top * 1.36)
    ax.set_xlabel(f"largest t in the first year (h = 1 to 4) when the measures are placed in random quarters (draws above {CLIP:.0f} shown at {CLIP:.0f})")
    ax.set_ylabel("placements")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    out = ROOT / "outputs/figures/22_ri_histogram"
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=150)
    print(f"[ri histogram] observed {obs:.2f}, p {p:.3f}, 95th pct {t95:.2f}; wrote {out}.pdf/png")


if __name__ == "__main__":
    main()
