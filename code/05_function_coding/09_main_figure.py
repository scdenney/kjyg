"""Main Figure 6: four rhetorical acts in era-matched article groups.

Reads outputs/function/comparators.csv (08_comparators.py); estimates nothing.
The left column shows group means and the right their differences with the stored
2,000-draw article-bootstrap percentile intervals. Rows are the two full coders.
Probabilities can overlap across acts; these are not mutually exclusive shares.

Outputs: outputs/figures/27_function_comparison.{pdf,png}, 7.2 x 4.6 inches.
Packages are pinned in requirements.txt. No randomness is used here.
Run with the repository's pinned uv environment (see run_all.sh).
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import figstyle

ACTS = ["justify", "define", "prescribe", "mobilize"]
LABELS = ["Justify", "Define", "Prescribe", "Mobilize"]
BLUE, GRAY = "#0072B2", "#555555"


def main():
    figstyle.apply()
    plt.rcParams.update({"axes.labelsize": 11, "xtick.labelsize": 10,
                         "ytick.labelsize": 11, "legend.fontsize": 10})
    data = pd.read_csv(ROOT / "outputs/function/comparators.csv")
    data = data[(data.comparison == "econ_mgmt") &
                (data.era == "era_weighted") & data.act.isin(ACTS)]
    assert len(data) == 8 and not data.duplicated(["coder", "act"]).any()
    assert (data.n_a == 628).all() and (data.n_b == 449).all()
    assert (data.unit == "articles").all()
    # CSV values are rounded to four decimals independently.
    assert np.allclose(data.mean_a - data.mean_b, data.gap, atol=0.00011)
    assert ((data.lo <= data.gap) & (data.gap <= data.hi)).all()

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex="col",
                             gridspec_kw={"width_ratios": [1.35, 1]})
    y = np.arange(4)[::-1]
    for row, (coder, name) in enumerate([("jev", "Jev"), ("qwen", "Qwen3.6")]):
        d = data[data.coder == coder].set_index("act").loc[ACTS]
        levels, gaps = axes[row]
        for pos, a, b in zip(y, d.mean_a, d.mean_b):
            levels.plot([b, a], [pos, pos], color="#aaaaaa", lw=1.4, zorder=1)
        # Offset vertically so almost equal means remain visible.
        levels.scatter(d.mean_a, y + .065, s=31, color=BLUE, zorder=3)
        levels.scatter(d.mean_b, y - .065, s=31, facecolors="white",
                       edgecolors=GRAY, linewidths=1.2, zorder=3)
        levels.set_yticks(y, LABELS)
        levels.set_ylabel(name, labelpad=12)
        levels.set_xlim(0, 1)
        levels.set_xticks(np.arange(0, 1.01, .2))
        levels.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        gaps.axvline(0, color="#777777", lw=.8, zorder=1)
        gaps.errorbar(d.gap, y, xerr=np.vstack([d.gap - d.lo, d.hi - d.gap]),
                      fmt="o", color=BLUE, markersize=5, lw=1.4, capsize=2.5)
        gaps.set_yticks(y, [""] * 4)
        gaps.set_xlim(-.03, .085)
        gaps.set_xticks([-.02, 0, .02, .04, .06, .08])
        gaps.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        for col, ax in enumerate((levels, gaps)):
            ax.set_ylim(-.5, 3.5)
            ax.grid(axis="y", visible=False)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.text(0, 1.05, "ABCD"[row * 2 + col], transform=ax.transAxes,
                    fontsize=11, fontweight="bold")

    axes[1, 0].set_xlabel("Mean act probability")
    axes[1, 1].set_xlabel("Difference in mean probability")
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, markersize=5,
                      label="Reform-dense articles"),
               Line2D([], [], marker="o", ls="", color=GRAY, mfc="white",
                      markersize=5, label="Other economic-management articles")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(.53, 1),
               handletextpad=.5, columnspacing=1.5)
    fig.subplots_adjust(left=.17, right=.985, bottom=.13, top=.86, hspace=.34, wspace=.2)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"outputs/figures/27_function_comparison.{ext}", dpi=300)
    plt.close(fig)
    print("Wrote outputs/figures/27_function_comparison.{pdf,png} from 8 stored rows")


if __name__ == "__main__":
    main()
