"""Main Figure 6 and SI Figure S1: what the rise consists of (second design, 2026-11-18).

Reads the stored outputs of 10_package_content.py; estimates nothing and uses no randomness.

Main Figure 6 (outputs/figures/28_package_content): the two issues three quarters after the two
broadest packages, 2003-2 and 2015-1, in plain shares.
  A  share of each issue's articles using its five most common reform terms (practical benefit counts
     its three forms together), with the number of articles and a tick for the share in other issues
     of the same leader's period;
  B  share of the 148 passages that contain a reform term in which each coder finds each act
     (probability at least 0.5): the share among such passages in other issues of the period (open
     point) and in the two issues (filled point), joined by an arrow only where both coders' intervals
     for the difference exclude zero (justify, define) and by a thin line otherwise.
SI Figure S1 (outputs/figures/29_package_issues): share of articles using practical benefit and the
package's own terms, issue by issue from four issues before each package to eight after.

    uv run --python 3.12 --no-project --with-requirements requirements.txt \
        python code/05_function_coding/11_package_figure.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import figstyle  # noqa: E402

FN = ROOT / "outputs/function"
ACTS = ["justify", "define", "prescribe", "mobilize"]
BLUE, STEEL, RED, PALE, ORANGE, GRAY = "#0072B2", "#9aa5ad", "#B2182B", "#9ecae1", "#D55E00", "#555555"
GLOSS = {"실리 (family)": "Practical benefit", "사회주의분배원칙": "Socialist distribution principle",
         "물질적자극": "Material incentives", "가치법칙": "Law of value", "번수입": "Earned income",
         "경제관리개선": "Improving economic management", "경제적공간": "Economic space",
         "국가기업리익금": "State enterprise profit levy", "생활비": "Wages", "자체충당금": "Self-financed reserve",
         "사회주의기업책임관리제": "Enterprise responsibility system", "가격공간": "Price lever",
         "자금원천": "Source of funds"}
ISSUE = {"2002": "2003-2, after the July 1 measures", "2014": "2015-1, after the 2014 package"}


def words(ax, T, k, top=5):
    d = T[(T.package == k) & (T.peak_articles > 0)].assign(ex=lambda d: d.peak - d.baseline)
    d = d.sort_values(["peak", "ex"], ascending=False).head(top)[::-1]
    assert d.term.iloc[-1] == "실리 (family)"
    y = np.arange(len(d))
    ax.barh(y, d.peak, color=[RED if "family" in t else PALE for t in d.term], height=.62, zorder=2)
    ax.scatter(d.baseline, y, marker="|", s=170, color="black", lw=1.6, zorder=3)
    for yi, (_, r) in zip(y, d.iterrows()):
        lab = f"{int(r.peak_articles)} of {int(r.n_peak)} articles" if "family" in r.term else f"{int(r.peak_articles)}"
        ax.text(r.peak + .012, yi, lab, va="center", fontsize=8.5, color="#333333")
    ax.set_yticks(y, [GLOSS[t] for t in d.term], fontsize=9.5)
    ax.set_xlim(0, .78)
    ax.set_xticks([0, .2, .4, .6], ["0", "20%", "40%", "60%"])
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(ISSUE[k], fontsize=9.8, loc="left")
    ax.set_xlabel("Share of the issue's articles")


def acts(ax, R):
    """The usual level (open point: reform-term passages in other issues of the period) and the level in
    the two issues (filled point), for each act and coder. An arrow joins them only where the stated
    rule is met: both coders' intervals for the difference exclude zero in the same direction. Elsewhere
    a thin line joins the points, so that the figure signals no difference the text does not report."""
    d = R[(R.subset == "reform_term") & (R.set == "peak") & (R.package == "pooled") & (R.measure == "share")]
    assert len(d) == 8 and (d.passages == 148).all() and (d.articles == 33).all()
    y = np.arange(4)[::-1]
    g = d.groupby("act")
    differs = ((g.lo_a.min() > 0) | (g.hi_a.max() < 0)).to_dict()      # the rule, from the stored intervals
    assert differs == {"justify": True, "define": True, "prescribe": False, "mobilize": False}, differs
    for off, coder, color in ((.17, "jev", BLUE), (-.17, "qwen", GRAY)):
        e = d[d.coder == coder].set_index("act").loc[ACTS]
        for a, yi, lv, us in zip(ACTS, y + off, e.level, e.other_issues):
            if differs[a]:
                ax.annotate("", xy=(lv, yi), xytext=(us, yi), zorder=2,
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, shrinkA=4, shrinkB=4, mutation_scale=11))
            elif abs(lv - us) >= .015:    # no line where the two points touch
                ax.plot([us, lv], [yi, yi], color=color, lw=.8, alpha=.55, zorder=2)
            near = abs(lv - us) < .015    # the two points coincide: ring the filled one
            ax.scatter([us], [yi], s=105 if near else 42, facecolors="white", edgecolors=color, linewidths=1.3, zorder=3)
            ax.scatter([lv], [yi], s=46, color=color, zorder=4)
            right = lv >= us
            ax.text(lv + ((.03 if near else .022) if right else -.022), yi, f"{100 * lv:.0f}%", va="center", ha="left" if right else "right",
                    fontsize=9, color=color)
    ax.set_yticks(y, [a.capitalize() for a in ACTS], fontsize=10.5)
    ax.set_ylim(-.5, 3.5)
    ax.set_xlim(0, 1.03)
    ax.set_xticks([0, .25, .5, .75, 1], ["0", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    for yi in (2, 0):
        ax.axhspan(yi - .5, yi + .5, color="#f2f4f6", zorder=0, lw=0)
    for yi in y[:-1] - .5:
        ax.axhline(yi, color="#e6e6e6", lw=.7, zorder=0)
    ax.set_xlabel("Share of passages that use a reform term")
    ax.set_title("What those passages do", fontsize=9.8, loc="left")
    h = [Line2D([], [], marker="o", ls="", color=BLUE, ms=6), Line2D([], [], marker="o", ls="", color=GRAY, ms=6),
         Line2D([], [], marker="o", ls="", color="#333333", mfc="white", ms=6),
         Line2D([], [], marker="o", ls="", color="#333333", ms=6)]
    ax.legend(h, ["Jev", "Qwen3.6", "Other issues of the period", "The two issues (148 passages)"], loc="upper center",
              bbox_to_anchor=(.5, -.245), ncol=4, fontsize=9, frameon=False, columnspacing=1.8, handletextpad=.3)


def figure6(T, R):
    fig = plt.figure(figsize=(7.2, 5.7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=.62, wspace=1.0)
    a1, a2, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    words(a1, T, "2002")
    words(a2, T, "2014")
    acts(b, R)
    a1.text(-1.05, 1.1, "A", transform=a1.transAxes, fontsize=11, fontweight="bold")
    b.text(-.34, 1.06, "B", transform=b.transAxes, fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=.27, right=.975, top=.945, bottom=.16)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"outputs/figures/28_package_content.{ext}", dpi=300)
    plt.close(fig)


def issues_panel(ax, iss, k, title):
    d = iss[(iss.package == k) & (iss.issue != "baseline")].sort_values("h")
    b = iss[(iss.package == k) & (iss.issue == "baseline")].iloc[0]
    assert list(d.h) == list(range(-4, 9))
    ax.axvspan(.5, 4.5, color="#eeeeee", zorder=0)
    ax.axhline(b.practical_benefit, color=BLUE, ls="--", lw=.9)
    ax.axhline(b.package_terms, color=ORANGE, ls="--", lw=.9)
    ax.plot(d.h, d.practical_benefit, "-o", color=BLUE, ms=4, lw=1.3)
    ax.plot(d.h, d.package_terms, "-s", color=ORANGE, ms=3.6, lw=1.3, mfc="white")
    pk = d[d.h == 3].iloc[0]
    ax.annotate(pk.issue, (3, pk.practical_benefit), xytext=(3.35, pk.practical_benefit + .025), fontsize=9, color=BLUE)
    ax.set_xticks(range(-4, 9, 2))
    ax.set_xlim(-4.5, 8.5)
    ax.set_ylim(-0.025, .62)
    ax.set_yticks([0, .2, .4, .6], ["0", "20%", "40%", "60%"])
    ax.set_title(title, fontsize=10.5, loc="left")
    ax.set_xlabel("Issues after the measures")


def figure_issues(iss):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    issues_panel(a1, iss, "2002", "July 1, 2002 measures")
    issues_panel(a2, iss, "2014", "2014 package")
    a1.set_ylabel("Share of articles")
    h = [Line2D([], [], color=BLUE, marker="o", ms=4, label="Practical benefit"),
         Line2D([], [], color=ORANGE, marker="s", ms=3.6, mfc="white", label="The package's own terms"),
         Line2D([], [], color=GRAY, ls="--", lw=.9, label="Other issues of the period")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.0), fontsize=9.5, handlelength=1.8)
    fig.subplots_adjust(left=.1, right=.98, top=.8, bottom=.17, wspace=.25)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"outputs/figures/29_package_issues.{ext}", dpi=300)
    plt.close(fig)


def main():
    figstyle.apply()
    plt.rcParams.update({"axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 10})
    T = pd.read_csv(FN / "rise_terms.csv", dtype={"package": str})
    R = pd.read_csv(FN / "rise_acts.csv", dtype={"package": str})
    iss = pd.read_csv(FN / "package_word_issues.csv", dtype={"package": str})
    figure6(T, R)
    figure_issues(iss)
    print("Wrote outputs/figures/28_package_content.{pdf,png} and 29_package_issues.{pdf,png}")


if __name__ == "__main__":
    main()
