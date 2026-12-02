# -*- coding: utf-8 -*-
"""Main-text figure: each kind of measure against its own vocabulary, with randomization p.

Added 2026-11-05 (author call: the kinds-of-measure figure returns to the main text). It redraws
07_arms_forest from the saved estimates and prints the randomization p beside each row, because
the Newey--West intervals understate the uncertainty with so few event quarters. Color follows
the randomization result, not the interval, so the opening fall does not read as a finding.

Redrawn 2026-11-18 (author request: one inference standard). Each kind is a panel with its own
path from four quarters before a measure to eight after, in the format of main Figure 3, with 95%
intervals set by random re-dating of that kind's measures (outputs/tables/ri_intervals.csv,
31_ri_intervals.py). Newey--West errors only scale the interval. The panels show directly that
the opening dip three quarters after a measure has a twin three quarters before one.

Reads outputs/tables/ri_intervals.csv and policy_arms.csv. Writes outputs/figures/23_kinds.{pdf,png}.
Estimates nothing.
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figstyle  # noqa: E402

figstyle.apply()

est = pd.read_csv(ROOT / "outputs/tables/policy_arms.csv").set_index("policy_arm")
ri = pd.read_csv(ROOT / "outputs/tables/ri_intervals.csv")
KINDS = [("Domestic marketization reform", "Domestic marketization", "reform anchors"),
         ("External opening", "External opening", "opening terms"),
         ("Retrenchment", "Retrenchment", "retrenchment markers")]
INK, RED, SHADE, GREY = "#1a1a1a", "#a61c1c", "#f3dcdc", "#8a8a8a"

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
for ax, (key, name, vocab) in zip(axes, KINDS):
    d = ri[ri.series == key].sort_values("h")
    assert abs(d[d.h == 3].beta.iloc[0] - est.loc[key, "beta_h3"]) < 5e-4, key
    ax.axvspan(0.5, 4.5, color=SHADE, lw=0, zorder=0)
    ax.axhline(0, color="#9a9a9a", lw=0.8, zorder=1)
    ax.axvline(0, color="#6b6b6b", lw=0.8, ls=(0, (3, 2.5)), zorder=1)
    for _, r in d.iterrows():
        col = RED if (key.startswith("Domestic") and r.h == 3) else GREY
        ax.plot([r.h, r.h], [r.lo, r.hi], color=col, lw=1.3, solid_capstyle="round", zorder=2)
        ax.scatter([r.h], [r.beta], s=18, color=col, zorder=3)
    ax.set_title(f"{name} ({int(est.loc[key, 'n_events'])})\non its {vocab}", fontsize=9, loc="left")
    ax.set_xticks([-4, 0, 3, 8])
    ax.set_xticklabels(["−4", "0", "+3", "+8"])
    ax.set_xlim(-4.6, 8.6)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(length=2.5, labelsize=8.5)
axes[0].set_ylabel("Change in the kind's own vocabulary\n(SD per point of scope)", fontsize=9)
axes[1].set_xlabel("Quarters before ($-$) and after ($+$) a measure", fontsize=9)
fig.tight_layout(w_pad=1.2)
for ext in ("pdf", "png"):
    fig.savefig(ROOT / f"outputs/figures/23_kinds.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)
print("[kinds] wrote outputs/figures/23_kinds.{pdf,png}")
