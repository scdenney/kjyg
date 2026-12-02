# -*- coding: utf-8 -*-
"""Stage 8 / 03: the themes under each reading of the passage question, and the human coder's answers by theme.

The content analysis defines a reform passage by the first version of the passage question (mean of
three coders at least 0.5). The human coder accepts about a third of those passages (Stage 9). This
script asks what in the description depends on that breadth, in two ways that do not depend on
each other:

  1. the same nine themes on the passage sets of the two narrower readings (the second version of
     the question, and the first version with the human coder's worked examples), from
     themes_by_definition.csv, which 01_describe.py writes;
  2. the human coder's own answers, theme by theme, for the hand-coded passages that fall inside the
     first version's reform set.

Writes outputs/reform_content/themes_by_reading.csv, themes_human.csv and
paper/tables/reform_content_readings.tex. Run after 01_describe.py and Stage 9's 02_score.py inputs.

    uv run --python 3.12 --no-project --with-requirements requirements.txt python code/08_reform_content/03_readings.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/reform_content"
HV = ROOT / "outputs/human_validation"
TEX = ROOT / "paper/tables"
READINGS = {"main": "First version", "v2": "Narrower question", "v3": "Worked examples"}


def tex_escape(s: str) -> str:
    return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def main() -> None:
    T = pd.read_csv(OUT / "themes.csv")[["theme", "label", "share"]].sort_values("share", ascending=False)
    D = pd.read_csv(OUT / "themes_by_definition.csv")
    D = D[D.definition.isin(READINGS) & (D.theme > 0)]
    W = pd.read_csv(OUT / "where_by_era.csv")
    present = [r for r in READINGS if r in set(D.definition)]

    # 1. themes under each reading
    R = D.merge(T[["theme", "label"]], on="theme")[["definition", "era", "theme", "label", "n_set", "n", "share"]]
    R.to_csv(OUT / "themes_by_reading.csv", index=False)

    # 2. the human coder's answers by theme, among hand-coded passages inside the first version's set
    key = pd.read_csv(HV / "key.csv")[["item", "passage_id"]]
    h = pd.read_excel(ROOT / "data/human_coding/kjyg_reform_coding_240.xlsx", sheet_name="Coding")[["item", "reform", "confidence"]]
    th = pd.read_csv(OUT / "passage_themes.csv")[["passage_id", "theme"]]
    c = key.merge(h, on="item").merge(th, on="passage_id")
    c = c[c.reform.isin(["Yes", "No"])]
    H = c.groupby("theme").agg(coded=("item", "size"), accepted=("reform", lambda s: int((s == "Yes").sum())),
                               sure=("confidence", lambda s: int((s == 3).sum())),
                               sure_accepted=("reform", lambda s: int(((s == "Yes") & (c.loc[s.index, "confidence"] == 3)).sum())))
    H = H.reindex(T.theme).fillna(0).astype(int).reset_index().merge(T[["theme", "label"]], on="theme")
    H.to_csv(OUT / "themes_human.csv", index=False)

    # table
    sh = lambda d, e, t: 100 * R[(R.definition == d) & (R.era == e) & (R.theme == t)].share.iloc[0]
    L = [r"\begin{tabular}{@{}l" + "rr" * len(present) + "rr@{}}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{READINGS[d]}}}" for d in present) + r" & \multicolumn{2}{c}{Human accepts} \\",
         "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(present) + 1)),
         "Theme" + " & All & KJU" * len(present) + r" & all & sure \\", r"\midrule"]
    for r in T.itertuples():
        hrow = H[H.theme == r.theme].iloc[0]
        L.append(tex_escape(r.label) + " & " + " & ".join(f"{sh(d, 'all', r.theme):.0f} & {sh(d, 'KJU', r.theme):.0f}" for d in present)
                 + f" & {hrow.accepted} of {hrow.coded} & {hrow.sure_accepted} of {hrow.sure} \\\\")
    n = lambda d, e: int(W[(W.definition == d) & (W.era == e)].n_reform.iloc[0])
    L += [r"\midrule", "Passages" + "".join(f" & {n(d, 'all'):,} & {n(d, 'KJU'):,}" for d in present)
          + f" & {int(H.accepted.sum())} of {int(H.coded.sum())} & {int(H.sure_accepted.sum())} of {int(H.sure.sum())} \\\\",
          r"\bottomrule", r"\end{tabular}"]
    (TEX / "reform_content_readings.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    with pd.option_context("display.width", 200):
        print(H[["label", "coded", "accepted", "sure", "sure_accepted"]].to_string(index=False))
    print("[readings] table -> paper/tables/reform_content_readings.tex")


if __name__ == "__main__":
    main()
