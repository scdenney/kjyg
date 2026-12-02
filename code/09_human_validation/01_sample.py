# -*- coding: utf-8 -*-
"""Stage 9: draw the passages for human coding and write the coding sheet.

One human coder (Peter Ward, who reads the journal in Korean) answers the same reform question the
three model coders answered (code/07_reform_share/question.json), on 240 passages, blind to date and
to the models' answers. The aim is to see whether the three models share a blind spot, which their
agreement with each other cannot show.

The sample is stratified on two things:
- the models' reading: clearly no (mean p < 0.2 and the coders within 0.5 of each other), clearly
  yes (mean p >= 0.8, coders within 0.5), and the rest (uncertain or disputed);
- timing: whether the passage's issue falls in the first year after a domestic measure (h=1..4),
  where the passage share shows no rise, or anywhere else.
40 passages per cell, 6 cells. Order is shuffled. 02_score.py reweights to the corpus.

Writes outputs/human_validation/coding_sheet.xlsx (sent to the coder), key.csv (kept here) and
sample240.jsonl (title, previous passage and passage, the fields a coder sees, for re-coding the
sample with a model: alice/jobs/reform_share_v2_vllm.slurm).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[2]
SHARE = ROOT / "outputs" / "reform_share"
OUT = ROOT / "outputs" / "human_validation"
SEED = 20261019
PER_CELL = 40
# Domestic-marketization event quarters (policy_reform_sum > 0 in quarterly_series.csv).
EVENTS = ["1993-4", "1996-2", "1998-3", "2001-4", "2002-3", "2003-1", "2012-2", "2014-2"]


def quarter_index(year_issue: str) -> int:
    y, q = year_issue.split("-")
    return int(y) * 4 + int(q) - 1


def load() -> pd.DataFrame:
    p = pd.read_parquet(ROOT / "data" / "processed" / "function" / "passages.parquet")
    for c in ["jev", "qwen", "gemma"]:
        s = pd.read_parquet(SHARE / f"{c}_passages.parquet")[["passage_id", "p_reform"]]
        p = p.merge(s.rename(columns={"p_reform": f"p_{c}"}), on="passage_id", how="inner")
    probs = p[["p_jev", "p_qwen", "p_gemma"]]
    p["p_mean"] = probs.mean(axis=1)
    p["p_spread"] = probs.max(axis=1) - probs.min(axis=1)
    p["band"] = np.select(
        [(p.p_mean < 0.2) & (p.p_spread < 0.5), (p.p_mean >= 0.8) & (p.p_spread < 0.5)],
        ["no", "yes"], default="uncertain")
    ev = {quarter_index(e) for e in EVENTS}
    qi = p.year_issue.map(quarter_index)
    p["first_year"] = qi.map(lambda t: any(t - e in (1, 2, 3, 4) for e in ev))
    return p


def sample(p: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    cells = []
    for (band, fy), g in p.groupby(["band", "first_year"]):
        take = g.sample(n=PER_CELL, random_state=int(rng.integers(1 << 31)))
        take = take.assign(cell_n=len(g))
        cells.append(take)
    s = pd.concat(cells)
    s = s.sample(frac=1, random_state=SEED).reset_index(drop=True)
    s.insert(0, "item", np.arange(1, len(s) + 1))
    return s


INSTRUCTIONS = [
    ("How to code", None),
    ("Each row of the sheet 'Coding' is one passage of about four sentences from an article in "
     "Kyongje Yongu. You see the article's title, the passage before it (context only) and the "
     "passage. Please answer one question about the passage itself.", None),
    ("The question", None),
    ("Does this passage discuss reform in domestic economic management: measures that move real "
     "economic authority, price-setting, trade decisions or material reward away from centralized "
     "plan administration, toward enterprises and other units, toward negotiated or "
     "supply-and-demand prices, toward earned income and results-based reward, or toward production "
     "and supply outside the plan? It counts whether the passage describes, explains, defines, "
     "justifies, or instructs how to apply such a measure, whatever its tone, including when it "
     "presents the measure as improving socialist economic management (경제관리개선), as our own "
     "style (우리 식), or as operating under the state's central guidance.", None),
    ("Answer Yes if", None),
    ("The passage is about such a measure: it describes, explains, defines, justifies, or instructs "
     "how to apply it.", None),
    ("Answer No if", None),
    ("The passage is about something else: the leader or ideology, self-reliance or output "
     "campaigns, statistics or accounting method, science and technology used to fix production "
     "without changing who decides or how prices and rewards form, criticism of capitalist "
     "economies, rejection of such measures or defence of central planning against them, or foreign "
     "investment, special economic zones and joint ventures.", None),
    ("Columns to fill", None),
    ("reform: Yes or No (drop-down). confidence: 1 = a guess, 2 = fairly sure, 3 = sure. "
     "comment: optional, for example if the question does not fit the passage or the passage is "
     "garbled.", None),
    ("Please", None),
    ("Code the passages in the order given and do not look up the article or its date. The language "
     "models saw exactly what you see (title, previous passage, passage). This is the same question "
     "the models answered; if you think the question itself draws the line in the wrong place, say "
     "so in your reply rather than coding to a different rule.", None),
]


def write_sheet(s: pd.DataFrame, path: Path) -> None:
    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    ins.column_dimensions["A"].width = 110
    for i, (text, _) in enumerate(INSTRUCTIONS, start=1):
        c = ins.cell(row=i, column=1, value=text)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if len(text) < 30:
            c.font = Font(bold=True)

    ws = wb.create_sheet("Coding")
    head = ["item", "title", "previous passage", "passage", "reform", "confidence", "comment"]
    widths = [6, 30, 45, 70, 10, 11, 30]
    ws.append(head)
    for j, w in enumerate(widths, start=1):
        ws.column_dimensions[ws.cell(row=1, column=j).column_letter].width = w
        ws.cell(row=1, column=j).font = Font(bold=True)
    fill = PatternFill("solid", fgColor="FFF2CC")
    for r in s.itertuples():
        ws.append([r.item, r.title, r.prev_text, r.text, None, None, None])
    n = len(s) + 1
    for row in ws.iter_rows(min_row=2, max_row=n):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        for c in row[4:7]:
            c.fill = fill
    dv_r = DataValidation(type="list", formula1='"Yes,No"', allow_blank=True)
    dv_c = DataValidation(type="list", formula1='"1,2,3"', allow_blank=True)
    ws.add_data_validation(dv_r)
    ws.add_data_validation(dv_c)
    dv_r.add(f"E2:E{n}")
    dv_c.add(f"F2:F{n}")
    ws.freeze_panes = "B2"
    wb.save(path)


def write_passages(s: pd.DataFrame, path: Path) -> None:
    cols = ["passage_id", "id", "title", "prev_text", "text"]
    s.sort_values("passage_id")[cols].to_json(path, orient="records", lines=True, force_ascii=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = load()
    s = sample(p)
    key = s[["item", "passage_id", "id", "year_issue", "band", "first_year", "cell_n",
             "p_jev", "p_qwen", "p_gemma", "p_mean", "p_spread"]]
    if (OUT / "key.csv").exists():      # the sheet has been sent and coded: never redraw a different sample
        old = pd.read_csv(OUT / "key.csv")
        assert old.passage_id.tolist() == key.passage_id.tolist(), "the draw differs from the key already sent"
        print("key.csv exists and matches this draw; sheet and key left as they are")
    else:
        write_sheet(s, OUT / "coding_sheet.xlsx")
        key.to_csv(OUT / "key.csv", index=False)
    write_passages(s, OUT / "sample240.jsonl")
    cells = p.groupby(["band", "first_year"]).size().rename("passages").reset_index()
    print(cells.to_string(index=False))
    print(f"{len(s)} passages written; {s.id.nunique()} articles; "
          f"{s.year_issue.nunique()} issues")


if __name__ == "__main__":
    main()
