"""Append reviewed fixes to data/processed/ocr/review/fixes.jsonl after checking they apply.

Each fix is checked against the page text after postcorrect.correct() and confusion.correct()
(the state review_fixes.apply() sees): `old` must occur exactly once, or at least once when
all=True. Fixes that would not apply are printed and not written.

    python code/01b_ocr/add_fixes.py fixes_batch.tsv   # stem<TAB>page<TAB>old<TAB>new<TAB>all<TAB>note
"""

import datetime
import json
import sys
from pathlib import Path

import confusion
import postcorrect
import review_fixes

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "data/processed/ocr/output/full_qwen36"
REVIEWER = "claude-opus-5-5 (in-session; OCR, dots.mocr and corpus evidence, scan where needed)"


def page_text(stem: str, page: int) -> str:
    rec = {json.loads(line)["page"]: json.loads(line)
           for line in (RUN / f"{stem}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}[page]
    text, _ = postcorrect.correct(rec["text"], int(rec["book_id"].split("_")[1][:4]))
    return confusion.correct(text)[0]


def main(tsv: Path):
    ok, bad = [], []
    for line in tsv.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        stem, page, old, new, all_, note = (line.split("\t") + [""] * 6)[:6]
        n = page_text(stem, int(page)).count(old)
        fix = {"stem": stem, "page": int(page), "old": old, "new": new, "all": all_ == "1",
               "reviewer": REVIEWER, "date": datetime.date.today().isoformat(), "note": note}
        (ok if (n >= 1 if fix["all"] else n == 1) else bad).append((fix, n))
    with open(review_fixes.FIXES, "a", encoding="utf-8") as f:
        for fix, _ in ok:
            f.write(json.dumps(fix, ensure_ascii=False) + "\n")
    print(f"wrote {len(ok)} fixes; {len(bad)} rejected")
    for fix, n in bad:
        print(f"  REJECTED ({n} matches): {fix['stem']}:{fix['page']} {fix['old']} -> {fix['new']}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
