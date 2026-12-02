"""OCR accuracy by correction stage, for the SI table (writes outputs/tables/ocr_accuracy.csv).

Character error rate on hangul only (spaces, punctuation, digits and markup removed) against pages
read in full from the 300 dpi scans (data/processed/ocr/groundtruth/*.gt.txt). Two sets:
  random     a035 p1 and 1995-4 p54, drawn at random after the correction rules were fixed
  development  the four hard pages the rules and reviews were developed on (a001 p1, a002 p1,
               a021 p2, 1995-4 p11); their "final" stage is the verified text itself
Stages: raw Qwen3.6 output; after postcorrect (rules) and confusion (look-alikes); after the
reviewed fixes (fixes.jsonl).

    uv run --no-project --with pandas --with pyarrow --with rapidfuzz python code/01b_ocr/score_final.py
"""

import json
import re
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein

import confusion
import postcorrect
import review_fixes

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "data/processed/ocr/output/full_qwen36"
GT = ROOT / "data/processed/ocr/groundtruth"
SETS = {"random": [("a035", 1), ("kjyg_1995-4_pages", 54)],
        "development": [("a001", 1), ("a002", 1), ("a021", 2), ("kjyg_1995-4_pages", 11)]}
hangul = lambda s: re.sub(r"[^가-힣]", "", s)  # noqa: E731


def main():
    fixes = review_fixes.load()
    rows = []
    for name, pages in SETS.items():
        tot = {"raw": 0, "rules": 0, "fixes": 0, "chars": 0}
        for stem, page in pages:
            rec = {json.loads(line)["page"]: json.loads(line)
                   for line in (RUN / f"{stem}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}[page]
            ref = hangul((GT / f"{stem}_p{page}.gt.txt").read_text(encoding="utf-8"))
            rules, _ = postcorrect.correct(rec["text"], int(rec["book_id"].split("_")[1][:4]))
            rules, _ = confusion.correct(rules)
            fixed, _ = review_fixes.apply(rules, fixes.get((stem, page), []))
            for k, t in (("raw", rec["text"]), ("rules", rules), ("fixes", fixed)):
                tot[k] += Levenshtein.distance(ref, hangul(t))
            tot["chars"] += len(ref)
        rows.append({"set": name, "pages": len(pages), "chars": tot["chars"],
                     "cer_raw": tot["raw"] / tot["chars"], "cer_rules": tot["rules"] / tot["chars"],
                     "cer_fixes": tot["fixes"] / tot["chars"],
                     "errors_after_fixes": tot["fixes"]})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "outputs/tables/ocr_accuracy.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
