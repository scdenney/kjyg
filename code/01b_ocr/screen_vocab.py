"""Flag likely OCR misreads: words containing a 3-character hangul sequence never seen in v1.

The v1 corpus (2,954 articles with text, DPRK orthography) is the reference vocabulary.
DPRK writes long compounds without spaces, so whole-word lookup flags almost everything;
a character trigram the corpus has never produced is a much sharper signal. On the pilot
this caught nearly every misread found by hand (판계, 통렬어져서, 파도적, 결박한 ...) plus
new ones, and surfaced the systematic rules now in postcorrect.py (되었, 페이지, 는메서).

False positives are mostly author names and rare technical compounds, so the output is a
review list, not a correction list. Words are ranked by how many unseen trigrams they hold.

    uv run --no-project --with pandas --with pyarrow python code/01b_ocr/screen_vocab.py \
        data/processed/ocr/output/<run> [out.csv]
"""

import collections
import json
import re
import sys
from pathlib import Path

import pandas as pd

from postcorrect import correct

ROOT = Path(__file__).resolve().parents[2]
HANGUL = re.compile(r"[가-힣]+")


def main(run: Path, out: Path):
    tri = collections.Counter()
    for text in pd.read_parquet(ROOT / "data/corpus/kjyg_v1.parquet").content.fillna(""):
        for w in HANGUL.findall(text):
            tri.update(w[i:i + 3] for i in range(len(w) - 2))
    rows = []
    for f in sorted(run.glob("*.jsonl")):
        pages = {}
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                pages[r["page"]] = r  # last record wins (retries)
        for page, r in sorted(pages.items()):
            text, _ = correct(r["text"], int(r["book_id"].split("_")[1][:4]))
            for m in HANGUL.finditer(text):
                w = m.group()
                unseen = [w[i:i + 3] for i in range(len(w) - 2) if tri[w[i:i + 3]] == 0]
                if unseen:
                    ctx = text[max(0, m.start() - 15):m.end() + 15].replace("\n", " ")
                    rows.append({"stem": f.stem, "page": page, "word": w, "n_unseen": len(unseen),
                                 "unseen": " ".join(unseen), "context": ctx})
    df = pd.DataFrame(rows).sort_values(["n_unseen", "stem", "page"], ascending=[False, True, True])
    df.to_csv(out, index=False)
    print(f"{len(df)} flagged tokens ({df.word.nunique()} types) on {df[['stem', 'page']].drop_duplicates().shape[0]} "
          f"pages -> {out}")


if __name__ == "__main__":
    run = Path(sys.argv[1])
    main(run, Path(sys.argv[2]) if len(sys.argv) > 2 else run / "screen_vocab.csv")
