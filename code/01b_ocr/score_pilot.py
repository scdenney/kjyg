"""Score OCR pilot runs: character error rate and DPRK spelling, per model, raw and post-corrected.

References:
  - text layer: pilot pages of kjyg_2019-4.pdf (clean modern print). The text layer renders
    the leaders' names in a private-use font, so 김일성/김정일/김정은 are removed from the
    OCR side before comparing.
  - hand-corrected pages: data/processed/ocr/groundtruth/<stem>_p<page>.gt.txt (the hard,
    low-resolution scans), scored once they exist.
CER is computed on hangul only (no spaces, punctuation, digits, markup), so it measures
character recognition, not layout. "post" applies postcorrect.correct() first.

Spelling: word-initial South Korean forms (노동, 이용, 여성 ...) against their DPRK
counterparts, before correction; a South Korean count points to pages to check by eye.
Leader: 김정은 in a page published before 2010 (impossible), before correction.

    uv run --no-project --with pymupdf --with rapidfuzz python code/01b_ocr/score_pilot.py \
        data/processed/ocr/output/<run1> [<run2> ...]
"""

import json
import re
import sys
from pathlib import Path

import pymupdf
from rapidfuzz.distance import Levenshtein

from postcorrect import correct

ROOT = Path(__file__).resolve().parents[2]
REF_PDF = ROOT / "data/raw/supplement_2026-09/issues/kjyg_2019-4.pdf"
GT_DIR = ROOT / "data/processed/ocr/groundtruth"

LEADERS = re.compile(r"김일성|김정일|김정은")
NON_HANGUL = re.compile(r"[^가-힣]")
SK_FORMS = ["노동", "이용", "이윤", "여성", "역사", "연합", "이론", "영도", "노선", "화폐", "이익", "폐"]


def load_ocr(run: Path) -> dict[tuple[str, int], dict]:
    pages = {}
    for f in sorted(run.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                pages[(f.stem, r["page"])] = r  # last record wins (retries)
    return pages


def hangul(s: str) -> str:
    return NON_HANGUL.sub("", s)


def year_of(rec: dict) -> int:
    return int(rec["book_id"].split("_")[1][:4])


def cer(refs: dict, pages: dict, post: bool, strip_leaders: bool) -> tuple[float, int]:
    d = n = 0
    for key, ref in refs.items():
        if key not in pages:
            continue
        text = pages[key]["text"]
        if post:
            text, _ = correct(text, year_of(pages[key]))
        if strip_leaders:
            text = LEADERS.sub("", text)
        d += Levenshtein.distance(ref, hangul(text))
        n += len(ref)
    return (d / n if n else float("nan")), n


def main(runs: list[Path]):
    ref_doc = pymupdf.open(REF_PDF)
    layer = {("kjyg_2019-4", p): hangul(ref_doc[p - 1].get_text()) for p in (5, 6)}  # body pages
    gt = {}
    for f in sorted(GT_DIR.glob("*.gt.txt")):
        stem, page = f.name.removesuffix(".gt.txt").rsplit("_p", 1)
        gt[(stem, int(page))] = hangul(f.read_text(encoding="utf-8"))

    print(f"{'run':28} {'layer raw':>9} {'post':>6} | {'GT raw':>7} {'post':>6} {'GT chars':>8} | "
          f"{'SK forms':>8} {'bad 김정은':>9} {'loops':>5} {'trunc':>5}")
    for run in runs:
        pages = load_ocr(run)
        lr, _ = cer(layer, pages, False, True)
        lp, _ = cer(layer, pages, True, True)
        gr, gn = cer(gt, pages, False, False)
        gp, _ = cer(gt, pages, True, False)
        text = "\n".join(r["text"] for r in pages.values())
        sk = sum(len(re.findall(rf"(?<![가-힣]){w}", text)) for w in SK_FORMS)
        bad = sum("김정은" in r["text"] for r in pages.values() if year_of(r) < 2010)
        loops = sum(r["loop"] or r["finish_reason"] == "length" for r in pages.values())
        trunc = sum(r["finish_reason"] == "length" for r in pages.values())
        print(f"{run.name:28} {lr:9.4f} {lp:6.4f} | {gr:7.4f} {gp:6.4f} {gn:8d} | "
              f"{sk:8d} {bad:9d} {loops:5d} {trunc:5d}")


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
