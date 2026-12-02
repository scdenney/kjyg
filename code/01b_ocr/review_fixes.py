"""Apply reviewed OCR corrections (the Opus spot-review step) with provenance.

Fixes live in data/processed/ocr/review/fixes.jsonl, one JSON object per line:
  {"stem": "a002", "page": 1, "old": "상품화페판계가", "new": "상품화페관계가",
   "reviewer": "claude-opus-5-5 (in-session, read against the 300 dpi scan)",
   "date": "2026-09-23", "note": "관 misread as 판"}
`old` must occur exactly once on that page after postcorrect.correct() and confusion.correct(),
so a fix can never land in the wrong place; a fix whose `old` is missing or ambiguous is
reported, not applied. A fix with "all": true replaces every occurrence on the page instead
(for a misread that recurs, e.g. 립제수입 -> 림계수입), and needs at least one.

Pages checked in full against the scan (data/processed/ocr/groundtruth/<stem>_p<page>.gt.txt)
replace the OCR text outright; verified() returns that text or None.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXES = ROOT / "data/processed/ocr/review/fixes.jsonl"
VERIFIED = ROOT / "data/processed/ocr/groundtruth"


def verified(stem: str, page: int) -> str | None:
    f = VERIFIED / f"{stem}_p{page}.gt.txt"
    return f.read_text(encoding="utf-8") if f.exists() else None


def load(path: Path = FIXES) -> dict[tuple[str, int], list[dict]]:
    by_page: dict[tuple[str, int], list[dict]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                f = json.loads(line)
                by_page.setdefault((f["stem"], int(f["page"])), []).append(f)
    return by_page


def apply(text: str, fixes: list[dict]) -> tuple[str, list[dict]]:
    """Return corrected text and the fixes that could not be applied."""
    skipped = []
    for f in fixes:
        if f.get("all") and text.count(f["old"]) >= 1:
            text = text.replace(f["old"], f["new"])
        elif text.count(f["old"]) == 1:
            text = text.replace(f["old"], f["new"])
        else:
            skipped.append({**f, "found": text.count(f["old"])})
    return text, skipped
