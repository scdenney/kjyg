"""Correct look-alike syllable misreads, checked against the v1 corpus, with a log.

The reviewed pilot and full-run pages show a small set of recurring OCR confusions between
visually similar syllables (판/관, 전/건, 법/범, 총/충, 제/계 ...). For each syllable of a
hangul run that belongs to a pair, the swap is made only if
  (a) a trigram covering the syllable was never produced by the v1 corpus, and
  (b) after the swap every trigram covering it occurs at least MIN_COUNT times in v1.
So 경제전설 -> 경제건설 and 가치법주 -> 가치범주 are fixed, while a real rare word is left
alone unless the swap turns it into well-attested text.

The trigram table is built from data/corpus/kjyg_v1.parquet (v1) and cached next to the OCR
outputs, so the corrections are reproducible from v1.
"""

import collections
import pickle
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/processed/ocr/v1_trigrams.pkl"
HANGUL = re.compile(r"[가-힣]+")
MIN_COUNT = 5

# (as read, as printed) pairs observed in reviewed pages, 2026-09-23
PAIRS = [("판", "관"), ("전", "건"), ("파", "과"), ("법", "범"), ("총", "충"), ("제", "계"),
         ("재", "채"), ("메", "데"), ("강", "장"), ("넙", "념"), ("토", "로"), ("천", "친"),
         ("정", "쟁"), ("결", "절"), ("세", "색"), ("미", "며"), ("더", "며"), ("과", "파"), ("편", "련"),
         ("룬", "륜"), ("함", "항"), ("라", "타")]
SWAP = collections.defaultdict(list)
for a, b in PAIRS:
    SWAP[a].append(b)

_tri = None


def trigrams() -> collections.Counter:
    global _tri
    if _tri is None:
        if CACHE.exists():
            _tri = pickle.loads(CACHE.read_bytes())
        else:
            import pandas as pd
            _tri = collections.Counter()
            for text in pd.read_parquet(ROOT / "data/corpus/kjyg_v1.parquet").content.fillna(""):
                for w in HANGUL.findall(text):
                    _tri.update(w[i:i + 3] for i in range(len(w) - 2))
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            CACHE.write_bytes(pickle.dumps(_tri))
    return _tri


def _fix_word(w: str, tri, log: list) -> str:
    chars = list(w)
    for i, c in enumerate(chars):
        if c not in SWAP:
            continue
        span = range(max(0, i - 2), min(len(chars) - 2, i + 1))
        if not span or not any(tri["".join(chars[j:j + 3])] == 0 for j in span):
            continue
        best = None
        for alt in SWAP[c]:
            trial = chars[:i] + [alt] + chars[i + 1:]
            score = min(tri["".join(trial[j:j + 3])] for j in span)
            if score >= MIN_COUNT and (best is None or score > best[1]):
                best = (alt, score)
        if best:
            log.append({"rule": "confusion", "from": w, "to": "".join(chars[:i] + [best[0]] + chars[i + 1:]),
                        "n": 1, "score": best[1]})
            chars[i] = best[0]
    return "".join(chars)


def correct(text: str) -> tuple[str, list[dict]]:
    tri, log = trigrams(), []
    out = HANGUL.sub(lambda m: _fix_word(m.group(), tri, log), text)
    return out, log
