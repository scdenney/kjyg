# -*- coding: utf-8 -*-
"""Stage 8 text helpers: despacing, the eojeol tokenizer, one-suffix normalization, the stoplist,
and the lexicon grouped by concept. Matching mirrors the count (whitespace removed, substring match
on the anchors). Moved here on 2026-11-11 from the retired Stage 4 config
(code/04_legitimation_text/00_config.py), unchanged apart from dropping what only Stage 4 used.
"""
from __future__ import annotations
import csv, re, hashlib
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data/corpus/kjyg.parquet"
SEEDS = ROOT / "codebook/seed_terms.csv"
ROMAN = ROOT / "codebook/romanization.csv"

# --------------------------------------------------------------------------- #
# Measurement helpers — replicated from 10_outcome_measures.py / 01_preprocess.py
# --------------------------------------------------------------------------- #
despace = lambda s: re.sub(r"\s+", "", str(s)) if pd.notna(s) else ""
_KEEP = re.compile(r"[0-9A-Za-z가-힣ᄀ-ᇿ㄰-㆏]+")  # 02_embeddings/01_preprocess.py:72


def tokenize(text: str) -> list[str]:
    """Eojeol tokenizer (DPRK-orthography safe; no ROK morph analyzer). See
    01_preprocess.py docstring for the rationale."""
    if not text:
        return []
    return [m.group(0).lower() for m in _KEEP.finditer(str(text))]


def article_id(title: str, year_issue: str) -> str:
    """sha1(title||year_issue)[:16] — the Stage-1 join key (01_classify/00_config.py:185)."""
    return hashlib.sha1(f"{title}||{year_issue}".encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Lexicon
# --------------------------------------------------------------------------- #
def load_seeds() -> list[dict]:
    return list(csv.DictReader(open(SEEDS, encoding="utf-8")))


def anchors_flat() -> list[str]:
    return [despace(r["term_ko"]) for r in load_seeds()
            if r.get("role") == "anchor" and despace(r["term_ko"])]


def markers_flat() -> list[str]:
    return [despace(r["term_ko"]) for r in load_seeds()
            if r.get("role") == "marker"
            and r.get("concept_group") == "retrench_marker" and despace(r["term_ko"])]


def anchors_by_group() -> dict[str, list[str]]:
    """All six reform mechanisms (concept_group) among role==anchor terms."""
    g: dict[str, list[str]] = {}
    for r in load_seeds():
        if r.get("role") == "anchor":
            t = despace(r["term_ko"])
            if t:
                g.setdefault(r["concept_group"], []).append(t)
    return g


# Display labels + stable ordering for the six mechanisms.
GROUP_LABELS = {
    "enterprise_autonomy": "Enterprise autonomy",
    "price_marketization": "Price / marketization",
    "incentives_distribution": "Incentives / distribution",
    "finance_banking": "Finance / banking",
    "trade_decentralization": "Trade decentralization",
    "other": "Other reform",
}
GROUP_ORDER = list(GROUP_LABELS)


# Heuristic DPRK-prose stoplist for keyness. Eojeol tokenization keeps particles
# attached, so this targets content-light grammatical/auxiliary forms that the G2
# frequency floor does not already suppress. Conservative ON PURPOSE — over-listing
# would delete real framing vocabulary. Documented as heuristic in the SI method doc.
STOPLIST = {
    "그리고", "그러나", "그러므로", "따라서", "또한", "그런데", "하지만", "그러면",
    "위하여", "위한", "위해", "통하여", "통한", "통해", "대한", "대하여", "관한", "관하여",
    "의하여", "의한", "따라", "따르는", "있어서", "있어", "여기서", "이때", "다음",
    "있다", "없다", "한다", "된다", "하는", "되는", "있는", "없는", "같은", "이라고",
    "것이다", "수있다", "그것", "이것", "그러한", "이러한", "어떤", "모든", "일정한",
    "일련의", "매우", "더욱", "가장", "보다", "바로", "다시", "이미", "그것은", "그것이",
    "우리", "그들", "자기", "등이", "등을", "등의", "등은", "하며", "되며", "이며",
    "라고", "면서", "그리하여", "특히", "결국", "물론", "즉", "곧",
    # content-light hortatory / aspectual verb fragments (eojeol leaves these as
    # bare stems; they carry exhortation but no nominal content, so they are noise
    # for a "what are they talking about" vocabulary list).
    "나가야", "나갈수", "나가는", "나가며", "이루어", "쥐고", "틀어쥐고", "틀어",
    "짜고", "밝혀", "주는", "준다", "진다", "지고", "높아", "보여", "되여",
    "하여야", "해야", "창조된", "놀고있는", "옳게", "되게", "하게", "지난",
    # light josa/eomi suffix list for NORMALIZE() — strip one (longest match) when
    # the residual is >=2 chars. NOT a morphological analyzer: it only consolidates
    # the most common case-particle / nominal-suffix inflections so that 경영권을 and
    # 경영권으로 count as the same form. Documented as heuristic in the SI.
}
NORM_SUFFIXES = sorted({
    "으로서", "으로써", "에서의", "에게서", "으로부터", "에서", "에게", "으로", "에는",
    "에", "을", "를", "이", "가", "은", "는", "의", "로", "와", "과", "도", "만", "들",
    "며", "적으로", "적인", "성을", "성이", "성",
}, key=len, reverse=True)


def normalize(tok: str) -> str:
    """Strip one trailing josa/eomi suffix if the residual stays >=2 chars (see NORM_SUFFIXES)."""
    for s in NORM_SUFFIXES:
        if tok.endswith(s) and len(tok) - len(s) >= 2:
            return tok[:-len(s)]
    return tok


def roman_map() -> dict[str, str]:
    """term (spaced AND despaced) -> McCune-Reischauer, from codebook/romanization.csv."""
    m: dict[str, str] = {}
    for r in csv.DictReader(open(ROMAN, encoding="utf-8")):
        m[r["term_ko"]] = r["mr"]
        m[despace(r["term_ko"])] = r["mr"]
    return m
