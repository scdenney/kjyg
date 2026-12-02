"""
Stage 2 / Step 01 — Corpus -> tokenized training text for fastText.

WHAT
    Read the KJYG corpus parquet, drop rows with missing/empty content, tokenize each
    article's full text, and write:
      (1) a plain-text training file  data/processed/embeddings/fasttext_train.txt
          (one tokenized article per line — the format gensim/facebook fastText read), and
      (2) a metadata index  data/processed/embeddings/fasttext_index.parquet
          aligning each line to (doc_id, year, year_issue, period, n_tokens) so later
          scripts can slice the corpus by period WITHOUT re-tokenizing.
    Also writes per-period training files (one tokenized article per line, filtered to
    that period) used by 02/04.

INPUTS
    data/corpus/kjyg.parquet      (columns: title, author, year_issue, word_count,
                                   file_path, content, source)
OUTPUTS
    data/processed/embeddings/fasttext_train.txt
    data/processed/embeddings/fasttext_train_<PERIOD>.txt   (one per active period)
    data/processed/embeddings/fasttext_index.parquet

TOKENIZATION — IMPORTANT (read before "improving" this)
    We tokenize by EOJEOL (whitespace-delimited word), then strip surrounding punctuation,
    keeping Hangul/digits/Latin. We deliberately do NOT run a morphological analyzer:
      * KoNLPy (Mecab/Okt/Komoran/Hannanum), Khaiii, and Kiwi are all trained on ROK
        (South Korean) text and orthography. DPRK spelling (로동/령도/리용, 두음법칙 not
        applied) and DPRK-specific lexicon cause systematic mis-segmentation and unknown-
        morpheme blowup. Running them here would inject ROK-normalization bias into a
        corpus whose whole point is DPRK discourse.
      * fastText's subword (char n-gram) model already shares signal across inflected
        eojeol forms, so eojeol tokenization + subwords is a coherent, low-bias default.
    TODO (domain input): if a DPRK-aware segmenter becomes available (e.g. a Kiwi user
    dictionary populated with DPRK forms, or a custom model), plug it in at tokenize();
    keep eojeol as the reproducible fallback and compare neighbor tables (03) before/after.

HOW TO RUN
    python code/02_embeddings/01_preprocess.py
    # idempotent: re-running overwrites the train files + index deterministically.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pandas as pd


# --- standalone config loader (see 00_config.py shim note) ------------------ #
def load_config():
    spec = importlib.util.spec_from_file_location(
        "cfg", Path(__file__).resolve().with_name("00_config.py")
    )
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg


cfg = load_config()


# --------------------------------------------------------------------------- #
# Tokenization
# --------------------------------------------------------------------------- #
# Keep: Hangul syllables (AC00–D7A3) + Hangul jamo, Latin letters, digits.
# Everything else (punctuation, CJK hanja, symbols, footnote markers) becomes a split point.
# Rationale: KJYG body text is overwhelmingly Hangul; stray hanja/punctuation add noise.
# TODO (domain decision): if hanja terms carry meaning you want embedded (rare in this
# corpus), widen the keep-class to include CJK Unified Ideographs (4E00–9FFF).
_KEEP = re.compile(r"[0-9A-Za-z가-힣ᄀ-ᇿ㄰-㆏]+")


def tokenize(text: str) -> list[str]:
    """
    Eojeol-ish tokenizer: extract runs of kept characters. This both splits on whitespace
    AND drops surrounding punctuation in one pass. Returns lowercased tokens.

    TODO: morphological segmentation hook — see module docstring. Replace the body with a
    DPRK-aware segmenter call when available; preserve this implementation as the fallback.
    """
    if not text:
        return []
    return [m.group(0).lower() for m in _KEEP.finditer(text)]


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def main() -> None:
    cfg.ensure_dirs()

    df = pd.read_parquet(cfg.CORPUS_PARQUET)

    # Derive year from 'YYYY-N' year_issue (per project convention).
    df["year"] = df["year_issue"].str.split("-").str[0].astype(int)

    # Drop rows with missing/empty content.
    n_before = len(df)
    df = df[df["content"].notna()].copy()
    df["content"] = df["content"].astype(str)
    df = df[df["content"].str.strip().astype(bool)]
    n_dropped = n_before - len(df)
    print(f"[01] loaded {n_before} rows; dropped {n_dropped} with empty content; kept {len(df)}.")

    # Stable doc_id: row position in the ORIGINAL parquet (so it joins back to other stages).
    df = df.reset_index().rename(columns={"index": "doc_id"})

    # Tokenize.
    df["tokens"] = df["content"].map(tokenize)
    df["n_tokens"] = df["tokens"].map(len)

    # Drop documents that tokenize to (almost) nothing — they only add noise / blank lines.
    MIN_DOC_TOKENS = 20  # TODO: revisit; KJYG articles are long, very short docs are likely OCR/extract failures.
    too_short = df["n_tokens"] < MIN_DOC_TOKENS
    if too_short.any():
        print(f"[01] dropping {int(too_short.sum())} docs with < {MIN_DOC_TOKENS} tokens.")
    df = df[~too_short].copy()

    # Period label per doc (for slicing in 02/04).
    df["period"] = df["year"].map(lambda y: cfg.period_for_year(int(y)))

    # --- write whole-corpus training file (one tokenized article per line) --- #
    # Order is the parquet order, which is stable -> deterministic train file.
    with cfg.TRAIN_TXT.open("w", encoding="utf-8") as fh:
        for toks in df["tokens"]:
            fh.write(" ".join(toks))
            fh.write("\n")
    print(f"[01] wrote {len(df)} lines -> {cfg.TRAIN_TXT.relative_to(cfg.ROOT)}")

    # --- write per-period training files -------------------------------------- #
    for label, _start, _end in cfg.active_periods():
        sub = df[df["period"] == label]
        out = cfg.period_model_paths(label)["train_txt"]
        with out.open("w", encoding="utf-8") as fh:
            for toks in sub["tokens"]:
                fh.write(" ".join(toks))
                fh.write("\n")
        print(f"[01]   period {label}: {len(sub)} docs -> {out.relative_to(cfg.ROOT)}")

    # --- write metadata index (line N of fasttext_train.txt == row N here) ---- #
    index = df[["doc_id", "year", "year_issue", "period", "n_tokens"]].reset_index(drop=True)
    index.to_parquet(cfg.META_INDEX, index=False)
    print(f"[01] wrote index ({len(index)} rows) -> {cfg.META_INDEX.relative_to(cfg.ROOT)}")

    # Quick sanity: token volume per period (min_count sensitivity lives here).
    print("[01] tokens per period:")
    print(df.groupby("period")["n_tokens"].agg(["count", "sum"]).to_string())


if __name__ == "__main__":
    main()
