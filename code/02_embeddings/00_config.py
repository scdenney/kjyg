"""
Stage 2 / fastText embeddings — shared configuration.

WHAT
    Single source of truth for paths, fastText hyperparameters, period bins for the
    temporal-shift analysis, and the RNG seed. Imported by every 0*_*.py script in
    this directory so that nothing else hardcodes a path or a hyperparameter.

WHY fastText (not word2vec / a transformer) FOR THIS CORPUS
    Korean is agglutinative and DPRK orthography differs from ROK (로동/령도/리용 vs
    노동/영도/이용). We tokenize by eojeol (whitespace word) rather than morpheme
    (see 01_preprocess.py for why morphological analyzers fail on DPRK text), so a
    single lemma surfaces under many inflected/particle-attached forms
    (개혁, 개혁을, 개혁의, 개혁적, 개혁하다 ...). fastText learns *subword* (character
    n-gram) vectors, so it (a) shares signal across these surface variants and
    (b) produces vectors for out-of-vocabulary forms at query time — both critical
    when we never lemmatize. This is the main reason Stage 2 is fastText, not word2vec.

CONVENTIONS
    - Paths are resolved relative to the project root (this file's grandparent),
      never hardcoded absolute. ROOT is the only place filesystem layout is defined.
    - Edit values here; do not duplicate them in the numbered scripts.

HOW TO RUN
    Not run directly. `from importlib import import_module` or, more simply, the
    sibling scripts do:  `import importlib.util` shim (see _load_config below) since
    a leading-digit filename ("00_config") is not a normal importable module name.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths (CONFIG — the one clearly-marked place we anchor to the filesystem)
# --------------------------------------------------------------------------- #
# This file lives at: <ROOT>/code/02_embeddings/00_config.py
ROOT = Path(__file__).resolve().parents[2]

CORPUS_PARQUET = ROOT / "data" / "corpus" / "kjyg.parquet"

# Intermediate / large artifacts (gitignored).
PROCESSED_DIR = ROOT / "data" / "processed"
TOKENS_DIR = PROCESSED_DIR / "embeddings"            # tokenized text + metadata index live here

# Stage outputs (committed where small; large vectors are gitignored — see note).
EMBED_OUT = ROOT / "outputs" / "embeddings"          # vectors, neighbor tables, shift tables
TABLES_OUT = ROOT / "outputs" / "tables"
FIGURES_OUT = ROOT / "outputs" / "figures"

# Domain inputs curated by the expert.
CODEBOOK_DIR = ROOT / "codebook"
SEED_TERMS_CSV = CODEBOOK_DIR / "seed_terms.csv"     # see 03_expand_vocab.py for schema

# Concrete training-file / model artifact names (referenced across scripts).
TRAIN_TXT = TOKENS_DIR / "fasttext_train.txt"        # one tokenized article per line (whole corpus)
META_INDEX = TOKENS_DIR / "fasttext_index.parquet"   # row -> (doc_id, year, year_issue, period, n_tokens)

# Whole-corpus model artifacts.
MODEL_FULL = EMBED_OUT / "ft_full.model"             # gensim native (retrainable, has subword buckets)
VECTORS_FULL_KV = EMBED_OUT / "ft_full.kv"           # gensim KeyedVectors (lookup-only, smaller)

# Per-period artifacts get a suffix, e.g. ft_period_KJU.model — see period_model_paths().

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED = 20260623

# --------------------------------------------------------------------------- #
# fastText hyperparameters
# --------------------------------------------------------------------------- #
# NOTE on workers vs reproducibility: gensim is only fully deterministic with
# workers=1 (and PYTHONHASHSEED fixed). For the *publication* run set WORKERS=1;
# for exploration bump it up and accept tiny run-to-run jitter.
FASTTEXT = dict(
    # Architecture.
    sg=1,             # 1 = skip-gram, 0 = CBOW. Skip-gram is the default here:
                      #   skip-gram handles rare words / small corpora better, and a
                      #   single-journal corpus (~3k articles) is small. Flip to 0 and
                      #   re-run if you want a CBOW robustness check.
    vector_size=200,  # embedding dim (spec: dim=200).
    window=5,         # context window in eojeols (spec: window=5).
    min_count=5,      # drop tokens with corpus freq < 5 (spec: minCount=5).
    epochs=10,        # passes over the corpus. 10 is a reasonable small-corpus default;
                      #   TODO: sweep {5,10,20} and pick by neighbor-table sanity (03).
    # Subword (the whole point of fastText for Korean — see 00_config docstring).
    min_n=2,          # min char n-gram length. Korean syllable blocks are dense;
    max_n=6,          #   2–6 captures sub-syllable + short-morpheme structure.
    bucket=2_000_000, # hashing buckets for n-grams. Keep IDENTICAL across the whole-corpus
                      #   and all per-period models so subword hashing is comparable.
    # Training schedule.
    negative=10,      # negative samples (skip-gram).
    sample=1e-4,      # subsampling threshold for frequent tokens.
    min_alpha=1e-4,
    alpha=0.025,
    workers=1,        # see reproducibility note above; raise for speed, lower for determinism.
    seed=SEED,
)

# --------------------------------------------------------------------------- #
# Period bins for temporal analysis
# --------------------------------------------------------------------------- #
# Coarse "leadership era" binning. Boundaries chosen by the year a succession became
# operative for editorial line, NOT calendar nicety:
#   KIS  ≤ 1994  (Kim Il Sung era)
#   KJI  1995–2011 (Kim Jong Il era; 1994 death, 1995 first full year)
#   KJU  ≥ 2012  (Kim Jong Un era; assumed power Dec 2011 -> 2012 first full year)
# These are the bins the spec calls for. Per-period models are trained on these by default.
PERIODS_ERA = [
    ("KIS", None, 1994),   # (label, start_year_inclusive_or_None, end_year_inclusive)
    ("KJI", 1995, 2011),
    ("KJU", 2012, None),   # None end -> open-ended (through 2020)
]

# Finer, evenly spaced 5-year bins. Use this option for a higher-resolution semantic-shift
# trajectory (more, but sparser, models — watch min_count). Switch which scheme a script
# uses via PERIOD_SCHEME below.
PERIODS_5YR = [
    ("p1987_1991", 1987, 1991),
    ("p1992_1996", 1992, 1996),
    ("p1997_2001", 1997, 2001),
    ("p2002_2006", 2002, 2006),
    ("p2007_2011", 2007, 2011),
    ("p2012_2016", 2012, 2016),
    ("p2017_2020", 2017, 2020),  # 4-year tail (corpus ends 2020).
]

# Which binning the temporal scripts use by default. "era" | "5yr".
PERIOD_SCHEME = "era"


def active_periods() -> list[tuple[str, int | None, int | None]]:
    """Return the period list selected by PERIOD_SCHEME."""
    return PERIODS_5YR if PERIOD_SCHEME == "5yr" else PERIODS_ERA


def period_for_year(year: int, scheme: str | None = None) -> str | None:
    """Map a publication year to its period label, or None if it falls outside all bins."""
    periods = PERIODS_5YR if (scheme or PERIOD_SCHEME) == "5yr" else PERIODS_ERA
    for label, start, end in periods:
        if (start is None or year >= start) and (end is None or year <= end):
            return label
    return None


def period_model_paths(label: str) -> dict[str, Path]:
    """Artifact paths for a single per-period model."""
    return {
        "model": EMBED_OUT / f"ft_period_{label}.model",
        "kv": EMBED_OUT / f"ft_period_{label}.kv",
        "train_txt": TOKENS_DIR / f"fasttext_train_{label}.txt",
    }


def ensure_dirs() -> None:
    """Create all output/intermediate dirs (idempotent). Call at the top of each script."""
    for d in (PROCESSED_DIR, TOKENS_DIR, EMBED_OUT, TABLES_OUT, FIGURES_OUT, CODEBOOK_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Importer shim
# --------------------------------------------------------------------------- #
# The sibling scripts have leading-digit names too, so we share config by file path
# rather than a normal `import`. Each script does:
#
#     import importlib.util, pathlib
#     _spec = importlib.util.spec_from_file_location(
#         "cfg", pathlib.Path(__file__).with_name("00_config.py"))
#     cfg = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(cfg)
#
# (A tiny helper `load_config()` is duplicated at the top of each script to keep them
#  standalone-runnable from any working directory.)
