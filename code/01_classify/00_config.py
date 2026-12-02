"""
00_config.py — Stage 1 (LLM classification) configuration.

Single source of truth for every path, model id, label schema, and decoding
parameter used by the Stage 1 classification scripts (01_build_prompt.py,
02_classify_articles.py, 03_validate_sample.py).

DESIGN RULES (house conventions):
  - This is the ONE place absolute-ish anchoring happens. Everything is derived
    from PROJECT_ROOT, which is computed relative to THIS file (two levels up:
    code/01_classify/ -> code/ -> <project root>). No other script hardcodes a
    path.
  - The model id is a config variable so the same pipeline runs the 2.4B, 7.8B,
    or 32B EXAONE checkpoint without touching inference code.
  - Decoding is deterministic (temperature=0, fixed seed) so a rerun reproduces
    labels exactly — required for the resumable design in 02_classify_articles.py.

INPUTS (read by downstream scripts, not by this file):
  - data/corpus/kjyg.parquet                 the 3,136-article corpus (v2; v1 archived as kjyg_v1.parquet)
  - codebook/reform_definition.md            the construct (3-valued reform/retrench/neither)
  - codebook/codebook.md                     subtype definitions + decision rules
  - codebook/labeled_examples.jsonl          few-shot exemplars (13: 8 reform / 4 neither / 1 retrench,
        each with sector + rationale; covers 5 of 6 subtypes + one external_opening=true case;
        TODO placeholders filtered out by load_fewshot_examples)
  (codebook resolved — see codebook/DECISIONS.md; minor residuals are edge cases that do not
   change this schema.)

OUTPUTS (written by downstream scripts):
  - outputs/classification/labels.jsonl      one JSON row per article. INTERFACE CONTRACT (matches
        CLAUDE.md): {article_id, year_issue, reform_class, subtypes[], external_opening, sector,
        confidence, rationale, model, prompt_version}. Stage 3 joins on `year_issue`.
  - outputs/classification/run_meta.json     run provenance (model, prompt hash, date)
  - outputs/classification/validation/...    hand-validation sheets + agreement stats

HOW TO USE:
  This module is imported, not run. From any Stage 1 script:
      import importlib.util, sys
      # (scripts in this dir add the dir to sys.path then `import config as cfg`)
  See 02_classify_articles.py for the canonical import shim (filenames start
  with digits, so they cannot be imported by name directly).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths — all derived from this file's location; nothing hardcoded.
# ---------------------------------------------------------------------------
# code/01_classify/00_config.py -> parents[2] == project root
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[2]

# Inputs
CORPUS_PATH = PROJECT_ROOT / "data" / "corpus" / "kjyg.parquet"
CODEBOOK_DIR = PROJECT_ROOT / "codebook"
REFORM_DEFINITION_PATH = CODEBOOK_DIR / "reform_definition.md"
CODEBOOK_PATH = CODEBOOK_DIR / "codebook.md"
FEWSHOT_PATH = CODEBOOK_DIR / "labeled_examples.jsonl"
SEED_TERMS_PATH = CODEBOOK_DIR / "seed_terms.csv"                     # keyword priors (respect `role`)
DECISIONS_PATH = CODEBOOK_DIR / "DECISIONS.md"                        # the resolved sign-offs

# Outputs
CLASSIFICATION_DIR = PROJECT_ROOT / "outputs" / "classification"
LABELS_PATH = CLASSIFICATION_DIR / "labels.jsonl"                    # one row per article
# Run provenance is written as a SIBLING of the actual output file
# (<labels>.meta.json), so per-model / EN-vs-KO runs each keep their own provenance
# and 08_cross_model.py can read each run's prompt_version. RUN_META_PATH below is
# only the meta path for the default LABELS_PATH; --out runs get <out>.meta.json.
RUN_META_PATH = LABELS_PATH.with_suffix(".meta.json")               # default-output provenance
VALIDATION_DIR = CLASSIFICATION_DIR / "validation"                   # hand-validation artifacts

# Intermediate/large artifacts (gitignored). Stage 1 is light, but keep the
# convention available for caches (e.g. a tokenized-prompt dump).
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# Model — EXAONE (LG AI Research), bilingual KO/EN instruct family.
# Swap MODEL_ID to scale: 2.4B (fast/cheap) -> 7.8B (default) -> 32B (best).
# Keep these as the only place model identity lives so the SLURM script and the
# run-meta provenance agree.
# ---------------------------------------------------------------------------
MODEL_ID = "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct"   # default
# Alternatives (uncomment / pass via --model-id override in 02_classify_articles.py):
#   "LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct"   # smallest, fits a MIG slice
#   "LGAI-EXAONE/EXAONE-3.5-32B-Instruct"    # largest, needs full A100 (or 4-bit)

# A short, filesystem-safe label derived from MODEL_ID, used in output filenames
# and the run_meta record so multiple model runs do not collide.
MODEL_LABEL = MODEL_ID.split("/")[-1].lower().replace(".", "_").replace("-", "_")

# ---------------------------------------------------------------------------
# Decoding parameters — deterministic by design.
# temperature=0 + fixed SEED => identical output on rerun => safe resume.
# ---------------------------------------------------------------------------
TEMPERATURE = 0.0
SEED = 42
MAX_NEW_TOKENS = 512          # room for the JSON even if the model writes a longer rationale
MAX_MODEL_LEN = 32768         # EXAONE-3.5 native context. The ~6-7K-token codebook system
                              # prompt + 12 few-shot + a full article can exceed 16K, and Ollama
                              # truncates from the FRONT (= the codebook) — 32K removes that risk.
# env-controllable so the A/B can flip them per-run on the cluster without editing files
FORMAT_JSON = os.environ.get("KJYG_FORMAT_JSON", "1") != "0"  # grammar-constrained JSON decoding
PROMPT_LANG = os.environ.get("KJYG_PROMPT_LANG", "en")        # "en" | "ko" — instruction language

# Batch size for the vLLM generate() call (number of prompts handed to the
# engine at once). vLLM schedules internally; this mostly bounds memory of the
# Python-side list. Tune down for the 32B model on a MIG slice.
BATCH_SIZE = 64

# How much of each article body to feed the model. Full text is preferred for
# accuracy, but very long PDFs (2019/2020 full-issue extractions) can blow the
# context window. Truncate to this many characters of `content` if needed.
# Set to None to never truncate (relies on MAX_MODEL_LEN to protect the engine).
CONTENT_CHAR_LIMIT = 12000    # TODO: revisit once token-length distribution is known

# ---------------------------------------------------------------------------
# Label schema — RESOLVED against the codebook (see codebook/DECISIONS.md).
#   PRIMARY label `reform_class` is THREE-VALUED: reform / retrench / neither.
#   `subtypes` is MULTI-LABEL (a list; the journal's domains move independently).
#   `external_opening` and `sector` are ORTHOGONAL flags, NOT part of reform_class
#   (D1: external opening is off the core reform axis; D2: agriculture is a sector
#   flag, not a subtype).
# The model is constrained to these enums; anything else is normalized and flagged
# (see 02_classify_articles.py).
# ---------------------------------------------------------------------------
# Primary three-valued reform class (D1/D2/D3 — matches codebook/reform_definition.md).
#   reform   = advocates/justifies loosening toward decentralized/market mechanisms
#   retrench = advocates re-centralization / defends the orthodox plan / property
#   neither  = ideological/eulogy/mobilization/descriptive, no allocative push
REFORM_CLASSES = ["reform", "retrench", "neither"]

# Reform subtypes (MULTI-LABEL). The model returns the SUBSET present (possibly
# empty for `neither`; for `reform`/`retrench` it tags the domain(s) at issue).
# `trade_decentralization` is DOMESTIC devolution only — external opening is the
# separate `external_opening` flag below (D1). These 6 IDs are the closed set and
# must match codebook/codebook.md and codebook/seed_terms.csv exactly.
REFORM_SUBTYPES = [
    "enterprise_autonomy",        # 기업소/농장 자율성, 사회주의기업책임관리제, 독립채산제, 포전담당
    "trade_decentralization",     # 무역 권한의 국내 분권화 (who-decides) — NOT external opening
    "price_marketization",        # 가격·시장 기능, 가치법칙, 상품화폐관계
    "incentives_distribution",    # 분배·물질적 자극, 번수입/사회순소득에 의한 분배
    "finance_banking",            # 재정·은행·금융, 화폐류통, 신용
    "other",                      # reform/retrench-present but unnamed
]

# ORTHOGONAL FLAGS (independent of reform_class) ----------------------------
# external_opening: does the article advocate/discuss inbound foreign capital /
# SEZ / 경제개발구 / 합영·합작 / 라선·개성? Tracked as a SEPARATE lead/lag arm; it
# is NOT evidence for/against domestic reform_class (D1, Ward heuristics #6/#7).
EXTERNAL_OPENING = [True, False]

# sector: which economic sector the article is about (carries the agriculture cut
# without a brittle low-N subtype — D2). Aligns with policy_timeline.csv category.
SECTORS = ["industry", "agriculture", "services", "general"]

# Confidence enum the model self-reports (calibration in 03_validate_sample.py).
CONFIDENCE_LEVELS = ["high", "medium", "low"]

# The exact JSON keys the model must emit. Parsing in 02 keys off these.
#   reform_class: one of REFORM_CLASSES
#   subtypes:     list[str], subset of REFORM_SUBTYPES (may be empty)
#   external_opening: bool
#   sector:       one of SECTORS
OUTPUT_KEYS = ["reform_class", "subtypes", "external_opening", "sector", "confidence", "rationale"]

# ---------------------------------------------------------------------------
# Prompt versioning — every label row records which prompt produced it so a
# codebook revision forces a clean re-run rather than silently mixing versions.
# Bump PROMPT_VERSION whenever the codebook or the system prompt changes.
# ---------------------------------------------------------------------------
PROMPT_VERSION = "v5-review-13fs"   # post-adversarial-review: 13 few-shot (8/4/1, +incentives
                                    # +external_opening), TODO/rationale fixes, constrained JSON, 32K ctx


def article_id(title: str, year_issue: str) -> str:
    """Stable article id = short hash of title + year_issue.

    Used as the join key everywhere (labels.jsonl, validation sheets, and the
    eventual merge back into the quarterly time series). Deterministic and
    independent of row order, so the resumable run can skip already-done ids.
    """
    h = hashlib.sha1(f"{title}||{year_issue}".encode("utf-8")).hexdigest()
    return h[:16]


def ensure_output_dirs() -> None:
    """Create output directories if missing (idempotent)."""
    for d in (CLASSIFICATION_DIR, VALIDATION_DIR, PROCESSED_DIR):
        d.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    # Sanity print so `python 00_config.py` shows the resolved configuration.
    print("Stage 1 classification config")
    print(f"  PROJECT_ROOT        {PROJECT_ROOT}")
    print(f"  CORPUS_PATH         {CORPUS_PATH}  (exists={CORPUS_PATH.exists()})")
    print(f"  CODEBOOK_DIR        {CODEBOOK_DIR}")
    print(f"    reform_definition {REFORM_DEFINITION_PATH.exists()}")
    print(f"    codebook.md       {CODEBOOK_PATH.exists()}")
    print(f"    labeled_examples  {FEWSHOT_PATH.exists()}")
    print(f"  LABELS_PATH         {LABELS_PATH}")
    print(f"  MODEL_ID            {MODEL_ID}")
    print(f"  MODEL_LABEL         {MODEL_LABEL}")
    print(f"  PROMPT_VERSION      {PROMPT_VERSION}")
    print(f"  REFORM_CLASSES      {REFORM_CLASSES}")
    print(f"  REFORM_SUBTYPES     {REFORM_SUBTYPES}  (multi-label)")
    print(f"  EXTERNAL_OPENING    {EXTERNAL_OPENING}  (orthogonal flag)")
    print(f"  SECTORS             {SECTORS}  (orthogonal flag)")
    print(f"  OUTPUT_KEYS         {OUTPUT_KEYS}")
