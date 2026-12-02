"""
Stage 2 / Step 03 — Seed-driven vocabulary expansion (for expert curation).

WHAT
    Load the domain expert's seed terms (codebook/seed_terms.csv), look up each seed's
    k nearest neighbors in the whole-corpus fastText space, and write ONE long candidate
    table the expert can review and accept/reject. The goal is to grow a precise reform-
    discourse lexicon from a small hand-picked seed set, exploiting fastText's subword
    space to surface inflected variants and DPRK-specific synonyms we wouldn't think of.

WHY this matters for the project
    The expanded, curated lexicon feeds (a) Stage 1 prompt/feature design and (b) the
    Stage 3 dictionary-based reform-discourse series as a transparent, auditable complement
    to the LLM labels. Expansion is a SUGGESTION step; nothing enters the lexicon without
    the expert's keep=1 decision.

INPUTS
    codebook/seed_terms.csv         (expert-curated; schema below)
    outputs/embeddings/ft_full.kv   (or ft_full.model) from 02
OUTPUTS
    outputs/tables/vocab_candidates.csv   (long: one row per (seed, neighbor) candidate)

seed_terms.csv SCHEMA (the curated file in codebook/)
    term_ko       : str  — seed surface form in DPRK orthography (e.g. 독립채산제, 실리, 농민시장).
    gloss_en      : str  — English gloss (review aid; not used in computation).
    concept_group : str  — reform subtype/cluster (enterprise_autonomy, price_marketization,
                           trade_decentralization, incentives_distribution, finance_banking, other).
    notes         : str  — expert provenance / cue notes.
    Back-compat: the loader also accepts a minimal {term[,subtype][,note]} schema.
    The reformist source notes in codebook/sources/*.docx are where these were mined from.

OUTPUT TABLE COLUMNS (vocab_candidates.csv)
    seed, seed_subtype, neighbor, cosine, seed_in_vocab, neighbor_in_vocab,
    keep (BLANK — expert fills 1/0), reason (BLANK — expert fills)

HOW TO RUN
    python code/02_embeddings/03_expand_vocab.py
    python code/02_embeddings/03_expand_vocab.py --topk 30 --min-cosine 0.45
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pandas as pd


def load_config():
    spec = importlib.util.spec_from_file_location(
        "cfg", Path(__file__).resolve().with_name("00_config.py")
    )
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg


cfg = load_config()


def _load_kv():
    """Load whole-corpus vectors. Prefer the lighter .kv; fall back to the full .model."""
    from gensim.models import KeyedVectors, FastText  # lazy import

    if cfg.VECTORS_FULL_KV.exists():
        return KeyedVectors.load(str(cfg.VECTORS_FULL_KV))
    if cfg.MODEL_FULL.exists():
        return FastText.load(str(cfg.MODEL_FULL)).wv
    raise FileNotFoundError(
        f"No embeddings found. Run 02_train_fasttext.py first "
        f"(expected {cfg.VECTORS_FULL_KV} or {cfg.MODEL_FULL})."
    )


def _load_seeds() -> pd.DataFrame:
    """Load + normalize seeds to columns: term, subtype, note.

    Accepts the curated schema {term_ko, gloss_en, concept_group, notes} and the minimal
    fallback {term[,subtype][,note]}.
    """
    if not cfg.SEED_TERMS_CSV.exists():
        raise FileNotFoundError(
            f"Seed file not found: {cfg.SEED_TERMS_CSV}. "
            f"Create it (see schema in this script's docstring)."
        )
    raw = pd.read_csv(cfg.SEED_TERMS_CSV, dtype=str).fillna("")
    # Map either schema onto canonical column names. The curated file carries a
    # `role` column (codebook DECISIONS.md, D3): anchor | marker | context_only | external_flag.
    if "term_ko" in raw.columns:
        seeds = pd.DataFrame({
            "term": raw["term_ko"],
            "subtype": raw.get("concept_group", ""),
            "role": raw.get("role", "anchor"),
            "note": raw.get("notes", ""),
        })
    elif "term" in raw.columns:
        seeds = pd.DataFrame({
            "term": raw["term"],
            "subtype": raw.get("subtype", ""),
            "role": raw.get("role", "anchor"),
            "note": raw.get("note", ""),
        })
    else:
        raise ValueError(
            f"{cfg.SEED_TERMS_CSV} must have a 'term_ko' (curated) or 'term' (minimal) column."
        )
    # Respect `role` (D3): NEVER expand `context_only` seeds (e.g. 예비) — their
    # dominant context would pull the neighbourhood toward the mobilization cluster.
    # `external_flag` rows stay (their own `external_opening` subtype keeps them a
    # separate expansion bucket, not mixed into the reform vocabulary).
    n_before = len(seeds)
    seeds = seeds[seeds["role"] != "context_only"].reset_index(drop=True)
    dropped = n_before - len(seeds)
    if dropped:
        print(f"[expand] dropped {dropped} context_only seed(s) from expansion (D3).")
    # Normalize to match the lowercasing done in 01_preprocess.tokenize().
    # NB: multi-eojeol seeds (e.g. '경제관리 개선') won't match a single embedded token;
    # those are flagged by neighbor_in_vocab/seed_in_vocab == 0 for the expert.
    seeds["term"] = seeds["term"].str.strip().str.lower()
    seeds = seeds[seeds["term"].astype(bool)].drop_duplicates("term").reset_index(drop=True)
    return seeds


def main() -> None:
    ap = argparse.ArgumentParser(description="Expand seed vocabulary via fastText neighbors.")
    ap.add_argument("--topk", type=int, default=25, help="neighbors per seed (default 25).")
    ap.add_argument("--min-cosine", type=float, default=0.0,
                    help="drop neighbors below this cosine (default 0.0 = keep all).")
    args = ap.parse_args()

    cfg.ensure_dirs()
    kv = _load_kv()
    seeds = _load_seeds()
    print(f"[03] {len(seeds)} seed terms; topk={args.topk}; vocab={len(kv):,}")

    rows: list[dict] = []
    for _, s in seeds.iterrows():
        term, subtype = s["term"], s["subtype"]
        in_vocab = term in kv.key_to_index
        # fastText returns a vector even for OOV terms (via subwords), so most_similar works
        # regardless; we still record whether the exact form was in-vocabulary for the expert.
        try:
            neighbors = kv.most_similar(term, topn=args.topk)
        except KeyError:
            # Truly unembeddable (e.g. all subwords below bucket) — record and move on.
            print(f"[03]   WARN: no neighbors for seed '{term}' (no subword coverage).")
            neighbors = []
        for nb, cos in neighbors:
            if cos < args.min_cosine:
                continue
            rows.append(dict(
                seed=term,
                seed_subtype=subtype,
                neighbor=nb,
                cosine=round(float(cos), 4),
                seed_in_vocab=int(in_vocab),
                neighbor_in_vocab=int(nb in kv.key_to_index),
                keep="",     # expert fills 1/0
                reason="",   # expert fills
            ))

    out = pd.DataFrame(rows)
    # Sort for review ergonomics: by subtype, then seed, then descending similarity.
    if not out.empty:
        out = out.sort_values(["seed_subtype", "seed", "cosine"],
                              ascending=[True, True, False]).reset_index(drop=True)
    dest = cfg.TABLES_OUT / "vocab_candidates.csv"
    out.to_csv(dest, index=False, encoding="utf-8-sig")  # BOM so Korean opens cleanly in Excel
    print(f"[03] wrote {len(out)} candidate rows -> {dest.relative_to(cfg.ROOT)}")
    print("[03] NEXT: expert fills 'keep'/'reason'; keep==1 rows become the curated lexicon.")


if __name__ == "__main__":
    main()
