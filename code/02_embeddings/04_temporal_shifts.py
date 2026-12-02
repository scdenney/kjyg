"""
Stage 2 / Step 04 — Diachronic embeddings: align per-period models & measure semantic shift.

WHAT
    Per-period fastText spaces (from 02 --per-period) are NOT comparable out of the box:
    each training run lands in an arbitrarily rotated/reflected coordinate system, so raw
    cosine distances between the "same" word across periods are meaningless. We fix this
    with ORTHOGONAL PROCRUSTES alignment (the Hamilton/Kulkarni diachronic-embeddings
    recipe): map every period's space onto a common reference space using a rotation
    learned from shared-vocabulary anchor words, then measure how far each reform term
    moves between adjacent periods (and vs. the reference).

WHY orthogonal Procrustes (not just retrofitting / one model)
    * Orthogonal (rotation+reflection only, no scaling/shear) preserves cosine geometry
      WITHIN each period while making spaces comparable ACROSS periods — exactly what a
      semantic-shift measurement needs.
    * Anchors = words shared by both vocabularies (optionally the most frequent / most
      stable ones), so the rotation is estimated from common ground, and the *movement*
      we then measure for reform terms is signal, not coordinate noise.
    Method, precisely, to align matrix B onto reference A over shared anchors:
        M = Bᵀ A ;  U, _, Vᵀ = SVD(M) ;  R = U Vᵀ ;  B_aligned = B R   (R orthogonal).

WHAT WE MEASURE (per reform term, per period transition)
    * cosine displacement: 1 − cos( v_term^period_t_aligned , v_term^period_{t+1}_aligned )
      Larger = the term's meaning/usage neighborhood shifted more.
    * (optional) neighbor turnover: Jaccard distance between the term's top-k neighbor sets
      across periods — a more interpretable, vocabulary-level view of shift.

INPUTS
    outputs/embeddings/ft_period_<P>.kv   (per-period vectors from 02 --per-period)
    codebook/seed_terms.csv               (terms to track; reuses the Stage-2 seed list)
    [optional] outputs/tables/vocab_candidates.csv with keep==1 (the curated lexicon, if ready)
OUTPUTS
    outputs/tables/temporal_shift.csv     (long: term × transition × shift metrics)
    outputs/tables/temporal_neighbors_<P>.csv  (top-k neighbors of each tracked term, per period)

REFERENCE SPACE
    We align every period to the LAST period (most recent, KJU) by default so shifts read
    "distance travelled to reach present-day usage." Configurable via --reference.

HOW TO RUN
    # first ensure per-period models exist:
    python code/02_embeddings/02_train_fasttext.py --per-period
    python code/02_embeddings/04_temporal_shifts.py
    python code/02_embeddings/04_temporal_shifts.py --topk 20 --reference KIS

CAVEATS (flag for the writeup)
    * Per-period vocab thinning: with the coarse ERA bins KIS (≤1994) is the smallest;
      min_count=5 can drop reform terms there. Check token counts printed by 01 and the
      'present_in_all_periods' flag in the output before interpreting a shift.
    * fastText subwords mean a term is *vectorizable* even when OOV, but a shift computed
      purely from subwords (term never seen in that period) is weak evidence — we record
      in_vocab flags so the expert can down-weight those.
    * Procrustes assumes comparable training; keep bucket/min_n/max_n identical across
      periods (they are, via 00_config). Do NOT change hyperparameters between periods.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def load_config():
    spec = importlib.util.spec_from_file_location(
        "cfg", Path(__file__).resolve().with_name("00_config.py")
    )
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg


cfg = load_config()


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _load_period_kv(label: str):
    from gensim.models import KeyedVectors, FastText  # lazy
    p = cfg.period_model_paths(label)
    if Path(p["kv"]).exists():
        return KeyedVectors.load(str(p["kv"]))
    if Path(p["model"]).exists():
        return FastText.load(str(p["model"])).wv
    return None


def _load_tracked_terms() -> list[str]:
    """Terms to follow over time: curated keep==1 lexicon if available, else raw seeds."""
    curated = cfg.TABLES_OUT / "vocab_candidates.csv"
    if curated.exists():
        c = pd.read_csv(curated, dtype=str).fillna("")
        kept = c.loc[c.get("keep", "") == "1", "neighbor"].str.lower().tolist()
        seed_set = c["seed"].str.lower().tolist()
        terms = sorted(set(kept) | set(seed_set))
        if terms:
            print(f"[04] tracking {len(terms)} terms from curated vocab_candidates.csv (keep==1 + seeds).")
            return terms
    # Fall back to raw seeds. Accept curated {term_ko,...} or minimal {term,...} schema.
    seeds = pd.read_csv(cfg.SEED_TERMS_CSV, dtype=str).fillna("")
    # Respect `role` (D3): drop context_only seeds (e.g. 예비) from tracking.
    if "role" in seeds.columns:
        seeds = seeds[seeds["role"] != "context_only"]
    col = "term_ko" if "term_ko" in seeds.columns else "term"
    terms = sorted(set(seeds[col].str.strip().str.lower()))
    print(f"[04] tracking {len(terms)} raw seed terms (no curated lexicon yet).")
    return terms


# --------------------------------------------------------------------------- #
# Orthogonal Procrustes alignment
# --------------------------------------------------------------------------- #
def _anchor_words(kv_ref, kv_other, max_anchors: int | None = None) -> list[str]:
    """Shared in-vocabulary words used to estimate the rotation.

    Default: intersection of both vocabularies (gensim orders vocab by frequency, so the
    head of the list is the most frequent — typically the most stable anchors). Optionally
    cap to the top `max_anchors` most frequent shared words.
    TODO (robustness): drop the tracked reform terms themselves from anchors so alignment
    isn't biased toward making them look stationary.
    """
    ref_set = set(kv_ref.key_to_index)
    shared = [w for w in kv_other.index_to_key if w in ref_set]  # frequency-ordered
    if max_anchors is not None:
        shared = shared[:max_anchors]
    return shared


def _procrustes_rotation(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Orthogonal matrix R minimizing ||B R − A||_F.  R = U Vᵀ from SVD(Bᵀ A)."""
    M = B.T @ A
    U, _s, Vt = np.linalg.svd(M)
    return U @ Vt


def _aligned_vector(term, kv, R):
    """Vector of `term` in `kv`'s space, rotated into the reference space by R."""
    # fastText returns a subword vector even for OOV terms.
    return kv.get_vector(term) @ R


def _cosine(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return float("nan")
    return float(np.dot(u, v) / (nu * nv))


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Diachronic semantic shift of reform terms (Procrustes).")
    ap.add_argument("--topk", type=int, default=15, help="neighbors per term per period.")
    ap.add_argument("--reference", default=None,
                    help="period label to align onto (default: last active period).")
    ap.add_argument("--max-anchors", type=int, default=None,
                    help="cap anchor words to top-N most frequent shared words.")
    args = ap.parse_args()

    cfg.ensure_dirs()

    labels = [lab for lab, _s, _e in cfg.active_periods()]
    kvs = {lab: _load_period_kv(lab) for lab in labels}
    missing = [lab for lab, kv in kvs.items() if kv is None]
    if missing:
        print(f"[04] WARN: no model for periods {missing}. "
              f"Run 02_train_fasttext.py --per-period. Proceeding with the rest.")
    labels = [lab for lab in labels if kvs[lab] is not None]
    if len(labels) < 2:
        print("[04] need >=2 period models to measure shift. Aborting.")
        return

    ref_label = args.reference or labels[-1]
    if ref_label not in labels:
        print(f"[04] reference '{ref_label}' has no model; using '{labels[-1]}'.")
        ref_label = labels[-1]
    kv_ref = kvs[ref_label]
    print(f"[04] reference space = {ref_label}")

    # --- learn a rotation from each period into the reference space ----------- #
    rotations: dict[str, np.ndarray] = {}
    for lab in labels:
        kv = kvs[lab]
        if lab == ref_label:
            rotations[lab] = np.eye(kv.vector_size)
            continue
        anchors = _anchor_words(kv_ref, kv, args.max_anchors)
        if len(anchors) < kv.vector_size:
            print(f"[04]   WARN: only {len(anchors)} anchors for {lab} "
                  f"(dim={kv.vector_size}); alignment may be unstable.")
        A = np.vstack([kv_ref.get_vector(w) for w in anchors])  # reference
        B = np.vstack([kv.get_vector(w) for w in anchors])      # to be rotated
        rotations[lab] = _procrustes_rotation(A, B)
        print(f"[04]   aligned {lab} -> {ref_label} on {len(anchors)} anchors.")

    terms = _load_tracked_terms()

    # --- per-period aligned vectors + neighbor tables ------------------------- #
    aligned_vecs: dict[str, dict[str, np.ndarray]] = {lab: {} for lab in labels}
    neighbor_rows: list[dict] = []
    for lab in labels:
        kv, R = kvs[lab], rotations[lab]
        for t in terms:
            aligned_vecs[lab][t] = _aligned_vector(t, kv, R)
            # Neighbor table is computed in the period's OWN (unrotated) space — neighbors
            # are a within-period notion, rotation doesn't change cosine ordering.
            try:
                nbrs = kv.most_similar(t, topn=args.topk)
            except KeyError:
                nbrs = []
            for rank, (nb, cos) in enumerate(nbrs, 1):
                neighbor_rows.append(dict(period=lab, term=t, rank=rank,
                                          neighbor=nb, cosine=round(float(cos), 4),
                                          term_in_vocab=int(t in kv.key_to_index)))
        nb_out = cfg.TABLES_OUT / f"temporal_neighbors_{lab}.csv"
        (pd.DataFrame([r for r in neighbor_rows if r["period"] == lab])
            .to_csv(nb_out, index=False, encoding="utf-8-sig"))
        print(f"[04]   wrote neighbors -> {nb_out.relative_to(cfg.ROOT)}")

    # --- shift metrics: adjacent-period transitions + distance-from-reference - #
    shift_rows: list[dict] = []
    for t in terms:
        present = {lab: (t in kvs[lab].key_to_index) for lab in labels}
        present_all = all(present.values())
        # Adjacent transitions (t_i -> t_{i+1}).
        for a, b in zip(labels[:-1], labels[1:]):
            cos = _cosine(aligned_vecs[a][t], aligned_vecs[b][t])
            shift_rows.append(dict(
                term=t, transition=f"{a}->{b}", from_period=a, to_period=b,
                cosine_similarity=round(cos, 4),
                cosine_displacement=round(1.0 - cos, 4),
                from_in_vocab=int(present[a]), to_in_vocab=int(present[b]),
                present_in_all_periods=int(present_all),
                kind="adjacent",
            ))
        # Distance from each period to the reference period.
        for lab in labels:
            if lab == ref_label:
                continue
            cos = _cosine(aligned_vecs[lab][t], aligned_vecs[ref_label][t])
            shift_rows.append(dict(
                term=t, transition=f"{lab}->{ref_label}(ref)", from_period=lab, to_period=ref_label,
                cosine_similarity=round(cos, 4),
                cosine_displacement=round(1.0 - cos, 4),
                from_in_vocab=int(present[lab]), to_in_vocab=int(present[ref_label]),
                present_in_all_periods=int(present_all),
                kind="vs_reference",
            ))

    shift = pd.DataFrame(shift_rows)
    dest = cfg.TABLES_OUT / "temporal_shift.csv"
    shift.to_csv(dest, index=False, encoding="utf-8-sig")
    print(f"[04] wrote {len(shift)} shift rows -> {dest.relative_to(cfg.ROOT)}")

    # TODO (plotting; lives in outputs/figures/, keep plotting OUT of this compute script
    #       or guard behind a --plot flag so the table step stays cheap/headless):
    #   * line plot: cosine_displacement of each tracked reform term across transitions
    #     (x = transition order, one line per term) -> outputs/figures/temporal_shift_lines.png
    #   * small-multiples of each term's top-k neighbors per period (neighbor turnover) to
    #     show HOW meaning moved, not just that it moved.
    #   * optional 2-D projection (PCA/UMAP) of a term + its neighbors across periods in the
    #     aligned reference space. Use a Korean-glyph-capable font (e.g. NanumGothic) for labels.


if __name__ == "__main__":
    main()
