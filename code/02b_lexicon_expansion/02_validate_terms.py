# -*- coding: utf-8 -*-
"""Phase 2/3 — ground the extracted candidates and emit the transparent expanded lexicon.

Pools the per-model candidate files from 01_extract_terms.py and runs every candidate
through the grounding stack before it may enter the dictionary:

  GATE 0  in source       -- term occurs in at least one of the articles it was extracted
                             from (added 2026-09-24: a raw extractor output can name a term
                             that is absent from its source article, e.g. an anchor echoed from
                             the prompt; see 04_audit_in_source.py).
  GATE 1  attestation     -- term occurs >= MIN_FREQ times in the corpus (despaced
                             substring). Zero occurrences = hallucination -> dropped.
  GATE 2  discrimination  -- reform-lift = P(term | reform-leaning article) /
                             P(term | corpus baseline) >= MIN_LIFT. Stops generic /
                             boilerplate vocabulary (경제, 당의 령도) from polluting a
                             REFORM dictionary. (kjyg-specific; not in textbook_kr.)
  GATE 3  consensus       -- proposed by >= MIN_MODELS of the kept models.
  (A fourth, fastText-neighbour gate was planned and never implemented.)

A one-off run: the committed outputs/lexicon_expansion/ trace was built on 2026-06-27 at
--min-lift 1.5. Rerunning cannot reproduce it, because 14 of its terms have since been added to
seed_terms.csv and are now rejected as already seeded.

Output: outputs/lexicon_expansion/expanded_lexicon.csv -- one row per candidate with
EVERY gate's value and the accept/reject decision (full transparency: the paper shows the
candidate -> gate -> outcome trace), plus accepted_terms.csv (the additions only).

  python code/02b_lexicon_expansion/02_validate_terms.py
"""
import argparse, csv, hashlib, json, re
from collections import defaultdict
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
# Term discovery was run on the released corpus (v1) with its EXAONE labels; the v2 corpus
# (adopted 2026-09-23) postdates it, so reproduce against v1.
CORPUS = ROOT / "data" / "corpus" / "kjyg_v1.parquet"
SEEDS = ROOT / "codebook" / "seed_terms.csv"
LABELS = ROOT / "outputs" / "classification" / "labels_exaone_7.8b.jsonl"
EXP = ROOT / "outputs" / "lexicon_expansion"

despace = lambda s: re.sub(r"\s+", "", str(s))
def aid(t, yi): return hashlib.sha1(f"{t}||{yi}".encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-freq", type=int, default=5, help="GATE1 corpus attestation")
    ap.add_argument("--min-lift", type=float, default=1.5, help="GATE2 reform enrichment (1.5 built the committed trace)")
    ap.add_argument("--min-models", type=int, default=2, help="GATE3 consensus")
    ap.add_argument("--max-docs", type=int, default=400,
                    help="GATE1b: drop over-common terms (in >max-docs articles ~13%; not reform-specific)")
    ap.add_argument("--min-len", type=int, default=2, help="min despaced term length")
    a = ap.parse_args()

    # --- pool candidates across models ---------------------------------------
    cand_models = defaultdict(set)   # despaced term -> set(models)
    cand_surface = {}                # despaced -> a surface form (for display)
    cand_example = {}                # despaced -> an example article id
    cand_sources = defaultdict(set)  # despaced -> ids of the articles it was extracted from
    files = sorted(EXP.glob("candidates_*.jsonl"))
    if not files:
        raise SystemExit(f"No candidate files in {EXP}. Run 01_extract_terms.py first.")
    for fp in files:
        for line in open(fp, encoding="utf-8"):
            if not line.strip():
                continue
            o = json.loads(line)
            for t in o.get("terms", []):
                d = despace(t)
                if len(d) < a.min_len:
                    continue
                cand_models[d].add(o["model"])
                cand_surface.setdefault(d, t.strip())
                cand_example.setdefault(d, o["id"])
                cand_sources[d].add(o["id"])
    print(f"[validate] pooled {len(cand_models)} distinct candidates from {len(files)} model file(s)")

    # --- corpus + reform-leaning mask ----------------------------------------
    seeds = list(csv.DictReader(open(SEEDS, encoding="utf-8")))
    anchors = [despace(r["term_ko"]) for r in seeds if r.get("role") == "anchor"]
    seed_set = {despace(r["term_ko"]) for r in seeds}
    df = pd.read_parquet(CORPUS, columns=["title", "year_issue", "content"])
    df["content"] = df["content"].fillna(""); df["title"] = df["title"].fillna("")
    df["id"] = [aid(t, yi) for t, yi in zip(df.title, df.year_issue)]
    df = df.drop_duplicates("id")
    df["hay"] = (df.title + df.content).map(despace)
    df["n_anchor"] = df.hay.map(lambda h: sum(1 for x in anchors if x and x in h))
    lab = {}
    if LABELS.exists():
        for l in open(LABELS, encoding="utf-8"):
            if l.strip():
                o = json.loads(l); lab[o["id"]] = o.get("reform_class")
    # Discrimination reference = articles that already carry the trusted hand-seeded
    # market-reform ANCHORS (>=2, the strongly-reform context). Grounding lift in the
    # hand-anchors -- NOT the LLM's contested reform labels -- means the LLM supplies
    # recall (proposing candidates) while the auditable lexicon supplies discrimination.
    # This is non-circular and, crucially, does NOT amplify the model's tendency to read
    # sci-tech / knowledge-economy modernization as "reform" (which validating against the
    # LLM-reform set does). A genuine market-reform term co-occurs with 독립채산제/번수입/
    # 가격/경영권; a 나노산업-type term does not.
    df["reform_lean"] = df.n_anchor >= 2
    hays = df.hay.tolist()
    hay_by_id = dict(zip(df.id, df.hay))
    reform_mask = df.reform_lean.tolist()
    N = len(df); R = sum(reform_mask)
    print(f"[validate] corpus N={N} anchor-context R={R}")

    # --- score every candidate through the gates -----------------------------
    rows = []
    for d, models in cand_models.items():
        docs = sum(1 for h in hays if d in h)             # GATE1 corpus doc-freq
        docs_R = sum(1 for h, m in zip(hays, reform_mask) if m and d in h)
        p_all = docs / N if N else 0.0
        p_R = docs_R / R if R else 0.0
        lift = (p_R / p_all) if p_all > 0 else 0.0
        in_src = sum(1 for i in cand_sources[d] if d in hay_by_id.get(i, ""))
        g0 = in_src >= 1                              # present in a source article
        g1 = a.min_freq <= docs <= a.max_docs        # attested but not ubiquitous-boilerplate
        g2 = lift >= a.min_lift
        g3 = len(models) >= a.min_models
        already = d in seed_set
        accept = g0 and g1 and g2 and g3 and not already
        rows.append({
            "term": cand_surface[d], "term_despaced": d,
            "n_models": len(models), "models": "|".join(sorted(m.split(":")[0] for m in models)),
            "corpus_docs": docs, "reform_docs": docs_R, "reform_lift": round(lift, 2),
            "already_seeded": already, "example_id": cand_example[d],
            "in_source_articles": in_src, "gate0_in_source": g0,
            "gate1_attest": g1, "gate2_discrim": g2, "gate3_consensus": g3,
            "decision": "accept" if accept else "reject",
        })
    out = pd.DataFrame(rows).sort_values(["decision", "reform_lift", "corpus_docs"],
                                         ascending=[True, False, False])
    EXP.mkdir(parents=True, exist_ok=True)
    out.to_csv(EXP / "expanded_lexicon.csv", index=False)
    acc = out[out.decision == "accept"]
    acc.to_csv(EXP / "accepted_terms.csv", index=False)
    print(f"[validate] candidates={len(out)} accepted={len(acc)} "
          f"(gate1 {out.gate1_attest.sum()}, gate2 {out.gate2_discrim.sum()}, gate3 {out.gate3_consensus.sum()})")
    print(f"[validate] wrote {EXP/'expanded_lexicon.csv'} + accepted_terms.csv")
    if len(acc):
        print("\nTop accepted terms by reform-lift:")
        print(acc.head(20)[["term", "n_models", "corpus_docs", "reform_lift"]].to_string(index=False))


if __name__ == "__main__":
    main()
