"""Rank OCR pages for targeted review (Qwen bulk OCR + Opus spot review).

For every page of a run, after postcorrect.correct() and confusion.correct():
  - screen:   words holding a 3-character sequence never seen in v1 (see screen_vocab.py),
              minus author names from the v1 corpus and the supplement manifest
  - lexicon:  near-misses of seed_terms.csv terms (anchor, adjacent, marker, external_flag):
              a same-length string one character away from a term of 3+ characters; these move
              net_density
  - leader:   김정은 left in a pre-2010 page (should be 0 after correction)
  - disagree: hangul CER between this run and each second-reader run, when given
risk = screen per 1,000 chars + 5 x lexicon + 20 x leader + 100 x mean disagreement.

Writes review_queue.csv (one row per page, by risk) and review_items.csv (one row per
flag, with context) into the run directory. Reviewed corrections go in
data/processed/ocr/review/fixes.jsonl (see review_fixes.py).

    uv run --no-project --with pandas --with pyarrow --with rapidfuzz python \
        code/01b_ocr/build_review_queue.py data/processed/ocr/output/full_qwen36 \
        [--second data/processed/ocr/output/pilot_paddle ...]
"""

import argparse
import collections
import json
import re
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein

import confusion
from postcorrect import correct

ROOT = Path(__file__).resolve().parents[2]
HANGUL = re.compile(r"[가-힣]+")
ONLY_HANGUL = re.compile(r"[^가-힣]")


def load_run(run: Path) -> dict[tuple[str, int], dict]:
    pages = {}
    for f in sorted(run.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                pages[(f.stem, r["page"])] = r
    return pages


def year_of(r: dict) -> int:
    return int(r["book_id"].split("_")[1][:4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--second", nargs="*", default=[])
    args = ap.parse_args()
    run = Path(args.run)

    corpus = pd.read_parquet(ROOT / "data/corpus/kjyg_v1.parquet")
    tri = collections.Counter()
    for text in corpus.content.fillna(""):
        for w in HANGUL.findall(text):
            tri.update(w[i:i + 3] for i in range(len(w) - 2))
    man = pd.read_csv(ROOT / "data/raw/supplement_2026-09/MANIFEST.csv", dtype=str)
    names = set()
    for a in pd.concat([corpus.author, man.author]).dropna():
        names.update(w for w in HANGUL.findall(a) if len(w) >= 2)
    terms = pd.read_csv(ROOT / "codebook/seed_terms.csv")
    terms = set(terms[terms.role.isin(["anchor", "adjacent", "marker", "external_flag"])].term_ko)
    near_terms = {t for t in terms if len(t) >= 3}  # one character off a 2-character term is noise
    seconds = [load_run(Path(s)) for s in args.second]

    pages, items = [], []
    for (stem, page), r in sorted(load_run(run).items()):
        text, _ = correct(r["text"], year_of(r))
        text, _ = confusion.correct(text)
        h = ONLY_HANGUL.sub("", text)
        n_screen = n_lex = 0
        for m in HANGUL.finditer(text):
            w = m.group()
            ctx = text[max(0, m.start() - 15):m.end() + 15].replace("\n", " ")
            if w not in names and any(tri[w[i:i + 3]] == 0 for i in range(len(w) - 2)):
                n_screen += 1
                items.append({"stem": stem, "page": page, "kind": "screen", "word": w, "context": ctx})
            for t in near_terms:
                for i in range(len(w) - len(t) + 1):
                    s = w[i:i + len(t)]
                    near = s != t and s not in terms and Levenshtein.distance(s, t) == 1
                    # count it only if the surrounding word holds an unseen trigram at that spot
                    if near and any(tri[w[j:j + 3]] == 0
                                    for j in range(max(0, i - 2), min(len(w) - 2, i + len(t)))):
                        n_lex += 1
                        items.append({"stem": stem, "page": page, "kind": f"lexicon~{t}", "word": w,
                                      "context": ctx})
        n_leader = text.count("김정은") if year_of(r) < 2010 else 0
        dis = []
        for sec in seconds:
            if (stem, page) in sec:
                o = ONLY_HANGUL.sub("", sec[(stem, page)]["text"])
                dis.append(Levenshtein.distance(h, o) / max(1, len(h)))
        mean_dis = sum(dis) / len(dis) if dis else 0.0
        risk = 1000 * n_screen / max(1, len(h)) + 5 * n_lex + 20 * n_leader + 100 * mean_dis
        pages.append({"stem": stem, "page": page, "chars": len(h), "screen": n_screen, "lexicon": n_lex,
                      "leader": n_leader, "disagree": round(mean_dis, 4), "risk": round(risk, 2),
                      "page_type": r.get("page_type", "")})

    q = pd.DataFrame(pages).sort_values("risk", ascending=False)
    q.to_csv(run / "review_queue.csv", index=False)
    pd.DataFrame(items).to_csv(run / "review_items.csv", index=False)
    print(f"{len(q)} pages, {len(items)} flags -> {run}/review_queue.csv, review_items.csv")
    print(q.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
