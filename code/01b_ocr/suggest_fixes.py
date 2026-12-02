"""Suggest one-syllable corrections for words the trigram screen flags.

For a flagged word, every syllable that sits in an unseen trigram is tried against the
syllables the v1 corpus actually uses in that context (the intersection of what follows
the two syllables before it, what precedes the two after it, and what sits between its
neighbours). A candidate is kept only if it removes every unseen trigram; the best one is
the candidate whose new trigrams are most frequent in v1. 경제전설 -> 경제건설 is the
typical case: a single misread syllable with a clear corpus-backed alternative.

Output (review_candidates.csv in the run dir): one row per flagged word type with its
suggestion, score (min corpus count of the new trigrams), how many pages and times it
occurs, and a sample context. It is a review list; nothing is applied automatically.

    uv run --no-project --with pandas --with pyarrow python code/01b_ocr/suggest_fixes.py \
        data/processed/ocr/output/full_qwen36
"""

import collections
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HANGUL = re.compile(r"[가-힣]+")


def main(run: Path):
    tri = collections.Counter()
    for text in pd.read_parquet(ROOT / "data/corpus/kjyg_v1.parquet").content.fillna(""):
        for w in HANGUL.findall(text):
            tri.update(w[i:i + 3] for i in range(len(w) - 2))
    after, before, between = (collections.defaultdict(set) for _ in range(3))
    for t in tri:
        after[t[:2]].add(t[2])
        before[t[1:]].add(t[0])
        between[t[0] + t[2]].add(t[1])

    items = pd.read_csv(run / "review_items.csv")
    items = items[items.kind == "screen"]
    rows = []
    for w, g in items.groupby("word"):
        best = None
        for i in range(len(w)):
            covering = [j for j in range(max(0, i - 2), min(len(w) - 2, i + 1))]
            if not any(tri[w[j:j + 3]] == 0 for j in covering):
                continue
            cands = None
            if i >= 2:
                cands = set(after[w[i - 2:i]])
            if i + 2 < len(w):
                s = before[w[i + 1:i + 3]]
                cands = s if cands is None else cands & s
            if 1 <= i < len(w) - 1:
                s = between[w[i - 1] + w[i + 1]]
                cands = s if cands is None else cands & s
            for c in cands or ():
                v = w[:i] + c + w[i + 1:]
                if all(tri[v[j:j + 3]] > 0 for j in range(len(v) - 2)):
                    score = min(tri[v[j:j + 3]] for j in covering)
                    if best is None or score > best[1]:
                        best = (v, score)
        rows.append({"word": w, "suggestion": best[0] if best else "", "score": best[1] if best else 0,
                     "n": len(g), "pages": g[["stem", "page"]].drop_duplicates().shape[0],
                     "where": ";".join(f"{s}:{p}" for s, p in g[["stem", "page"]].drop_duplicates().values[:6]),
                     "context": g.context.iloc[0]})
    df = pd.DataFrame(rows).sort_values(["score", "n"], ascending=False)
    df.to_csv(run / "review_candidates.csv", index=False)
    has = df.suggestion != ""
    print(f"{len(df)} flagged word types; {has.sum()} with a one-syllable corpus-backed suggestion")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
