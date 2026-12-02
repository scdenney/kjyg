# -*- coding: utf-8 -*-
"""Stage 6 / 01 -- the article texts and the comparison design for pairwise scaling.

Articles: one row per article id (sha1 of title||year_issue, first 16 hex; drop_duplicates on it,
as every density script does), empty bodies dropped. The body is cleaned as Stage 5 cleans it
(OCR line wraps undone, the PDF-layer issue colophon cut, whitespace collapsed) and cut at
CHAR_CAP characters with a trailing […] so that two articles fit one request.

Pairs, following the DiGiuseppe & Flynn design as replicated in jev-replication-2026
(llama3_405b_comparisons.R:106-124): every article draws K random distinct opponents; unordered
duplicates are dropped, so each article sits in about 2K comparisons. Pairing is global, not
within era, so all scores sit on one scale. The orientation (which article is id1) is random.
The comparison graph must be connected (a BT scale is only identified within a component).
TEST_SHARE of pairs are held out (the textscale-style validation split, by pair because a BT
model cannot score an unseen article), and RETEST pairs are asked of Jev a second time.

Writes data/processed/pairwise/articles.parquet  id, year_issue, year, quarter, t, era, title,
                                                 text, chars_full, truncated
       data/processed/pairwise/pairs.parquet     pair_id, id1, id2, split, retest
and JSONL copies of both for the ALICE venv (no pandas there).

    uv run --no-project --with pandas --with pyarrow --with numpy python code/06_pairwise/01_build_pairs.py
"""
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/processed/pairwise"
SEED = 20260930
K = 8                # opponents drawn per article
CHAR_CAP = 8000      # characters of body per article (p90 of article length is ~8,200)
TEST_SHARE = 0.10
N_RETEST = 500


def clean(text) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace("．", ".").replace("，", ",").replace("？", "?")
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.split(r"주체\d{3}\(\d{4}\)년\s*제\d호\s*경제연구\s*\(루계|편\s*집\s*위\s*원\s*회\s*낸\s*곳|ISSN\s*\d", text)[0]
    return re.sub(r"\s{2,}", " ", text).strip()


def era(year: int) -> str:
    return "KIS" if year <= 1994 else ("KJI" if year <= 2011 else "KJU")


def connected(n: int, a: np.ndarray, b: np.ndarray) -> bool:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in zip(a, b):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    return len({find(i) for i in range(n)}) == 1


def main():
    c = pd.read_parquet(ROOT / "data/corpus/kjyg.parquet", columns=["title", "year_issue", "content"])
    c["id"] = [hashlib.sha1(f"{t}||{y}".encode()).hexdigest()[:16] for t, y in zip(c.title, c.year_issue)]
    c = c.drop_duplicates("id", keep="first").reset_index(drop=True)
    c["body"] = c.content.map(clean)
    n_empty = int((c.body == "").sum())
    c = c[c.body != ""].reset_index(drop=True)
    c["year"] = c.year_issue.str[:4].astype(int)
    c["quarter"] = c.year_issue.str[5:].astype(int)
    c["t"] = (c.year - 1987) * 4 + c.quarter - 1
    c["era"] = c.year.map(era)
    c["chars_full"] = c.body.str.len()
    c["truncated"] = c.chars_full > CHAR_CAP
    c["text"] = [b[:CHAR_CAP].rstrip() + " […]" if tr else b for b, tr in zip(c.body, c.truncated)]
    arts = c[["id", "year_issue", "year", "quarter", "t", "era", "title", "text", "chars_full", "truncated"]]

    rng = np.random.default_rng(SEED)
    n = len(arts)
    seen, pa, pb = set(), [], []
    for i in range(n):
        for j in rng.choice(np.delete(np.arange(n), i), size=K, replace=False):
            key = (min(i, int(j)), max(i, int(j)))
            if key in seen:
                continue
            seen.add(key)
            if rng.random() < 0.5:                    # random orientation
                pa.append(key[0]); pb.append(key[1])
            else:
                pa.append(key[1]); pb.append(key[0])
    pa, pb = np.array(pa), np.array(pb)
    assert connected(n, pa, pb), "comparison graph is not connected"
    m = len(pa)
    split = np.full(m, "train", dtype=object)
    split[rng.permutation(m)[:round(TEST_SHARE * m)]] = "test"
    retest = np.zeros(m, dtype=bool)
    retest[rng.permutation(m)[:N_RETEST]] = True
    ids = arts.id.to_numpy()
    pairs = pd.DataFrame({"pair_id": [f"p{k:05d}" for k in range(m)], "id1": ids[pa], "id2": ids[pb],
                          "split": split, "retest": retest})

    OUT.mkdir(parents=True, exist_ok=True)
    arts.to_parquet(OUT / "articles.parquet", index=False)
    pairs.to_parquet(OUT / "pairs.parquet", index=False)
    arts.to_json(OUT / "articles.jsonl", orient="records", lines=True, force_ascii=False)
    pairs.to_json(OUT / "pairs.jsonl", orient="records", lines=True, force_ascii=False)
    deg = pd.concat([pairs.id1, pairs.id2]).value_counts()
    pair_chars = arts.set_index("id").text.str.len()
    pc = pair_chars[pairs.id1].to_numpy() + pair_chars[pairs.id2].to_numpy()
    print(f"[pairs] {n:,} articles ({n_empty} empty dropped; {int(arts.truncated.sum())} truncated at {CHAR_CAP:,} chars); "
          f"{m:,} unique pairs ({int((split == 'test').sum()):,} test, {N_RETEST} retest); "
          f"comparisons per article median {deg.median():.0f} (min {deg.min()}, max {deg.max()}); "
          f"pair text chars mean {pc.mean():,.0f}, max {pc.max():,}; connected")


if __name__ == "__main__":
    main()
