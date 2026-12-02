# -*- coding: utf-8 -*-
"""Stage 5 / 01 -- cut every article into passages for rhetorical-function coding.

The coding unit is a passage of about four sentences (~350-500 characters), not the article
(articles do several things at once) and not the line (line breaks in this corpus are OCR
wraps, median 96 characters). Sentences are split on the journal's regular sentence ending:
a full stop after 다 / 까 / 요 or after a closing 》 of a quotation. Windows are consecutive,
non-overlapping, four sentences long; a short tail (< 2 sentences) is merged into the
previous window. Each passage carries the preceding passage as context for the coder.

Article ids and the duplicate-title drop follow the density scripts (sha1 of title||year_issue,
first 16 hex, drop_duplicates on it) so passages join to every other table by `id`.

Writes data/processed/function/passages.parquet with
    passage_id, id, year_issue, year, quarter, title, k (0-based position), n_passages,
    n_sent, text, prev_text, chars

    uv run --no-project --with pandas --with pyarrow python code/05_function_coding/01_segment_passages.py
"""
import hashlib
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/processed/function"
WINDOW = 4          # sentences per passage
MIN_SENT_CHARS = 6  # drop fragments shorter than this (stray numerals, headings)

# a sentence ends at a full stop that follows 다/까/요 or a closing quotation mark
_SPLIT = re.compile(r"(?<=[다까요》])\s*\.\s*|(?<=[다까요]\.》)\s*")


def sentences(text: str) -> list[str]:
    if not isinstance(text, str):                        # empty article (NaN content)
        return []
    text = text.replace("．", ".").replace("，", ",").replace("？", "?")   # fullwidth punctuation in some issues
    text = re.sub(r"\s*\n\s*", " ", text)                # undo OCR line wraps
    # the PDF text layers (2019-4, 2020-3) append the issue colophon to the last article; cut it
    text = re.split(r"주체\d{3}\(\d{4}\)년\s*제\d호\s*경제연구\s*\(루계|편\s*집\s*위\s*원\s*회\s*낸\s*곳|ISSN\s*\d", text)[0]
    text = re.sub(r"\s{2,}", " ", text).strip()
    out = []
    for s in _SPLIT.split(text):
        s = s.strip()
        if len(s) >= MIN_SENT_CHARS:
            out.append(s if s.endswith(("다", "까", "요", "》", ".")) else s)
    return out


def windows(sents: list[str]) -> list[list[str]]:
    chunks = [sents[i:i + WINDOW] for i in range(0, len(sents), WINDOW)]
    if len(chunks) > 1 and len(chunks[-1]) < 2:            # merge a one-sentence tail
        chunks[-2].extend(chunks.pop())
    return chunks


def main():
    c = pd.read_parquet(ROOT / "data/corpus/kjyg.parquet")
    c["id"] = [hashlib.sha1(f"{t}||{y}".encode()).hexdigest()[:16] for t, y in zip(c.title, c.year_issue)]
    c = c.drop_duplicates("id", keep="first").reset_index(drop=True)
    rows = []
    for r in c.itertuples(index=False):
        sents = sentences(r.content)
        if not sents:
            continue
        chunks = windows(sents)
        prev = ""
        for k, ch in enumerate(chunks):
            text = " ".join(s if s.endswith(("》", ".")) else s + "." for s in ch)
            rows.append({"passage_id": f"{r.id}_{k:03d}", "id": r.id, "year_issue": r.year_issue,
                         "year": int(r.year_issue[:4]), "quarter": int(r.year_issue[5:]),
                         "title": r.title, "k": k, "n_passages": len(chunks), "n_sent": len(ch),
                         "text": text, "prev_text": prev, "chars": len(text)})
            prev = text
    p = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    p.to_parquet(OUT / "passages.parquet", index=False)
    # what a coder sees, as JSON lines: the coders on ALICE and ai2 read this file (no pandas there).
    # It carries no year, issue or quarter, so the date never reaches a model.
    p[["passage_id", "id", "title", "text", "prev_text", "chars"]].to_json(
        OUT / "passages.jsonl", orient="records", lines=True, force_ascii=False)
    per_art = p.groupby("id").size()
    print(f"[segment] {len(p):,} passages from {p.id.nunique():,} articles; "
          f"per article median {per_art.median():.0f}, chars median {p.chars.median():.0f} "
          f"(p10 {p.chars.quantile(.1):.0f}, p90 {p.chars.quantile(.9):.0f}); "
          f"total chars {p.chars.sum()/1e6:.1f}M")


if __name__ == "__main__":
    main()
