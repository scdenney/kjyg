"""Build data/corpus/kjyg.parquet: v1 plus the 2026-09 supplement. v1 is not modified.

  - 81 v1 rows with empty content get OCR text (Qwen3.6 run, then postcorrect rules, then
    look-alike syllable corrections (confusion.py), then reviewed fixes, then fully verified pages). Each scan is cut at the article's own title:
    the text starts after the `# title` / `저자:` lines that best match the v1 title and stops
    at the next `# ` heading. Source becomes `ocr_2026_09`.
  - 1995-4: OCR of the split spreads, segmented at `# ` headings (toc/front/back pages
    skipped); source `ocr_2026_09`.
  - 2019-4, 2020-3: the nlp_corpora text-layer extractor (kjyg_extract.extract_pdf), the same
    path as the other 2019-2020 rows; source `pdf_text`.

Text cleaning: markdown heading/bold markers and table pipes removed, LaTeX reduced to the
hangul inside \\text{}, footnotes/captions after `=== NOTES ===` kept at the end of the
page, printed line breaks inside a paragraph joined without a space (Stage 1 despaces
before matching, so this does not move the lexical measure).

    uv run --no-project --with pandas --with pyarrow --with pymupdf --with python-docx \
        python code/01b_ocr/build_v2.py data/processed/ocr/output/full_qwen36
"""

import difflib
import json
import re
import sys
from pathlib import Path

import pandas as pd

import confusion
import review_fixes
from postcorrect import correct

ROOT = Path(__file__).resolve().parents[2]
NLP = Path.home() / "Documents/github/resources/nlp_corpora/data/kyongje_yongu"
sys.path.insert(0, str(NLP))
import kjyg_extract as E  # noqa: E402

V1 = ROOT / "data/corpus/kjyg_v1.parquet"
V2 = ROOT / "data/corpus/kjyg.parquet"
RAW = ROOT / "data/raw/supplement_2026-09"
COLS = ["title", "author", "year_issue", "word_count", "file_path", "content", "source"]
SKIP_TYPES = {"toc", "front", "back", "blank"}
despace = lambda s: re.sub(r"\s+", "", str(s))  # noqa: E731


def page_text(stem: str, page: int, rec: dict, fixes: dict) -> tuple[str, list]:
    v = review_fixes.verified(stem, page)
    if v is not None:
        return v, []
    text, _ = correct(rec["text"], int(rec["book_id"].split("_")[1][:4]))
    text, _ = confusion.correct(text)
    return review_fixes.apply(text, fixes.get((stem, page), []))


def clean(text: str) -> str:
    text = re.sub(r"\\text\{([^}]*)\}", r" \1 ", text)
    text = re.sub(r"\$\$.*?\$\$|\$[^$\n]*\$", lambda m: " ".join(re.findall(r"[\uac00-\ud7a3]+", m.group())),
                  text, flags=re.S)
    text = text.replace("=== NOTES ===", "")
    text = re.sub(r"\*\*|__", "", text)
    text = re.sub(r"^\s*\|?[\s:|-]+\|?\s*$", "", text, flags=re.M)  # table rules
    text = text.replace("|", " ")
    paras = []
    for block in re.split(r"\n\s*\n", text):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if lines:
            paras.append("".join(lines) if len(lines) > 1 and max(map(len, lines)) < 40
                         else " ".join(lines))
    return "\n".join(paras)


def headings(text: str) -> list[tuple[int, int, str, str]]:
    """(start, body_start, title, author) for every `# ` heading.

    A long title printed on two lines comes back as consecutive `# ` lines; they are
    merged into one title.
    """
    out = []
    for m in re.finditer(r"^# +.+(?:\s*\n# +.+)*$", text, flags=re.M):
        title = " ".join(t.strip() for t in re.findall(r"^# +(.+)$", m.group(), flags=re.M))
        body = m.end()
        am = re.match(r"\s*\n\s*저자:\s*(.*)\n", text[body:])
        author = am.group(1).strip() if am else ""
        out.append((m.start(), body + (am.end() if am else 0), title, author))
    return out


def plain_title_cut(full: str, title: str, author: str, hs: list) -> tuple[str, str]:
    """Fallback when Qwen printed the article title without `# `: cut at the plain line that
    best matches the v1 title (ratio >= 0.8), skip an author line right after it, and stop at
    the next `# ` heading (the following article). Otherwise keep the whole scan."""
    lines = full.split("\n")
    offsets = [0]
    for ln in lines:
        offsets.append(offsets[-1] + len(ln) + 1)
    ratio = lambda ln: difflib.SequenceMatcher(None, despace(ln), despace(title)).ratio()  # noqa: E731
    k = max(range(len(lines)), key=lambda i: ratio(lines[i]))
    if ratio(lines[k]) < 0.8:
        return full, "no title match: whole scan"
    start = offsets[k + 1]
    for j in range(k + 1, min(k + 4, len(lines))):
        name = despace(re.sub(r"(교수|박사|부교수|학사|원사|준박사|,)", "", str(author)))
        if name and name in despace(lines[j]):
            start = offsets[j + 1]
            break
    nxt = [h[0] for h in hs if h[0] > start]
    return full[start:nxt[0] if nxt else len(full)], f"plain title line {ratio(lines[k]):.2f}"


def load_run(run: Path) -> dict[str, dict[int, dict]]:
    out = {}
    for f in sorted(run.glob("*.jsonl")):
        pages = {}
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                pages[r["page"]] = r
        out[f.stem] = pages
    return out


def main(run: Path):
    v1 = pd.read_parquet(V1)
    ocr, fixes = load_run(run), review_fixes.load()
    man = pd.read_csv(RAW / "MANIFEST.csv", dtype=str)
    qa = {"articles": [], "issue_1995_4": [], "unapplied_fixes": []}

    v2 = v1.copy()
    for r in man[man.kind == "article"].itertuples():
        stem = "a" + Path(r.path).name[:3]
        pages = ocr.get(stem, {})
        if not pages:
            qa["articles"].append({"stem": stem, "row": int(r.corpus_row), "year_issue": r.year_issue,
                                   "cut": "no OCR output: left empty", "pages": 0, "words": 0})
            continue
        parts = []
        for p in sorted(pages):
            t, skipped = page_text(stem, p, pages[p], fixes)
            qa["unapplied_fixes"] += skipped
            parts.append(t)
        full = "\n\n".join(parts)
        hs = headings(full)
        score = lambda h: difflib.SequenceMatcher(None, despace(h[2]), despace(r.title)).ratio()  # noqa: E731
        best = max(hs, key=score) if hs else None
        if best and score(best) >= 0.6:
            nxt = [h for h in hs if h[0] > best[0]]
            body = full[best[1]:nxt[0][0] if nxt else len(full)]
            how = f"title {score(best):.2f}"
        else:
            body, how = plain_title_cut(full, r.title, r.author, hs)
        content = clean(body)
        i = int(r.corpus_row)
        v2.loc[i, ["content", "word_count", "source"]] = [content, E.word_count(content), "ocr_2026_09"]
        qa["articles"].append({"stem": stem, "row": i, "year_issue": r.year_issue, "cut": how,
                               "pages": len(pages), "words": E.word_count(content)})

    rows = []
    pages = ocr.get("kjyg_1995-4_pages", {})
    body_pages = [p for p in sorted(pages) if pages[p].get("page_type") not in SKIP_TYPES]
    full = "\n\n".join(page_text("kjyg_1995-4_pages", p, pages[p], fixes)[0] for p in body_pages)
    hs = headings(full)
    # the table of contents (page 1) supplies authors the article pages print without `저자:`
    toc = headings(page_text("kjyg_1995-4_pages", 1, pages[1], fixes)[0]) if 1 in pages else []
    for k, (start, body_start, title, author) in enumerate(hs):
        end = hs[k + 1][0] if k + 1 < len(hs) else len(full)
        body = full[body_start:end]
        if not author and toc:
            t = max(toc, key=lambda h: difflib.SequenceMatcher(None, despace(h[2]), despace(title)).ratio())
            if difflib.SequenceMatcher(None, despace(t[2]), despace(title)).ratio() >= 0.8:
                author = re.sub(r"\(\s*\d+\s*\)", "", t[3]).strip()
                name = despace(author.split()[-1]) if author else ""
                first = body.lstrip().split("\n", 1)
                if name and despace(first[0]) == name:  # byline printed as a plain line
                    body = first[1] if len(first) > 1 else ""
        content = clean(body)
        # "김 정 일" -> "김정일" as in the other sources, keeping degree prefixes ("준박사 홍명순")
        pre = re.match(r"((?:(?:원사|교수|부교수|준박사|박사|학사),?\s*)*)(.*)", author)
        author = f"{pre.group(1).strip()} {E.collapse_author(pre.group(2))}".strip()
        rows.append({"title": title, "author": author or None, "year_issue": "1995-4",
                     "word_count": E.word_count(content),
                     "file_path": "supplement_2026-09/issues/kjyg_1995-4.pdf", "content": content,
                     "source": "ocr_2026_09"})
        qa["issue_1995_4"].append({"title": title, "author": author, "words": E.word_count(content)})

    for yi in ("2019-4", "2020-3"):
        for x in E.extract_pdf(str(RAW / f"issues/kjyg_{yi}.pdf"), yi)[0]:
            rows.append({"title": x["title"], "author": x.get("author") or None, "year_issue": yi,
                         "word_count": x["word_count"], "file_path": f"supplement_2026-09/issues/kjyg_{yi}.pdf",
                         "content": x["content"], "source": "pdf_text"})

    v2 = pd.concat([v2, pd.DataFrame(rows)], ignore_index=True)[COLS]
    v2["_y"] = v2.year_issue.str.split("-").str[0].astype(int)
    v2["_i"] = v2.year_issue.str.split("-").str[1].astype(int)
    v2 = v2.sort_values(["_y", "_i"], kind="stable").drop(columns=["_y", "_i"]).reset_index(drop=True)
    v2.to_parquet(V2, index=False)

    expected = {f"{y}-{i}" for y in range(1987, 2021) for i in (1, 2, 3, 4)}
    qa["summary"] = {
        "v1_rows": len(v1), "v2_rows": len(v2),
        "empty_content_v1": int((v1.word_count == 0).sum()), "empty_content_v2": int((v2.word_count == 0).sum()),
        "by_source": {k: int(n) for k, n in v2.source.value_counts().items()},
        "new_rows_by_issue": {k: int(n) for k, n in pd.DataFrame(rows).year_issue.value_counts().items()},
        "missing_issues": sorted(expected - set(v2.year_issue)),
        "articles_cut_without_title": sum(a["cut"].startswith("no title") for a in qa["articles"]),
        "articles_without_ocr": sum(a["cut"].startswith("no OCR") for a in qa["articles"]),
        "unapplied_fixes": len(qa["unapplied_fixes"]),
    }
    out = ROOT / "data/corpus/kjyg_build_qa_v2.json"
    out.write_text(json.dumps(qa, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(qa["summary"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
