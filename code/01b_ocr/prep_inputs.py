"""Stage the 2026-09 supplement scans for OCR and write the manifests.

Reads  data/raw/supplement_2026-09/  (see its README.md and MANIFEST.csv)
Writes data/processed/ocr/pdfs/       ASCII-named PDFs, uploaded to ALICE as-is
       code/01b_ocr/manifest_{pilot,full}.csv   (book_id, pdf, n_pages, pages, context)

`context` is filled into the OCR prompt: publication year and issue, the leaders who can
be named in that year, and for single articles the title and author from the v1 corpus.

The 1995-4 issue is scanned as two journal pages per PDF page, rotated 90 degrees
clockwise. The client only honours the PDF /Rotate flag, so the spreads are
rotated and split here: each PDF page becomes two upright journal pages, left
page first. The split falls on the emptiest pixel column near the middle.
The 2026 issue (out_of_scope/) is not staged.

    uv run --no-project --with pymupdf --with pillow --with numpy --with pandas \
        python code/01b_ocr/prep_inputs.py
"""

import csv
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
from PIL import Image

from prompts import leaders_for

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/supplement_2026-09"
OUT = ROOT / "data/processed/ocr/pdfs"
HERE = Path(__file__).resolve().parent

# Pilot: two articles from each scan resolution, the 1995-4 table of contents plus
# two body pages, and the first body pages of 2019-4, which has a text layer to
# score against.
PILOT_ARTICLES = ["001", "037", "002", "021", "012", "074"]
PILOT_PAGES = {"kjyg_1995-4_pages": "1;11;12", "kjyg_2019-4": "3;4;5;6"}


def split_spreads(src: Path, dst: Path) -> int:
    doc, out = pymupdf.open(src), pymupdf.open()
    for page in doc:
        xref = page.get_images()[0][0]
        img = Image.open(io.BytesIO(doc.extract_image(xref)["image"])).convert("L")
        img = img.rotate(90, expand=True)  # counter-clockwise: undoes the clockwise scan
        w, h = img.size
        ink = (255 - np.asarray(img, dtype=np.int32)).sum(axis=0)
        lo, hi = int(w * 0.4), int(w * 0.6)
        cut = lo + int(np.argmin(ink[lo:hi]))
        for half in (img.crop((0, 0, cut, h)), img.crop((cut, 0, w, h))):
            buf = io.BytesIO()
            half.save(buf, format="JPEG", quality=92)
            pw, ph = half.width * 72 / 200, half.height * 72 / 200  # scans are 200 ppi
            p = out.new_page(width=pw, height=ph)
            p.insert_image(p.rect, stream=buf.getvalue())
    out.save(dst, garbage=3, deflate=True)
    return out.page_count


def context(year_issue: str, title: str = "", author: str = "") -> str:
    year, issue = year_issue.split("-")
    lines = [f"This page is from issue {issue} of {year}.", leaders_for(int(year))]
    if title:
        lines.append(f"The scan is of the article 「{title}」 by {author}. The page may also contain "
                     "the end of the preceding article.")
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(RAW / "MANIFEST.csv", dtype=str)
    rows = []
    for r in man[man.kind == "article"].itertuples():
        num = Path(r.path).name[:3]
        dst = OUT / f"a{num}.pdf"
        if not dst.exists():
            dst.write_bytes((RAW / r.path).read_bytes())
        rows.append({"book_id": f"a{num}_{r.year_issue}", "pdf": dst.name, "n_pages": r.pages, "pages": "",
                     "context": context(r.year_issue, r.title, r.author)})
    n = split_spreads(RAW / "issues/kjyg_1995-4.pdf", OUT / "kjyg_1995-4_pages.pdf")
    rows.append({"book_id": "issue_1995-4", "pdf": "kjyg_1995-4_pages.pdf", "n_pages": n, "pages": "",
                 "context": context("1995-4")})
    for yi in ("2019-4", "2020-3"):
        dst = OUT / f"kjyg_{yi}.pdf"
        if not dst.exists():
            dst.write_bytes((RAW / f"issues/kjyg_{yi}.pdf").read_bytes())
        rows.append({"book_id": f"issue_{yi}", "pdf": dst.name,
                     "n_pages": pymupdf.open(dst).page_count, "pages": "", "context": context(yi)})

    fields = ["book_id", "pdf", "n_pages", "pages", "context"]
    with open(HERE / "manifest_full.csv", "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fields).writeheader()
        csv.DictWriter(f, fields).writerows(rows)
    pilot = [r for r in rows if r["pdf"][1:4] in PILOT_ARTICLES and r["pdf"].startswith("a")]
    pilot += [{**r, "pages": PILOT_PAGES[r["pdf"][:-4]]} for r in rows if r["pdf"][:-4] in PILOT_PAGES]
    with open(HERE / "manifest_pilot.csv", "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fields).writeheader()
        csv.DictWriter(f, fields).writerows(pilot)

    total = sum(int(r["n_pages"]) for r in rows)
    ptotal = sum(len(r["pages"].split(";")) if r["pages"] else int(r["n_pages"]) for r in pilot)
    print(f"staged {len(rows)} PDFs, {total} pages -> {OUT}")
    print(f"pilot: {len(pilot)} PDFs, {ptotal} pages; 1995-4 split into {n} pages")


if __name__ == "__main__":
    main()
