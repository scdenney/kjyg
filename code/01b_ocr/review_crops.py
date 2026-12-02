"""Render one OCR page as column crops for review against the scan.

Renders the staged PDF page at 300 dpi, finds the column gutters from the ink profile
(2 columns on a portrait page, 4 on a landscape two-page spread), and cuts each column into
overlapping vertical pieces small enough to read hangul reliably.

    uv run --no-project --with pymupdf --with pillow --with numpy python \
        code/01b_ocr/review_crops.py a002 1 [out_dir]
"""

import sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PDFS = ROOT / "data/processed/ocr/pdfs"


def crops(stem: str, page: int, out: Path, pieces: int = 4, overlap: int = 60) -> list[Path]:
    pix = pymupdf.open(PDFS / f"{stem}.pdf")[page - 1].get_pixmap(dpi=300)
    im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("L")
    ink = 255 - np.asarray(im, dtype=np.int32)
    rows = np.where(ink.sum(1) > ink.shape[1] * 8)[0]
    cols = np.where(ink.sum(0) > ink.shape[0] * 4)[0]
    y0, y1, x0, x1 = rows.min(), rows.max(), cols.min(), cols.max()
    ncol = 4 if im.width > im.height else 2
    prof = ink[y0:y1].sum(0)
    cuts = [x0]
    for k in range(1, ncol):
        c = x0 + (x1 - x0) * k // ncol
        lo, hi = c - (x1 - x0) // 10, c + (x1 - x0) // 10
        cuts.append(lo + int(np.argmin(prof[lo:hi])))
    cuts.append(x1)
    out.mkdir(parents=True, exist_ok=True)
    step, paths = (y1 - y0) // pieces, []
    for c in range(ncol):
        for i in range(pieces):
            box = (cuts[c] - 10, max(0, y0 + i * step - overlap), cuts[c + 1] + 10,
                   min(im.height, y0 + (i + 1) * step + overlap))
            p = out / f"{stem}_p{page}_c{c}_{i}.png"
            im.crop(box).save(p)
            paths.append(p)
    return paths


def spot(stem: str, page: int, text: str, word: str, out: Path, half: float = 0.12) -> Path:
    """Crop the region of the page where `word` should sit, from its offset in the page text.

    Two-column pages read left column then right, so the first half of the text maps to the
    left column. The crop spans +-`half` of the page height around the estimated line.
    """
    pos = text.find(word) / max(1, len(text))
    pix = pymupdf.open(PDFS / f"{stem}.pdf")[page - 1].get_pixmap(dpi=300)
    im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("L")
    col, y = (0, pos * 2) if pos < 0.5 else (1, (pos - 0.5) * 2)
    w, h = im.size
    box = (0 if col == 0 else w // 2 - 40, int(max(0, (0.08 + 0.84 * y - half) * h)),
           w // 2 + 40 if col == 0 else w, int(min(h, (0.08 + 0.84 * y + half) * h)))
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{stem}_p{page}_{word[:6]}.png"
    im.crop(box).save(p)
    return p


if __name__ == "__main__":
    stem, page = sys.argv[1], int(sys.argv[2])
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "data/processed/ocr/review/crops"
    for p in crops(stem, page, out):
        print(p)
