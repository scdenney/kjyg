# -*- coding: utf-8 -*-
"""House figure style for the kjyg paper: EB Garamond serif + a roc-natid-cbc-like
minimal theme, so the matplotlib figures match the EB Garamond body (and the R
figures). Registers the EB Garamond OTFs shipped with the system / TeX Live; falls
back to a generic serif if they are absent (e.g. on a headless replication box).

Usage in a figure script (its own directory is on sys.path; this file lives one
level up in code/):
    import sys; from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import figstyle; figstyle.apply()

Then build plots as usual and let the LaTeX \\figcap carry the title (no baked-in
plot titles, per house style); short bold panel labels (A/B) are fine.
"""
from __future__ import annotations
import glob
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

SERIF = "DejaVu Serif"  # set to "EB Garamond" if the OTFs register


def _register_garamond() -> str:
    global SERIF
    cands = (glob.glob(str(Path.home() / "Library/Fonts/EBGaramond-*.otf"))
             + glob.glob("/usr/local/texlive/*/texmf-dist/fonts/opentype/**/[Ee][Bb][Gg]aramond*.otf", recursive=True)
             + glob.glob("/usr/share/fonts/**/EBGaramond*.*tf", recursive=True))
    for p in cands:
        try:
            fm.fontManager.addfont(p)
        except Exception:
            pass
    if any("EB Garamond" == f.name for f in fm.fontManager.ttflist):
        SERIF = "EB Garamond"
    return SERIF


def apply() -> str:
    """Set house rcParams; return the resolved serif family name."""
    fam = _register_garamond()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [fam, "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "dejavuserif",
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlepad": 8,
        "axes.labelsize": 9.5, "axes.labelcolor": "#1a1a1a",
        "axes.edgecolor": "#8a8a8a", "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True,
        "grid.color": "#dcdcdc", "grid.linewidth": 0.5,
        "xtick.color": "#3a3a3a", "ytick.color": "#3a3a3a",
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8, "legend.frameon": False,
        "figure.dpi": 150, "savefig.dpi": 150,
    })
    return fam
