"""
03_validate_sample.py — Hand-validation of the LLM labels (audit + kappa).

Implements the llm-classification-audit pattern: draw a stratified validation
sample that over-represents the harder/rarer cases, write a blank coding sheet a
human fills in, then (on a second run) compute human-vs-model agreement
(Cohen's kappa) and a short calibration summary.

Two modes:
  --make-sheet   draw the sample and write a BLANK coding sheet (CSV).
  --score        read the FILLED sheet and compute kappa + a breakdown.

STRATIFICATION:
  - Primary stratum: decade (1987-1996, 1997-2006, 2007-2016, 2017-2020) so each
    era of the journal is represented (the substantive question is temporal).
  - We also over-sample reform-labeled and low-confidence rows, since those are
    the costly failure modes for a discourse-presence measure (audit skill:
    "over-represent rare classes and known failure modes").

INPUTS:
  - outputs/classification/labels.jsonl                  (cfg.LABELS_PATH)

OUTPUTS:
  - outputs/classification/validation/coding_sheet_<model_label>.csv   blank sheet
  - outputs/classification/validation/agreement_<model_label>.json     scores (on --score)

CODING SHEET COLUMNS (blank sheet the human edits):
  id, year_issue, year, decade, title, author,
  model_reform_class, model_subtypes, model_external_opening, model_sector,
  model_confidence, model_rationale,
  human_reform_class,     <- HUMAN FILLS (required): EXACTLY one of reform | retrench | neither
  human_subtypes,         <- HUMAN FILLS (optional): |-joined subset of the subtype enums
  human_external_opening, <- HUMAN FILLS (optional): True | False
  human_sector,           <- HUMAN FILLS (optional): industry | agriculture | services | general
  human_note              <- HUMAN FILLS (optional): free text
The human reads the full article (file_path in the corpus) to decide. The primary
reliability number (kappa) is computed on the THREE-VALUED human_reform_class — code
it as the single best label, not a binary reform/non-reform collapse.

HOW TO RUN:
  # 1. After a classification run, draw a 150-row stratified sample:
  python code/01_classify/03_validate_sample.py --make-sheet --n 150 --seed 42

  # 2. Hand-code human_label (and optionally human_subtype) in the CSV.

  # 3. Score it:
  python code/01_classify/03_validate_sample.py --score
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd

# --- Import sibling 00_config.py ---------------------------------------------
_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("kjyg_stage1_config", _HERE / "00_config.py")
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)  # type: ignore[union-attr]


DECADE_BINS = [(1987, 1996), (1997, 2006), (2007, 2016), (2017, 2020)]


def _decade_label(year: int) -> str:
    for lo, hi in DECADE_BINS:
        if lo <= year <= hi:
            return f"{lo}-{hi}"
    return "other"


def _load_labels() -> pd.DataFrame:
    if not cfg.LABELS_PATH.exists():
        raise SystemExit(
            f"No labels at {cfg.LABELS_PATH}. Run 02_classify_articles.py first."
        )
    rows = [json.loads(l) for l in cfg.LABELS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["decade"] = df["year"].astype(int).apply(_decade_label)
    return df


def _sheet_path() -> Path:
    return cfg.VALIDATION_DIR / f"coding_sheet_{cfg.MODEL_LABEL}.csv"


def _agreement_path() -> Path:
    return cfg.VALIDATION_DIR / f"agreement_{cfg.MODEL_LABEL}.json"


# ---------------------------------------------------------------------------
# Mode 1: draw a stratified sample, write a blank sheet
# ---------------------------------------------------------------------------
def make_sheet(n: int, seed: int) -> None:
    df = _load_labels()
    cfg.ensure_output_dirs()

    # Weight rows so reform-labeled and low-confidence cases are over-sampled,
    # within an even split across decades.
    df = df.copy()
    # Empty-content / minimal rows may lack these columns — backfill so weighting is safe.
    for col, default in (("parse_error", False), ("confidence", ""), ("reform_class", "")):
        if col not in df:
            df[col] = default
    df["parse_error"] = df["parse_error"].fillna(False).astype(bool)
    df["w"] = 1.0
    df.loc[df["reform_class"].isin(["reform", "retrench"]), "w"] *= 3.0  # rarer, costlier to miss
    df.loc[df["confidence"] == "low", "w"] *= 2.0         # model-uncertain cases
    df.loc[df["parse_error"] | df.get("oov", False), "w"] *= 4.0  # failure modes

    per_decade = max(1, n // len(DECADE_BINS))
    picks = []
    for lo, hi in DECADE_BINS:
        sub = df[(df["year"] >= lo) & (df["year"] <= hi)]
        if len(sub) == 0:
            continue
        k = min(per_decade, len(sub))
        picks.append(sub.sample(n=k, weights="w", random_state=seed))
    sample = pd.concat(picks).drop_duplicates(subset="id").reset_index(drop=True)

    sheet = pd.DataFrame({
        "id": sample["id"],
        "year_issue": sample["year_issue"],
        "year": sample["year"],
        "decade": sample["decade"],
        "title": sample["title"],
        "author": sample["author"],
        "model_reform_class": sample["reform_class"],
        "model_subtypes": sample["subtypes"].apply(
            lambda s: "|".join(s) if isinstance(s, list) else (s or "")),
        "model_external_opening": sample["external_opening"],
        "model_sector": sample["sector"],
        "model_confidence": sample["confidence"],
        "model_rationale": sample["rationale"],
        # Blank columns the human fills:
        "human_reform_class": "",
        "human_subtypes": "",
        "human_external_opening": "",
        "human_sector": "",
        "human_note": "",
    })
    out = _sheet_path()
    sheet.to_csv(out, index=False)
    print(f"[make-sheet] wrote {len(sheet)} rows to {out}")
    print("  Fill 'human_reform_class' (EXACTLY one of reform|retrench|neither) per row, then --score.")
    print("  Tip: join 'id' back to the corpus for file_path to read each article.")


# ---------------------------------------------------------------------------
# Mode 2: score a filled sheet (Cohen's kappa + breakdown)
# ---------------------------------------------------------------------------
def _cohen_kappa(human: list[str], model: list[str]) -> float:
    """Cohen's kappa for two equal-length label lists (no sklearn dependency)."""
    cats = sorted(set(human) | set(model))
    idx = {c: i for i, c in enumerate(cats)}
    n = len(human)
    if n == 0:
        return float("nan")
    k = len(cats)
    conf = [[0] * k for _ in range(k)]
    for h, m in zip(human, model):
        conf[idx[h]][idx[m]] += 1
    po = sum(conf[i][i] for i in range(k)) / n
    row = [sum(conf[i]) for i in range(k)]
    col = [sum(conf[i][j] for i in range(k)) for j in range(k)]
    pe = sum((row[i] / n) * (col[i] / n) for i in range(k))
    if pe == 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def score() -> None:
    sheet_path = _sheet_path()
    if not sheet_path.exists():
        raise SystemExit(f"No coding sheet at {sheet_path}. Run --make-sheet first.")
    sheet = pd.read_csv(sheet_path, dtype=str).fillna("")

    coded = sheet[sheet["human_reform_class"].str.strip() != ""].copy()
    if len(coded) == 0:
        raise SystemExit("No rows have 'human_reform_class' filled in yet.")

    # Primary agreement is on the three-valued reform_class (subtypes/flags can be
    # scored separately; the class is the headline reliability number).
    coded["human_reform_class"] = coded["human_reform_class"].str.strip().str.lower()
    coded["model_reform_class"] = coded["model_reform_class"].str.strip().str.lower()

    bad = set(coded["human_reform_class"]) - set(cfg.REFORM_CLASSES)
    if bad:
        raise SystemExit(f"human_reform_class has values outside {cfg.REFORM_CLASSES}: {bad}")

    human = coded["human_reform_class"].tolist()
    model = coded["model_reform_class"].tolist()
    n = len(coded)
    agree = sum(h == m for h, m in zip(human, model))
    kappa = _cohen_kappa(human, model)

    # Per-decade accuracy.
    by_decade = {}
    for dec, grp in coded.groupby("decade"):
        a = (grp["human_reform_class"] == grp["model_reform_class"]).mean()
        by_decade[dec] = {"n": int(len(grp)), "accuracy": round(float(a), 3)}

    # Calibration: accuracy within each model confidence bin.
    by_conf = {}
    for conf, grp in coded.groupby(coded["model_confidence"].str.lower()):
        a = (grp["human_reform_class"] == grp["model_reform_class"]).mean()
        by_conf[conf or "(blank)"] = {"n": int(len(grp)), "accuracy": round(float(a), 3)}

    result = {
        "model_label": cfg.MODEL_LABEL,
        "n_coded": n,
        "target": "reform_class (3-valued)",
        "overall_accuracy": round(agree / n, 3),
        "cohen_kappa": round(kappa, 3),
        "by_decade": by_decade,
        "by_model_confidence": by_conf,
        "classes_in_play": sorted(set(human) | set(model)),
    }
    _agreement_path().write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                 encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\n[score] wrote {_agreement_path()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stratified hand-validation + kappa.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--make-sheet", action="store_true",
                      help="Draw a stratified sample and write a blank coding sheet.")
    mode.add_argument("--score", action="store_true",
                      help="Score the filled coding sheet (Cohen's kappa).")
    ap.add_argument("--n", type=int, default=150, help="Sample size (--make-sheet).")
    ap.add_argument("--seed", type=int, default=cfg.SEED, help="Sampling seed.")
    args = ap.parse_args()

    if args.make_sheet:
        make_sheet(n=args.n, seed=args.seed)
    else:
        score()
