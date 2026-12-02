# -*- coding: utf-8 -*-
"""Cross-model validation: agreement between two model runs on the same articles.

PURPOSE & ITS LIMIT (read before trusting the number).
  This is a *robustness* check, NOT a substitute for human ground truth. It tells
  you whether two models AGREE — agreement only implies *correctness* when the two
  models can make INDEPENDENT errors. Two EXAONE checkpoints (2.4B vs 7.8B) share a
  tokenizer, pretraining corpus, and instruction-tuning lineage, so they share the
  same blind spots (e.g. reading ubiquitous 당의 령도 boilerplate as retrench). Their
  agreement therefore measures *shared bias*, not accuracy — a high kappa here is
  necessary but far from sufficient.

  The meaningful cross-model test is CROSS-FAMILY: EXAONE vs a different lineage
  (Qwen2.5-7B / Llama-3.1-8B, both in the ALICE Ollama cache). Disagreement there
  localizes genre-specific failure; agreement there is real corroboration. Pass
  --family-a / --family-b so the report records which lineages were compared and
  flags a same-family comparison as low-information.

  Human hand-coding remains the gold standard; 03_validate_sample.py builds that
  sheet, and NOTHING here replaces it.

CONFOUND GUARD. Agreement is only interpretable if both runs classified the SAME
  articles under the SAME prompt. We intersect on `id` (so the comparison set is
  exactly the shared articles, not a "stratified sample" — there is no sampling here)
  and, when run-meta is available, warn if the two runs used different prompt
  versions (then the disagreement could be prompt-driven, not model-driven).

Usage:
  python code/01_classify/08_cross_model.py A.jsonl B.jsonl \
      --name-a 7.8b --name-b qwen --family-a exaone --family-b qwen
"""
import argparse, json
from collections import Counter
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "classification" / "validation"


def kappa(a, b):
    n = len(a)
    if not n:
        return float("nan")
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[c]/n)*(cb[c]/n) for c in cats)
    return (po - pe)/(1 - pe) if pe != 1 else float("nan")


def _decade(year_issue):
    """'1994-3' / '1994' -> 1990. Returns None if unparseable."""
    try:
        y = int(str(year_issue).split("-")[0].split("/")[0][:4])
        return (y // 10) * 10
    except Exception:
        return None


def _prompt_version(path, df=None):
    """The run's prompt_version. It lives in EACH row (written by 02), so read it
    from the data first (the per-run .meta.json sibling is not always present —
    review M1). Fall back to the sibling meta only if the rows lack the field."""
    if df is not None and "prompt_version" in df.columns:
        vals = df["prompt_version"].dropna().unique().tolist()
        if len(vals) == 1:
            return vals[0]
        if len(vals) > 1:
            return "MIXED:" + "/".join(map(str, sorted(vals)))
    meta = Path(path).with_suffix(".meta.json")
    if meta.exists():
        try:
            return json.loads(meta.read_text(encoding="utf-8")).get("prompt_version")
        except Exception:
            return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file_a"); ap.add_argument("file_b")
    ap.add_argument("--name-a", default="A"); ap.add_argument("--name-b", default="B")
    ap.add_argument("--family-a", default="unknown"); ap.add_argument("--family-b", default="unknown")
    a = ap.parse_args()
    A_full = pd.read_json(a.file_a, lines=True)
    B_full = pd.read_json(a.file_b, lines=True)
    # Carry empty_content so we can drop articles that were never model-classified
    # (no text) — they are labelled 'neither' deterministically by EVERY model and
    # would trivially inflate agreement/kappa (review m-3).
    for d in (A_full, B_full):
        if "empty_content" not in d.columns:
            d["empty_content"] = False
    A = A_full[["id", "year_issue", "reform_class", "empty_content"]]
    B = B_full[["id", "reform_class", "empty_content"]]
    m = A.merge(B, on="id", suffixes=(f"_{a.name_a}", f"_{a.name_b}"))
    ca, cb = f"reform_class_{a.name_a}", f"reform_class_{a.name_b}"
    ea, eb = f"empty_content_{a.name_a}", f"empty_content_{a.name_b}"
    n_merged = len(m)
    n_empty = int((m[ea].fillna(False) | m[eb].fillna(False)).sum())
    m = m[~(m[ea].fillna(False) | m[eb].fillna(False))]   # drop empty-content articles
    m = m[(m[ca] != "") & (m[cb] != "")]

    # --- coverage diagnostics (review M2): the agreement number is only meaningful
    # if both runs actually labelled the same articles. Make the shrinkage visible. ---
    coverage = {
        "n_a": int(len(A)), "n_b": int(len(B)), "n_merged": int(n_merged),
        "n_empty_excluded": n_empty,
        "n_scored_both": int(len(m)),
        "dropped_blank": int(n_merged - n_empty - len(m)),
        "ids_only_in_a": int(len(set(A["id"]) - set(B["id"]))),
        "ids_only_in_b": int(len(set(B["id"]) - set(A["id"]))),
    }

    # --- confound guards -----------------------------------------------------
    warnings = []
    same_family = a.family_a == a.family_b and a.family_a != "unknown"
    if same_family:
        warnings.append(
            f"SAME-FAMILY comparison ({a.family_a}): agreement measures SHARED bias, "
            f"not accuracy. Use a cross-family reference (e.g. qwen/llama) for a real check.")
    if coverage["n_merged"] and coverage["dropped_blank"] / coverage["n_merged"] > 0.02:
        warnings.append(
            f"{coverage['dropped_blank']} rows dropped for blank reform_class "
            f"({coverage['dropped_blank']/coverage['n_merged']:.1%} of the merge) — agreement "
            f"is computed on the surviving {len(m)} only.")
    if coverage["ids_only_in_a"] or coverage["ids_only_in_b"]:
        warnings.append(
            f"id-set mismatch: {coverage['ids_only_in_a']} only in {a.name_a}, "
            f"{coverage['ids_only_in_b']} only in {a.name_b}.")
    pv_a, pv_b = _prompt_version(a.file_a, A_full), _prompt_version(a.file_b, B_full)
    if pv_a and pv_b and pv_a != pv_b:
        warnings.append(
            f"PROMPT MISMATCH: {a.name_a}={pv_a} vs {a.name_b}={pv_b}. Disagreement may be "
            f"prompt-driven, not model-driven.")

    # --- per-decade agreement ------------------------------------------------
    m = m.assign(_dec=m["year_issue"].map(_decade))
    by_decade = {}
    for dec, g in m.dropna(subset=["_dec"]).groupby("_dec"):
        by_decade[f"{int(dec)}s"] = {
            "n": int(len(g)),
            "agreement": round(float((g[ca] == g[cb]).mean()), 4),
            "kappa": round(kappa(g[ca].tolist(), g[cb].tolist()), 4),
        }

    rep = {
        "n": int(len(m)), "model_a": a.name_a, "model_b": a.name_b,
        "family_a": a.family_a, "family_b": a.family_b,
        "same_family": same_family,
        "coverage": coverage,
        "prompt_version_a": pv_a, "prompt_version_b": pv_b,
        "agreement": round(float((m[ca] == m[cb]).mean()), 4),
        "kappa": round(kappa(m[ca].tolist(), m[cb].tolist()), 4),
        "by_decade": by_decade,
        "confusion": pd.crosstab(m[ca], m[cb]).to_dict(),
        "dist_a": {k: int(v) for k, v in m[ca].value_counts().items()},
        "dist_b": {k: int(v) for k, v in m[cb].value_counts().items()},
        "warnings": warnings,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"crossmodel_{a.name_a}_vs_{a.name_b}.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    m[m[ca] != m[cb]].to_csv(OUT / f"crossmodel_disagreements_{a.name_a}_vs_{a.name_b}.csv", index=False)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    for w in warnings:
        print(f"[xmodel] WARNING: {w}")
    print(f"\n[xmodel] {a.name_a} vs {a.name_b}: agreement={rep['agreement']}, kappa={rep['kappa']}, n={rep['n']}")


if __name__ == "__main__":
    main()
