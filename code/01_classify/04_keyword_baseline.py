# -*- coding: utf-8 -*-
"""Stage 1 validation baseline — a transparent rule-based reform classifier.

Scores each article by seed-term presence (codebook/seed_terms.csv): reform
anchors vs retrench markers. The point is a non-LLM reference series to compare
the EXAONE labels against (agreement, divergences). NOT the production label.

Rule (per article, on the despaced full text):
  reform_hits   = # distinct anchor seeds present (role == anchor)
  retrench_hits = # distinct retrench_marker seeds present
  reform_class  = neither if both 0; reform if reform>retrench;
                  retrench if retrench>reform; tie -> reform (anchors are the
                  substantive reform vocabulary; ties favor presence of reform talk).
  external_opening = any external_flag seed present.
context_only seeds (예비) are excluded (D3).

Output: outputs/classification/keyword_baseline.jsonl  (id, year_issue, reform_class, ...)
Run:  python code/01_classify/04_keyword_baseline.py
"""
import csv, json, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus" / "kjyg.parquet"
SEEDS = ROOT / "codebook" / "seed_terms.csv"
OUT = ROOT / "outputs" / "classification" / "keyword_baseline.jsonl"
import hashlib
def article_id(t, yi): return hashlib.sha1(f"{t}||{yi}".encode()).hexdigest()[:16]
despace = lambda s: re.sub(r"\s+", "", str(s))


def main():
    seeds = list(csv.DictReader(open(SEEDS, encoding="utf-8")))
    anchors  = [despace(r["term_ko"]) for r in seeds if r.get("role") == "anchor"]
    retrench = [despace(r["term_ko"]) for r in seeds if r.get("role") == "marker"
                and r["concept_group"] == "retrench_marker"]
    external = [despace(r["term_ko"]) for r in seeds if r.get("role") == "external_flag"]
    print(f"[baseline] anchors={len(anchors)} retrench={len(retrench)} external={len(external)}")

    df = pd.read_parquet(CORPUS, columns=["title", "author", "year_issue", "content"])
    df["content"] = df["content"].fillna("")
    df["id"] = [article_id(t, yi) for t, yi in zip(df["title"], df["year_issue"])]
    df = df.drop_duplicates("id", keep="first")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with OUT.open("w", encoding="utf-8") as f:
        for r in df.itertuples(index=False):
            hay = despace(r.title) + despace(r.content)
            rh = sum(1 for a in anchors if a and a in hay)
            th = sum(1 for a in retrench if a and a in hay)
            eh = any(a and a in hay for a in external)
            if rh == 0 and th == 0:
                cls = "neither"
            elif rh >= th:
                cls = "reform"
            else:
                cls = "retrench"
            f.write(json.dumps({"id": r.id, "year_issue": r.year_issue,
                                "reform_class": cls, "reform_hits": rh,
                                "retrench_hits": th, "external_opening": bool(eh)},
                               ensure_ascii=False) + "\n")
            n += 1
    print(f"[baseline] wrote {n} rows -> {OUT}")
    bl = pd.read_json(OUT, lines=True)
    print("[baseline] class distribution:", bl.reform_class.value_counts().to_dict())


if __name__ == "__main__":
    main()
