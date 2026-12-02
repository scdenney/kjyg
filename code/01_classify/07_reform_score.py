# -*- coding: utf-8 -*-
"""Graded reform-intensity score (0-100) per article via EXAONE/Ollama.

Ward's original design was classify-then-SCORE. The 3-valued class threw away
variance (most articles -> "neither"); a continuous 0-100 reform-intensity score
gives a higher-variance quarterly series with far more time-series power. This is
a focused, single-number prompt (no class), so the output is a robust integer.

Resumable; reads data/corpus/kjyg.parquet, writes one JSON row per article to
outputs/classification/reform_scores.jsonl. Run under the ALICE Ollama harness
(MODE=score sbatch alice/jobs/classify_exaone.slurm).
"""
import argparse, hashlib, json, os, re, sys, time
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus" / "kjyg.parquet"
OUT = ROOT / "outputs" / "classification" / "reform_scores.jsonl"
CHAR_LIMIT = 12000

PROMPT = """You rate articles from the North Korean economics journal Kyongje Yongu on
how strongly they advocate MARKET-ORIENTED ECONOMIC REFORM — loosening central control:
devolving decision authority to enterprises/farms (사회주의기업책임관리제, 독립채산제,
경영권, 포전담당), price/market mechanisms (가격, 가치법칙, 시장), material incentives and
results-based distribution (번수입, 사회순소득, 물질적자극).

Use the FULL 0-100 range; do not default to the middle. Behavioral anchors:
  0   No reform content: pure ideology/leader praise/plan-affirmation, or technical,
      statistical, historical, or about-capitalism-abroad articles.
  25  Touches an economic-management topic but only restates orthodox plan doctrine.
  50  The SUBJECT is enterprise/market/incentive management, described within the
      orthodox frame, with no clear push toward devolution.
  75  Argues, even briefly, for more enterprise autonomy / price or incentive mechanisms.
  100 Strong, sustained, explicit advocacy of decentralization / market mechanisms.

IGNORE the routine "당의 령도 / 국가의 중앙집권적 지도" boilerplate that frames nearly every
article — it is not evidence either way. Judge substantive economic content, not the wrapper.

Output ONLY a JSON object: {{"score": <integer 0-100>}}

--- ARTICLE ---
Title: {title}
Issue: {year_issue}
{body}
--- END ---"""


def aid(t, yi):
    return hashlib.sha1(f"{t}||{yi}".encode()).hexdigest()[:16]


def _usable(rec):
    """A score row is DONE iff it has a real score, or is an empty-content sentinel
    (no text to ever score). A null score from a transient failure is NOT done."""
    return rec.get("score") is not None or rec.get("empty_content") is True


def compact_scores(path):
    """Dedup the scores file in place (atomic), return the set of DONE ids.

    Mirrors 02_classify_articles.compact_labels (review fixes B2/B3/B4): retried
    rows are appended, so keep one best row per id (a real score beats a null;
    among equals the later wins), rewrite atomically. Called at startup (compute
    `done`) and on completion (clean file for the Stage-3 join)."""
    if not path.exists():
        return set()
    best, order = {}, []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line); rid = rec["id"]
        except (json.JSONDecodeError, KeyError):
            continue
        u = _usable(rec)
        if rid not in best:
            best[rid] = (rec, u); order.append(rid)
        elif u or not best[rid][1]:
            best[rid] = (rec, u)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rid in order:
            f.write(json.dumps(best[rid][0], ensure_ascii=False) + "\n")
    tmp.replace(path)
    return {rid for rid in order if best[rid][1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="exaone3.5:2.4b")
    ap.add_argument("--dry-run", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--restart", action="store_true", help="ignore existing scores, re-score all")
    a = ap.parse_args()
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    host = host if host.startswith("http") else "http://" + host
    url = f"{host}/api/generate"

    df = pd.read_parquet(CORPUS, columns=["title", "year_issue", "content"])
    for c in ("title", "content"):
        df[c] = df[c].fillna("")
    df["id"] = [aid(t, yi) for t, yi in zip(df.title, df.year_issue)]
    df = df.drop_duplicates("id")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if a.restart and OUT.exists():
        # Timestamped so a second --restart (e.g. requeue) can't clobber the first backup.
        bak = OUT.with_suffix(f".{int(time.time())}.jsonl.bak")
        OUT.replace(bak)
        print(f"[score] --restart: rotated old scores to {bak}")

    # compact_scores returns ids that already have a real score OR are empty sentinels,
    # so empties are NOT re-written every resume (B3) and nulls ARE retried.
    done = compact_scores(OUT)
    # Draw the fixed pool from the FULL corpus before subtracting done, so a resumed
    # sample run tops up the SAME ids (review B2). (Mirrors 02_classify_articles.)
    if a.sample:
        pool = df.sample(n=min(a.sample, len(df)), random_state=42)
    elif a.dry_run:
        pool = df.head(a.dry_run)
    else:
        pool = df
    todo = pool[~pool.id.isin(done)].reset_index(drop=True)

    # Empty-content articles: no text to score -> record null + empty_content, no model call.
    empties = todo[todo.content.str.strip() == ""]
    if len(empties):
        with OUT.open("a", encoding="utf-8") as f:
            for r in empties.itertuples(index=False):
                f.write(json.dumps({"id": r.id, "year_issue": r.year_issue, "score": None,
                                    "empty_content": True, "score_prompt": "v2-anchored",
                                    "model_id": a.model_id}, ensure_ascii=False) + "\n")
        print(f"[score] {len(empties)} empty-content articles -> score=null (no model call)")
        todo = todo[todo.content.str.strip() != ""].reset_index(drop=True)
    print(f"[score] corpus={len(df)} done={len(done)} todo={len(todo)} model={a.model_id}", flush=True)

    t0, n, consec_fail = time.time(), 0, 0
    with OUT.open("a", encoding="utf-8") as f:
        for r in todo.itertuples(index=False):
            body = r.content[:CHAR_LIMIT]
            prompt = PROMPT.format(title=r.title, year_issue=r.year_issue, body=body)
            score = None
            for attempt in range(4):
                try:
                    resp = requests.post(url, json={"model": a.model_id, "prompt": prompt,
                                                    "stream": False, "think": False, "format": "json",
                                                    "options": {"temperature": 0, "seed": 42,
                                                                "num_ctx": 32768, "num_predict": 32}},
                                         timeout=900)
                    resp.raise_for_status()
                    txt = resp.json().get("response", "")
                    try:
                        score = max(0, min(100, int(json.loads(txt).get("score"))))
                    except Exception:
                        # Only salvage a score that is explicitly key-anchored — never a
                        # bare integer run (it would grab the issue/year and fabricate a score, M4).
                        mm = re.search(r'"?score"?\s*[:=]\s*(\d{1,3})', txt)
                        if mm:
                            score = max(0, min(100, int(mm.group(1))))
                    break
                except requests.exceptions.RequestException as e:
                    print(f"[score] request failed ({attempt+1}/4): {e}", flush=True)
                    time.sleep(15 * (2 ** attempt))
            if score is None:
                consec_fail += 1
                if consec_fail >= 8:
                    raise RuntimeError(f"[score] 8 consecutive failures @ {host} (article {n}); "
                                       f"server likely down. Aborting; resubmit to resume cleanly.")
            else:
                consec_fail = 0
            f.write(json.dumps({"id": r.id, "year_issue": r.year_issue, "score": score,
                                "empty_content": False, "score_prompt": "v2-anchored",
                                "model_id": a.model_id}, ensure_ascii=False) + "\n")
            n += 1
            if n % 100 == 0:
                print(f"[score] {n}/{len(todo)} ({n/max(time.time()-t0,1e-9):.2f}/s)", flush=True)
    final = compact_scores(OUT)   # dedup retried rows -> one clean row per id
    print(f"[score] wrote {n} -> {OUT}; {len(final)} scored ids after compaction", flush=True)


if __name__ == "__main__":
    main()
