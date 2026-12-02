# -*- coding: utf-8 -*-
"""Phase 1 — gap-targeted reform-term extraction (M1 expanded lexicon).

Extract candidate reform-vocabulary terms from exactly the articles where the LLM
and the baseline lexicon DISAGREE: articles an LLM labelled `reform` but that carry
ZERO baseline seed-anchors. That disagreement set is where the vocabulary the hand
lexicon misses (esp. the Kim Jong-un register) lives. The model is asked to EXTRACT
terms that actually appear in the passage (no invention) -- grounding happens here
and, decisively, in 02_validate_terms.py (corpus attestation).

Resumable; one row per (article, term). Run via Ollama on ALICE (kept models).
  python code/02b_lexicon_expansion/01_extract_terms.py --model-id exaone3.5:32b
Inspired by textbook_kr/04_term_discovery (the LLM proposes, the corpus disposes),
adapted: extractive + gap-targeted + reform domain.
"""
import argparse, csv, hashlib, json, os, re, time
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus" / "kjyg.parquet"
SEEDS = ROOT / "codebook" / "seed_terms.csv"
LABELS = ROOT / "outputs" / "classification" / "labels_exaone_7.8b.jsonl"   # LLM-reform definition
OUTDIR = ROOT / "outputs" / "lexicon_expansion"
CHAR_LIMIT = 4000

despace = lambda s: re.sub(r"\s+", "", str(s))
def aid(t, yi): return hashlib.sha1(f"{t}||{yi}".encode()).hexdigest()[:16]

PROMPT = """다음은 북한 경제학 학술지 《경제연구》의 기사 본문입니다.
이 기사에서 **시장지향적 경제개혁** — 중앙집권적 통제의 완화, 기업·농장의 경영자율성
(독립채산제, 사회주의기업책임관리제, 경영권), 가격·시장 기능(가격, 가치법칙, 시장),
물질적 자극과 실적기반 분배(번수입, 사회순소득, 물질적자극) — 을 시사하는 핵심 용어와
표현을 추출하시오.

규칙:
- 본문에 **실제로 나타나는** 구체적인 명사 또는 명사구만 나열하시오.
- 본문에 없는 단어를 지어내지 마시오.
- '개념', '용어', '문제'와 같은 일반적 메타단어나 추상적 표현은 제외하시오.
- 당의 령도·중앙집권적 지도와 같은 상투적 표현은 제외하시오(개혁 신호가 아님).
- 출력은 JSON 객체만: {{"terms": ["용어1", "용어2", "용어3"]}}

--- 기사 ---
제목: {title}
{body}
--- 끝 ---"""


def gap_set():
    """Articles that are LLM-reform AND carry zero baseline anchors (the disagreement set)."""
    seeds = list(csv.DictReader(open(SEEDS, encoding="utf-8")))
    anchors = [despace(r["term_ko"]) for r in seeds if r.get("role") == "anchor"]
    df = pd.read_parquet(CORPUS, columns=["title", "year_issue", "content"])
    df["content"] = df["content"].fillna(""); df["title"] = df["title"].fillna("")
    df["id"] = [aid(t, yi) for t, yi in zip(df.title, df.year_issue)]
    df = df.drop_duplicates("id")
    df["hay"] = (df.title + df.content).map(despace)
    df["n_anchor"] = df.hay.map(lambda h: sum(1 for a in anchors if a and a in h))
    lab = {}
    if LABELS.exists():
        for l in open(LABELS, encoding="utf-8"):
            if l.strip():
                o = json.loads(l); lab[o["id"]] = o.get("reform_class")
    df["llm_reform"] = df.id.map(lambda i: lab.get(i) == "reform")
    gap = df[(df.llm_reform) & (df.n_anchor == 0) & (df.content.str.len() > 50)].copy()
    return gap[["id", "title", "year_issue", "content"]].reset_index(drop=True)


def parse_terms(txt):
    """Accept {"terms":[...]}, a bare [...] array, or any object whose first
    list-valued field holds the terms (robust to format:json object-wrapping)."""
    def _clean(seq):
        return [str(t).strip() for t in seq if str(t).strip()]
    try:
        obj = json.loads(txt)
        if isinstance(obj, list):
            return _clean(obj)
        if isinstance(obj, dict):
            if isinstance(obj.get("terms"), list):
                return _clean(obj["terms"])
            for v in obj.values():               # first list-valued field
                if isinstance(v, list):
                    return _clean(v)
            return []
    except Exception:
        pass
    m = re.search(r"\[.*\]", txt, re.S)           # regex salvage
    if m:
        try:
            return _clean(json.loads(m.group(0)))
        except Exception:
            return []
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="exaone3.5:32b")
    ap.add_argument("--dry-run", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--restart", action="store_true")
    a = ap.parse_args()
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    host = host if host.startswith("http") else "http://" + host
    url = f"{host}/api/generate"
    OUTDIR.mkdir(parents=True, exist_ok=True)
    safe = a.model_id.split("/")[-1].replace(":", "_").replace(".", "_")
    out = OUTDIR / f"candidates_{safe}.jsonl"
    if a.restart and out.exists():
        out.replace(out.with_suffix(f".{int(time.time())}.jsonl.bak"))

    gap = gap_set()
    if a.sample:
        gap = gap.sample(n=min(a.sample, len(gap)), random_state=42).reset_index(drop=True)
    elif a.dry_run:
        gap = gap.head(a.dry_run)
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in open(out, encoding="utf-8") if l.strip()}
    todo = gap[~gap.id.isin(done)].reset_index(drop=True)
    print(f"[extract] gap={len(gap)} done={len(done)} todo={len(todo)} model={a.model_id}", flush=True)

    t0, n, consec = time.time(), 0, 0
    with out.open("a", encoding="utf-8") as f:
        for r in todo.itertuples(index=False):
            prompt = PROMPT.format(title=r.title, body=r.content[:CHAR_LIMIT])
            terms, raw = None, ""
            for attempt in range(4):
                try:
                    # NOTE: no format:json here. It is model-dependent for a LIST task --
                    # EXAONE-7.8B emits {"terms":[...]} but EXAONE-32B collapses to {} under
                    # the object grammar. parse_terms() handles bare arrays / objects / salvage,
                    # so we let the model answer naturally and parse robustly.
                    resp = requests.post(url, json={"model": a.model_id, "prompt": prompt,
                                                    "stream": False, "think": False,
                                                    "options": {"temperature": 0.2, "seed": 42,
                                                                "num_ctx": 8192, "num_predict": 512}},
                                         timeout=900)
                    resp.raise_for_status()
                    raw = resp.json().get("response", "")
                    terms = parse_terms(raw)
                    break
                except requests.exceptions.RequestException as e:
                    print(f"[extract] req fail ({attempt+1}/4): {e}", flush=True); time.sleep(15 * (2 ** attempt))
            if terms is None:
                consec += 1
                if consec >= 8:
                    raise RuntimeError(f"[extract] 8 consecutive failures @ {host}; aborting.")
                terms = []
            else:
                consec = 0
            f.write(json.dumps({"id": r.id, "year_issue": r.year_issue, "model": a.model_id,
                                "terms": terms, "raw": raw[:300]}, ensure_ascii=False) + "\n")
            n += 1
            if n % 100 == 0:
                print(f"[extract] {n}/{len(todo)} ({n/max(time.time()-t0,1e-9):.2f}/s)", flush=True)
    print(f"[extract] wrote {n} -> {out}", flush=True)


if __name__ == "__main__":
    main()
