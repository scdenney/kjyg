# -*- coding: utf-8 -*-
"""Stage 7 / 02b -- third coder for the passage reform question: Gemma 4 12B via Ollama on ai2.

A third model family (Google), independent of both Jev and Qwen. The prompt is built by
02_code_vllm.py's build_messages (same system and user text as the Qwen coder), sent to Ollama's
/api/chat with thinking off, temperature 0 and one output token; P(yes) is read from that token's
top-20 logprobs with the same yes/no token sets (예/네/yes vs 아/no).

Stdlib only (runs on ai2's system python). Resumable: one JSON line per passage in
<out>/gemma_passages.jsonl; a rerun skips passages already present.

    # on ai2, after copying 02_code_vllm.py, 02b_code_ollama.py, question.json and passages.jsonl:
    python3 02b_code_ollama.py --passages passages.jsonl --questions question.json --out . --workers 4
    # back on the workstation, after copying gemma_passages.jsonl to outputs/reform_share/:
    uv run --no-project --with pandas --with pyarrow python code/07_reform_share/02b_code_ollama.py --out outputs/reform_share --finish
"""
import argparse
import importlib.util
import json
import math
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("vllm_coder", HERE / "02_code_vllm.py")
_vc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_vc)                      # build_messages, load_questions (no vllm import at load)
MODEL = "gemma4:12b"
URL = "http://localhost:11434/api/chat"


def ask(messages):
    body = {"model": MODEL, "messages": messages, "stream": False, "think": False, "logprobs": True,
            "top_logprobs": 20, "options": {"temperature": 0, "num_predict": 1, "seed": 20260930}}
    req = urllib.request.Request(URL, data=json.dumps(body, ensure_ascii=False).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode())
        except Exception:  # noqa: BLE001
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def parse(resp):
    top = resp["logprobs"][0]["top_logprobs"]
    y = n = 0.0
    for t in top:
        txt = t["token"].strip().lower()
        p = math.exp(t["logprob"])
        if txt.startswith(("예", "네", "yes")):
            y += p
        elif txt.startswith(("아", "no")):
            n += p
    return (y / (y + n) if y + n > 0 else None), y + n, resp["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passages", type=Path)
    ap.add_argument("--questions", type=Path, default=HERE / "question.json")
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--finish", action="store_true", help="convert the JSONL in --out to parquet (needs pandas)")
    a = ap.parse_args()
    if a.finish:
        import pandas as pd
        d = pd.read_json(a.out / "gemma_passages.jsonl", lines=True).drop_duplicates("passage_id", keep="last")
        d.to_parquet(a.out / "gemma_passages.parquet", index=False)
        print(f"[gemma] {len(d):,} passages -> {a.out / 'gemma_passages.parquet'}; mean P {d.p_reform.mean():.3f}; "
              f"missing P {int(d.p_reform.isna().sum())}")
        return
    q, questions, qhash = _vc.load_questions(a.questions)
    rows = [SimpleNamespace(**json.loads(l)) for l in a.passages.read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.pilot:
        import random
        rows = random.Random(20260930).sample(rows, a.pilot)
    out = a.out / "gemma_passages.jsonl"
    done = {json.loads(l)["passage_id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()} if out.exists() else set()
    todo = [r for r in rows if r.passage_id not in done]
    print(f"[gemma] questions {qhash}; {len(todo):,} passages to code ({len(done):,} done)", flush=True)
    lock, fh = threading.Lock(), out.open("a", encoding="utf-8")
    t0, n_err = time.monotonic(), 0

    def work(r):
        p, mass, tok = parse(ask(_vc.build_messages(r, "reform", questions["reform"], q["preamble"])))
        return {"passage_id": r.passage_id, "id": r.id, "p_reform": p, "mass_reform": mass, "tok_reform": tok,
                "model": MODEL, "questions_hash": qhash, "backend": "ollama"}

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(work, r): r.passage_id for r in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rec = f.result()
                with lock:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
            except Exception as e:  # noqa: BLE001
                n_err += 1
                print(f"[gemma] {futs[f]}: {e}", file=sys.stderr)
            if i % 2000 == 0 or i == len(futs):
                print(f"[gemma] {i:,}/{len(futs):,} err {n_err} {(time.monotonic() - t0) / 60:.1f} min", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
