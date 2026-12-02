# -*- coding: utf-8 -*-
"""Stage 5 / 02 -- code every passage's rhetorical function with Jev (primary coder).

Jev (TypeSafe System One model, pinned `jev-1.13.0`) answers the five yes/no ("Noul") questions of
`codebook_questions.json` about one passage per call and returns a calibrated probability per
question. The request shape follows the local Jev verifier runtime (`post_live` in
~/.local/share/oss-experiments/jev-verifier/current/tools/jev/verify.py): POST
https://api.typesafe.ai/v1/systemone with {"state", "model", "questions"}; response
{"model", "answers": {qid: {"type": "noul", "noul": p}}, "usage"}.

What Jev sees (the `state`): the contract id, the preamble, the article title, the previous passage,
and the passage. Not the year, issue, author, or any event marker.

Resumable: every answered passage is appended as one JSON line to
outputs/function/jev_scores.jsonl; a rerun skips ids already present. `--finish` converts the
JSONL to outputs/function/jev_scores.parquet. The API key comes from TYPESAFE_API_KEY or from
Secret Service (`secret-tool lookup service typesafe-jev username $USER`); it is never written.

    uv run --no-project --with pandas --with pyarrow python code/05_function_coding/02_code_jev.py --dry-run
    uv run --no-project --with pandas --with pyarrow python code/05_function_coding/02_code_jev.py --pilot 200
    uv run --no-project --with pandas --with pyarrow python code/05_function_coding/02_code_jev.py
    uv run --no-project --with pandas --with pyarrow python code/05_function_coding/02_code_jev.py --finish
"""
import argparse
import hashlib
import json
import os
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PASSAGES = ROOT / "data/processed/function/passages.parquet"
OUT = ROOT / "outputs/function"
JSONL = OUT / "jev_scores.jsonl"
ENDPOINT = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-1.13.0"
TIMEOUT = 30.0
MAX_ATTEMPTS = 4
CODES = ["justify", "define", "prescribe", "mobilize", "other"]


def api_key() -> str:
    key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if not key:
        try:
            key = subprocess.run(["secret-tool", "lookup", "service", "typesafe-jev", "username",
                                  os.environ.get("USER", "")], capture_output=True, text=True,
                                 timeout=10).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            key = ""
    if not key:
        sys.exit("TYPESAFE_API_KEY not found in the environment or Secret Service "
                 "(secret-tool store --label='TypeSafe Jev API' service typesafe-jev username $USER)")
    return key


def load_questions():
    q = json.loads((HERE / "codebook_questions.json").read_text(encoding="utf-8"))
    questions = {k: {"type": v["type"], "instructions": v["instructions"], "criteria": v["criteria"]}
                 for k, v in q["questions"].items()}
    canon = json.dumps(questions, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return q, questions, hashlib.sha256(canon).hexdigest()[:16]


def payload(row, q, questions):
    return {"state": {"contract": q["contract"], "instructions": q["preamble"],
                      "article_title": row.title, "previous_passage": row.prev_text,
                      "passage": row.text},
            "model": MODEL, "questions": questions}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_opener = urllib.request.build_opener(_NoRedirect(), urllib.request.HTTPSHandler(context=ssl.create_default_context()))


def post(body: dict, key: str) -> tuple[dict, float]:
    data = json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    req = urllib.request.Request(ENDPOINT, data=data, method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
        "Accept": "application/json", "User-Agent": "kjyg-function-coding/0.1"})
    for attempt in range(MAX_ATTEMPTS):
        t0 = time.monotonic()
        try:
            with _opener.open(req, timeout=TIMEOUT) as r:
                return json.loads(r.read().decode("utf-8")), (time.monotonic() - t0) * 1000
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < MAX_ATTEMPTS - 1:
                time.sleep(2 ** attempt + 0.5)
                continue
            raise RuntimeError(f"HTTP {e.code}: {e.read(500).decode('utf-8', 'replace')}") from None
        except (urllib.error.URLError, TimeoutError, ssl.SSLError) as e:
            if attempt < MAX_ATTEMPTS - 1:
                time.sleep(2 ** attempt + 0.5)
                continue
            raise RuntimeError(f"network: {e}") from None


def parse(resp: dict) -> dict:
    ans = resp["answers"]
    out = {f"p_{c}": float(ans[c]["noul"]) for c in CODES}
    out["usage_in"] = int(resp.get("usage", {}).get("input_tokens", 0))
    out["usage_out"] = int(resp.get("usage", {}).get("output_tokens", 0))
    out["model"] = resp.get("model", MODEL)
    return out


def finish():
    rows = [json.loads(l) for l in JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    d = pd.DataFrame(rows).drop_duplicates("passage_id", keep="last")
    d.to_parquet(OUT / "jev_scores.parquet", index=False)
    print(f"[jev] {len(d):,} passages -> {OUT/'jev_scores.parquet'}; "
          f"tokens in {d.usage_in.sum():,}; mean P: " +
          ", ".join(f"{c} {d[f'p_{c}'].mean():.2f}" for c in CODES))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=0, help="code a random sample of N passages (seed 20260923)")
    ap.add_argument("--dry-run", action="store_true", help="print one payload and a token estimate; no network")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--finish", action="store_true", help="convert the JSONL to parquet and stop")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.finish:
        return finish()
    q, questions, qhash = load_questions()
    p = pd.read_parquet(PASSAGES)
    if a.pilot:
        p = p.sample(a.pilot, random_state=20260923)
    done = set()
    if JSONL.exists():
        done = {json.loads(l)["passage_id"] for l in JSONL.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = p[~p.passage_id.isin(done)]
    print(f"[jev] questions {qhash}; {len(todo):,} passages to code ({len(done):,} already done)")
    if a.dry_run:
        ex = payload(todo.iloc[0], q, questions)
        print(json.dumps(ex, ensure_ascii=False, indent=1)[:3000])
        fixed = len(json.dumps({"instructions": q["preamble"], "questions": questions}, ensure_ascii=False))
        est = (fixed + todo.chars.sum() / len(todo) * 2) * len(todo) / 2.5   # ~2.5 bytes/token for mixed Korean/JSON
        print(f"[jev] rough input estimate: {est/1e6:.0f}M tokens for {len(todo):,} passages")
        return
    key = api_key()
    lock = threading.Lock()
    fh = JSONL.open("a", encoding="utf-8")
    n_ok = n_err = 0
    t_start = time.monotonic()

    def work(row):
        resp, ms = post(payload(row, q, questions), key)
        rec = {"passage_id": row.passage_id, "id": row.id, **parse(resp),
               "latency_ms": round(ms), "questions_hash": qhash}
        return rec

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(work, r): r.passage_id for r in todo.itertuples(index=False)}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rec = f.result()
                with lock:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                n_ok += 1
            except Exception as e:  # noqa: BLE001
                n_err += 1
                print(f"[jev] {futs[f]}: {e}", file=sys.stderr)
                if n_err > 50 and n_err > n_ok:
                    sys.exit("[jev] too many failures; stopping (rerun resumes)")
            if i % 500 == 0 or i == len(futs):
                el = time.monotonic() - t_start
                print(f"[jev] {i:,}/{len(futs):,} ok {n_ok:,} err {n_err} {el/60:.1f} min", flush=True)
    fh.close()
    finish()


if __name__ == "__main__":
    main()
