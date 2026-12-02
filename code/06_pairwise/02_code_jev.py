# -*- coding: utf-8 -*-
"""Stage 6 / 02 -- ask Jev which of two articles contains more discussion of domestic economic-management reform.

Primary coder. Every pair is asked in both orders (fwd: id1 in slot 1; rev: id2 in slot 1), and
the RETEST pairs are asked once more in fwd order (rep=1). Each request carries two questions
about the same state, as in the Jev replication of DiGiuseppe & Flynn: a Choice over
first/second/equal (primary outcome: p_first / (p_first + p_second)) and a Noul (P that
article 1 argues more). The client (endpoint, pinned model, key lookup, retries, resumable
JSONL) is Stage 5's 02_code_jev.py; see that file for the request shape.

What Jev sees: the question and the two article blocks (title + body, cut at 8,000 characters).
Not the year, issue, author, or any event marker.

Resumable: one JSON line per answered task (pair_id, order, rep) in
outputs/pairwise/jev_pairs.jsonl; a rerun skips tasks already present. `--audit` projects the
full-run cost from the rows done so far ($0.042 per 1M input tokens, output free; posted price,
2026-09). `--finish` writes outputs/pairwise/jev_pairs.parquet.

    uv run --no-project --with pandas --with pyarrow python code/06_pairwise/02_code_jev.py --dry-run
    uv run --no-project --with pandas --with pyarrow python code/06_pairwise/02_code_jev.py --pilot 200
    uv run --no-project --with pandas --with pyarrow python code/06_pairwise/02_code_jev.py --audit
    uv run --no-project --with pandas --with pyarrow python code/06_pairwise/02_code_jev.py --workers 16
    uv run --no-project --with pandas --with pyarrow python code/06_pairwise/02_code_jev.py --finish
"""
import argparse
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

from pw_common import load_questions, slots, state

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/pairwise"
OUT = ROOT / "outputs/pairwise"
JSONL = OUT / "jev_pairs.jsonl"
ENDPOINT = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-1.13.0"
PRICE_IN = 0.042          # USD per 1M input tokens
TIMEOUT = 60.0            # long states: two articles of up to 8,000 characters
MAX_ATTEMPTS = 5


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


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_opener = urllib.request.build_opener(_NoRedirect(), urllib.request.HTTPSHandler(context=ssl.create_default_context()))


def post(body: dict, key: str) -> tuple[dict, float]:
    data = json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    req = urllib.request.Request(ENDPOINT, data=data, method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
        "Accept": "application/json", "User-Agent": "kjyg-pairwise/0.1"})
    for attempt in range(MAX_ATTEMPTS):
        t0 = time.monotonic()
        try:
            with _opener.open(req, timeout=TIMEOUT) as r:
                return json.loads(r.read().decode("utf-8")), (time.monotonic() - t0) * 1000
        except urllib.error.HTTPError as e:
            if e.code in (408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524) and attempt < MAX_ATTEMPTS - 1:
                time.sleep(2 ** attempt + 0.5)
                continue
            raise RuntimeError(f"HTTP {e.code}: {e.read(500).decode('utf-8', 'replace')}") from None
        except (urllib.error.URLError, TimeoutError, ssl.SSLError) as e:
            if attempt < MAX_ATTEMPTS - 1:
                time.sleep(2 ** attempt + 0.5)
                continue
            raise RuntimeError(f"network: {e}") from None


def parse(resp: dict) -> dict:
    ch = resp["answers"]["choice_pairwise"]
    pr = ch["probabilities"]
    return {"choice": ch["choice"], "p_first": float(pr["first"]), "p_second": float(pr["second"]),
            "p_equal": float(pr["equal"]), "confidence": float(ch.get("confidence", float("nan"))),
            "noul": float(resp["answers"]["noul_pairwise"]["noul"]),
            "usage_in": int(resp.get("usage", {}).get("input_tokens", 0)),
            "usage_out": int(resp.get("usage", {}).get("output_tokens", 0)),
            "model": resp.get("model", MODEL)}


def tasks(pairs: pd.DataFrame) -> pd.DataFrame:
    t = [pairs.assign(order=o, rep=0) for o in ("fwd", "rev")]
    t.append(pairs[pairs.retest].assign(order="fwd", rep=1))
    t = pd.concat(t, ignore_index=True)
    t["task"] = t.pair_id + ":" + t.order + ":" + t.rep.astype(str)
    return t


def done_tasks() -> set:
    if not JSONL.exists():
        return set()
    return {json.loads(l)["task"] for l in JSONL.read_text(encoding="utf-8").splitlines() if l.strip()}


def audit(n_total: int):
    d = pd.DataFrame([json.loads(l) for l in JSONL.read_text(encoding="utf-8").splitlines() if l.strip()])
    per = d.usage_in.mean()
    print(f"[jev] audit: {len(d):,} tasks done; input tokens mean {per:,.0f} (max {d.usage_in.max():,}); "
          f"latency median {d.latency_ms.median():,.0f} ms; spent ~${d.usage_in.sum() / 1e6 * PRICE_IN:.2f}; "
          f"projected full run ({n_total:,} tasks) ~${per * n_total / 1e6 * PRICE_IN:.2f}")
    pf = d.p_first / (d.p_first + d.p_second)
    print(f"[jev] audit: first-slot share {(pf > .5).mean():.3f}; mean P(first) {pf.mean():.3f}; "
          f"choice counts {d.choice.value_counts().to_dict()}")


def finish():
    d = pd.DataFrame([json.loads(l) for l in JSONL.read_text(encoding="utf-8").splitlines() if l.strip()])
    d = d.drop_duplicates("task", keep="last")
    d.to_parquet(OUT / "jev_pairs.parquet", index=False)
    print(f"[jev] {len(d):,} tasks -> {OUT / 'jev_pairs.parquet'}; input tokens {d.usage_in.sum():,} "
          f"(~${d.usage_in.sum() / 1e6 * PRICE_IN:.2f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=0, help="both orders of a random sample of N pairs (seed 20260930)")
    ap.add_argument("--dry-run", action="store_true", help="print one payload and its size; no network")
    ap.add_argument("--audit", action="store_true", help="project the full-run cost from the rows done so far")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--finish", action="store_true", help="convert the JSONL to parquet and stop")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.finish:
        return finish()
    q, questions, qhash = load_questions()
    arts = pd.read_parquet(DATA / "articles.parquet").set_index("id")[["title", "text"]].to_dict("index")
    pairs = pd.read_parquet(DATA / "pairs.parquet")
    all_tasks = tasks(pairs)
    if a.audit:
        return audit(len(all_tasks))
    todo = all_tasks
    if a.pilot:
        pil = pairs.sample(a.pilot, random_state=20260930).pair_id
        todo = todo[todo.pair_id.isin(pil) & (todo.rep == 0)]
    done = done_tasks()
    todo = todo[~todo.task.isin(done)]
    print(f"[jev] questions {qhash}; {len(todo):,} tasks to run ({len(done):,} already done; "
          f"full design {len(all_tasks):,})")

    def body(r):
        return {"state": state(q, arts, r._asdict(), r.order), "model": MODEL, "questions": questions}

    if a.dry_run:
        r = next(todo.itertuples(index=False))
        b = body(r)
        print(json.dumps(b, ensure_ascii=False, indent=1)[:4000])
        sizes = [len(state(q, arts, x._asdict(), x.order)) for x in todo.head(2000).itertuples(index=False)]
        print(f"[jev] state chars over the first 2,000 tasks: mean {sum(sizes) / len(sizes):,.0f}, max {max(sizes):,}")
        return
    key = api_key()
    lock = threading.Lock()
    fh = JSONL.open("a", encoding="utf-8")
    n_ok = n_err = 0
    t_start = time.monotonic()

    def work(r):
        resp, ms = post(body(r), key)
        first, second = slots(r._asdict(), r.order)
        return {"task": r.task, "pair_id": r.pair_id, "order": r.order, "rep": int(r.rep),
                "id1": r.id1, "id2": r.id2, "id_first": first, "id_second": second,
                **parse(resp), "latency_ms": round(ms), "questions_hash": qhash}

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(work, r): r.task for r in todo.itertuples(index=False)}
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
            if i % 1000 == 0 or i == len(futs):
                el = time.monotonic() - t_start
                print(f"[jev] {i:,}/{len(futs):,} ok {n_ok:,} err {n_err} {el / 60:.1f} min", flush=True)
    fh.close()
    finish()


if __name__ == "__main__":
    main()
