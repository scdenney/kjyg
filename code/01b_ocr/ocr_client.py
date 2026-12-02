#!/usr/bin/env python3
"""
Qwen3.6 OCR client for a running vLLM server (kjyg copy).

Copied unchanged in logic from textbook_kr-ocr/02_ocr/qwen36/ocr_client.py
(branch ocr-qwen36, commit 9951359); only the prompt module differs
(prompts.py here is the 경제연구 / DPRK-orthography prompt), plus: a per-row
`context` manifest column filled into the prompt, and --fixed-prompt-file / --image-first for
OCR-specialist models that take a fixed task prompt. That client was
adapted from gei_textbooks/ocr_pipeline/run_qwen35_vllm.py, the Qwen path that
ran on ALICE. Changes: pages are rendered from the PDFs in
memory (PyMuPDF applies /Rotate, so the landscape-stored 2011 scans come out
upright), requests run concurrently so vLLM can batch them, output is one
append-only JSONL per book so a job can resume, and pages that end in a
repetition loop or hit max_tokens are re-run once with a repetition penalty.

Usage (inside serve_and_ocr.slurm):
    python ocr_client.py --manifest manifest_full.csv --pdf-dir ../pdfs \
        --output ../output --model Qwen/Qwen3.6-35B-A3B-FP8
"""

import argparse
import base64
import csv
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pymupdf as fitz
from openai import OpenAI

from prompts import PROMPT_SHA, build_prompt

PAGE_TYPE_RE = re.compile(r"^\s*\[PAGE_TYPE:\s*(\w+)\s*\]\s*\n?", re.IGNORECASE)
# Same run regex used to measure loop junk in the DeepSeek-era corpus, plus a
# no-space variant for loops inside a line. The unit must start with a word
# character so dotted leaders in tables of contents do not count as loops.
LOOP_RES = [re.compile(r"((\S{1,3}) )\1{9,}"), re.compile(r"(\w.{0,19}?)\1{9,}")]

_render_lock = threading.Lock()
_write_lock = threading.Lock()
_docs: dict[str, fitz.Document] = {}


def render_page(pdf_path: Path, page_no: int, dpi: int) -> str:
    """Render a 1-based page to a base64 PNG. get_pixmap applies /Rotate."""
    with _render_lock:
        key = str(pdf_path)
        if key not in _docs:
            _docs[key] = fitz.open(pdf_path)
        pix = _docs[key][page_no - 1].get_pixmap(dpi=dpi)
        return base64.b64encode(pix.tobytes("png")).decode()


def has_loop(text: str) -> bool:
    return any(r.search(text) for r in LOOP_RES)


def ocr_page(client, model, img_b64, max_tokens, repetition_penalty, prompt, image_first):
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    if repetition_penalty:
        extra["repetition_penalty"] = repetition_penalty
    parts = [{"type": "text", "text": prompt},
             {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}}]
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": parts if not image_first else parts[::-1]}],
        max_tokens=max_tokens,
        temperature=0,
        seed=2025,
        extra_body=extra,
    )
    choice = resp.choices[0]
    raw = re.sub(r"<think>.*?</think>", "", choice.message.content or "", flags=re.DOTALL).strip()
    return raw, choice.finish_reason, resp.usage.completion_tokens


def parse_page_type(raw: str) -> tuple[str, str]:
    m = PAGE_TYPE_RE.match(raw)
    if not m:
        return "unknown", raw
    return m.group(1).lower(), raw[m.end():].strip()


def pages_for(row: dict, n_pages: int) -> list[int]:
    if row.get("pages"):
        return [int(p) for p in row["pages"].split(";") if p]
    return list(range(1, n_pages + 1))


def load_done(path: Path) -> dict[int, dict]:
    """Last record per page wins, so a retry overrides its first attempt."""
    done: dict[int, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["page"]] = rec
    return done


def process(task, client, args, out_path, attempt, repetition_penalty):
    book_id, pdf_path, page_no, context = task
    t0 = time.time()
    # --fixed-prompt: OCR-specialist models that take a fixed task prompt (no context, no tag)
    prompt = args.fixed_prompt or build_prompt(context)
    try:
        img = render_page(pdf_path, page_no, args.dpi)
        raw, finish, ntok = ocr_page(client, args.model, img, args.max_tokens, repetition_penalty,
                                     prompt, args.image_first)
        page_type, text = parse_page_type(raw) if not args.fixed_prompt else ("unknown", raw)
        err = None
    except Exception as e:  # keep the run going; the page is retried on resume
        raw, finish, ntok, page_type, text, err = "", "error", 0, "error", "", repr(e)
    rec = {
        "book_id": book_id, "page": page_no, "page_type": page_type, "text": text,
        "finish_reason": finish, "completion_tokens": ntok, "attempt": attempt,
        "loop": has_loop(text), "secs": round(time.time() - t0, 2),
        "model": args.model, "prompt_sha": "fixed" if args.fixed_prompt else PROMPT_SHA,
        "context": "" if args.fixed_prompt else context, "dpi": args.dpi, "error": err,
    }
    with _write_lock:
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def run_pass(tasks, clients, args, out_for, attempt, repetition_penalty):
    """Spread pages round-robin over the vLLM servers (one per GPU)."""
    n, t_start = len(tasks), time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency * len(clients)) as pool:
        futs = [pool.submit(process, t, clients[i % len(clients)], args, out_for[t[0]],
                            attempt, repetition_penalty)
                for i, t in enumerate(tasks)]
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            if i % 25 == 0 or i == n or rec["error"]:
                rate = i / max(1e-6, time.time() - t_start)
                print(f"  [{i}/{n}] {rec['book_id']} p{rec['page']} {rec['page_type']} "
                      f"{len(rec['text'])}ch {rec['finish_reason']} {rec['secs']}s "
                      f"({rate:.2f} pages/s){' ERROR ' + rec['error'] if rec['error'] else ''}",
                      flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pdf-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-url", nargs="+", default=["http://127.0.0.1:8000/v1"],
                    help="one URL per vLLM server")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--concurrency", type=int, default=12, help="requests in flight per server")
    ap.add_argument("--retry-penalty", type=float, default=1.05)
    ap.add_argument("--fixed-prompt-file", default="", help="task prompt for OCR-specialist models")
    ap.add_argument("--image-first", action="store_true", help="put the image before the text")
    args = ap.parse_args()
    args.fixed_prompt = Path(args.fixed_prompt_file).read_text(encoding="utf-8") if args.fixed_prompt_file else ""

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    clients = [OpenAI(api_key="dummy", base_url=u, timeout=900) for u in args.api_url]

    with open(args.manifest, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    tasks, out_for = [], {}
    for row in rows:
        pdf = Path(args.pdf_dir) / row["pdf"]
        n_pages = fitz.open(pdf).page_count
        out_for[row["book_id"]] = out_dir / f"{row['pdf'].removesuffix('.pdf')}.jsonl"
        done = load_done(out_for[row["book_id"]])
        todo = [p for p in pages_for(row, n_pages)
                if p not in done or done[p]["finish_reason"] == "error"]
        print(f"{row['book_id']}: {n_pages} pages in PDF, {len(todo)} to do", flush=True)
        tasks += [(row["book_id"], pdf, p, row.get("context", "")) for p in todo]

    print(f"Pass 1: {len(tasks)} pages, {len(clients)} server(s) x {args.concurrency} in flight", flush=True)
    run_pass(tasks, clients, args, out_for, attempt=1, repetition_penalty=None)

    # Pass 2: one retry with a repetition penalty for loops and truncations.
    retry = []
    for row in rows:
        for p, rec in load_done(out_for[row["book_id"]]).items():
            if rec["attempt"] == 1 and (rec["loop"] or rec["finish_reason"] == "length"):
                retry.append((row["book_id"], Path(args.pdf_dir) / row["pdf"], p, row.get("context", "")))
    print(f"Pass 2 (repetition_penalty={args.retry_penalty}): {len(retry)} pages", flush=True)
    if retry:
        run_pass(retry, clients, args, out_for, attempt=2, repetition_penalty=args.retry_penalty)


if __name__ == "__main__":
    main()
