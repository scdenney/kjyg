# -*- coding: utf-8 -*-
"""Stage 6 / 03 -- the same pairwise question put to an open local model (offline vLLM).

Secondary coder, Qwen3.6-35B-A3B-FP8 on ALICE. Every pair is asked once in its random fwd
orientation, and the test pairs are also asked reversed, so position bias can be measured on
them. The prompt is the question's construct text (system) and the same two article blocks Jev sees
(user), with the answer line from questions.json; thinking is disabled so the first generated
token is the answer. P(article 1) = P("1") / (P("1") + P("2")) from that token's top-20
logprobs; `mass` is P("1") + P("2"). Prompts longer than the context are skipped and logged,
never truncated further.

Adapted from code/05_function_coding/03_code_vllm.py (offline vllm.LLM, stdlib fallback because
the ALICE venv has no pandas, hash-keyed stub backend for laptop checks).

Resumable: tasks run in shards; after each shard one row per task is appended to
qwen_pairs.jsonl in --out, and a rerun skips tasks already present. `--finish` writes the parquet.

    uv run --no-project --with pandas --with pyarrow python code/06_pairwise/03_code_vllm.py --backend stub --pilot 20 --out /tmp/x
    python code/03_code_vllm.py --data data/ --out output/ --pilot 100         # vllm backend, on ALICE
"""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

try:
    import pandas as pd
except ImportError:           # the ALICE vLLM venv has no pandas
    pd = None

from pw_common import load_questions, slots, state

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SEED = 20260930
SHARD_SIZE = 2000
MAX_LEN = 16384
MODEL_DEFAULT = "Qwen/Qwen3.6-35B-A3B-FP8"


def read_jsonl(path: Path) -> list:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_design(data: Path):
    arts = {r["id"]: {"title": r["title"], "text": r["text"]} for r in read_jsonl(data / "articles.jsonl")}
    pairs = read_jsonl(data / "pairs.jsonl")
    tasks = []
    for p in pairs:
        orders = ("fwd", "rev") if p["split"] == "test" else ("fwd",)
        for o in orders:
            tasks.append(SimpleNamespace(task=f"{p['pair_id']}:{o}:0", pair_id=p["pair_id"], order=o,
                                         id1=p["id1"], id2=p["id2"], split=p["split"]))
    return arts, tasks


def messages(q: dict, arts: dict, t) -> list[dict]:
    pair = {"id1": t.id1, "id2": t.id2}
    return [{"role": "system", "content": q["construct"]},
            {"role": "user", "content": state(q, arts, pair, t.order) + "\n\n" + q["qwen_answer"]}]


def stub_answer(task: str):
    h = hashlib.sha256(f"{task}:stub".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF, 0.9 + 0.1 * int(h[8:16], 16) / 0xFFFFFFFF


def run_stub(q, arts, shard, printed):
    out = {}
    for t in shard:
        if len(printed) < 1:
            m = messages(q, arts, t)
            printed.append(f"----- {t.task}\n[system]\n{m[0]['content']}\n[user]\n{m[1]['content'][:1500]} ...")
        p1, mass = stub_answer(t.task)
        out[t.task] = {"p1": p1, "mass": mass, "tok": "1" if p1 >= .5 else "2", "n_tokens": None, "skipped": False}
    return out


def run_vllm(llm, tok, sp, q, arts, shard):
    texts, keep, out = [], [], {}
    for t in shard:
        m = messages(q, arts, t)
        try:
            text = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        n = len(tok(text, add_special_tokens=False).input_ids)
        if n > MAX_LEN - 8:
            out[t.task] = {"p1": None, "mass": None, "tok": None, "n_tokens": n, "skipped": True}
            continue
        texts.append(text)
        keep.append((t.task, n))
    for (task, n), o in zip(keep, llm.generate(texts, sp)):
        gen = o.outputs[0]
        lp0 = gen.logprobs[0] if gen.logprobs else {}
        m1 = m2 = 0.0
        for lp in lp0.values():
            txt = (getattr(lp, "decoded_token", None) or "").strip()
            if txt == "1":
                m1 += math.exp(lp.logprob)
            elif txt == "2":
                m2 += math.exp(lp.logprob)
        mass = m1 + m2
        out[task] = {"p1": (m1 / mass) if mass > 0 else None, "mass": mass, "tok": gen.text, "n_tokens": n,
                     "skipped": False,
                     "top": sorted(((getattr(lp, "decoded_token", "") or "", round(math.exp(lp.logprob), 4))
                                    for lp in lp0.values()), key=lambda x: -x[1])[:5]}
    return out


def load_vllm(model: str):
    from vllm import LLM, SamplingParams  # deferred: stub backend must run without vllm/torch
    # As in Stage 5 (A40 48 GB): no image/video inputs, no CUDA graphs (one-token decode), and a
    # small batch because each prompt is long (two articles, mean ~12k characters).
    llm = LLM(model=model, dtype="auto", max_model_len=MAX_LEN, gpu_memory_utilization=0.90,
              tensor_parallel_size=1, enable_prefix_caching=True, enforce_eager=True,
              limit_mm_per_prompt={"image": 0, "video": 0}, max_num_seqs=16,
              max_num_batched_tokens=MAX_LEN)
    sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20, seed=SEED)
    return llm, llm.get_tokenizer(), sp


def finish(out_dir: Path):
    rows = read_jsonl(out_dir / "qwen_pairs.jsonl")
    if pd is None:
        print(f"[vllm] {len(rows):,} rows; no pandas here, run --finish locally to write the parquet")
        return
    d = pd.DataFrame(rows).drop_duplicates("task", keep="last")
    if "top" in d.columns:
        d["top"] = d.top.map(lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, list) else None)
    d.to_parquet(out_dir / "qwen_pairs.parquet", index=False)
    ok = d[~d.skipped]
    print(f"[vllm] {len(d):,} tasks -> {out_dir / 'qwen_pairs.parquet'}; skipped {int(d.skipped.sum())}; "
          f"mean P(1) {ok.p1.mean():.3f}; mean mass {ok.mass.mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data/processed/pairwise")
    ap.add_argument("--questions", type=Path, default=HERE / "questions.json")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/pairwise")
    ap.add_argument("--backend", choices=["vllm", "stub"], default="vllm")
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--pilot", type=int, default=0, help="a random sample of N tasks (seed 20260930)")
    ap.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    ap.add_argument("--finish", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.finish:
        return finish(a.out)
    q, _, qhash = load_questions(a.questions)
    arts, tasks = load_design(a.data)
    if a.pilot:
        tasks = random.Random(SEED).sample(tasks, a.pilot)
    jsonl = a.out / "qwen_pairs.jsonl"
    done = {r["task"] for r in read_jsonl(jsonl)} if jsonl.exists() else set()
    todo = [t for t in tasks if t.task not in done]
    print(f"[vllm] questions {qhash}; backend={a.backend}; {len(todo):,} tasks to run ({len(done):,} done)", flush=True)
    if not todo:
        return
    llm = tok = sp = None
    if a.backend == "vllm":
        llm, tok, sp = load_vllm(a.model)
    printed: list = []
    fh = jsonl.open("a", encoding="utf-8")
    n_shards = (len(todo) + a.shard_size - 1) // a.shard_size
    for si in range(n_shards):
        shard = todo[si * a.shard_size:(si + 1) * a.shard_size]
        ans = run_stub(q, arts, shard, printed) if a.backend == "stub" else run_vllm(llm, tok, sp, q, arts, shard)
        for t in shard:
            first, second = slots({"id1": t.id1, "id2": t.id2}, t.order)
            fh.write(json.dumps({"task": t.task, "pair_id": t.pair_id, "order": t.order, "rep": 0, "id1": t.id1,
                                 "id2": t.id2, "id_first": first, "id_second": second, **ans[t.task],
                                 "model": a.model, "questions_hash": qhash, "backend": a.backend},
                                ensure_ascii=False) + "\n")
        fh.flush()
        print(f"[vllm] shard {si + 1}/{n_shards} done", flush=True)
    fh.close()
    for p in printed:
        print(p)
    finish(a.out)


if __name__ == "__main__":
    main()
