# -*- coding: utf-8 -*-
"""Stage 5 / 03 -- code every passage's rhetorical function with an open, local model (vLLM).

Secondary coder: an independent, fully open, re-runnable second reader of the five yes/no
questions in `codebook_questions.json`, to be compared against the primary hosted coder (Jev,
`02_code_jev.py`). Runs offline `vllm.LLM` (batched, deterministic, prefix-cached) -- not the
vLLM server -- with EXAONE-3.5-32B-Instruct by default. For each passage and each question the
model sees one chat prompt (system = codebook preamble + one-word-answer instruction; user =
article title, previous passage labelled as context only, the passage, the question's
instructions and true/false criteria, and the one-word request) and answers with a single
token. P(yes) is read from that token's top-20 logprobs, not from the sampled text alone, so a
"예" that narrowly beat "아니" is distinguishable from a confident one. The model is never told
the year, issue, author, or any event marker.

Resumable: passages are processed in shards of 2,000 (10,000 prompts); after each shard, one row
per passage is appended to outputs/function/vllm_scores.jsonl, and a rerun skips passage_ids
already present. `--pilot N` codes a random sample (random_state=20260923). `--finish` converts
the JSONL to outputs/function/vllm_scores.parquet.

`--backend stub` needs no GPU, no vllm, and no torch: it returns pseudo-random p_yes values (a
deterministic hash of passage_id + question, not draws from a stateful RNG, so results do not
depend on which passages are already done) and prints two fully assembled prompts, so prompt
assembly can be checked on a laptop before a cluster run.

    uv run --no-project --with pandas --with pyarrow --with numpy python code/05_function_coding/03_code_vllm.py --backend stub --pilot 20
    uv run --no-project --with pandas --with pyarrow --with numpy python code/05_function_coding/03_code_vllm.py --backend stub --pilot 20 --finish
    python code/05_function_coding/03_code_vllm.py --pilot 200                       # vllm backend, on ALICE
    python code/05_function_coding/03_code_vllm.py                                   # full run
    python code/05_function_coding/03_code_vllm.py --finish
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import random
from types import SimpleNamespace
try:
    import pandas as pd
except ImportError:           # the ALICE vLLM venv has no pandas: read/write JSONL with the stdlib
    pd = None

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CODES = ["justify", "define", "prescribe", "mobilize", "other"]
SHARD_SIZE = 2000               # passages per shard (5 questions each -> 10,000 prompts/shard)
SEED = 20260923
MODEL_DEFAULT = "Qwen/Qwen3.6-35B-A3B-FP8"


def load_questions(path: Path):
    """Return (raw json, {code: {instructions, criteria}}, questions_hash).

    Same canonicalization recipe as 02_code_jev.py's load_questions: subset each question to
    type/instructions/criteria, dump with sort_keys + compact separators + ensure_ascii=False,
    sha256, first 16 hex -- so the hash is comparable across the two coders.
    """
    q = json.loads(path.read_text(encoding="utf-8"))
    questions = {k: {"type": v["type"], "instructions": v["instructions"], "criteria": v["criteria"]}
                 for k, v in q["questions"].items()}
    canon = json.dumps(questions, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return q, questions, hashlib.sha256(canon).hexdigest()[:16]


def build_messages(row, qkey: str, qval: dict, preamble: str) -> list[dict]:
    """One chat prompt (system + user) for one (passage, question) pair.

    The model sees the article title, the previous passage (labelled as context only), the
    passage itself, and the question's instructions and true/false criteria -- never the year,
    issue, quarter, author, or any other event marker.
    """
    system = (f"{preamble} Answer with exactly one word: 예 or 아니 "
              "(YES or NO is also accepted).")
    prev = row.prev_text if isinstance(row.prev_text, str) and row.prev_text.strip() else "(none)"
    crit = qval["criteria"]
    user = (
        f"기사 제목 (article title): {row.title}\n\n"
        "이전 문단 (previous passage -- context only, do NOT answer about "
        f"this passage): {prev}\n\n"
        f"판단할 문단 (the passage to judge): {row.text}\n\n"
        f"질문 (question): {qval['instructions']}\n"
        f"예/YES 기준 (true): {crit['true']}\n"
        f"아니/NO 기준 (false): {crit['false']}\n\n"
        "한 단어로만 답하십시오: 예 또는 "
        "아니 (Answer with exactly one word: 예 or 아니)."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def format_prompt_for_print(passage_id, qkey, messages) -> str:
    lines = [f"----- PROMPT passage_id={passage_id} question={qkey} -----",
             f"[system]\n{messages[0]['content']}", f"[user]\n{messages[1]['content']}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------- stub backend -----

def stub_answer(passage_id: str, qkey: str):
    """Deterministic pseudo-random (p_yes, p_mass, token) keyed on (passage_id, qkey).

    Hash-keyed rather than drawn from a running RNG so that resuming a partial run, or piloting
    a different sample, reproduces the same value for any (passage_id, qkey) pair already seen.
    """
    h = hashlib.sha256(f"{passage_id}:{qkey}:stub".encode()).hexdigest()
    p_yes = int(h[:8], 16) / 0xFFFFFFFF
    p_mass = 0.85 + 0.15 * (int(h[8:16], 16) / 0xFFFFFFFF)
    tok = "예" if p_yes >= 0.5 else "아니"
    return p_yes, p_mass, tok


def iter_rows(todo):
    return todo.itertuples(index=False) if pd is not None and isinstance(todo, pd.DataFrame) else iter(todo)


def load_passages(path: Path):
    """Passages as a DataFrame (parquet, pandas present) or a list of records (JSONL, stdlib)."""
    if path.suffix == ".parquet" and pd is not None:
        return pd.read_parquet(path)
    if path.suffix == ".parquet":
        path = path.with_suffix(".jsonl")
    return [SimpleNamespace(**json.loads(l)) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def run_stub(todo, questions: dict, preamble: str, printed: list) -> dict:
    out = {}
    for row in iter_rows(todo):
        rec = {}
        for qkey in CODES:
            if len(printed) < 2:
                msgs = build_messages(row, qkey, questions[qkey], preamble)
                printed.append(format_prompt_for_print(row.passage_id, qkey, msgs))
            p_yes, p_mass, tok = stub_answer(row.passage_id, qkey)
            rec[f"p_{qkey}"] = p_yes
            rec[f"mass_{qkey}"] = p_mass
            rec[f"tok_{qkey}"] = tok
        out[row.passage_id] = rec
    return out


# --------------------------------------------------------------------------- vllm backend ------

def run_vllm(llm, tok, sp, todo, questions: dict, preamble: str) -> dict:
    prompt_texts = []
    index = []                                     # (passage_id, qkey) per prompt, in order
    for row in iter_rows(todo):
        for qkey in CODES:
            msgs = build_messages(row, qkey, questions[qkey], preamble)
            try:      # Qwen3.x: disable thinking so the first generated token is the answer
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            prompt_texts.append(text)
            index.append((row.passage_id, qkey))
    outputs = llm.generate(prompt_texts, sp)
    out = {}
    for (passage_id, qkey), o in zip(index, outputs):
        gen = o.outputs[0]
        lp0 = gen.logprobs[0] if gen.logprobs else {}
        p_yes_mass = p_no_mass = 0.0
        for lp in lp0.values():
            txt = (getattr(lp, "decoded_token", None) or "").strip().lower()
            prob = math.exp(lp.logprob)
            # Qwen's tokenizer splits 아니 so the first token is "아" (pilot job 5090099): count it as no
            if txt.startswith(("예", "네", "yes")):
                p_yes_mass += prob
            elif txt.startswith(("아", "no")):
                p_no_mass += prob
        mass = p_yes_mass + p_no_mass
        p_yes = (p_yes_mass / mass) if mass > 0 else float("nan")
        rec = out.setdefault(passage_id, {})
        rec[f"p_{qkey}"] = p_yes
        rec[f"mass_{qkey}"] = mass
        rec[f"tok_{qkey}"] = gen.text
        rec[f"top_{qkey}"] = sorted(((getattr(lp, "decoded_token", "") or "", round(math.exp(lp.logprob), 4))
                                     for lp in lp0.values()), key=lambda t: -t[1])[:5]
    return out


def load_vllm(model: str):
    from vllm import LLM, SamplingParams  # deferred: stub backend must run without vllm/torch
    # Text-only, one-token answers. On a 44 GB A40 the default CUDA-graph profiling (a dummy
    # max-size batch incl. the vision encoder) ran out of memory (job 5090075): disable image/video
    # inputs, skip CUDA graphs (decode is one token, nothing to gain) and cap the batch.
    llm = LLM(model=model, dtype="auto", max_model_len=4096, gpu_memory_utilization=0.90,   # auto: FP8 checkpoint
              tensor_parallel_size=1, enable_prefix_caching=True, enforce_eager=True,
              limit_mm_per_prompt={"image": 0, "video": 0}, max_num_seqs=64,
              max_num_batched_tokens=16384)
    sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20, seed=SEED)
    return llm, llm.get_tokenizer(), sp


# --------------------------------------------------------------------------- driver ------------

def finish(out_dir: Path):
    jsonl = out_dir / "vllm_scores.jsonl"
    rows = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if pd is None:
        print(f"[vllm] {len(rows):,} rows in {jsonl}; no pandas here, run --finish locally to write the parquet")
        return
    d = pd.DataFrame(rows).drop_duplicates("passage_id", keep="last")
    cols = (["passage_id", "id"] + [f"p_{c}" for c in CODES] + [f"mass_{c}" for c in CODES]
            + [f"tok_{c}" for c in CODES] + ["model", "questions_hash", "backend"])
    cols += [f"top_{c}" for c in CODES if f"top_{c}" in d.columns]
    d = d[cols]
    for c in CODES:                                  # top-5 (token, prob) lists as JSON strings for parquet
        if f"top_{c}" in d.columns:
            d[f"top_{c}"] = d[f"top_{c}"].map(lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, list) else None)
    out_dir.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out_dir / "vllm_scores.parquet", index=False)
    print(f"[vllm] {len(d):,} passages -> {out_dir / 'vllm_scores.parquet'}; mean P: " +
          ", ".join(f"{c} {d[f'p_{c}'].mean():.2f}" for c in CODES))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passages", type=Path, default=ROOT / "data/processed/function/passages.parquet")
    ap.add_argument("--questions", type=Path, default=HERE / "codebook_questions.json")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/function")
    ap.add_argument("--backend", choices=["vllm", "stub"], default="vllm")
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--pilot", type=int, default=0, help="code a random sample of N passages (seed 20260923)")
    ap.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    ap.add_argument("--finish", action="store_true", help="convert the JSONL to parquet and stop")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.finish:
        return finish(a.out)

    q, questions, qhash = load_questions(a.questions)
    preamble = q["preamble"]
    p = load_passages(a.passages)
    if a.pilot:
        p = p.sample(a.pilot, random_state=SEED) if pd is not None and isinstance(p, pd.DataFrame) \
            else random.Random(SEED).sample(p, a.pilot)

    jsonl = a.out / "vllm_scores.jsonl"
    done = set()
    if jsonl.exists():
        done = {json.loads(l)["passage_id"] for l in jsonl.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = p[~p.passage_id.isin(done)].reset_index(drop=True) if pd is not None and isinstance(p, pd.DataFrame) \
        else [r for r in p if r.passage_id not in done]
    print(f"[vllm] questions {qhash}; backend={a.backend}; {len(todo):,} passages to code "
          f"({len(done):,} already done)")
    if len(todo) == 0:
        return

    llm = tok = sp = None
    if a.backend == "vllm":
        llm, tok, sp = load_vllm(a.model)

    printed: list = []
    fh = jsonl.open("a", encoding="utf-8")
    n_shards = (len(todo) + a.shard_size - 1) // a.shard_size
    for si in range(n_shards):
        lo, hi = si * a.shard_size, (si + 1) * a.shard_size
        shard = todo.iloc[lo:hi] if pd is not None and isinstance(todo, pd.DataFrame) else todo[lo:hi]
        if a.backend == "stub":
            answers = run_stub(shard, questions, preamble, printed)
        else:
            answers = run_vllm(llm, tok, sp, shard, questions, preamble)
        for row in iter_rows(shard):
            rec = {"passage_id": row.passage_id, "id": row.id, **answers[row.passage_id],
                   "model": a.model, "questions_hash": qhash, "backend": a.backend}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        print(f"[vllm] shard {si + 1}/{n_shards}: {len(shard):,} passages "
              f"({(si + 1) * a.shard_size if (si + 1) * a.shard_size < len(todo) else len(todo):,}/{len(todo):,})")
    fh.close()

    if a.backend == "stub":
        for prompt in printed:
            print(prompt)

    finish(a.out)


if __name__ == "__main__":
    main()
