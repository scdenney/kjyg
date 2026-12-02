# -*- coding: utf-8 -*-
"""Brittleness benchmark — classify the validation sample with a proprietary API model.

Runs the SAME codebook system prompt + few-shot + Korean instructions as the EXAONE/Ollama
classifiers (built by 01_build_prompt.py), but against the Anthropic API (Claude Sonnet by
default) -- a frontier, proprietary, non-Korean-specialized family. The point is the appendix
brittleness check: does even a frontier API model agree with the Korean-specialized EXAONE on
this euphemistic genre? Output schema matches the val_*.jsonl files so 08_cross_model.py can
compute kappa directly.

Key is read from the ANTHROPIC_API_KEY environment variable (never hard-coded / committed).
  KJYG_PROMPT_LANG=ko ANTHROPIC_API_KEY=$(cat /path/.akey) \
    python code/01_classify/10_classify_api.py --model claude-sonnet-4-6 --sample 400
"""
import argparse, importlib.util, json, os, time
from pathlib import Path
import pandas as pd
import requests

_HERE = Path(__file__).resolve().parent
def _load(name, fn):
    s = importlib.util.spec_from_file_location(name, _HERE / fn)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
cfg = _load("kjyg_cfg", "00_config.py")
prompt_mod = _load("kjyg_prompt", "01_build_prompt.py")
clf = _load("kjyg_clf", "02_classify_articles.py")   # for parse_output

API_URL = "https://api.anthropic.com/v1/messages"


def call_api(model, system, messages, key):
    """Anthropic messages API. The prompt instructs JSON-only output; parse_output
    salvages the object. (Sonnet does not support assistant prefill, so the message
    list must end with a user turn -- which build_messages already guarantees.)"""
    body = {"model": model, "max_tokens": cfg.MAX_NEW_TOKENS, "temperature": 0.0,
            "system": system, "messages": messages}
    for attempt in range(4):
        try:
            r = requests.post(API_URL, headers={"x-api-key": key,
                              "anthropic-version": "2023-06-01", "content-type": "application/json"},
                              json=body, timeout=120)
            if r.status_code in (429,) or r.status_code >= 500:   # transient -> retry
                time.sleep(10 * (2 ** attempt)); continue
            if r.status_code >= 400:                              # bad request -> don't loop
                print(f"[api] {r.status_code}: {r.text[:160]}", flush=True); return "{}"
            return (r.json().get("content") or [{}])[0].get("text", "") or "{}"
        except requests.exceptions.RequestException as e:
            print(f"[api] {attempt+1}/4 {e}", flush=True); time.sleep(10 * (2 ** attempt))
    return "{}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-sonnet-4-6")
    ap.add_argument("--sample", type=int, default=400)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("Set ANTHROPIC_API_KEY (read from your key file; never commit it).")

    safe = a.model.replace("/", "_").replace(".", "_")
    out = Path(a.out) if a.out else cfg.CLASSIFICATION_DIR / f"val_ko_{safe}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(cfg.CORPUS_PATH, columns=["title", "author", "year_issue", "content", "source"])
    for c in ("title", "author", "content", "source"):
        df[c] = df[c].fillna("")
    df["year"] = df.year_issue.str.split("-").str[0].astype(int)
    df["id"] = [cfg.article_id(t, yi) for t, yi in zip(df.title, df.year_issue)]
    df = df.drop_duplicates("id")
    pool = df.sample(n=min(a.sample, len(df)), random_state=cfg.SEED)   # SAME seeded 400 as EXAONE
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    todo = pool[~pool.id.isin(done)].reset_index(drop=True)

    fewshot = prompt_mod.load_fewshot_examples()
    system = prompt_mod.build_system_prompt()
    print(f"[api] model={a.model} lang={getattr(cfg,'PROMPT_LANG','en')} sample={len(pool)} done={len(done)} todo={len(todo)}", flush=True)

    t0, n = time.time(), 0
    with out.open("a", encoding="utf-8") as f:
        for r in todo.itertuples(index=False):
            msgs = prompt_mod.build_messages(r._asdict(), fewshot=fewshot)
            msgs = [m for m in msgs if m["role"] != "system"]   # system handled separately
            raw = call_api(a.model, system, msgs, key)
            parsed = clf.parse_output(raw)
            f.write(json.dumps({"id": r.id, "year_issue": r.year_issue, "year": int(r.year),
                                **parsed, "empty_content": (r.content.strip() == ""),
                                "model_id": a.model, "prompt_version": cfg.PROMPT_VERSION},
                               ensure_ascii=False) + "\n")
            n += 1
            if n % 50 == 0:
                print(f"[api] {n}/{len(todo)} ({n/max(time.time()-t0,1e-9):.2f}/s)", flush=True)
    print(f"[api] wrote {n} -> {out}", flush=True)


if __name__ == "__main__":
    main()
