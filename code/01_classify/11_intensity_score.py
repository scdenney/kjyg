# -*- coding: utf-8 -*-
"""Continuous reform-intensity via SELF-CONSISTENCY probability (no rubric anchors).

Motivation. The binary/three-valued label is the argmax of a distribution the
deterministic (temperature=0) run throws away, and the hand-rubric 0-100 score
(07_reform_score.py) degenerated -- the model clustered on round numbers (only ~10
distinct values across 3,035 articles). Rubric anchors did NOT buy gradations.

This scorer recovers the wasted variance WITHOUT any rubric anchor in the prompt. It
re-uses the *identical* classification prompt (01_build_prompt.build_messages -- the
codebook construct, no scale text) and queries the model K times at temperature tau
with K different seeds. The reform-intensity of an article is then the vote share:

    p_reform   = #(label == reform)   / K
    p_retrench = #(label == retrench) / K
    intensity  = p_reform - p_retrench           in [-1, 1]

The SCALE is the probability simplex -- intrinsically anchored and comparable across
eras, derived from information we have (the model's own distribution) rather than a
written rubric. K=11 at tau=0.7 resolves intensity to ~1/11 ~= 0.09.

Resumable; ALICE/Ollama harness (mirrors 02_classify_articles.run_ollama). Writes one
row per article to outputs/classification/intensity_scores.jsonl.

  KJYG_PROMPT_LANG=ko python code/01_classify/11_intensity_score.py --k 11 --temp 0.7
  # on ALICE, behind `ollama serve` (see alice/jobs/classify_exaone.slurm):
  #   MODE=intensity sbatch alice/jobs/classify_exaone.slurm
"""
import argparse, importlib.util, json, os, time
from collections import Counter
from pathlib import Path
import pandas as pd
import requests

_HERE = Path(__file__).resolve().parent
def _load(name, fn):
    s = importlib.util.spec_from_file_location(name, _HERE / fn)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
cfg = _load("kjyg_cfg", "00_config.py")
prompt_mod = _load("kjyg_prompt", "01_build_prompt.py")
clf = _load("kjyg_clf", "02_classify_articles.py")   # parse_output + Ollama conventions


def one_pass(messages, seed, temp, host, model):
    """Single stochastic classification pass -> reform_class string (or '')."""
    body = {"model": model, "messages": messages, "stream": False, "format": "json",
            "options": {"temperature": temp, "seed": seed,
                        "num_ctx": cfg.MAX_MODEL_LEN, "num_predict": cfg.MAX_NEW_TOKENS}}
    for attempt in range(4):
        try:
            r = requests.post(f"{host}/api/chat", json=body, timeout=900)
            r.raise_for_status()
            raw = r.json().get("message", {}).get("content", "") or "{}"
            return clf.parse_output(raw).get("reform_class", "") or ""
        except requests.exceptions.RequestException as e:
            print(f"[intensity] pass retry {attempt+1}/4: {e}", flush=True); time.sleep(8 * (2 ** attempt))
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=11, help="self-consistency samples per article")
    ap.add_argument("--temp", type=float, default=0.7, help="sampling temperature (>0)")
    ap.add_argument("--model", default=cfg.MODEL_ID)
    ap.add_argument("--sample", type=int, default=0, help="0 = full corpus; else a seeded N")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

    out = Path(a.out) if a.out else cfg.CLASSIFICATION_DIR / "intensity_scores.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(cfg.CORPUS_PATH, columns=["title", "author", "year_issue", "content", "source"])
    for c in ("title", "author", "content", "source"):
        df[c] = df[c].fillna("")
    df["year"] = df.year_issue.str.split("-").str[0].astype(int)
    df["id"] = [cfg.article_id(t, yi) for t, yi in zip(df.title, df.year_issue)]
    df = df.drop_duplicates("id")
    if a.sample:
        df = df.sample(n=min(a.sample, len(df)), random_state=cfg.SEED)
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    todo = df[~df.id.isin(done)].reset_index(drop=True)

    fewshot = prompt_mod.load_fewshot_examples()
    print(f"[intensity] model={a.model} K={a.k} temp={a.temp} todo={len(todo)} done={len(done)}", flush=True)

    t0 = 0
    with out.open("a", encoding="utf-8") as f:
        for t0, r in enumerate(todo.itertuples(index=False), 1):
            empty = (r.content.strip() == "")
            if empty:
                rec = {"p_reform": 0.0, "p_retrench": 0.0, "p_neither": 1.0, "intensity": 0.0,
                       "votes": {}, "k_used": 0}
            else:
                msgs = prompt_mod.build_messages(r._asdict(), fewshot=fewshot)
                votes = Counter(one_pass(msgs, cfg.SEED + j, a.temp, host, a.model) for j in range(a.k))
                kk = sum(votes[c] for c in ("reform", "retrench", "neither"))  # drop parse-fails
                kk = kk or 1
                pr, pt = votes.get("reform", 0) / kk, votes.get("retrench", 0) / kk
                rec = {"p_reform": round(pr, 4), "p_retrench": round(pt, 4),
                       "p_neither": round(votes.get("neither", 0) / kk, 4),
                       "intensity": round(pr - pt, 4), "votes": dict(votes), "k_used": kk}
            f.write(json.dumps({"id": r.id, "year_issue": r.year_issue, "year": int(r.year),
                                **rec, "empty_content": empty, "model_id": a.model,
                                "temp": a.temp, "k": a.k, "method": "self_consistency",
                                "prompt_version": cfg.PROMPT_VERSION}, ensure_ascii=False) + "\n")
            f.flush()   # per-row durability: a long resumable job must not lose a buffer on timeout
            if t0 % 100 == 0:
                print(f"[intensity] {t0}/{len(todo)}", flush=True)
    print(f"[intensity] wrote {t0} -> {out}", flush=True)


if __name__ == "__main__":
    main()
