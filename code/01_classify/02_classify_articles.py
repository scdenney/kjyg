"""
02_classify_articles.py — Resumable batch LLM classification of the corpus.

Runs the EXAONE model over every article in data/corpus/kjyg.parquet and writes
one JSON row per article to outputs/classification/labels.jsonl. This is the
GPU-heavy step: it MUST run inside a SLURM job (alice/jobs/classify_exaone.slurm),
never on a login node.

RESUMABILITY (core design):
  - Each article gets a stable id = sha1(title || year_issue)[:16] (00_config.article_id).
  - On start, we read labels.jsonl and collect the set of already-labeled ids.
  - We classify only the missing ids, then APPEND their rows to labels.jsonl.
  - Because decoding is deterministic (temperature=0, fixed seed), a re-run after
    an interruption reproduces identical labels for the rows it redoes — so even a
    partially-written final line is safe to discard and recompute.
  - Use --restart to ignore existing output and relabel everything from scratch.

CODEBOOK DEPENDENCY:
  The prompt (01_build_prompt.py) is assembled from the codebook. If the codebook
  changes, bump cfg.PROMPT_VERSION. This script REFUSES to append rows whose
  prompt_version differs from the current config unless --allow-mixed-prompt is
  passed, so one labels.jsonl never silently mixes codebook versions.

INPUTS:
  - data/corpus/kjyg.parquet                  (cfg.CORPUS_PATH)
  - codebook/* via 01_build_prompt.py          (system prompt + few-shot)

OUTPUTS:
  - outputs/classification/labels.jsonl        one row per article (appended)
  - outputs/classification/run_meta.json       run provenance (overwritten each run)

OUTPUT ROW SCHEMA (labels.jsonl) — the Stage 1<->3 interface contract:
  {
    "id": str, "title": str, "author": str, "year_issue": str,
    "year": int, "source": str,
    "reform_class": "reform"|"retrench"|"neither"|"",  # "" => parse error / OOV
    "subtypes": [<REFORM_SUBTYPES>],                    # multi-label, may be []
    "external_opening": bool|None,                      # orthogonal flag (D1)
    "sector": <SECTORS>|"",                             # orthogonal flag (D2)
    "confidence": <CONFIDENCE_LEVELS>|"",
    "rationale": str,
    "parse_error": bool, "oov": bool,         # oov => model emitted a non-enum value
    "raw_output": str,                        # full model text, for audit
    "model_id": str, "prompt_version": str, "system_prompt_hash": str
  }

HOW TO RUN:
  Local smoke test (CPU, tiny, no real model — uses --dry-run + a stub backend):
      python code/01_classify/02_classify_articles.py --backend stub --dry-run 5

  Real run on ALICE (inside the SLURM job; see alice/jobs/classify_exaone.slurm):
      python code/01_classify/02_classify_articles.py --backend vllm
      # or, if vLLM/Triton is unavailable on the node:
      python code/01_classify/02_classify_articles.py --backend transformers
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import pandas as pd

# --- Import sibling 00_config.py and 01_build_prompt.py ----------------------
_HERE = Path(__file__).resolve().parent


def _load_sibling(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


cfg = _load_sibling("kjyg_stage1_config", "00_config.py")
prompt_mod = _load_sibling("kjyg_stage1_prompt", "01_build_prompt.py")


# ---------------------------------------------------------------------------
# Output parsing — constrain to the closed label/subtype enums.
# ---------------------------------------------------------------------------
def parse_output(raw_text: str) -> dict:
    """Parse the model's JSON object into the validated label fields.

    Returns dict with keys: label, subtype, confidence, rationale, parse_error, oov.
    - parse_error: no JSON object could be read.
    - oov: JSON parsed but label/subtype were not in the allowed enums (normalized
      to "" and flagged, per the audit skill's 'map OOV to a residual + log it').
    """
    import re

    text = (raw_text or "").strip()
    # Strip code fences if the model added them despite instructions.
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()

    obj = None
    # First try the whole string; then the first {...} block.
    for candidate in (text, _first_json_block(text)):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
            break
        except json.JSONDecodeError:
            continue

    # Regex salvage for truncated/verbose output (e.g. a multi-paragraph rationale
    # that overran the token budget and broke the JSON). The classification fields
    # appear before the long rationale, so we can usually recover them.
    if not isinstance(obj, dict):
        rc = re.search(r'"reform_class"\s*:\s*"(reform|retrench|neither)"', text)
        if rc:
            sub = re.search(r'"subtypes"\s*:\s*\[([^\]]*)\]', text)
            ext = re.search(r'"external_opening"\s*:\s*(true|false)', text)
            sec = re.search(r'"sector"\s*:\s*"([a-z]+)"', text)
            con = re.search(r'"confidence"\s*:\s*"([a-z]+)"', text)
            obj = {"reform_class": rc.group(1),
                   "subtypes": [s.strip().strip('"') for s in (sub.group(1).split(",") if sub else []) if s.strip()],
                   "external_opening": (ext.group(1) == "true") if ext else None,
                   "sector": sec.group(1) if sec else "",
                   "confidence": con.group(1) if con else "",
                   "rationale": "(salvaged)"}

    blank = {"reform_class": "", "subtypes": [], "external_opening": None,
             "sector": "", "confidence": "", "rationale": ""}
    if not isinstance(obj, dict):
        return {**blank, "parse_error": True, "oov": False}

    reform_class = str(obj.get("reform_class", "")).strip().lower()
    confidence = str(obj.get("confidence", "")).strip().lower()
    sector = str(obj.get("sector", "")).strip().lower()
    rationale = str(obj.get("rationale", "")).strip()

    # subtypes: accept a list, or a single string / comma-separated string.
    raw_sub = obj.get("subtypes", obj.get("subtype", []))
    if isinstance(raw_sub, str):
        raw_sub = [s for s in re.split(r"[,\s]+", raw_sub) if s]
    elif not isinstance(raw_sub, list):
        raw_sub = []
    subtypes, sub_oov = [], False
    for s in raw_sub:
        s = str(s).strip().lower()
        if s in cfg.REFORM_SUBTYPES:
            subtypes.append(s)
        elif s and s not in ("none", "n/a"):
            sub_oov = True

    # external_opening: coerce common truthy/falsey encodings to a bool.
    raw_ext = obj.get("external_opening", None)
    if isinstance(raw_ext, bool):
        external_opening = raw_ext
    elif isinstance(raw_ext, str):
        external_opening = raw_ext.strip().lower() in ("true", "yes", "1", "t")
    else:
        external_opening = None

    oov = sub_oov
    # SALVAGE a misplaced field value before flagging OOV: the model sometimes writes
    # a SUBTYPE or "external_opening" into reform_class (a deterministic, recurring
    # field-confusion). A reform subtype implies reform (and is added to subtypes);
    # "external_opening" is the orthogonal flag, so reform_class defaults to neither.
    # Recovers the row instead of dropping it to a parse-error hole.
    if reform_class not in cfg.REFORM_CLASSES:
        if reform_class in cfg.REFORM_SUBTYPES:
            if reform_class not in subtypes:
                subtypes.append(reform_class)
            reform_class = "reform"
        elif reform_class == "external_opening":
            external_opening = True
            reform_class = "neither"
    if reform_class not in cfg.REFORM_CLASSES:
        oov = oov or bool(reform_class)
        reform_class = ""
    if sector not in cfg.SECTORS:
        sector = ""
    if confidence not in cfg.CONFIDENCE_LEVELS:
        confidence = ""

    # format:json guarantees valid JSON but NOT the schema — a parseable object
    # with no usable reform_class is still a failure, so flag it.
    return {"reform_class": reform_class, "subtypes": subtypes,
            "external_opening": external_opening, "sector": sector,
            "confidence": confidence, "rationale": rationale,
            "parse_error": reform_class == "", "oov": oov}


def _first_json_block(text: str) -> str | None:
    """Return the first balanced {...} block, or None."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start: i + 1]
    return None


# ---------------------------------------------------------------------------
# Resume bookkeeping
# ---------------------------------------------------------------------------
def _is_usable(rec: dict) -> bool:
    """A label row counts as DONE only if it carries a usable classification:
    a non-empty reform_class, or an empty_content sentinel (no text to ever label).
    A parse-error row (blank reform_class) is therefore NOT done and gets retried."""
    return bool(rec.get("reform_class")) or rec.get("empty_content") is True


def compact_labels(labels_path: Path) -> set[str]:
    """Dedup the labels file in place (atomic) and return the set of DONE ids.

    Rationale (adversarial-review fixes B1/B3/B4): the file is append-only, so a
    resumed run that RETRIES a previously failed/parse-error row would otherwise
    accumulate two rows for the same id. Here we keep, per id, the best row seen
    (a usable row beats a parse-error row; among equals, the later one wins),
    rewrite the file atomically (temp + os.replace — safe if killed mid-write),
    and return the ids that now have a usable label. Parse-error/empty rows that
    were never successfully labelled are kept but excluded from the returned set,
    so they are re-attempted. Called at BOTH startup (compute `done`) and on
    completion (guarantee one clean row per id for downstream consumers)."""
    if not labels_path.exists():
        return set()
    best: dict[str, tuple[dict, bool]] = {}
    order: list[str] = []
    with labels_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                rid = rec["id"]
            except (json.JSONDecodeError, KeyError):
                continue  # tolerate a truncated final line from a killed job
            usable = _is_usable(rec)
            prev = best.get(rid)
            if prev is None:
                best[rid] = (rec, usable)
                order.append(rid)
            elif usable or not prev[1]:
                # take the later row, but never let a non-usable row clobber a usable one
                best[rid] = (rec, usable)
    tmp = labels_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rid in order:
            fh.write(json.dumps(best[rid][0], ensure_ascii=False) + "\n")
    tmp.replace(labels_path)
    return {rid for rid in order if best[rid][1]}


def check_prompt_version_consistency(labels_path: Path, allow_mixed: bool) -> None:
    """Guard against silently mixing codebook/prompt versions in one file."""
    if not labels_path.exists():
        return
    # Key on (prompt_version, system_prompt_hash) so that a same-version but
    # different-language/codebook prompt (EN vs KO -> different hash) is ALSO caught.
    cur = (cfg.PROMPT_VERSION, prompt_mod.system_prompt_hash())
    seen: set = set()
    with labels_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
                seen.add((o.get("prompt_version", ""), o.get("system_prompt_hash", "")))
            except json.JSONDecodeError:
                continue
    other = {v for v in seen if v[0] and v != cur}
    if other and not allow_mixed:
        raise SystemExit(
            f"ERROR: {labels_path} already contains rows from prompt (version, hash) "
            f"{sorted(other)}, but current is {cur}.\n"
            f"The codebook/prompt changed. Either (a) move/clear the old file and re-run "
            f"with --restart, or (b) pass --allow-mixed-prompt (NOT recommended)."
        )


# ===========================================================================
# >>> GPU-HEAVY SECTION — runs under SLURM only. <<<
# Backends return a list of raw model-output strings, one per input message list.
# ===========================================================================
def run_vllm(message_lists: list[list[dict]]) -> list[str]:
    """vLLM batch inference (preferred for throughput). Requires a GPU."""
    from vllm import LLM, SamplingParams

    print(f"[vllm] loading {cfg.MODEL_ID}", flush=True)
    llm = LLM(
        model=cfg.MODEL_ID,
        dtype="auto",
        max_model_len=cfg.MAX_MODEL_LEN,
        gpu_memory_utilization=0.90,
        trust_remote_code=True,      # EXAONE ships a custom chat template
        enforce_eager=True,
        seed=cfg.SEED,
    )
    tok = llm.get_tokenizer()
    prompts = [
        tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in message_lists
    ]
    sp = SamplingParams(
        temperature=cfg.TEMPERATURE,
        seed=cfg.SEED,
        max_tokens=cfg.MAX_NEW_TOKENS,
    )
    print(f"[vllm] generating {len(prompts)} prompts", flush=True)
    outputs = llm.generate(prompts, sp)
    return [o.outputs[0].text for o in outputs]


def run_transformers(message_lists: list[list[dict]]) -> list[str]:
    """transformers fallback (no vLLM/Triton). Slower; loops one prompt at a time."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[transformers] loading {cfg.MODEL_ID}", flush=True)
    tok = AutoTokenizer.from_pretrained(cfg.MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    torch.manual_seed(cfg.SEED)

    out: list[str] = []
    n = len(message_lists)
    for i, m in enumerate(message_lists):
        if i % 50 == 0:
            print(f"[transformers] {i}/{n}", flush=True)
        input_ids = tok.apply_chat_template(
            m, return_tensors="pt", add_generation_prompt=True
        ).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                input_ids,
                max_new_tokens=cfg.MAX_NEW_TOKENS,
                do_sample=False,            # greedy == temperature 0
            )
        new = gen[0, input_ids.shape[1]:]
        out.append(tok.decode(new, skip_special_tokens=True))
    return out


def run_stub(message_lists: list[list[dict]]) -> list[str]:
    """No-GPU stub backend for local smoke tests of the resume/parse plumbing.

    Returns a fixed valid JSON object for every input so the end-to-end file
    handling can be exercised without downloading or running EXAONE.
    """
    fake = json.dumps(
        {"reform_class": "neither", "subtypes": [], "external_opening": False,
         "sector": "general", "confidence": "low",
         "rationale": "STUB BACKEND - not a real classification."},
        ensure_ascii=False,
    )
    return [fake for _ in message_lists]


def run_ollama(message_lists: list[list[dict]]) -> list[str]:
    """Ollama backend — the proven ALICE path (textbook_kr). Talks to a local
    `ollama serve` (started by the SLURM script) via /api/chat, preserving the
    system + few-shot + user message structure. cfg.MODEL_ID is the Ollama tag
    (e.g. 'exaone3.5:2.4b'); OLLAMA_HOST comes from the environment.
    """
    import os
    import requests

    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    if not host.startswith("http"):
        host = "http://" + host
    url = f"{host}/api/chat"
    out: list[str] = []
    n = len(message_lists)
    consec_fail = 0          # consecutive total failures -> the server is likely dead
    ABORT_AFTER = 8          # bail rather than poison a contiguous block with "{}"
    for i, m in enumerate(message_lists):
        if i % 50 == 0:
            print(f"[ollama] {i}/{n} via {cfg.MODEL_ID} @ {host}", flush=True)
        body = {
            "model": cfg.MODEL_ID, "messages": m, "stream": False, "think": False,
            "options": {"temperature": cfg.TEMPERATURE, "seed": cfg.SEED,
                        "num_ctx": cfg.MAX_MODEL_LEN, "num_predict": cfg.MAX_NEW_TOKENS},
        }
        if getattr(cfg, "FORMAT_JSON", False):
            body["format"] = "json"   # grammar-constrained: guarantees parseable JSON
        text = None
        # Retry ALL transient request failures (timeout, connection-refused, 5xx),
        # not just timeouts — `ollama serve` can OOM/restart over a 12h run.
        for attempt in range(4):
            try:
                r = requests.post(url, json=body, timeout=900)
                r.raise_for_status()
                rj = r.json()
                # CTX GATE (review M-3): on the first request, log prompt_eval_count vs the
                # requested num_ctx. If prompt_eval_count >= num_ctx the prompt was truncated
                # from the front (= the codebook). This is the direct, log-format-independent
                # check the pilot gate reads.
                if i == 0:
                    pec = rj.get("prompt_eval_count")
                    nctx = cfg.MAX_MODEL_LEN
                    flag = "  <-- TRUNCATION RISK: prompt >= num_ctx" if (pec and pec >= nctx) else ""
                    print(f"[ctx-gate] prompt_eval_count={pec} num_ctx={nctx}{flag}", flush=True)
                text = (rj.get("message", {}) or {}).get("content", "").strip() or "{}"
                break
            except requests.exceptions.RequestException as e:
                wait = 15 * (2 ** attempt)
                print(f"[ollama] request failed ({attempt+1}/4): {e}; retry in {wait}s", flush=True)
                time.sleep(wait)
        if text is None:
            # All retries exhausted. Do NOT silently write "{}" (which becomes a
            # parse-error row and corrupts the series) — count it, and if the
            # failures are sustained the server is down: abort the whole run loudly
            # so SLURM marks it FAILED and a resume retries cleanly, rather than
            # exiting 0 with a block of the corpus nulled out.
            consec_fail += 1
            if consec_fail >= ABORT_AFTER:
                raise RuntimeError(
                    f"[ollama] {consec_fail} consecutive request failures @ {host} "
                    f"(article {i}/{n}); server is likely down. Aborting so the partial "
                    f"output stays clean and a resubmit can resume.")
            text = "{}"   # this single article becomes a parse-error row, retried on resume
        else:
            consec_fail = 0
        out.append(text)
    return out


BACKENDS = {"vllm": run_vllm, "transformers": run_transformers,
            "ollama": run_ollama, "stub": run_stub}
# ===========================================================================
# >>> END GPU-HEAVY SECTION <<<
# ===========================================================================


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable EXAONE classification.")
    ap.add_argument("--backend", choices=list(BACKENDS), default="vllm")
    ap.add_argument("--model-id", default=None,
                    help="Override cfg.MODEL_ID (e.g. the 2.4B or 32B checkpoint).")
    ap.add_argument("--dry-run", type=int, default=0, metavar="N",
                    help="Classify only the first N missing articles (0 = all).")
    ap.add_argument("--sample", type=int, default=0, metavar="N",
                    help="Classify a random seeded sample of N missing articles "
                         "(spans all years; for prompt validation).")
    ap.add_argument("--out", default=None,
                    help="Override the labels output path (e.g. for per-model validation files).")
    ap.add_argument("--restart", action="store_true",
                    help="Ignore existing labels.jsonl and relabel everything.")
    ap.add_argument("--allow-mixed-prompt", action="store_true",
                    help="Permit appending across differing prompt_versions.")
    args = ap.parse_args()

    if args.model_id:
        cfg.MODEL_ID = args.model_id
        cfg.MODEL_LABEL = args.model_id.split("/")[-1].lower().replace(".", "_").replace("-", "_")

    cfg.ensure_output_dirs()
    labels_path = Path(args.out) if args.out else cfg.LABELS_PATH
    labels_path.parent.mkdir(parents=True, exist_ok=True)

    if args.restart and labels_path.exists():
        # Timestamped backup so a SECOND --restart (e.g. an over-eager requeue)
        # cannot clobber the first, real backup (adversarial-review B2).
        backup = labels_path.with_suffix(f".{int(time.time())}.jsonl.bak")
        labels_path.replace(backup)
        print(f"[restart] moved existing labels to {backup}")

    check_prompt_version_consistency(labels_path, args.allow_mixed_prompt)

    # --- Load corpus, derive year, compute ids -------------------------------
    print(f"[load] {cfg.CORPUS_PATH}", flush=True)
    df = pd.read_parquet(
        cfg.CORPUS_PATH,
        columns=["title", "author", "year_issue", "content", "source"],
    )
    # Coerce missing text fields (82 rows have NaN content; some authors NaN) to "".
    for _c in ("title", "author", "content", "source"):
        df[_c] = df[_c].fillna("")
    df["year"] = df["year_issue"].str.split("-").str[0].astype(int)
    df["id"] = [cfg.article_id(t, yi) for t, yi in zip(df["title"], df["year_issue"])]
    # Guard: ids must be unique (the join key for the whole project).
    dupes = df["id"].duplicated().sum()
    if dupes:
        print(f"[warn] {dupes} duplicate article ids (title+year_issue collisions); "
              f"keeping first occurrence.", file=sys.stderr)
        df = df.drop_duplicates(subset="id", keep="first")

    done = compact_labels(labels_path)   # dedups + retries failed rows (B1/B3/B4)

    # Select the working POOL deterministically from the FULL corpus FIRST, then
    # subtract `done`. Drawing the sample BEFORE the resume filter means a resumed
    # run tops up the SAME fixed set of ids — required so cross-family/EN-KO runs
    # (and any resume of them) compare like-for-like (review B2). Sampling after the
    # filter would re-draw a different set once any row is done.
    if args.sample > 0:
        pool = df.sample(n=min(args.sample, len(df)), random_state=cfg.SEED)
        print(f"[sample] fixed seeded sample of {len(pool)} articles (seed={cfg.SEED}, spans all years)")
    elif args.dry_run > 0:
        pool = df.head(args.dry_run)
        print(f"[dry-run] limiting to first {len(pool)} articles")
    else:
        pool = df
    todo = pool[~pool["id"].isin(done)].reset_index(drop=True)
    print(f"[resume] corpus={len(df)} pool={len(pool)} done_in_pool={len(pool)-len(todo)} todo={len(todo)}")

    # Empty-content articles carry no text to classify — do NOT call the model on
    # them (it just hallucinates from the title). Record them as `neither` with an
    # empty_content flag. Done AFTER --sample/--dry-run so a validation sample is
    # not polluted with all 82 empties (which would inflate cross-model agreement).
    empties = todo[todo["content"].str.strip() == ""]
    if len(empties):
        with labels_path.open("a", encoding="utf-8") as fh:
            for row in empties.itertuples(index=False):
                fh.write(json.dumps({
                    "id": row.id, "title": row.title, "author": row.author,
                    "year_issue": row.year_issue, "year": int(row.year), "source": row.source,
                    "reform_class": "neither", "subtypes": [], "external_opening": False,
                    "sector": "general", "confidence": "low", "rationale": "",
                    "parse_error": False, "oov": False, "empty_content": True,
                    "raw_output": "", "model_id": cfg.MODEL_ID,
                    "prompt_version": cfg.PROMPT_VERSION, "system_prompt_hash": prompt_mod.system_prompt_hash(),
                }, ensure_ascii=False) + "\n")
        print(f"[empty] {len(empties)} empty-content articles labelled 'neither' (no model call)")
        todo = todo[todo["content"].str.strip() != ""].reset_index(drop=True)

    if len(todo) == 0:
        print("[done] nothing to classify; labels.jsonl is complete.")
        _write_run_meta(args, n_new=0, n_total=len(df), labels_path=labels_path)
        return

    # --- Build prompts (codebook-dependent) ----------------------------------
    fewshot = prompt_mod.load_fewshot_examples()
    if not fewshot and args.backend != "stub":
        print("[warn] no few-shot exemplars loaded — codebook/labeled_examples.jsonl "
              "is empty or missing. Finalize the codebook before a production run.",
              file=sys.stderr)

    # --- Classify in batches, appending after each so a crash loses ≤1 batch -
    backend_fn = BACKENDS[args.backend]
    t0 = time.time()
    n_written = 0
    with labels_path.open("a", encoding="utf-8") as out_fh:
        for start in range(0, len(todo), cfg.BATCH_SIZE):
            chunk = todo.iloc[start: start + cfg.BATCH_SIZE]
            message_lists = [
                prompt_mod.build_messages(row._asdict(), fewshot=fewshot)
                for row in chunk.itertuples(index=False)
            ]
            raw_texts = backend_fn(message_lists)

            for row, raw in zip(chunk.itertuples(index=False), raw_texts):
                parsed = parse_output(raw)
                rec = {
                    "id": row.id,
                    "title": row.title,
                    "author": row.author,
                    "year_issue": row.year_issue,
                    "year": int(row.year),
                    "source": row.source,
                    **parsed,
                    "empty_content": False,   # uniform schema with the empties block
                    "raw_output": raw,
                    "model_id": cfg.MODEL_ID,
                    "prompt_version": cfg.PROMPT_VERSION,
                    "system_prompt_hash": prompt_mod.system_prompt_hash(),
                }
                out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_written += 1
            out_fh.flush()
            rate = n_written / max(time.time() - t0, 1e-9)
            print(f"[progress] {n_written}/{len(todo)} ({rate:.1f}/s)", flush=True)

    # Final compaction: retried rows were appended, so dedup to exactly one clean
    # row per id (last-usable) before any downstream consumer reads the file (B4).
    final_done = compact_labels(labels_path)
    print(f"[done] wrote {n_written} new rows to {labels_path} "
          f"in {time.time() - t0:.0f}s; {len(final_done)} usable labels after compaction")
    _write_run_meta(args, n_new=n_written, n_total=len(df), labels_path=labels_path)


def _write_run_meta(args, n_new: int, n_total: int, labels_path: Path = None) -> None:
    """Record run provenance. Meta filename tracks the output so per-model/A-B runs
    don't clobber each other's provenance."""
    labels_path = labels_path or cfg.LABELS_PATH
    meta = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model_id": cfg.MODEL_ID,
        "model_label": cfg.MODEL_LABEL,
        "backend": args.backend,
        "prompt_version": cfg.PROMPT_VERSION,
        "prompt_lang": getattr(cfg, "PROMPT_LANG", "en"),
        "format_json": getattr(cfg, "FORMAT_JSON", False),
        "num_ctx": cfg.MAX_MODEL_LEN,
        "system_prompt_hash": prompt_mod.system_prompt_hash(),
        "fewshot_n": len(prompt_mod.load_fewshot_examples()),
        "fewshot_hash": hashlib.sha1(
            json.dumps([prompt_mod._example_to_output(e) for e in prompt_mod.load_fewshot_examples()],
                       ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:12],
        "temperature": cfg.TEMPERATURE,
        "seed": cfg.SEED,
        "corpus_path": str(cfg.CORPUS_PATH),
        "n_corpus": n_total,
        "n_new_this_run": n_new,
        "labels_path": str(labels_path),
    }
    meta_path = labels_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[meta] {meta_path}")


if __name__ == "__main__":
    main()
