# -*- coding: utf-8 -*-
"""Stage 5 / 07 -- third coder (Sonnet, in-session, subscription only) on a sample.

Author decision 2026-09-23: a third reader on a SAMPLE, not the corpus: a stratified random draw
(era x window status: baseline / pre-event tau -4..-1 / post-event tau +1..+4) plus the passages on
which the two full-corpus coders (Jev, Qwen3.6) disagree most. Sonnet answers the same five questions
from the same three fields (title, previous passage, passage) as verbalized probabilities; it has
no logprobs, so its scores serve three-coder agreement and adjudication, not the headline series.

Two subcommands:
    build   draw the sample, write outputs/function/third_batches/batch_NNN.md (one prompt file per
            ~40 passages) and data/processed/function/third_sample.csv (passage_id, stratum, part)
    ingest  read outputs/function/third_batches/batch_NNN.json (the coder's answers, one JSON object
            {passage_id: {justify: p, define: p, prescribe: p, mobilize: p, other: p}}), validate,
            write outputs/function/sonnet_scores.parquet

The coding itself is done by dispatching one Sonnet subagent per batch file from the session; each
agent reads the .md and writes the .json next to it. Nothing here calls an API.

    uv run --no-project --with pandas --with pyarrow --with numpy python code/05_function_coding/07_code_third.py build
    uv run --no-project --with pandas --with pyarrow --with numpy python code/05_function_coding/07_code_third.py ingest
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FN = ROOT / "outputs/function"
BATCHES = FN / "third_batches"
SAMPLE = ROOT / "data/processed/function/third_sample.csv"
CODES = ["justify", "define", "prescribe", "mobilize", "other"]
N_RANDOM, N_DISAGREE, BATCH = 2000, 1000, 40
SEED = 20260923


def window_status(passages):
    pol = pd.read_csv(ROOT / "codebook/policy_timeline.csv")
    pol = pol[(pol.arm == "domestic_reform") & (pol.direction == "reform")].copy()
    pol["year"] = pol.date.str[:4].astype(int)
    pol["q"] = (pd.to_numeric(pol.date.str[5:7], errors="coerce").fillna(6).astype(int) - 1) // 3 + 1
    ev = sorted(set((pol.year - 1987) * 4 + pol.q - 1))
    ev = [t for t in ev if t >= 0]
    t = (passages.year - 1987) * 4 + passages.quarter - 1
    post = t.isin({e + d for e in ev for d in range(1, 5)})
    pre = t.isin({e + d for e in ev for d in range(-4, 0)}) & ~post
    anyw = t.isin({e + d for e in ev for d in range(-4, 9)})
    return np.where(post, "post_1_4", np.where(pre, "pre_-4_-1", np.where(anyw, "other_window", "baseline")))


def build():
    rng = np.random.default_rng(SEED)
    p = pd.read_parquet(ROOT / "data/processed/function/passages.parquet")
    p["era"] = np.where(p.year <= 1994, "KIS", np.where(p.year <= 2011, "KJI", "KJU"))
    p["window"] = window_status(p)
    p["stratum"] = p.era + "|" + p.window
    # random part: equal allocation across the 12 strata, capped by stratum size
    strata = [s for s in p.stratum.unique() if not s.endswith("other_window")]
    per = N_RANDOM // len(strata)
    picks = []
    for s in strata:
        ids = p.loc[p.stratum == s, "passage_id"].to_numpy()
        picks.append(pd.DataFrame({"passage_id": rng.choice(ids, min(per, len(ids)), replace=False), "part": "random"}))
    sample = pd.concat(picks)
    # disagreement part: largest Jev-vs-Qwen gap on any code (skipped if the Qwen scores are absent)
    f_j, f_v = FN / "jev_scores.parquet", FN / "vllm_scores.parquet"
    if f_v.exists():
        j = pd.read_parquet(f_j, columns=["passage_id"] + [f"p_{c}" for c in CODES]).set_index("passage_id")
        v = pd.read_parquet(f_v, columns=["passage_id"] + [f"p_{c}" for c in CODES]).set_index("passage_id")
        both = j.index.intersection(v.index)
        gap = (j.loc[both] - v.loc[both]).abs().max(axis=1).sort_values(ascending=False)
        gap = gap[~gap.index.isin(sample.passage_id)]
        sample = pd.concat([sample, pd.DataFrame({"passage_id": gap.index[:N_DISAGREE], "part": "disagreement"})])
    else:
        print("[third] no vllm_scores.parquet yet: disagreement part not drawn (rerun build later)")
    sample = sample.merge(p[["passage_id", "stratum", "id", "title", "prev_text", "text"]], on="passage_id")
    # shuffle within part so batches mix strata; parts are batched separately (random_NNN, disagreement_NNN)
    # so adding the disagreement part later never reshuffles batches already coded
    sample = pd.concat([g.sample(frac=1, random_state=SEED) for _, g in sample.groupby("part", sort=True)]).reset_index(drop=True)
    sample[["passage_id", "id", "stratum", "part"]].to_csv(SAMPLE, index=False)

    q = json.loads((HERE / "codebook_questions.json").read_text(encoding="utf-8"))
    BATCHES.mkdir(parents=True, exist_ok=True)
    done = {f.stem for f in BATCHES.glob("*.json")}
    head = ["# Rhetorical-function coding batch", "", q["preamble"], "",
            "Answer EVERY question for EVERY passage with a probability between 0 and 1 that the answer is yes.",
            "Return ONLY a JSON object mapping passage_id to {\"justify\": p, \"define\": p, \"prescribe\": p, \"mobilize\": p, \"other\": p}.", ""]
    for k, v in q["questions"].items():
        head += [f"## {k}", v["instructions"], f"- true: {v['criteria']['true']}", f"- false: {v['criteria']['false']}", ""]
    n_b = 0
    for part, sp in sample.groupby("part", sort=True):
        for k, i in enumerate(range(0, len(sp), BATCH)):
            stem = f"{part}_{k:03d}"
            if stem in done:                       # already coded: leave the prompt file as it was
                continue
            b = sp.iloc[i:i + BATCH]
            lines = list(head) + ["# Passages", ""]
            for r in b.itertuples():
                lines += [f"### passage_id: {r.passage_id}", f"article title: {r.title}",
                          f"previous passage (context only): {r.prev_text or '(none)'}", f"passage: {r.text}", ""]
            (BATCHES / f"{stem}.md").write_text("\n".join(lines), encoding="utf-8")
            n_b += 1
    print(f"[third] sample {len(sample):,} passages ({(sample.part == 'random').sum():,} random, "
          f"{(sample.part == 'disagreement').sum():,} disagreement) -> {n_b} batch files in {BATCHES}")


def ingest():
    sample = pd.read_csv(SAMPLE)
    rows, bad = [], 0
    for f in sorted(BATCHES.glob("*.json")):
        try:
            ans = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            print(f"[third] {f.name}: bad JSON ({e})"); bad += 1; continue
        for pid, d in ans.items():
            try:
                rec = {"passage_id": pid, **{f"p_{c}": float(d[c]) for c in CODES}, "batch": f.stem}
            except (KeyError, TypeError, ValueError):
                bad += 1; continue
            if all(0 <= rec[f"p_{c}"] <= 1 for c in CODES):
                rows.append(rec)
            else:
                bad += 1
    d = pd.DataFrame(rows).drop_duplicates("passage_id", keep="last")
    d = d.merge(sample, on="passage_id", how="inner")
    d["model"] = "claude-sonnet (Claude Code subagent)"
    d.to_parquet(FN / "sonnet_scores.parquet", index=False)
    print(f"[third] {len(d):,} of {len(sample):,} sampled passages ingested ({bad} rejected rows/files); "
          f"mean P: " + ", ".join(f"{c} {d[f'p_{c}'].mean():.2f}" for c in CODES))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "ingest"])
    a = ap.parse_args()
    build() if a.cmd == "build" else ingest()
