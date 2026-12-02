"""
Stage 2 / Step 02 — Train fastText embeddings.

WHAT
    Train a fastText (subword) model on the whole corpus, and (optionally) one model
    per period. Saves both the native gensim model (retrainable, contains the subword
    n-gram buckets needed to vectorize OOV query terms) and a lighter KeyedVectors file.

WHY fastText subwords here
    See 00_config.py docstring. Eojeol tokenization (no morphological analysis on DPRK
    text) means each lemma appears in many inflected forms; fastText's character n-grams
    tie those together and let us query arbitrary surface forms in 03/04.

INPUTS
    data/processed/embeddings/fasttext_train.txt           (whole corpus, from 01)
    data/processed/embeddings/fasttext_train_<PERIOD>.txt  (per period, from 01)
OUTPUTS
    outputs/embeddings/ft_full.model      (gensim native)
    outputs/embeddings/ft_full.kv         (gensim KeyedVectors)
    outputs/embeddings/ft_period_<P>.model, ft_period_<P>.kv   (if --per-period)

RESUMABILITY
    Skips any model whose artifact already exists unless --force is passed.

HOW TO RUN
    # whole corpus only:
    python code/02_embeddings/02_train_fasttext.py
    # whole corpus + per-period:
    python code/02_embeddings/02_train_fasttext.py --per-period
    # retrain everything:
    python code/02_embeddings/02_train_fasttext.py --per-period --force

    This is CPU work and fits on a workstation for a ~3k-article corpus. If you'd rather
    run it on ALICE, submit via sbatch (CPU partition; NO GPU needed — fastText training
    is CPU-only). NEVER run on a login node. A minimal job script:
        #!/bin/bash
        #SBATCH -J kjyg_ft -p cpu-short --cpus-per-task=8 --mem=16G --time=00:30:00
        module load Python/3.11   # (module avail Python to confirm exact version)
        source <your venv>/bin/activate
        python code/02_embeddings/02_train_fasttext.py --per-period
    For full determinism set FASTTEXT["workers"]=1 in 00_config.py and export
    PYTHONHASHSEED=0 before launching.

DEPENDENCY
    gensim >= 4.x  (FastText). Facebook's `fasttext` wheel is a valid alternative but
    gensim's API is used throughout 03/04 (KeyedVectors), so we standardize on gensim.
    TODO: pin the version in the project's environment file once chosen.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


def load_config():
    spec = importlib.util.spec_from_file_location(
        "cfg", Path(__file__).resolve().with_name("00_config.py")
    )
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg


cfg = load_config()


def _train_one(train_txt: Path, model_path: Path, kv_path: Path, force: bool) -> None:
    """Train (or skip) a single fastText model from a one-doc-per-line text file."""
    if model_path.exists() and not force:
        print(f"[02] skip (exists): {model_path.relative_to(cfg.ROOT)}  (use --force to retrain)")
        return
    if not train_txt.exists():
        print(f"[02] WARN: missing training file {train_txt.relative_to(cfg.ROOT)} — run 01 first. Skipping.")
        return

    # Imported lazily so the file imports cleanly even before gensim is installed.
    from gensim.models import FastText
    from gensim.models.word2vec import LineSentence

    hp = cfg.FASTTEXT
    print(f"[02] training {model_path.name} from {train_txt.name} ...")
    model = FastText(
        sentences=LineSentence(str(train_txt)),  # streams line-by-line; memory-safe
        sg=hp["sg"],
        vector_size=hp["vector_size"],
        window=hp["window"],
        min_count=hp["min_count"],
        epochs=hp["epochs"],
        min_n=hp["min_n"],
        max_n=hp["max_n"],
        bucket=hp["bucket"],
        negative=hp["negative"],
        sample=hp["sample"],
        alpha=hp["alpha"],
        min_alpha=hp["min_alpha"],
        workers=hp["workers"],
        seed=hp["seed"],
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))                 # full model (subword buckets retained)
    model.wv.save(str(kv_path))                 # lookup-only vectors
    print(f"[02]   vocab={len(model.wv):,}  dim={model.wv.vector_size}  "
          f"-> {model_path.relative_to(cfg.ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train fastText embeddings for KJYG Stage 2.")
    ap.add_argument("--per-period", action="store_true",
                    help="also train one model per active period (00_config.PERIOD_SCHEME).")
    ap.add_argument("--force", action="store_true", help="retrain even if artifacts exist.")
    args = ap.parse_args()

    cfg.ensure_dirs()

    # Whole-corpus model.
    _train_one(cfg.TRAIN_TXT, cfg.MODEL_FULL, cfg.VECTORS_FULL_KV, args.force)

    # Per-period models.
    if args.per_period:
        for label, _s, _e in cfg.active_periods():
            paths = cfg.period_model_paths(label)
            _train_one(paths["train_txt"], paths["model"], paths["kv"], args.force)

    print("[02] done.")


if __name__ == "__main__":
    main()
