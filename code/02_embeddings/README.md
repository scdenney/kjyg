# Stage 2 — fastText embeddings of reform discourse

> **Retired, 2026-11.** Nothing in the paper uses this stage, and `run_all.sh` does not run it.
> The models in `outputs/embeddings/` were trained once, on corpus v1, in June 2026 and fed only the
> retired Stage 4. The "Status" section at the end predates that run. Kept as a record.

Stage 2 of the KJYG project ("Reform Discourse in *Kyŏngje Yŏngu* (경제연구), 1987–2020").
This stage characterizes the **structure and vocabulary** of reform discourse and its
**temporal semantic shift**, complementing Stage 1 (LLM article-level labels) and feeding
Stage 3 (the quarterly time-series / lead–lag tests).

## Why fastText (subword embeddings)

Korean is agglutinative and this corpus is in **DPRK orthography** (로동/령도/리용, two-headed-
sound rule not applied — distinct from ROK 노동/영도/이용). We tokenize by **eojeol**
(whitespace word), **not** by morpheme, because the available Korean morphological analyzers
(KoNLPy's Mecab/Okt/Komoran/Hannanum, Khaiii, Kiwi) are trained on **South Korean** text and
orthography and mis-segment DPRK spelling and lexicon — running them would inject ROK-
normalization bias into the very discourse we want to study (see `01_preprocess.py`).

Without morphological segmentation, a single lemma appears under many surface forms
(개혁 / 개혁을 / 개혁의 / 개혁적 / 개혁하다 …). **fastText learns character n-gram (subword)
vectors**, so it (1) shares signal across these inflected/particle-attached variants and
(2) can vectorize **out-of-vocabulary** forms at query time. That makes eojeol-tokenized
fastText the right, low-bias default for this corpus — it is the reason Stage 2 uses fastText
rather than word2vec.

## Inputs

| Input | Path | Produced by |
|---|---|---|
| Corpus | `data/corpus/kjyg.parquet` | upstream |
| Seed terms (expert) | `codebook/seed_terms.csv` (`term_ko, gloss_en, concept_group, notes`) | domain expert |
| Reformist source notes (seed mining) | `codebook/sources/*.docx` | domain expert |

## Outputs

| Output | Path | Produced by |
|---|---|---|
| Tokenized training text + metadata index | `data/processed/embeddings/` *(gitignored)* | `01` |
| Whole-corpus vectors (`ft_full.model`, `ft_full.kv`) | `outputs/embeddings/` | `02` |
| Per-period vectors (`ft_period_<P>.{model,kv}`) | `outputs/embeddings/` | `02 --per-period` |
| Vocabulary-expansion candidates (for curation) | `outputs/tables/vocab_candidates.csv` | `03` |
| Temporal-shift table + per-period neighbor tables | `outputs/tables/temporal_shift.csv`, `temporal_neighbors_<P>.csv` | `04` |
| Figures (TODO) | `outputs/figures/` | `04` plotting TODO |

> Note: trained vector files can be large. Keep `outputs/embeddings/*.model` / `*.kv`
> **gitignored**; the small CSV tables under `outputs/tables/` are the committable artifacts.

## Run order

```bash
# 0) config is shared by all scripts (not run directly): code/02_embeddings/00_config.py

# 1) corpus -> tokenized train file(s) + metadata index
python code/02_embeddings/01_preprocess.py

# 2) train fastText (whole corpus; add --per-period for the diachronic models)
python code/02_embeddings/02_train_fasttext.py --per-period
#    resumable: skips existing models unless --force

# 3) expand the seed lexicon via nearest neighbors -> expert curates keep=1
python code/02_embeddings/03_expand_vocab.py --topk 25

# 4) align per-period spaces (orthogonal Procrustes) & measure semantic shift
python code/02_embeddings/04_temporal_shifts.py
```

Whole-corpus training for ~3k articles runs comfortably on a workstation. fastText training
is **CPU-only** (no GPU). To run on **ALICE**, submit via `sbatch` to a CPU partition —
never run compute on a login node (see the job-script snippet in `02_train_fasttext.py`).
For the publication run, set `FASTTEXT["workers"]=1` in `00_config.py` and export
`PYTHONHASHSEED=0` for determinism.

## Temporal analysis

Period bins are defined in `00_config.py`:

- **Era bins (default):** KIS ≤ 1994, KJI 1995–2011, KJU ≥ 2012.
- **5-year bins (option):** finer trajectory; switch via `PERIOD_SCHEME = "5yr"`.

Per-period embedding spaces are not directly comparable (each lands in an arbitrary rotation).
`04_temporal_shifts.py` aligns them with **orthogonal Procrustes** (the Hamilton/Kulkarni
diachronic recipe) using shared-vocabulary anchor words: `R = U Vᵀ` from `SVD(Bᵀ A)`, applied
as `B_aligned = B R`. Orthogonality preserves within-period cosine geometry while making spaces
comparable across periods, so the cosine displacement of a reform term between periods is
**signal, not coordinate noise**. Watch the `present_in_all_periods` / `*_in_vocab` flags:
the earliest era (KIS) is the smallest bin and `min_count` can thin reform terms there.

## Dependencies

- Python ≥ 3.11, `pandas`, `pyarrow`, `numpy`, `gensim ≥ 4` (FastText / KeyedVectors).
- TODO: pin exact versions in the project environment file once chosen.

## Status

Scaffolding/stubs. Scripts are runnable structure with explicit `TODO` markers where real
logic or domain inputs (DPRK-aware segmentation, curated seed list, plotting) go. No training
has been run.
