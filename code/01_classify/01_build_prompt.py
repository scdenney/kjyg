"""
01_build_prompt.py — Build the classification prompt for one article.

Assembles the system + user messages an EXAONE instruct model needs to label a
single Kyŏngje Yŏngu article for reform-oriented economic discourse. The codebook
is the domain input: this script reads the prose definition, the subtype decision
rules, and a few-shot exemplar file and turns them into a deterministic prompt.

INPUTS (paths come from 00_config.py):
  - codebook/reform_definition.md     prose: what counts as "reform discourse" (3-valued)
  - codebook/codebook.md              subtype enum definitions + decision rules
  - codebook/labeled_examples.jsonl   few-shot exemplars, one JSON object per line
        each line: {"title": str, "year_issue": str, "excerpt_ko": str,
                    "label": "reform"|"not_reform", "concept_group": str, ...}
        -> mapped to the OUTPUT_KEYS schema by _example_to_output() (reform_class,
           subtypes[], external_opening, sector, ...).

OUTPUT:
  - build_messages(article) -> list[{"role","content"}]   chat messages for the model
  - A module-level SYSTEM_PROMPT assembled once from the codebook.

DESIGN:
  - The system prompt is fully determined by the codebook + the label schema in
    00_config.py. We hash it (see system_prompt_hash) so every label row can
    record which prompt produced it (PROMPT_VERSION + hash).
  - Few-shot exemplars are injected as prior user/assistant turns so the model
    sees the exact output JSON shape it must emit.
  - The model is told to output ONLY a JSON object with OUTPUT_KEYS. Parsing
    happens in 02_classify_articles.py.

HOW TO RUN (smoke test, no GPU):
    python code/01_classify/01_build_prompt.py --demo
  Prints the assembled system prompt and a sample user message for the first
  corpus article. Does NOT call any model.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

# --- Import the sibling 00_config.py (filename starts with a digit) ----------
_CFG_PATH = Path(__file__).resolve().parent / "00_config.py"
_spec = importlib.util.spec_from_file_location("kjyg_stage1_config", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Codebook loading
# ---------------------------------------------------------------------------
def _read_text_or_placeholder(path: Path, what: str) -> str:
    """Read a codebook file; return a loud placeholder if it isn't authored yet.

    Keeps the pipeline runnable for smoke tests before the codebook is final,
    while making it obvious in the prompt that the definition is a stub.
    """
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return (
        f"[[TODO: {what} not yet authored. Expected at {path}. "
        f"Stage 1 must not be run for real until this is finalized.]]"
    )


def load_fewshot_examples() -> list[dict]:
    """Load few-shot exemplars from labeled_examples.jsonl (may be empty).

    Returns a list of dicts. Missing/empty file -> [] (zero-shot), which is
    valid for a smoke test but NOT for a production run.

    The codebook's exemplar schema (codebook/labeled_examples.jsonl) uses:
      id, year_issue, title, author, concept_group, label, excerpt_ko, source_note
    We normalize a couple of those field names here so the prompt builder is
    decoupled from the exact codebook column names:
      excerpt_ko  -> excerpt   (the Korean passage shown to the model)
      concept_group -> subtype (the reform subtype enum value)
    """
    path = cfg.FEWSHOT_PATH
    if not path.exists():
        return []
    examples: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            # DEFENSE: never inject unfilled TODO placeholders as exemplars.
            if str(ex.get("id", "")).startswith("TODO") or "TODO(expert)" in str(ex.get("excerpt_ko", "")):
                continue
            # Normalize codebook field names -> the names build_messages expects.
            if "excerpt" not in ex and "excerpt_ko" in ex:
                ex["excerpt"] = ex["excerpt_ko"]
            if "subtype" not in ex and "concept_group" in ex:
                ex["subtype"] = ex["concept_group"]
            examples.append(ex)
    return examples


# ---------------------------------------------------------------------------
# System prompt assembly
# ---------------------------------------------------------------------------
def build_system_prompt() -> str:
    """Assemble the system prompt from the codebook + the label schema.

    The schema enums are injected verbatim from 00_config.py so the prompt and
    the parser can never drift apart.
    """
    reform_definition = _read_text_or_placeholder(
        cfg.REFORM_DEFINITION_PATH, "reform_definition.md"
    )
    codebook = _read_text_or_placeholder(cfg.CODEBOOK_PATH, "codebook.md")

    classes = ", ".join(cfg.REFORM_CLASSES)
    subtypes = ", ".join(cfg.REFORM_SUBTYPES)
    sectors = ", ".join(cfg.SECTORS)
    confidences = ", ".join(cfg.CONFIDENCE_LEVELS)

    # NOTE: instructions are in English; the article text is Korean (DPRK
    # orthography: 로동/령도/리용). EXAONE is bilingual and handles this well.
    # TODO: the user may prefer a Korean-language system prompt — A/B during
    # validation (03_validate_sample.py) and keep whichever scores higher kappa.
    en_task = f"""=== YOUR TASK ===
For the single article given by the user, output a JSON object and NOTHING ELSE,
with exactly these keys:
  "reform_class":     one of [{classes}]
  "subtypes":         a JSON list, a subset of [{subtypes}] (may be empty)
  "external_opening": true or false
  "sector":           one of [{sectors}]
  "confidence":       one of [{confidences}]
  "rationale":        one short sentence (<= 25 words) citing the decisive textual cue

Rules:
  - reform_class = "reform" if the article advances/endorses ANY loosening toward
    decentralized, results-based, or market-mediated mechanisms (enterprise autonomy,
    managerial discretion, price/market functions, material incentives, net-income
    distribution), even briefly and even wrapped in orthodox framing — not merely
    mentioning the economy.
  - reform_class = "retrench" ONLY when the article's actual ARGUMENT is to RE-centralize
    authority, REVERSE or curb a prior loosening, suppress markets, or attack
    enterprise/market mechanisms. This is RARE.
  - CRITICAL — boilerplate is not retrench. The phrases "당의 령도", "국가의 중앙집권적
    지도", "수령의 사상", references to central planning and Party leadership appear as
    ROUTINE BOILERPLATE in almost EVERY article in this journal. Their mere presence is
    NOT evidence of retrench and does NOT override a reform claim made elsewhere in the
    article. Do NOT label an article "retrench" just because it contains this standard
    framing — only if re-centralization/reversal is what the article actually argues for.
  - reform_class = "neither" for ideological, mobilization, eulogy, technology-upgrade,
    or purely descriptive articles with no allocative push in either direction. When an
    article is mostly boilerplate but makes no reform AND no genuine re-centralization
    argument, it is "neither", not "retrench".
  - TOPIC HEURISTIC (important): if the article's SUBJECT is enterprise/farm management
    autonomy or responsibility (사회주의기업책임관리제, 독립채산제, 경영전략, 분조/포전담당),
    price/market mechanisms (가격, 가치법칙, 시장), material incentives or net-income
    distribution (번수입, 사회순소득, 물질적자극), then it leans "reform" — code it reform
    UNLESS it explicitly argues against these. Do NOT let the standard Party-guidance
    boilerplate, which frames nearly every article, pull a substantively reform-topic
    article down to "neither". Articles merely DESCRIBING capitalism abroad, or pure
    technology/science/statistics/history, are "neither".
  - Keep "rationale" to ONE short sentence (<= 25 words). Do not write multiple sentences,
    bullet points, or paragraphs.
  - subtypes: tag the domain(s) at issue (multi-label). For reform_class="neither",
    use []. trade_decentralization is DOMESTIC trade-authority devolution ONLY.
  - external_opening: true if the article advocates/discusses inbound foreign capital,
    SEZ / 경제개발구 / 합영·합작 / 라선·개성. This is INDEPENDENT of reform_class —
    foreign opening is NOT evidence for or against domestic reform.
  - sector: agriculture if about 농장/협동농장/포전담당/분조; industry if 공장/기업소;
    services if 봉사/상업/류통; general otherwise.
  - Output valid JSON on a single line. No markdown, no code fences, no extra text.
"""

    ko_task = f"""=== 과제 ===
다음 기사에 대해 JSON 객체만 출력하시오(다른 텍스트 금지). 키는 정확히 다음과 같다:
  "reform_class":     [{classes}] 중 하나
  "subtypes":         [{subtypes}]의 부분집합(JSON 리스트, 비어 있을 수 있음)
  "external_opening": true 또는 false
  "sector":           [{sectors}] 중 하나
  "confidence":       [{confidences}] 중 하나
  "rationale":        결정적 근거를 인용한 한 문장(25단어 이내)

규칙:
  - reform_class="reform": 기사가 분권화·실적기반·시장매개 메커니즘(기업/농장 경영 자율성,
    경영 재량, 가격·시장 기능, 물질적 자극, 번수입/사회순소득 분배)으로의 완화를 조금이라도
    옹호·지지하면 — 정통적(주체·계획) 표현으로 포장돼 있어도 — reform. 단순히 경제를 언급하는
    것은 reform이 아니다.
  - reform_class="retrench": 기사의 실제 주장이 권한을 재집권화하거나, 이전의 완화를 되돌리거나,
    시장을 억제하거나, 기업·시장 메커니즘을 공격하는 경우에만. 매우 드물다.
  - 결정적 — 상투구는 retrench가 아니다: "당의 령도", "국가의 중앙집권적지도", "수령의 사상",
    중앙계획·당적지도에 대한 언급은 이 잡지의 거의 모든 기사에 나오는 상투적 표현이다. 그 존재만으로는
    retrench의 근거가 아니며, 기사 다른 곳의 reform 주장을 무효화하지 않는다.
  - reform_class="neither": 이념·동원·찬양·기술향상·순수 서술 기사로 어느 방향으로도 배분적
    추동이 없는 경우. 상투구만 있고 reform도 재집권화 주장도 없으면 retrench가 아니라 neither.
  - 주제 휴리스틱(중요): 기사의 주제가 기업/농장 경영 자율성·책임(사회주의기업책임관리제, 독립채산제,
    경영전략, 분조/포전담당), 가격·시장(가격, 가치법칙, 시장), 물질적 자극·번수입/사회순소득 분배이면
    reform 쪽으로 코딩하라 — 명시적으로 이를 반대하지 않는 한. 당적지도 상투구가 실질적 reform 주제
    기사를 neither로 끌어내리지 않게 하라. 자본주의를 서술만 하거나 순수 기술/통계/력사 기사는 neither.
  - subtypes: 해당 영역(들)을 태그(다중 라벨). reform_class="neither"이면 []. trade_decentralization은
    국내 무역권한 분권화에만 해당.
  - external_opening: 외국자본 유치, 경제개발구/합영·합작/라선·개성을 옹호·논의하면 true.
    reform_class와 독립적이다.
  - sector: 농장/협동농장/포전담당/분조이면 agriculture; 공장/기업소이면 industry; 봉사/상업/류통이면
    services; 그 외 general.
  - 한 줄짜리 유효한 JSON만 출력. 마크다운·코드펜스·추가 텍스트 금지.
"""

    lang = getattr(cfg, "PROMPT_LANG", "en")
    if lang == "ko":
        header = ("당신은 북한 경제담론 전문 코더이다. 북한 잡지 《경제연구》(Kyŏngje Yŏngu)의 전문(全文)\n"
                  "기사를 읽고 각 기사가 개혁지향적 경제담론을 담고 있는지 아래 정의에 따라 판정한다.\n"
                  "본문은 북한 철자법(로동, 령도, 리용 등)을 쓴다 — 표준 한국어로 취급하라.")
        task = ko_task
    else:
        header = ("You are an expert coder of North Korean economic discourse. You read full-text\n"
                  "articles from the DPRK journal Kyŏngje Yŏngu (경제연구) and decide whether each\n"
                  "article contains REFORM-ORIENTED economic discourse, as defined below.\n"
                  "The text uses North Korean orthography (e.g. 로동, 령도, 리용) — treat it as standard Korean.")
        task = en_task
    return (f"{header}\n\n=== WHAT COUNTS AS REFORM DISCOURSE ===\n{reform_definition}\n\n"
            f"=== SUBTYPE CODEBOOK ===\n{codebook}\n\n{task}")


# Assemble once at import; downstream scripts reuse this constant.
SYSTEM_PROMPT = build_system_prompt()


def system_prompt_hash() -> str:
    """Short hash of the assembled system prompt (for provenance in run_meta)."""
    return hashlib.sha1(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Per-article user message + full message list
# ---------------------------------------------------------------------------
def _format_article_user_message(title: str, author: str, year_issue: str,
                                 content: str) -> str:
    """Render one article into the user turn handed to the model."""
    # content can be NaN (float) for the 82 missing-content rows — coerce to "".
    body = content if isinstance(content, str) else ""
    if cfg.CONTENT_CHAR_LIMIT is not None and len(body) > cfg.CONTENT_CHAR_LIMIT:
        # Truncate very long extractions (e.g. 2019/2020 full-issue PDFs).
        body = body[: cfg.CONTENT_CHAR_LIMIT] + "\n[...truncated...]"
    return (
        f"Classify this Kyŏngje Yŏngu article.\n\n"
        f"Title: {title}\n"
        f"Author: {author}\n"
        f"Issue: {year_issue}\n\n"
        f"--- ARTICLE TEXT ---\n{body}\n--- END ---"
    )


def _example_to_output(ex: dict) -> dict:
    """Map a codebook labeled example (label + concept_group) to the OUTPUT_KEYS schema.

    labeled_examples.jsonl predates the 3-valued schema, so translate:
      label "reform"      -> reform_class "reform"
      concept_group "retrench" (the hard negatives) -> reform_class "retrench"
      else                -> reform_class "neither"
    concept_group becomes a single-item `subtypes` list iff it is a real reform subtype.
    """
    cg = ex.get("concept_group", "")
    if cg == "retrench":
        reform_class = "retrench"
    elif ex.get("label") == "reform":
        reform_class = "reform"
    else:
        reform_class = "neither"
    subtypes = [cg] if cg in cfg.REFORM_SUBTYPES else []
    return {
        "reform_class": reform_class,
        "subtypes": subtypes,
        "external_opening": cg == "external_opening",
        "sector": ex.get("sector", "general"),
        "confidence": ex.get("confidence", "high"),
        "rationale": ex.get("rationale", ""),
    }


def _fewshot_turns(examples: list[dict]) -> list[dict]:
    """Turn exemplars into alternating user/assistant turns the model imitates."""
    turns: list[dict] = []
    for ex in examples:
        user = _format_article_user_message(
            title=ex.get("title", ""),
            author=ex.get("author", ""),
            year_issue=ex.get("year_issue", ""),
            content=ex.get("excerpt", ex.get("content", "")),
        )
        assistant = json.dumps(_example_to_output(ex), ensure_ascii=False)
        turns.append({"role": "user", "content": user})
        turns.append({"role": "assistant", "content": assistant})
    return turns


def build_messages(article: dict, fewshot: list[dict] | None = None) -> list[dict]:
    """Build the full chat message list for one article.

    Args:
        article: dict with keys title, author, year_issue, content.
        fewshot: optional pre-loaded exemplars; if None, loads from disk once.

    Returns:
        [{"role": "system", ...}, <few-shot turns...>, {"role": "user", ...}]
    """
    if fewshot is None:
        fewshot = load_fewshot_examples()

    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(_fewshot_turns(fewshot))
    messages.append(
        {
            "role": "user",
            "content": _format_article_user_message(
                title=article.get("title", ""),
                author=article.get("author", ""),
                year_issue=article.get("year_issue", ""),
                content=article.get("content", ""),
            ),
        }
    )
    return messages


# ---------------------------------------------------------------------------
# Smoke test (no model call)
# ---------------------------------------------------------------------------
def _demo() -> None:
    import pandas as pd

    print("=== SYSTEM PROMPT ===")
    print(SYSTEM_PROMPT)
    print(f"\n[system_prompt_hash={system_prompt_hash()} "
          f"prompt_version={cfg.PROMPT_VERSION}]")

    fewshot = load_fewshot_examples()
    print(f"\n=== FEW-SHOT EXEMPLARS: {len(fewshot)} loaded ===")
    if not fewshot:
        print("  (none — zero-shot; finalize codebook/labeled_examples.jsonl "
              "before a production run)")

    if cfg.CORPUS_PATH.exists():
        df = pd.read_parquet(cfg.CORPUS_PATH, columns=["title", "author",
                                                       "year_issue", "content"])
        row = df.iloc[0].to_dict()
        msgs = build_messages(row, fewshot=fewshot)
        print(f"\n=== SAMPLE MESSAGE LIST ({len(msgs)} turns) for article 0 ===")
        # Print the final user turn truncated so the demo stays readable.
        last = msgs[-1]["content"]
        print(last[:1200] + ("\n[...]" if len(last) > 1200 else ""))
    else:
        print(f"\n[corpus not found at {cfg.CORPUS_PATH}; skipping sample]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build/inspect the Stage 1 prompt.")
    ap.add_argument("--demo", action="store_true",
                    help="Print the assembled system prompt and a sample message.")
    args = ap.parse_args()
    if args.demo:
        _demo()
    else:
        # Default: print just the system prompt + hash so it can be diffed in CI.
        print(SYSTEM_PROMPT)
        print(f"\n[system_prompt_hash={system_prompt_hash()}]", file=sys.stderr)
