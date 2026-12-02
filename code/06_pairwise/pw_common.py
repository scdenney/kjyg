# -*- coding: utf-8 -*-
"""Stage 6 shared helpers (stdlib only, so the ALICE vLLM venv can import it).

The question file, its hash, and the rendering of one presented pair. Both coders see exactly
the same two article blocks in the same slots; only the answer format differs.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDERS = ("fwd", "rev")          # fwd shows id1 first, rev shows id2 first


def load_questions(path: Path = HERE / "questions.json"):
    """Return (raw json, Jev questions with the construct filled in, questions_hash).

    The hash follows the Stage 5 recipe (02_code_jev.py): type/instructions/criteria, sorted
    keys, compact separators, sha256, first 16 hex. It also covers the state template, the
    article template, and the vLLM answer line, so any wording change shows up in both coders.
    """
    q = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = {k: {"type": v["type"], "instructions": v["instructions"].replace("{construct}", q["construct"]),
                     "criteria": v["criteria"]} for k, v in q["questions"].items()}
    canon = json.dumps({"questions": questions, "state": q["state_template"], "article": q["article_template"],
                        "qwen": q["qwen_answer"]}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return q, questions, hashlib.sha256(canon.encode()).hexdigest()[:16]


def article_block(q: dict, art) -> str:
    return q["article_template"].format(title=art["title"], text=art["text"])


def state(q: dict, arts: dict, pair: dict, order: str) -> str:
    """The presented text: id1 in slot 1 for fwd, id2 in slot 1 for rev."""
    first, second = (pair["id1"], pair["id2"]) if order == "fwd" else (pair["id2"], pair["id1"])
    return q["state_template"].format(article1=article_block(q, arts[first]), article2=article_block(q, arts[second]))


def slots(pair: dict, order: str) -> tuple[str, str]:
    return (pair["id1"], pair["id2"]) if order == "fwd" else (pair["id2"], pair["id1"])
