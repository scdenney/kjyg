"""OCR prompt for 경제연구 (Kyŏngje Yŏngu) scans, Qwen3.6 via vLLM.

Adapted from the textbook_kr-ocr Qwen3.6 prompt (textbook_kr-ocr/02_ocr/qwen36/prompts.py).
Changes for this corpus:
  - DPRK orthography is transcribed as printed. The model's prior is South Korean
    spelling (노동, 이용, 여성); the corpus spells 로동, 리용, 녀성, and the lexical
    measure counts DPRK forms, so a silent "correction" would bias the density series.
  - Article titles and author lines are marked, because a single-article scan
    usually opens with the tail of the preceding article and has to be cut at the
    article's own title.
  - Footnotes and captions go after a delimiter, so they never split a sentence.
"""

import hashlib

BOX_DELIMITER = "=== NOTES ==="

KOREAN_PROMPT = f"""You are transcribing one page of 경제연구 (Economic Research), an academic economics journal published in North Korea (DPRK).

{{context}}

Line 1: exactly one tag of the form [PAGE_TYPE: X], where X is one of
- body: article text (including the first page of an article and pages where one article ends and another begins)
- toc: table of contents (차례, 목차)
- front: cover, masthead, publication data
- back: back matter, colophon, back cover
- blank: no text

Then transcribe all text on the page exactly as printed, in reading order (the left column top to bottom, then the right column).

Spelling: the text uses North Korean (DPRK) orthography. Copy every character exactly as printed. Never convert it to South Korean spelling. In particular:
- keep word-initial ㄹ and ㄴ: 로동, 리용, 리윤, 련합, 량, 력사, 녀성, 년간 (not 노동, 이용, 이윤, 연합, 양, 역사, 여성, 연간)
- keep DPRK forms such as 되였다, 하였다, 화페, 페지, and loanwords such as 에네르기, 쏘프트웨어, 마르꼬브, 뜨락또르
- keep the spacing as printed; DPRK text often writes compounds and 것 constructions without spaces (경제관리체계, 할수 있다)
Do not translate, summarize, modernize, or correct anything, including apparent typos.

Structure:
- Mark each article title with "# " and put the author line printed under it on its own line starting with "저자: ". A page may contain the end of one article and the start of the next; transcribe both, in order.
- Transcribe section headings as "## " headings, and quotations of the leaders exactly as printed (including their bold names).
- Transcribe tables as markdown tables and mathematical formulas in LaTeX between $ signs.
- After the main text, write a line containing only {BOX_DELIMITER} and then any footnotes, figure captions, and marginal notes, each as its own paragraph. If there are none, omit the {BOX_DELIMITER} line.

Omit running headers, running footers, and page numbers. Output only the transcription, with no commentary."""

PROMPT_SHA = hashlib.sha256(KOREAN_PROMPT.encode("utf-8")).hexdigest()[:12]


def leaders_for(year: int) -> str:
    """Leaders who can be named in an issue of this year (김정은 first appears in 2010)."""
    names = "김일성, 김정일" + (", 김정은" if year >= 2010 else "")
    note = "" if year >= 2010 else " 김정은 is never named in this period."
    return f"Leaders who can be named in this issue: {names}.{note}"


def build_prompt(context: str) -> str:
    return KOREAN_PROMPT.replace("{context}", context.strip())
