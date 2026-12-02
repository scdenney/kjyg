"""Deterministic post-OCR corrections for DPRK orthography and leader names, with a log.

VLMs fall back on South Korean spelling and on the current leader when a scan is unclear.
These rules undo that, and only where the v1 corpus (3,036 DPRK articles) shows the
South Korean form never or almost never occurs:

  - 폐 -> 페 everywhere (폐: 0 occurrences in v1; 페: 10,651).
  - GLOBAL: South Korean forms with 0 occurrences anywhere in v1 (노동, 화폐 ...).
  - INITIAL: forms whose South Korean spelling has ~0 word-initial occurrences in v1
    (이용, 역사 ...); replaced only at the start of a hangul run, so 역할-type words
    and mid-word matches are untouched.
  - 김정은 in a text published before 2010 is impossible (0 rows in v1) and becomes
    김정일, the only leader whose name it can be a misreading of in that period.

Ambiguous words (노력, 예산, 이자, 이해, 양, 열) are left alone: both spellings occur in
the DPRK corpus. Every change is returned as a log row, so the number of corrections is
reportable per page and per rule.
"""

import re

H = "[가-힣]"
GLOBAL = [("화폐", "화페"), ("폐지", "페지"), ("노동", "로동"), ("이윤", "리윤"), ("노선", "로선"),
          ("이익", "리익"), ("논의", "론의"), ("연간", "년간"), ("이념", "리념"),
          # added after the hand-checked reference pages (v1 corpus: 0 vs 12,252 / 948 / 511 / 142)
          ("되어", "되여"), ("영역", "령역"), ("내어", "내여"), ("예컨대", "례컨대"),
          # also inside compounds (동원이용): 이용 3, 연합 1, 이론 4 occurrences anywhere in v1
          ("이용", "리용"), ("연합", "련합"), ("이론", "리론"),
          # found by the trigram screen on pilot output (v1: 되었 1 vs 되였 8,159; 페이지 0 vs 페지 1,971;
          # 메서 is a misread of 데서: 는메서 0 vs 는데서 10,023)
          ("되었", "되였"), ("페이지", "페지"), ("는메서", "는데서"), ("내었", "내였"),
          # 율 never occurs in v1 (률 8,386): 세율, 비율, 효율 -> 세률, 비률, 효률
          ("율", "률"),
          # found reviewing the full run's disputed words (v1 counts, DPRK form vs other):
          # 이였 1,664 vs 이었 1; 옳바 817/0; 랑비 523/0; 키로메터 4/0; 가리워 27/0; 호상 2,454/0;
          # 테두리 75/0; Qwen's inserted 으 in 사회적로동/운동/현상 (0 in v1 for the 으 forms used here)
          ("이었", "이였"), ("올바", "옳바"), ("낭비", "랑비"), ("킬로미터", "키로메터"), ("가려워", "가리워"),
          ("효상", "호상"), ("태두리", "테두리"), ("되여야야", "되여야"), ("사회적으로운동", "사회적운동"),
          ("사회적으로현상", "사회적현상"), ("사회적으로동생산", "사회적로동생산"),
          ("사회적으로동활동", "사회적로동활동"),
          # v1: 략탈 2,017 vs 락탈/약탈 0; 딸라 907 vs 달러 0; 부르죠아 1,865 vs 부르조아 0; 량극 35/0;
          # 잉여 493 vs 임여 0; 괴뢰 342 vs 피뢰 0; 중계무역 158 vs 중재무역 0
          ("락탈", "략탈"), ("약탈", "략탈"), ("달러", "딸라"), ("부르조아", "부르죠아"), ("양극", "량극"),
          ("임여", "잉여"), ("피뢰", "괴뢰"), ("중재무역", "중계무역"),
          # v1: 시초원료 149/0; 그라프 11/0; 콤퓨터 1,888/0; 이딸리아 88/0; 오래동안 143/0; 곤난 72/0;
          # 늘이 2,984 vs 늘리 2; 늘여 1,062 vs 늘려 0; 오유 69 vs 오류 0; 메히꼬 107 vs 멕시코 0
          ("시조원료", "시초원료"), ("그래프", "그라프"), ("컴퓨터", "콤퓨터"), ("이탈리아", "이딸리아"),
          ("오랫동안", "오래동안"), ("곤란", "곤난"), ("늘리", "늘이"), ("늘려", "늘여"), ("오류", "오유"),
          ("멕시코", "메히꼬"),
          # v1: 파라메터 42/0; 료금 528 vs 요금 6; 년말 142/0; 수렬 4/0; 플래트홈 3/0; 합법칙적 865 vs 합법최적 0
          ("파라미터", "파라메터"), ("요금", "료금"), ("연말", "년말"), ("수열", "수렬"), ("플랫폼", "플래트홈"),
          ("합법최적", "합법칙적"),
          # v1: 콩크리트 26/0; 알루미니움 25/0; 다음과로 0 vs 다음으로 3,529; 여야야 0; 페설물 600 vs 페쇄물 0;
          # 창조적적극성 356 vs 창조적극성 0; 념두 48 vs 넘두 0
          ("콘크리트", "콩크리트"), ("알루미늄", "알루미니움"), ("다음과로", "다음으로"), ("여야야", "여야"),
          ("페쇄물", "페설물"), ("창조적극성", "창조적적극성"), ("넘두", "념두"),
          # v1: 프로그람 1,101/0; 시계렬 87/0; 증보판 301 vs 중보판 0; 이룩하 1,464 vs 이루하 0;
          # 다같이 1,022 vs 다갈이 0; 불리운 15/0; 리자률 772 vs 이자률 0 (after 율->률); 령수증 14 vs 령수중 0
          ("프로그램", "프로그람"), ("시계열", "시계렬"), ("중보판", "증보판"), ("이루하", "이룩하"),
          ("다갈이", "다같이"), ("불려운", "불리운"), ("이자률", "리자률"), ("령수중", "령수증"),
          # v1: 계렬 245 vs 계열 1; 배렬 50/0; 벡토르 24 vs 벡터 0; 사회적로동을/의 191/214 vs 0; 닫긴 26 vs 단긴 0;
          # 홈페지 15 vs 흡페지 0
          ("계열", "계렬"), ("배열", "배렬"), ("벡터", "벡토르"), ("사회적으로동을", "사회적로동을"),
          ("사회적으로동의", "사회적로동의"), ("단긴", "닫긴"), ("흡페지", "홈페지")]
INITIAL = [("역사", "력사"), ("영도", "령도"),
           ("내일", "래일"), ("양적", "량적"), ("연도", "년도"), ("역량", "력량"), ("연관", "련관"),
           ("예를", "례를"), ("여성", "녀성"), ("예외", "례외")]


def correct(text: str, year: int) -> tuple[str, list[dict]]:
    log = []

    def sub(pattern, repl, rule, s):
        n = len(re.findall(pattern, s))
        if n:
            log.append({"rule": rule, "from": pattern.replace(f"(?<!{H})", ""), "to": repl, "n": n})
        return re.sub(pattern, repl, s)

    for sk, dprk in GLOBAL:
        text = sub(sk, dprk, "global", text)
    for sk, dprk in INITIAL:
        text = sub(f"(?<!{H}){sk}", dprk, "initial", text)
    text = sub("폐", "페", "pye", text)
    if year < 2010:
        text = sub("김정은", "김정일", "leader_date", text)
    return text, log
