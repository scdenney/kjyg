# measure_terms.csv: each domestic measure's own vocabulary

Written 2026-10-07, BEFORE any estimate that uses it (post hoc in the project's sense: the 실리
dependence of the count was already known from robust_spec.csv and the 2026-10-07 review). Built
from what each measure is known to have named, not from the corpus response. Domain input,
awaiting Peter Ward's sign-off.

Rules: a term is matched to a measure if it is the measure's name, the measure's stated watchword,
or an instrument the measure introduced or legalized. Only the 40 canonical anchors are eligible.
Two measures have no matched anchor and are left out of the matched test: 1993-12 (buffer-period
plenum) and 1996 (분조관리제 revision; 포전담당책임제 is the 2014 name). 10·3 and 7·1
share the 실리 family, as do 6·28 and 5·30 their umbrella terms; where two matched measures fall in
the same event quarter or share terms, the test uses the union.

Used by code/03_timeseries/19_word_dependence.py, block "matched".
