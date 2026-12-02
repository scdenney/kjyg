# Build the paper and the SI. `make` -> out/main.pdf and out/si.pdf. `make anon` -> anonymous main text.
# pdflatex, biber, then pdflatex twice; no latexmk needed. The two documents compile separately,
# so each refers to the other by hard-coded numbers (grep "main-text" and "SI " before renumbering).
PDFLATEX = pdflatex -interaction=nonstopmode -halt-on-error
# Figures the two documents include (outputs/figures/ is the source of record).
FIGS = 01_timeline 06_era_forest 08_eventstudy 09_function_profile 12_measure_views \
       13_vocab_split 17_reform_share 19_reform_content 20_sili_path 21_era_split \
       22_ri_histogram 23_kinds 25_lp_path 26_packages 27_function_comparison \
       28_package_content 29_package_issues

# $(call build,<document>,<output directory>)
define build
	mkdir -p $(2)
	$(PDFLATEX) -output-directory=$(2) $(1).tex >/dev/null || (tail -30 $(2)/$(1).log; false)
	cd $(2) && biber --input-directory .. $(1) >/dev/null
	$(PDFLATEX) -output-directory=$(2) $(1).tex >/dev/null
	$(PDFLATEX) -output-directory=$(2) $(1).tex >/dev/null
	@grep -c "undefined" $(2)/$(1).log | sed 's/^/$(1): lines mentioning undefined references: /'
endef

.PHONY: all main si replication anon titlepage submission clean figures
all: figures main si replication

figures:                       # sync generated figures (outputs/figures/) into paper/figures/
	mkdir -p figures
	cp $(FIGS:%=../outputs/figures/%.pdf) $(FIGS:%=../outputs/figures/%.png) figures/

main:
	rm -f .anon
	$(call build,main,out)

si:
	rm -f .anon
	$(call build,si,out)

replication:
	rm -f .anon
	$(call build,replication,out)

titlepage:
	mkdir -p out
	$(PDFLATEX) -output-directory=out titlepage.tex >/dev/null || (tail -30 out/titlepage.log; false)
	$(PDFLATEX) -output-directory=out titlepage.tex >/dev/null

anon: figures
	touch .anon
	$(call build,main,out-anon)
	$(call build,si,out-anon)
	rm -f .anon

submission: titlepage anon
	mkdir -p submission
	cp out/titlepage.pdf submission/01_title_page.pdf
	cp out-anon/main.pdf submission/02_manuscript_anonymized.pdf
	cp out-anon/si.pdf submission/03_si_anonymized.pdf
	uv run --python 3.12 --no-project --with python-docx --with pillow python build_docx.py

clean:
	rm -rf out out-anon submission .anon
