# Build the technical report: `make` -> main.pdf, `make bundle` -> arxiv_submission.tar.gz
main.pdf: main.tex deepseek_style.sty references.bib
	latexmk -pdf -interaction=nonstopmode main.tex

bundle:
	tar -czf arxiv_submission.tar.gz main.tex deepseek_style.sty references.bib figures/*.png

clean:
	latexmk -C

.PHONY: clean bundle
