# Build the technical report: `make` -> main.pdf
main.pdf: main.tex references.bib
	latexmk -pdf -interaction=nonstopmode main.tex

clean:
	latexmk -C

.PHONY: clean
