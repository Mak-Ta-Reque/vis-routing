main.pdf: main.tex sections/*.tex appendix/*.tex *.bib figures/*.pdf figures/appendix/*.pdf
	pdflatex -interaction=nonstopmode main.tex >/dev/null
	bibtex main >/dev/null
	pdflatex -interaction=nonstopmode main.tex >/dev/null
	pdflatex -interaction=nonstopmode main.tex

clean:
	rm -f main.aux main.bbl main.blg main.log main.out
