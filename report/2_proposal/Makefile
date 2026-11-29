.PHONY: all figures

all: project_proposal.pdf

project_proposal.pdf: project_proposal.tex $(wildcard figures/*.pdf figures/*.png)
	TEXMFVAR=/tmp/highway-proposal-slides-tex TEXMFCACHE=/tmp/highway-proposal-slides-tex latexmk -lualatex -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build project_proposal.tex
	cp build/project_proposal.pdf project_proposal.pdf

# Optional: rebuild the cropped vector assets from the retained manuscripts.
figures:
	python3 figures/extract_figures.py
