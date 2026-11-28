.PHONY: all

all: project_proposal.pdf

project_proposal.pdf: project_proposal.tex
	TEXMFVAR=/tmp/highway-proposal-slides-tex TEXMFCACHE=/tmp/highway-proposal-slides-tex latexmk -lualatex -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build project_proposal.tex
	cp build/project_proposal.pdf project_proposal.pdf
