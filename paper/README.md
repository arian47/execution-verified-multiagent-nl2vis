# Paper sources

Camera-ready LaTeX for *Execution-Verified Multiagent Pipelines for Natural Language
Visualization Code Generation* (AgenticSE @ AAAI-27, non-archival).

## Build

From the repository root (TeX Live with `latexmk` and `latexpand`):

```bash
python evaluation/analysis/paper_tables.py   # regenerates numbers.tex
python scripts/build_paper.py
```

Outputs go to `paper/build/main.pdf` and `paper/build/main_flat.pdf`.

## Style files

`aaai2027.sty` and `aaai2027.bst` are from the AAAI-2027 author kit. They are not
authored by us.

## Paper text

The paper text belongs to the authors and carries the copyright notice printed in
the PDF. There is no separate license file for the paper body beyond that notice.
