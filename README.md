# Execution-Verified Multiagent Pipelines for Natural Language Visualization Code Generation

Companion code, recorded run records, and paper sources for an execution-verified multiagent NL2Vis framework and its parity comparison with a stock coding agent.

## Paper and authors

Arian Yavari, Christian Gagné, Jiayi Hong  
Université Laval, Québec, QC, Canada

Accepted at the Workshop on Agentic Software Engineering (AgenticSE) at AAAI-27 (non-archival), Montréal, February 23, 2027.  
OpenReview: https://openreview.net/forum?id=lypVVJ4SRj · arXiv: https://arxiv.org/abs/2612.13330

## Overview

Natural language visualization (NL2Vis) systems often answer a request by generating chart code, yet that code does not always run, and code that runs can still draw the wrong chart. This repository releases a multiagent NL2Vis framework that treats execution as a delivery contract: code is returned only after it runs and produces a chart. The framework routes each request, infers intent, grounds it in the data, plans and styles the chart, and generates code with an orchestrator and workers. Each worker's code passes a four-gate harness (truncation, transport, structure, execution) with typed repair, wrapped in a reliability loop that ends in a minimal verified scaffold. We compare the framework with stock Pi 1.3.0 under a parity protocol on VisEval and on a 54-file Vega corpus. Execution verification guarantees delivery, not correctness.

<p align="center">
  <img src="docs/assets/framework.png" alt="Framework overview: routing, grounding, planning, orchestrator-worker codegen, harness gates, and reliability loop" width="920"/>
</p>

<p align="center"><em>Figure 1.</em> Framework overview (from the camera-ready paper).</p>

## Main results

Values below are produced by `python scripts/readme_results_table.py` from `paper/numbers.tex` (not typed by hand).

| Quantity | Framework | Pi 1.3.0 | Paper |
|----------|-----------|---------|-------|
| First-pass delivery (VisEval) | 135/150 | 14/150 | Table 5 |
| Mean executions (VisEval) | 1.16 | 3.06 | Table 5 |
| Legality (VisEval) | 82/150 | 81/150 | Table 4 (exact McNemar p = 1.00) |
| Corpus non-shippable, Codestral (unpaired) | 1/54 | 11/54 | Table 3 |
| Corpus non-shippable, Claude 1 goal / 5 goals (framework only) | 0/54 / 3/270 | n/a | Table 3 |

First-pass delivery and mean executions are the VisEval paired comparison (Table 5). Legality is tied on VisEval under an exact two-sided McNemar test (Table 4). Corpus non-shippable rates are unpaired (Table 3); the Claude rows are the framework on a second model.

## Repository structure

```
backend/           Framework (routing, grounding, planner/stylist, harness, reliability loop, providers)
evaluation/        Runners, Pi baseline, analysis, config, schema
results/           Recorded compact run records and analysis JSON (CC BY 4.0)
data/              Corpus list, VisEval-150 item ids, Vega files used in the evaluation
paper/             Camera-ready LaTeX sources and AAAI style files
scripts/           setup.py, reproduce.py, build_paper.py, figure and README helpers
tests/             Offline tests (no API keys required)
docs/              Setup, parity, results layout; Figure 1 asset
```

## Requirements

- Tested on macOS 27.2.1 (Apple M5, 10 cores, 16 GB RAM); no GPU required. The offline reproduction also runs in CI on Ubuntu. Re-running experiments on Linux has not been tested.
- Python 3.14 (tested 3.14.3)
- Node.js 26 or later (tested v26.13.0; required for Pi 1.3.0)
- TeX Live with `latexmk` and `latexpand` (paper build)
- cairo (`brew install cairo` on macOS, or `libcairo2` on Debian/Ubuntu) for VisEval scoring deps
- About 1.5 GB of disk after `scripts/setup.py` (includes `third_party/`, the VisEval dataset, and a local `.venv`)
- API keys only when re-running experiments (not needed to regenerate tables or the PDF from recorded results)

## Installation

```bash
git clone https://github.com/arian47/execution-verified-multiagent-nl2vis.git
cd execution-verified-multiagent-nl2vis
python3.14 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python scripts/setup.py            # tested on macOS 27.2.1
```

`scripts/setup.py` (no model API calls):

- verifies SHA-256 of the 54 files under `data/vega_datasets/` and reports matches against vega-datasets releases and LIDA sample data
- installs Pi 1.3.0 under `third_party/pi` via npm
- clones VisEval at commit `55162fac5765d8873180d962cce7e20e75b2c092` under `third_party/viseval`, creates its venv, installs `requirements-viseval.txt`, and copies the VisEval databases to `data/viseval150/databases/`
- installs `requirements.txt` (offline) and `requirements-experiments.txt` (re-run deps) into the active environment

## Reproduce the paper's numbers (offline, no keys)

```bash
python scripts/reproduce.py
```

Expected: all 324 macros in `paper/numbers.tex` match the regenerated values; offline tests pass; runner `--help` checks pass; paper PDF builds.  
Run time: under a minute on the tested machine.

Without TeX Live (CI uses this):

```bash
python scripts/reproduce.py --skip-pdf
```

## Build the paper

```bash
python scripts/build_paper.py
```

Writes `paper/build/main.pdf` and a flattened `paper/build/main_flat.pdf`. See `paper/README.md`.

## Re-run the experiments

```bash
cp .env.example .env   # set MISTRAL_API_KEY
```

Settings for the released paired Codestral batches: model `codestral-latest`, version `codestral-2508`; Pi limits 24 `chart.py` executions / 180 s wall / 30 model calls / 16,384 output tokens; temperature not sent. The framework runs unchanged; evaluation routing selects Mistral/Codestral in memory without editing `backend/config.yaml`.

Exact commands (tested on macOS):

```bash
# VisEval, framework
python evaluation/runners/run_paired_batches.py --only viseval150/framework

# VisEval, Pi
python evaluation/runners/run_paired_batches.py --only viseval150/pi

# Corpus, Pi
python evaluation/runners/run_paired_batches.py --only corpus54/pi

# All three in one job (resume-safe; skips items that already have a record)
python evaluation/runners/run_paired_batches.py
```

Expected wall time on the tested machine with the provider's rate limits (sum of per-item `wall_seconds` in `results/analysis/paired_runs.json`, plus recorded pacing wait of about 2 s): about 2 hours (VisEval framework), about 25 minutes (VisEval Pi), about 15 minutes (corpus Pi); about 3 hours for all three together. Times vary with provider load. Cost depends on the provider's pricing.

Results can differ from the released records because model sampling uses the provider's defaults.

The three framework batches on the corpus were run before the paired comparison and are reported as run (paper, Experimental Setup). Their records are released for Table 3 and Table 6; the script that ran them is not part of this release, and their records do not include token counts.

## Reproducibility details

- Runs: one run per item per system for the paired VisEval and corpus Pi batches
- VisEval subset: 150 single-table items, seed `20261017` (`evaluation/tools/select_subset.py`)
- Model: `codestral-latest`, version `codestral-2508`; temperature not sent
- Pi limits: 24 executions, 180 s, 30 calls, 16,384 output tokens
- Software: `requirements.txt`, `requirements-experiments.txt`, `requirements-viseval.txt`, Pi 1.3.0, VisEval commit `55162fac5765d8873180d962cce7e20e75b2c092`
- Hardware: Tested on macOS 27.2.1 (Apple M5, 10 cores, 16 GB RAM); no GPU required. Offline reproduction also runs in CI on Ubuntu. Re-running experiments on Linux has not been tested.
- Statistics: Wilson 95% intervals; exact two-sided McNemar test
- Paper tables: regenerated by `evaluation/analysis/paper_tables.py` from `results/` (and recorded corpus CSVs) into `paper/numbers.tex`

## Scope

- The paired comparison uses one model (Codestral).
- The corpus comparison with Pi is unpaired; the Claude corpus rows are framework-only.
- Evaluation covers Python chart output only.
- VisEval uses 150 single-table items; legality is VisEval's automatic check, not a human judgment.

## Data and licenses

- Vega corpus files: see `data/README.md` and `data/vega_datasets/LICENSE` (BSD-3-Clause); cite [vega-datasets](https://github.com/vega/vega-datasets)
- VisEval: not shipped; setup downloads upstream; cite Chen et al., IEEE TVCG 31(1), 2025; MIT code; dataset terms from upstream. Our item list: `data/viseval150/LICENSE` (CC BY 4.0)
- Run records: `results/LICENSE` (CC BY 4.0)
- Code: MIT (`LICENSE`)

## Citation

```bibtex
@inproceedings{yavari2027execution,
  title     = {Execution-Verified Multiagent Pipelines for Natural Language Visualization Code Generation},
  author    = {Yavari, Arian and Gagn{\'e}, Christian and Hong, Jiayi},
  booktitle = {Workshop on Agentic Software Engineering at AAAI-27},
  year      = {2027},
  note      = {Non-archival},
  url       = {https://openreview.net/forum?id=lypVVJ4SRj},
  eprint        = {2612.13330},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE}
}
```

## License and contact

MIT for code; CC BY 4.0 for results and VisEval item lists; `paper/aaai2027.sty` and `paper/aaai2027.bst` are AAAI author-kit files; third-party components under their own licenses (see `data/README.md`).

Contact: arian.yavari.1@ulaval.ca · GitHub issues on this repository.
