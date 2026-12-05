# Setup

No API keys are required to regenerate tables or the PDF from recorded results.

```bash
python3.14 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python scripts/setup.py     # Pi 1.3.0 + VisEval + experiment deps (tested on macOS)
python scripts/reproduce.py # numbers.tex (302 macros), offline tests, PDF
```

On machines without TeX Live:

```bash
python scripts/reproduce.py --skip-pdf
```

CI uses `--skip-pdf`. `scripts/setup.py` verifies `data/vega_datasets.sha256` against the 54 corpus files (no download of those files), installs VisEval scoring deps from `requirements-viseval.txt`, and installs `requirements-experiments.txt` for re-running batches. Secrets stay in `.env` (never committed).
