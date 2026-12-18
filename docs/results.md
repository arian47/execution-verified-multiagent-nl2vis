# Results layout

| Path | Contents |
|------|----------|
| `results/viseval150/{framework,pi}/` | One JSON run record per VisEval item |
| `results/corpus54/pi/` | One JSON run record per corpus file (Pi) |
| `results/corpus54/framework/` | Recorded framework CSVs and five-goal JSONL |
| `results/analysis/paired_runs.json` | Paired-batch rollup |
| `results/analysis/pi_execution_summary.json` | Failed chart.py counts before the last |
| `results/analysis/diagnosis_facts.json` | Legality/validity diagnosis facts |
| `results/analysis/discordant_items.csv` | Discordant VisEval items |
| `results/analysis/viseval_rescore.json` | Cache-cleared rescore summary |

`evaluation/analysis/paper_tables.py` reads only `results/`, `data/`, `paper/`, and
`evaluation/config/`, and writes `paper/numbers.tex`.

`model_calls` was added to the released records from the full run folders, which are not part of this release.
