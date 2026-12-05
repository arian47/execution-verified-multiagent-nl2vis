# Data

## Vega corpus (`vega_datasets/`)

The 54 files listed in `corpus54.txt` are the corpus used in the evaluation, shipped
with SHA-256 digests in `vega_datasets.sha256`. License: BSD-3-Clause
(`vega_datasets/LICENSE`), from the [vega-datasets](https://github.com/vega/vega-datasets)
project (University of Washington Interactive Data Lab).

All 54 files match a vega-datasets release (same SHA-256). The table below lists one
matching tag per file (the newest matching release tag). `scripts/setup.py` reprints
the full match report, including every matching tag and any LIDA sample hits.

| File | Matching vega-datasets tag |
|------|----------------------------|
| `airports.csv` | `v3.3.1` |
| `anscombe.json` | `v3.3.1` |
| `birdstrikes.csv` | `v3.3.1` |
| `budget.json` | `v3.3.1` |
| `budgets.json` | `v3.3.1` |
| `cars.json` | `v3.3.1` |
| `co2-concentration.csv` | `v3.3.1` |
| `disasters.csv` | `v3.3.1` |
| `driving.json` | `v3.3.1` |
| `earthquakes.json` | `v3.3.1` |
| `flare-dependencies.json` | `v3.3.1` |
| `flare.json` | `v3.3.1` |
| `flights-5k.json` | `v3.3.1` |
| `flights-airport.csv` | `v3.3.1` |
| `football.json` | `v3.3.1` |
| `gapminder-health-income.csv` | `v3.3.1` |
| `gapminder.json` | `v3.3.1` |
| `github.csv` | `v3.3.1` |
| `global-temp.csv` | `v3.3.1` |
| `income.json` | `v3.3.1` |
| `iowa-electricity.csv` | `v3.3.1` |
| `jobs.json` | `v3.3.1` |
| `la-riots.csv` | `v3.3.1` |
| `londonBoroughs.json` | `v3.3.1` |
| `londonTubeLines.json` | `v3.3.1` |
| `lookup_groups.csv` | `v3.3.1` |
| `lookup_people.csv` | `v3.3.1` |
| `miserables.json` | `v3.3.1` |
| `monarchs.json` | `v3.3.1` |
| `movies.json` | `v3.3.1` |
| `normal-2d.json` | `v3.3.1` |
| `penguins.json` | `v3.3.1` |
| `platformer-terrain.json` | `v3.3.1` |
| `population.json` | `v3.3.1` |
| `population_engineers_hurricanes.csv` | `v3.3.1` |
| `seattle-weather-hourly-normals.csv` | `v3.3.1` |
| `seattle-weather.csv` | `v3.3.1` |
| `sp500-2000.csv` | `v3.3.1` |
| `sp500.csv` | `v3.3.1` |
| `species.csv` | `v3.3.1` |
| `stocks.csv` | `v3.3.1` |
| `udistrict.json` | `v3.3.1` |
| `unemployment-across-industries.json` | `v3.3.1` |
| `uniform-2d.json` | `v3.3.1` |
| `us-10m.json` | `v3.3.1` |
| `us-employment.csv` | `v3.3.1` |
| `us-state-capitals.json` | `v3.3.1` |
| `volcano.json` | `v3.3.1` |
| `weather.csv` | `v3.3.1` |
| `weekly-weather.json` | `v3.3.1` |
| `wheat.json` | `v3.3.1` |
| `windvectors.csv` | `v3.3.1` |
| `world-110m.json` | `v3.3.1` |
| `zipcodes.csv` | `v3.3.1` |

Cite vega-datasets when using these files:
https://github.com/vega/vega-datasets

## VisEval subset (`viseval150/`)

`visEval.json` lists the 150 single-table items used in the paired comparison
(seed `20261017`). Our item list is CC BY 4.0 (`viseval150/LICENSE`).

VisEval itself is **not** shipped. `scripts/setup.py` clones
[microsoft/VisEval](https://github.com/microsoft/VisEval) at commit
`55162fac5765d8873180d962cce7e20e75b2c092` and copies its databases under
`data/viseval150/databases/` (gitignored).

Cite VisEval as: Chen et al., IEEE TVCG 31(1), 2025. Upstream licenses: MIT for
the VisEval code; dataset terms from VisEval/upstream sources.
