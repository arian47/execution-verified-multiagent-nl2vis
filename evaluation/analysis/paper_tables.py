#!/usr/bin/env python3
"""Regenerate paper/numbers.tex from recorded CSVs and paired records. Reads recorded CSVs and paired records.

Does not re-run a batch. Exits if paired is short of 54 and 150 and 150 records.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "evaluation/runners"))
sys.path.insert(0, str(REPO / "evaluation/tools"))

from batch import load_records  # noqa: E402
from pilot_common import PRICES, is_server  # noqa: E402

RECORDED = REPO / "results/corpus54/framework"
RUNS = REPO / "results"
OUT = REPO / "results/analysis"
Z = 1.959963984540054
JS_ITEMS = (
    ("codestral_1goal", "us-employment.csv", ""),
    ("claude_5goals", "flights-airport.csv", "4"),
)
RECORDED_BATCHES = (
    ("codestral_1goal", "Mistral 54x1", "framework"),
    ("claude_1goal", "Claude 54x1", "framework"),
    ("claude_5goals", "Claude 54x5", "framework"),
)


def wilson(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("wilson n")
    p = k / n
    z2 = Z * Z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    margin = Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def mcnemar(b: int, c: int) -> float:
    """Two-sided exact binomial on the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def self_check() -> None:
    low, high = wilson(1, 54)
    if abs(low - 0.003276487718229061) > 1e-12 or abs(high - 0.09771437488781931) > 1e-12:
        raise SystemExit(f"wilson fixture {low} {high}")
    if mcnemar(8, 2) != 0.109375:
        raise SystemExit(f"mcnemar fixture {mcnemar(8, 2)}")
    counts = []
    for batch_id, _title, _system in RECORDED_BATCHES:
        rows = _csv(batch_id)
        counts.append(sum(1 for row in rows if row["ver_ship_fail"] == "True"))
    if counts != [1, 0, 3]:
        raise SystemExit(f"recorded non-shippable {counts}")
    raw, excluded = _nsr(_csv("claude_5goals"), "claude_5goals")
    if raw != (3, 270) or excluded != (2, 269):
        raise SystemExit(f"claude 54x5 rates {raw} {excluded}")
    if _failed_output(0, "UserWarning: FigureCanvasAgg is non-interactive"):
        raise SystemExit("warning counted as a failed execution")
    if not _failed_output(1, "") or not _failed_output(0, "Traceback (most recent call last):"):
        raise SystemExit("failure classifier")
    if (_failed_before_last([]), _failed_before_last([True]), _failed_before_last([True, False])) != (0, 0, 1):
        raise SystemExit("before-last count")


def _csv(batch_id: str) -> list[dict]:
    with (RECORDED / f"{batch_id}.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _truthy(value: str) -> bool:
    return value == "True"


def _api_error(row: dict) -> bool:
    return row.get("cause") == "API error"


def _js(batch_id: str, row: dict) -> bool:
    goal = row.get("goal_index") or ""
    return any(batch_id == bid and row["dataset"] == name and goal == g for bid, name, g in JS_ITEMS)


def _nsr(rows: list[dict], batch_id: str) -> tuple[tuple[int, int], tuple[int, int]]:
    raw_bad = sum(1 for row in rows if _truthy(row["ver_ship_fail"]))
    kept = [row for row in rows if not _api_error(row)]
    kept_bad = sum(1 for row in kept if _truthy(row["ver_ship_fail"]))
    return (raw_bad, len(rows)), (kept_bad, len(kept))


def _fmt_rate(k: int, n: int) -> str:
    if n == 0:
        return "0/0"
    low, high = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.2f}% (Wilson 95% {100 * low:.2f} to {100 * high:.2f})"


def _md(headers: list[str], rows: list[list[str]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    bar = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([head, bar, *body])


def _new(experiment: str, system: str) -> list[dict]:
    folder = RUNS / experiment / system
    return load_records(folder)


def _infra(record: dict) -> bool:
    """Provider or transport failure. A chart sandbox timeout is a chart result."""
    text = f"{record.get('failure_cause') or ''} {record.get('stop_reason') or ''}"
    low = text.lower()
    if "execution timed out" in low or "timed out after" in low:
        return False
    return is_server(text) or "429" in low


def _chart_cost(record: dict, uncached: bool) -> float:
    block = record["tokens"]["chart"]
    cache = PRICES["input"] if uncached else PRICES["cache_read"]
    total = block["input"] * PRICES["input"] + block["cache_read"] * cache + block["output"] * PRICES["output"]
    if block["cache_write"]:
        raise RuntimeError("cache_write tokens have no price")
    return total / 1_000_000


def _mpl(library: str | None) -> bool:
    low = (library or "").lower()
    return "matplotlib" in low or "seaborn" in low


def _vis_counts(records: list[dict]) -> dict:
    def tally(rows, field):
        values = [(row.get("vis_eval") or {}).get(field) for row in rows]
        return {"n": len(rows), "true": values.count(True), "false": values.count(False), "null": values.count(None)}

    kept = [row for row in records if _mpl(row.get("library"))]
    return {
        "all": {field: tally(records, field) for field in ("validity", "legality", "layout")},
        "matplotlib": {field: tally(kept, field) for field in ("validity", "legality", "layout")},
        "excluded": len(records) - len(kept),
        "scaffold": sum(1 for row in records if row.get("scaffold")),
        "non_matplotlib": len(records) - len(kept),
    }


def _dist(values: list) -> str:
    counts: dict = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    parts = [f"{key}: {counts[key]}" for key in sorted(counts, key=lambda item: (item is None, str(item)))]
    return "; ".join(parts) if parts else "(none)"


def _num_stats(values: list[float]) -> str:
    if not values:
        return "n=0"
    return (
        f"n={len(values)}; mean={statistics.fmean(values):.2f}; "
        f"median={statistics.median(values):.2f}; max={max(values):.2f}"
    )


def table2(recorded: dict[str, list[dict]], pi_corpus: list[dict]) -> str:
    lines = [
        "# Table 2",
        "",
        "NSR is non-shippable over the batch. LIDA VER and VisEval rates are not in this table.",
        "LIDA's published 3.5% is historical context only. Our re-engineered LIDA is omitted: no run records.",
        "The five-goal recorded batch was dataset-with-goal with custom probing. One of its three",
        "non-shippable runs is the budgets.json goal 4 overload.",
        "",
        _md(
            ["Batch", "Raw NSR", "NSR excluding API errors", "NSR excluding the JavaScript item"],
            [_recorded_row(bid, title, recorded[bid]) for bid, title, _system in RECORDED_BATCHES]
            + [_pi_row(pi_corpus)],
        ),
        "",
        "The unpaired corpus batch is not part of the paired VisEval set. Pi has no goal text, so it is not the same task as the framework row.",
        "E2 is not in paired, so there is no McNemar test against the recorded 270.",
        "",
        "JavaScript items Pi's Python template cannot emit: Mistral 54x1 us-employment.csv;",
        "Claude 54x5 flights-airport.csv goal 4. The last column drops that item from the row that contains it.",
        "Pi corpus drops us-employment.csv. The Claude 54x1 row has neither item, so that cell repeats the API-excluded rate.",
        "",
    ]
    return "\n".join(lines)


def _recorded_row(batch_id: str, title: str, rows: list[dict]) -> list[str]:
    raw, excluded = _nsr(rows, batch_id)
    without_js = [row for row in rows if not _js(batch_id, row)]
    js_bad = sum(1 for row in without_js if _truthy(row["ver_ship_fail"]))
    js_cell = _fmt_rate(js_bad, len(without_js))
    if len(without_js) == len(rows):
        js_cell = _fmt_rate(*excluded) + " (no JavaScript item on this row)"
    return [title, _fmt_rate(*raw), _fmt_rate(*excluded), js_cell]


def _pi_row(records: list[dict]) -> list[str]:
    raw_bad = sum(1 for row in records if not row["shippable"])
    kept = [row for row in records if not _infra(row)]
    kept_bad = sum(1 for row in kept if not row["shippable"])
    no_js = [row for row in records if row["item_id"] != "us-employment.csv"]
    js_bad = sum(1 for row in no_js if not row["shippable"])
    return [
        "Pi corpus Codestral",
        _fmt_rate(raw_bad, len(records)),
        _fmt_rate(kept_bad, len(kept)),
        _fmt_rate(js_bad, len(no_js)),
    ]


def viseval(framework: list[dict], pi: list[dict]) -> str:
    pairs = _legality_pairs(framework, pi)
    lines = [
        "# VisEval",
        "",
        "Validity, legality, and layout. No readability column. Scaffold counts and non-matplotlib",
        "counts sit beside the rates. The second row drops outputs that are not matplotlib or seaborn.",
        "Non-matplotlib output stays in the first row as VisEval scored it.",
        "",
    ]
    for label, records in (("Framework Codestral", framework), ("Pi Codestral", pi)):
        counts = _vis_counts(records)
        lines.append(f"## {label}")
        lines.append("")
        lines.append(
            f"Scaffold {_fmt_rate(counts['scaffold'], len(records))}. "
            f"Non-matplotlib outputs: {counts['non_matplotlib']}."
        )
        lines.append("")
        lines.append(_vis_table("Primary", counts["all"]))
        lines.append("")
        lines.append(
            f"Secondary row, excluding {counts['excluded']} non-matplotlib outputs."
        )
        lines.append("")
        lines.append(_vis_table("Secondary", counts["matplotlib"]))
        lines.append("")
    lines.append("## Measurement check")
    lines.append("")
    lines.append(
        "Not a main result. Class d is a chart whose legality flips to true after decorative "
        "styling is removed. This row counts those charts as legal. Layout was not run on them, "
        "so they are not counted as layout passes."
    )
    lines.append("")
    lines.append(_md(
        ["System", "Legality, class d counted legal", "Layout passes"],
        [_sensitivity_row("Framework Codestral", framework, "framework"), _sensitivity_row("Pi Codestral", pi, "pi")],
    ))
    lines.append("")
    b = sum(1 for fw, pi_row in pairs if fw is True and pi_row is False)
    c = sum(1 for fw, pi_row in pairs if fw is False and pi_row is True)
    lines.append("## McNemar")
    lines.append("")
    lines.append(
        f"Legality on the {len(pairs)} shared queries. Discordant pairs: framework legal and Pi illegal {b}; "
        f"framework illegal and Pi legal {c}. Exact two-sided p = {mcnemar(b, c):.6f}."
    )
    lines.append("A null legality (the chart was invalid) counts as not legal.")
    lines.append("")
    return "\n".join(lines)


def _sensitivity_row(title: str, records: list[dict], system: str) -> list[str]:
    decorated = _class_d(system)
    legal = 0
    layout = 0
    for row in records:
        vis = row.get("vis_eval") or {}
        if vis.get("legality") is True or (row["item_id"] in decorated and vis.get("legality") is False):
            legal += 1
        if vis.get("layout") is True:
            layout += 1
    return [title, _fmt_rate(legal, len(records)), _fmt_rate(layout, len(records))]


def _vis_table(title: str, counts: dict) -> str:
    rows = []
    for field in ("validity", "legality", "layout"):
        cell = counts[field]
        rows.append([field, _fmt_rate(cell["true"], cell["n"]), str(cell["false"]), str(cell["null"])])
    return _md([title, "True", "False", "Null"], rows)


def _legal(row: dict, decorated: set[str] | None = None) -> bool:
    """VisEval legality. A null stays not legal. Class d counts only when the flag flipped a false."""
    legality = (row.get("vis_eval") or {}).get("legality")
    if legality is True:
        return True
    return bool(decorated) and row["item_id"] in decorated and legality is False


def _paired(framework: list[dict], pi: list[dict], fw_extra: set[str] | None = None, pi_extra: set[str] | None = None) -> list[tuple[bool, bool]]:
    pi_by = {row["item_id"]: row for row in pi}
    pairs = []
    for row in framework:
        other = pi_by.get(row["item_id"])
        if other is None:
            continue
        pairs.append((_legal(row, fw_extra), _legal(other, pi_extra)))
    return pairs


def _legality_pairs(framework: list[dict], pi: list[dict]) -> list[tuple[bool, bool]]:
    return _paired(framework, pi)


def repair(recorded: dict[str, list[dict]], batches: list[tuple[str, list[dict], str | None]]) -> str:
    lines = [
        "# Repair work and cost",
        "",
        "Recorded rows use the CSV fields only. Codegen tokens, call counts, and cost are blank there.",
        "New rows price chart tokens only. run_summary tokens are excluded from chart cost.",
        "Billed cost is the free-plan field on the record. Uncached-equivalent prices cache-read tokens",
        "at the normal input rate.",
        "",
        "## Recorded",
        "",
        _md(
            ["Batch", "Rounds", "Attempts", "Regenerations", "First pass", "Scaffold", "Failure codes", "Wall seconds", "Pre-codegen tokens"],
            [_recorded_repair(title, recorded[bid]) for bid, title, _system in RECORDED_BATCHES],
        ),
        "",
        "## paired",
        "",
        _md(
            ["Batch", "Rounds", "Executions", "Regenerations", "Failed executions before delivery", "First pass", "Scaffold", "Failure causes", "Wall seconds", "Chart tokens in/out/cache", "Chart list price", "Billed", "Uncached-equivalent"],
            [_new_repair(title, rows, experiment) for title, rows, experiment in batches],
        ),
        "",
        "Executions are the stored `attempts` field. For Pi that is how many times `chart.py` was run; those runs are executions, not repairs. For the framework it is `total_attempts`, and that value matches the number of codegen harness iterations in the run log. Regenerations are the framework's stored `regeneration_count`. Pi has no regeneration count.",
        "A failed execution is a `chart.py` bash call whose exit code is non-zero or whose output contains a traceback, Error, or Exception. A Matplotlib UserWarning with exit code 0 is not a failure. The count is those failures before the last `chart.py` call. An item with no `chart.py` call counts as zero.",
        "First pass is the same rule for both: the item is shippable and executions is 1, so the first executed chart is the one delivered and no further attempt ran.",
        "",
        "## Infrastructure failures",
        "",
    ]
    found = []
    for title, rows, _experiment in batches:
        for row in rows:
            if _infra(row):
                found.append(f"- {title} {row['item_id']}: {row.get('failure_cause') or row.get('stop_reason')}")
    lines.append("\n".join(found) if found else "None.")
    lines.append("")
    total = sum(row["list_price_cost"] for _title, rows, _experiment in batches for row in rows)
    billed = sum(row["billed_cost"] for _title, rows, _experiment in batches for row in rows)
    lines.append(f"Total list-price cost across the three paired batches: ${total:.6f}. Billed ${billed:.6f}.")
    lines.append("")
    return "\n".join(lines)


def _recorded_repair(title: str, rows: list[dict]) -> list[str]:
    attempts = [float(row["total_attempts"]) for row in rows if row["total_attempts"]]
    regen = [float(row["regeneration_count"]) for row in rows if row["regeneration_count"] != ""]
    walls = [float(row["wall_seconds"]) for row in rows if row["wall_seconds"]]
    first = sum(1 for row in rows if _truthy(row["first_pass_success"]))
    scaffold = sum(1 for row in rows if _truthy(row["scaffold"]))
    tokens = sum(int(row["pre_codegen_total"] or 0) for row in rows)
    return [
        title,
        _dist([row["reliability_round"] or None for row in rows]),
        _num_stats(attempts),
        _num_stats(regen),
        f"{first}/{len(rows)}",
        f"{scaffold}/{len(rows)}",
        _dist([row["failure_codes"] or "(none)" for row in rows]),
        _num_stats(walls),
        str(tokens),
    ]


def _first_pass(row: dict) -> bool:
    """The delivered chart is the first executed chart, and nothing was tried after it."""
    return row.get("shippable") is True and row.get("attempts") == 1


def _class_d(system: str) -> set[str]:
    path = REPO / "results/analysis/diagnosis_facts.json"
    if not path.is_file():
        return set()
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {
        row["item"]
        for row in rows
        if row.get("system") == system and (row.get("diagnosis") or {}).get("legality_flipped")
    }


def _failed_output(exit_code, output: str) -> bool:
    low = output.lower()
    return exit_code not in (0, None) or "traceback" in low or "error:" in low or "exception" in low


def _failed_before_last(flags: list[bool]) -> int:
    if len(flags) < 2:
        return 0
    return sum(1 for flag in flags[:-1] if flag)


def _pi_failed_before(experiment: str, item_id: str) -> int:
    summary = json.loads((REPO / "results/analysis/pi_execution_summary.json").read_text(encoding="utf-8"))
    batch = summary["batches"][experiment]
    if item_id not in batch:
        raise SystemExit(f"missing pi execution summary for {experiment} {item_id}")
    return int(batch[item_id])


def _new_repair(title: str, rows: list[dict], experiment: str | None) -> list[str]:
    def nums(field):
        return [float(row[field]) for row in rows if row.get(field) is not None]

    chart = {"input": 0, "output": 0, "cache_read": 0}
    for row in rows:
        for key in chart:
            chart[key] += int(row["tokens"]["chart"][key])
    price = sum(_chart_cost(row, False) for row in rows)
    billed = sum(row["billed_cost"] for row in rows)
    uncached = sum(_chart_cost(row, True) for row in rows)
    first = sum(1 for row in rows if _first_pass(row))
    scaffold = sum(1 for row in rows if row.get("scaffold"))
    causes = [row.get("failure_cause") or "(none)" for row in rows]
    if experiment:
        failed = [_pi_failed_before(experiment, row["item_id"]) for row in rows]
        zero = sum(1 for value in failed if value == 0)
        failed_cell = f"{_num_stats(failed)}; zero={zero}/{len(rows)}"
        regen_cell = "—"
    else:
        failed_cell = "—"
        regen_cell = _num_stats(nums("regenerations"))
    return [
        title,
        _dist([row.get("reliability_round") for row in rows]),
        _num_stats(nums("attempts")),
        regen_cell,
        failed_cell,
        f"{first}/{len(rows)}",
        f"{scaffold}/{len(rows)}",
        _dist(causes),
        _num_stats(nums("wall_seconds")),
        f"{chart['input']}/{chart['output']}/{chart['cache_read']}",
        f"${price:.6f}",
        f"${billed:.6f}",
        f"${uncached:.6f}",
    ]


PAPER = REPO / "paper"


def _tex(value: str) -> str:
    return (
        value.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
        .replace("$", r"\$")
    )


def _frac(k: int, n: int) -> str:
    return f"{k}/{n}"


def _pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}%"


def _ci(k: int, n: int) -> str:
    low, high = wilson(k, n)
    return f"{100 * low:.1f}--{100 * high:.1f}"


def _int(value: int) -> str:
    # {,} keeps the separator a plain comma in both text and math mode.
    return f"{int(value):,}".replace(",", "{,}")


def _money(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def _stat(values: list[float], field: str, digits: int = 2) -> str:
    if field == "n":
        return str(len(values))
    if field == "mean":
        number = statistics.fmean(values)
    elif field == "median":
        number = statistics.median(values)
    elif field == "max":
        number = max(values)
    else:
        raise ValueError(field)
    return f"{number:.{digits}f}"


class _Macros:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []

    def add(self, name: str, value: str, source: str) -> None:
        if not name.isalpha():
            raise SystemExit(f"macro name {name}")
        self.rows.append((name, _tex(value), source))

    def rate(self, stem: str, k: int, n: int, source: str) -> None:
        self.add(stem, _frac(k, n), source)
        self.add(stem + "Pct", _pct(k, n), source + "; percent")
        self.add(stem + "CI", _ci(k, n), source + "; Wilson 95% percent")

    def write(self, path: Path) -> None:
        lines = [
            "% Generated by evaluation/analysis/paper_tables.py. Do not edit.",
            "% Each command is one claims-ledger number. The comment is the source.",
            "",
        ]
        for name, value, source in self.rows:
            lines.append(f"% {source}")
            lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        for name, value, source in self.rows:
            print(f"{name}\t{value}\t{source}")


def _diagnosis_classes() -> dict[tuple[str, str], int]:
    rows = json.loads((REPO / "results/analysis/diagnosis_facts.json").read_text(encoding="utf-8"))
    counts: dict[tuple[str, str], int] = {}
    for row in rows:
        if row.get("record_legality") is not False and row.get("record_validity") is not False:
            continue
        diagnosis = row["diagnosis"]
        library = (row.get("library") or "").lower()
        if diagnosis.get("legality_flipped"):
            clazz = "d"
        elif diagnosis.get("strip_error"):
            clazz = "syntax"
        elif not _mpl(library):
            clazz = "a"
        elif row.get("record_validity") is False:
            clazz = "invalid"
        else:
            failed = [
                check["aspect"]
                for check in diagnosis.get("checks") or []
                if not check.get("answer") and check.get("aspect") not in ("code execution", "surface-form check")
            ]
            clazz = "check:" + ",".join(failed)
        key = (row["system"], clazz)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _proposed_counts() -> tuple[int, int, dict[str, int]]:
    path = REPO / "results/analysis/discordant_items.csv"
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    empty = sum(1 for row in rows if not (row.get("hand_label") or "").strip())
    counts: dict[str, int] = {}
    for row in rows:
        label = (row.get("proposed_label") or "").strip()
        counts[label] = counts.get(label, 0) + 1
    return len(rows), empty, counts


FIVE_GOAL_JSONL = REPO / "results/corpus54/framework/claude_5goals_goals.jsonl"


# Our re-engineered LIDA (the parity decisions doc): counts as stated in report/report.pdf of the
# repository https://github.com/arian47/lida (pages 1-2: 23 Vega CSVs, 5 goals each,
# 26 of 115 failed, 21 of them parser-level). No per-goal records exist, so only these counts are
# kept and every share is computed from them. The report names MiniMax 2.7 at temperature 0; its
# notebook (report/report.ipynb) sets MiniMax-M2.5 at temperature 0.5. Context only, never compared.
LIDA_RE_DATASETS = 23
LIDA_RE_GOALS_PER_DATASET = 5
LIDA_RE_FAILED = 26
LIDA_RE_PARSER = 21


def _lida_reengineered_macros(macros: "_Macros") -> None:
    source = "https://github.com/arian47/lida report.pdf counts ; context only"
    goals = LIDA_RE_DATASETS * LIDA_RE_GOALS_PER_DATASET
    macros.add("LidaReModel", "MiniMax 2.7", source + ", model as named in the report")
    macros.add("LidaReDatasets", str(LIDA_RE_DATASETS), source + ", Vega CSV files")
    macros.add("LidaReGoals", str(goals), source + ", datasets times goals per dataset")
    macros.add("LidaReVER", _pct(LIDA_RE_FAILED, goals), source + ", failed over goals")
    macros.add("LidaReParserShare", _pct(LIDA_RE_PARSER, LIDA_RE_FAILED), source + ", parser-level over failed")
    macros.add("LidaReExecVER", _pct(LIDA_RE_FAILED - LIDA_RE_PARSER, goals), source + ", non-parser failures over goals")


def _corpus_kind_macros(macros: "_Macros", recorded: dict[str, list[dict]]) -> None:
    """Tabular versus other corpus files (read from the data), delivery on tabular files, recovery totals."""
    corpus = [
        line.strip()
        for line in (REPO / "data/corpus54.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    data = REPO / "data/vega_datasets"
    tabular = set()
    for name in corpus:
        if name.endswith(".csv"):
            tabular.add(name)
            continue
        loaded = json.loads((data / name).read_text(encoding="utf-8"))
        if isinstance(loaded, list) and loaded and all(isinstance(row, dict) for row in loaded):
            tabular.add(name)
    source = "data/vega_datasets, CSV or JSON list of records"
    macros.add("CorpusTabularFiles", str(len(tabular)), source)
    macros.add("CorpusNonTabularFiles", str(len(corpus) - len(tabular)), source + "; the rest (TopoJSON, GeoJSON, graph, grid)")
    rows = [row for batch in recorded.values() for row in batch]
    reached = [row for row in rows if row["dataset"] in tabular and row["codegen_status"]]
    not_shipped = [row for row in reached if row["codegen_status"] not in ("success", "fallback_success")]
    if not_shipped:
        raise SystemExit(f"tabular runs that reached codegen and did not ship: {len(not_shipped)}")
    macros.add("TabularCodegenRuns", str(len(reached)), "three recorded batches, runs on tabular files with a codegen status")
    macros.add("TabularCodegenNonShippable", str(len(not_shipped)), "three recorded batches, of those, not success or fallback_success")
    later = [row for row in rows if row["reliability_round"] in {"2", "3"}]
    recovered = [row for row in later if not _truthy(row["ver_ship_fail"])]
    macros.add("CorpusFrameworkLaterTotal", str(len(later)), "three recorded batches, reliability_round 2 or 3, summed")
    macros.add("CorpusFrameworkRecoveredTotal", str(len(recovered)), "three recorded batches, round 2 or 3 and ver_ship_fail false, summed")


def _model_call_macros(macros: "_Macros", loaded: dict[str, list[dict]]) -> None:
    """Model calls per item (record field model_calls)."""
    def plain(number: float) -> str:
        return str(int(number)) if float(number).is_integer() else f"{number:.1f}"

    for key, stem in (
        ("viseval150/framework", "FrameworkVisEval"),
        ("viseval150/pi", "PiVisEval"),
        ("corpus54/pi", "PiCorpus"),
    ):
        calls = [row["model_calls"] for row in loaded[key]]
        if any(not isinstance(value, int) for value in calls):
            raise SystemExit(f"{key} model_calls missing")
        source = f"{key} records, model_calls"
        macros.add(f"ModelCallsMean{stem}", f"{statistics.fmean(calls):.2f}", source + ", mean")
        macros.add(f"ModelCallsMedian{stem}", plain(statistics.median(calls)), source + ", median")
        macros.add(f"ModelCallsMax{stem}", plain(max(calls)), source + ", max")


def _corpus_json_kind(name: str) -> str:
    loaded = json.loads((REPO / "data/vega_datasets" / name).read_text(encoding="utf-8"))
    if isinstance(loaded, dict) and loaded.get("type") == "Topology":
        return "TopoJSON"
    if isinstance(loaded, list) and loaded and all(isinstance(row, dict) for row in loaded):
        if all(set(row) == {"source", "target"} for row in loaded):
            return "Graph"
        if any(isinstance(value, (dict, list)) for row in loaded for value in row.values()):
            return "Nested"
        return "Flat"
    return "Other"


def _pi_corpus_failure_macros(macros: "_Macros", pi_corpus: list[dict]) -> None:
    """Non-shippable baseline corpus runs: file kind (read from the data), error type, how the run ended."""
    words = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
    failed = [row for row in pi_corpus if not row["shippable"]]
    if any(not row["item_id"].endswith(".json") for row in failed):
        raise SystemExit("non-JSON baseline corpus failure")
    source = "corpus54/pi records, shippable false"
    macros.add("PiCorpusFailTotal", str(len(failed)), source)
    kinds = [_corpus_json_kind(row["item_id"]) for row in failed]
    for kind in ("Flat", "TopoJSON", "Nested", "Graph"):
        macros.add(f"PiCorpusFail{kind}", str(kinds.count(kind)), source + f"; data/vega_datasets content is {kind}")
    errors = [(row["failure_cause"] or "").split(":")[0] for row in failed]
    for error in ("TypeError", "KeyError"):
        macros.add(f"PiCorpusFail{error}", str(errors.count(error)), source + f"; failure_cause starts with {error}")
    if kinds.count("Other") or len(failed) != errors.count("TypeError") + errors.count("KeyError"):
        raise SystemExit(f"baseline corpus failures {kinds} {errors}")
    finished = [row for row in failed if row["stop_reason"] == "finished"]
    no_run = [row for row in finished if row["attempts"] == 0]
    limit = [row for row in failed if row["stop_reason"] == "calls"]
    if len(finished) + len(limit) != len(failed):
        raise SystemExit("baseline corpus stop reasons")
    for name, rows, note, starts_sentence in (
        ("PiCorpusFailFinished", finished, "stop_reason finished", True),
        ("PiCorpusFailFinishedNoRun", no_run, "stop_reason finished and attempts 0 (chart.py never run)", False),
        ("PiCorpusFailCallLimit", limit, "stop_reason calls (model-call limit)", False),
    ):
        macros.add(name, str(len(rows)), source + "; " + note)
        if len(rows) >= len(words):
            raise SystemExit(f"{name} {len(rows)} has no word form")
        word = words[len(rows)].capitalize() if starts_sentence else words[len(rows)]
        macros.add(name + "Word", word, source + "; " + note + ", word form")


def _protocol_macros(macros: "_Macros", recorded: dict[str, list[dict]], loaded: dict[str, list[dict]]) -> None:
    """Protocol settings and counts read from their source files, so the paper types none of them."""
    import re

    import yaml

    corpus = [
        line.strip()
        for line in (REPO / "data/corpus54.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if len(corpus) != len(recorded["codestral_1goal"]) or len(corpus) != len(loaded["corpus54/pi"]):
        raise SystemExit(f"corpus size {len(corpus)}")
    macros.add("CorpusSize", str(len(corpus)), "data/corpus54.txt, non-empty lines")

    subset = json.loads((REPO / "data/viseval150/visEval.json").read_text(encoding="utf-8"))
    if len(subset) != len(loaded["viseval150/framework"]) or len(subset) != len(loaded["viseval150/pi"]):
        raise SystemExit(f"subset size {len(subset)}")
    macros.add("VisSubsetSize", str(len(subset)), "data/viseval150/visEval.json, instances")
    charts: dict[str, int] = {}
    for spec in subset.values():
        charts[spec["chart"]] = charts.get(spec["chart"], 0) + 1
    macros.add("VisSubsetChartTypes", str(len(charts)), "viseval150 visEval.json, distinct chart types")
    macros.add("VisSubsetMinPerChart", str(min(charts.values())), "viseval150 visEval.json, smallest chart-type count")
    seed = re.search(r'"--seed", type=int, default=(\d+)', (REPO / "evaluation/tools/select_subset.py").read_text(encoding="utf-8"))
    if not seed:
        raise SystemExit("subset seed not found")
    macros.add("VisSubsetSeed", seed.group(1), "evaluation/tools/select_subset.py, --seed default")

    run_item = (REPO / "evaluation/baseline_pi/run_item.py").read_text(encoding="utf-8")
    for const, name, source in (
        ("MAX_CHART_EXEC", "PiMaxChartExec", "chart.py executions"),
        ("WALL_S", "PiWallSeconds", "agent wall seconds"),
        ("MAX_CALLS", "PiMaxCalls", "model calls"),
    ):
        found = re.search(rf"^{const} = (\d+)$", run_item, re.M)
        if not found:
            raise SystemExit(f"{const} not found")
        macros.add(name, found.group(1), f"evaluation/baseline_pi/run_item.py, {const} ({source})")
    pi_cfg = yaml.safe_load((REPO / "evaluation/config/baseline_pi.yaml").read_text(encoding="utf-8"))
    macros.add("PiMaxTokens", _int(pi_cfg["max_tokens"]), "evaluation/config/baseline_pi.yaml, max_tokens")
    macros.add("PiProviderRetries", str(pi_cfg["provider_retries"]), "evaluation/config/baseline_pi.yaml, provider_retries")
    config = yaml.safe_load((REPO / "backend/config.yaml").read_text(encoding="utf-8"))
    macros.add(
        "FrameworkCodegenMaxTokens",
        _int(config["pipeline"]["codegen"]["max_output_tokens"]),
        "backend/config.yaml, pipeline.codegen.max_output_tokens",
    )
    pi_cfg = yaml.safe_load((REPO / "evaluation/config/baseline_pi.yaml").read_text())
    macros.add("PiVersion", str(pi_cfg["version"]), "evaluation/config/baseline_pi.yaml, version")

    stems = {"codestral_1goal": "CorpusFrameworkCodestral", "claude_1goal": "CorpusFrameworkClaudeOne", "claude_5goals": "CorpusFrameworkClaudeFive"}
    for batch_id, stem in stems.items():
        rows = recorded[batch_id]
        status = {
            "Success": sum(1 for row in rows if row["codegen_status"] == "success"),
            "ScaffoldShipped": sum(1 for row in rows if row["codegen_status"] == "fallback_success"),
            "Failure": sum(1 for row in rows if row["codegen_status"] == "failure"),
            "RunFailed": sum(1 for row in rows if row["status"] == "failed"),
        }
        if sum(status.values()) != len(rows):
            raise SystemExit(f"{batch_id} status {status}")
        for name, count in status.items():
            macros.add(stem + name, str(count), f"recorded CSV {batch_id}, codegen_status or run status")
    five = [json.loads(line) for line in FIVE_GOAL_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(five) != len(recorded["claude_5goals"]):
        raise SystemExit(f"five-goal JSONL {len(five)}")
    with_goal = sum(1 for row in five if row.get("intent") == "dataset_with_goal")
    explore = sum(1 for row in five if row.get("intent") == "dataset_explore")
    if with_goal + explore != len(five):
        raise SystemExit("five-goal intents")
    macros.add("CorpusFrameworkClaudeFiveWithGoal", _frac(with_goal, len(five)), "five-goal batch JSONL, intent dataset_with_goal")
    macros.add("CorpusFrameworkClaudeFiveExplore", str(explore), "five-goal batch JSONL, intent dataset_explore")


def _diagnosis_sums(macros: "_Macros", classes: dict[tuple[str, str], int]) -> None:
    """Group the automatic diagnosis classes used in the failure analysis."""
    groups = {
        "ParsingSum": ("a", "check:deconstruction", "d"),
        "DataSum": ("check:data check", "check:chart type check,data check"),
    }
    for system, side in (("framework", "Framework"), ("pi", "Pi")):
        for name, keys in groups.items():
            macros.add(f"Diag{side}{name}", str(sum(classes.get((system, key), 0) for key in keys)), f"facts.json classes {', '.join(keys)} summed")
        total = sum(count for (owner, _clazz), count in classes.items() if owner == system)
        macros.add(f"Diag{side}Total", str(total), "facts.json, charts with legality or validity false")


def write_latex(recorded: dict[str, list[dict]], loaded: dict[str, list[dict]]) -> None:
    macros = _Macros()
    pi_corpus = loaded["corpus54/pi"]
    framework = loaded["viseval150/framework"]
    pi_vis = loaded["viseval150/pi"]
    paired = json.loads((REPO / "results/analysis/paired_runs.json").read_text(encoding="utf-8"))
    rescore = json.loads((REPO / "results/analysis/viseval_rescore.json").read_text(encoding="utf-8"))

    versions = {row["model_version"] for rows in loaded.values() for row in rows}
    models = {row["model"] for rows in loaded.values() for row in rows}
    if versions != {"codestral-2508"} or models != {"codestral-latest"}:
        raise SystemExit(f"model mix {models} {versions}")
    macros.add("ModelAlias", "codestral-latest", "paired records, field model")
    macros.add("ModelVersion", "codestral-2508", "paired records, field model_version")
    off = paired["framework_agents"]["not_codestral"]
    macros.add("FrameworkAgentsOffModel", str(len(off)), "results/analysis/paired_runs.json, framework_agents.not_codestral")

    corpus_rows = []
    for batch_id, title, _system in RECORDED_BATCHES:
        rows = recorded[batch_id]
        raw, excluded = _nsr(rows, batch_id)
        stem = {"codestral_1goal": "CorpusNSRCodestral", "claude_1goal": "CorpusNSRClaudeOne", "claude_5goals": "CorpusNSRClaudeFive"}[batch_id]
        macros.rate(stem, raw[0], raw[1], f"recorded CSV {batch_id}, ver_ship_fail")
        macros.rate(stem + "NoAPI", excluded[0], excluded[1], f"recorded CSV {batch_id}, cause is not API error")
        without = [row for row in rows if not _js(batch_id, row)]
        js_bad = sum(1 for row in without if _truthy(row["ver_ship_fail"]))
        macros.rate(stem + "NoJS", js_bad, len(without), f"recorded CSV {batch_id}, JavaScript item dropped when present")
        paper_title = {
            "codestral_1goal": "Framework, Codestral, one goal",
            "claude_1goal": "Framework, Claude, one goal",
            "claude_5goals": "Framework, Claude, five goals",
        }[batch_id]
        corpus_rows.append((paper_title, stem))
    pi_bad = sum(1 for row in pi_corpus if not row["shippable"])
    pi_kept = [row for row in pi_corpus if not _infra(row)]
    pi_kept_bad = sum(1 for row in pi_kept if not row["shippable"])
    pi_no_js = [row for row in pi_corpus if row["item_id"] != "us-employment.csv"]
    pi_js_bad = sum(1 for row in pi_no_js if not row["shippable"])
    macros.rate("CorpusNSRPiCodestral", pi_bad, len(pi_corpus), "corpus54/pi records, shippable is false")
    macros.rate("CorpusNSRPiCodestralNoAPI", pi_kept_bad, len(pi_kept), "corpus54/pi records, infrastructure failures dropped")
    macros.rate("CorpusNSRPiCodestralNoJS", pi_js_bad, len(pi_no_js), "corpus54/pi records, item_id us-employment.csv dropped")
    macros.add("CorpusShipPiCodestral", _frac(len(pi_corpus) - pi_bad, len(pi_corpus)), "complement of CorpusNSRPiCodestral")
    shipped = next(row for row in pi_corpus if row["item_id"] == "us-employment.csv")
    if shipped["shippable"] is not True:
        raise SystemExit("us-employment.csv did not ship")
    macros.add("JsItemShipped", "yes", "corpus54/pi record us-employment.csv, shippable")
    corpus_rows.append(("Baseline, Codestral, one goal", "CorpusNSRPiCodestral"))

    def vis_block(stem: str, records: list[dict], subset: str, source: str) -> None:
        counts = _vis_counts(records)[subset]
        for field, name in (("validity", "Validity"), ("legality", "Legality"), ("layout", "Layout")):
            cell = counts[field]
            base = f"{stem}{name}"
            macros.rate(base, cell["true"], cell["n"], source + f", vis_eval.{field} is true")
            macros.add(base + "False", str(cell["false"]), source + f", vis_eval.{field} is false")
            macros.add(base + "Null", str(cell["null"]), source + f", vis_eval.{field} is null")

    vis_block("Vis", framework, "all", "viseval150/framework records")
    vis_block("VisPi", pi_vis, "all", "viseval150/pi records")
    vis_block("VisNoMpl", framework, "matplotlib", "viseval150/framework records, matplotlib or seaborn")
    vis_block("VisPiNoMpl", pi_vis, "matplotlib", "viseval150/pi records, matplotlib or seaborn")
    fw_counts = _vis_counts(framework)
    pi_counts = _vis_counts(pi_vis)
    macros.add("NonMatplotlibFramework", str(fw_counts["non_matplotlib"]), "viseval150/framework records, library is not matplotlib or seaborn")
    macros.add("NonMatplotlibPi", str(pi_counts["non_matplotlib"]), "viseval150/pi records, library is not matplotlib or seaborn")
    macros.add(
        "VisScaffoldFramework",
        _frac(fw_counts["scaffold"], len(framework)),
        "viseval150/framework records, scaffold true",
    )
    macros.add(
        "VisScaffoldPi",
        _frac(pi_counts["scaffold"], len(pi_vis)),
        "viseval150/pi records, scaffold true",
    )
    plotly = sum(1 for row in framework if row.get("library") == "plotly")
    if plotly != fw_counts["non_matplotlib"]:
        raise SystemExit(f"plotly {plotly} vs non-matplotlib {fw_counts['non_matplotlib']}")
    macros.add("PlotlyFramework", str(plotly), "viseval150/framework records, library plotly")
    for system, records, stem in (("framework", framework, "VisClassD"), ("pi", pi_vis, "VisPiClassD")):
        legal, layout = _sensitivity_row("", records, system)[1:]
        # _sensitivity_row returns formatted strings. Recompute the counts.
        decorated = _class_d(system)
        legal_n = sum(1 for row in records if _legal(row, decorated))
        layout_n = sum(1 for row in records if (row.get("vis_eval") or {}).get("layout") is True)
        macros.rate(stem + "Legality", legal_n, len(records), f"viseval150/{system} records plus facts.json legality_flipped")
        macros.rate(stem + "Layout", layout_n, len(records), f"viseval150/{system} records, vis_eval.layout is true; class d not rerun")
        del legal, layout
    fw_valid = fw_counts["all"]["validity"]["true"]
    fw_illegal = fw_counts["all"]["legality"]["false"]
    pi_valid = pi_counts["all"]["validity"]["true"]
    pi_illegal = pi_counts["all"]["legality"]["false"]
    macros.add("IllegalAmongValidFramework", _frac(fw_illegal, fw_valid), "viseval150/framework, legality false over validity true")
    macros.add("IllegalAmongValidPi", _frac(pi_illegal, pi_valid), "viseval150/pi, legality false over validity true")
    pairs = _legality_pairs(framework, pi_vis)
    discordant_fw = sum(1 for fw, other in pairs if fw is True and other is False)
    discordant_pi = sum(1 for fw, other in pairs if fw is False and other is True)
    macros.add("McNemarDiscordantFw", str(discordant_fw), "paired VisEval legality, framework true and Pi not true")
    macros.add("McNemarDiscordantPi", str(discordant_pi), "paired VisEval legality, Pi true and framework not true")
    macros.add("McNemarP", f"{mcnemar(discordant_fw, discordant_pi):.2f}", "exact two-sided McNemar on the discordant counts")
    macros.add("McNemarN", str(len(pairs)), "paired VisEval item ids")
    fw_d = _class_d("framework")
    pi_d = _class_d("pi")
    class_d_pairs = _paired(framework, pi_vis, fw_d, pi_d)
    class_d_fw = sum(1 for fw, other in class_d_pairs if fw and not other)
    class_d_pi = sum(1 for fw, other in class_d_pairs if other and not fw)
    macros.add("McNemarClassDDiscordantFw", str(class_d_fw), "paired VisEval class-d legality, framework legal and Pi not")
    macros.add("McNemarClassDDiscordantPi", str(class_d_pi), "paired VisEval class-d legality, Pi legal and framework not")
    macros.add("McNemarClassDP", f"{mcnemar(class_d_fw, class_d_pi):.2f}", "exact two-sided McNemar on the class-d discordant counts")
    macros.add("McNemarClassDN", str(len(class_d_pairs)), "paired VisEval item ids, class-d legality")
    macros.add("RescoreCachesDeleted", str(rescore["deleted_caches"]), "results/analysis/viseval_rescore.json, deleted_caches")
    macros.add("RescoreDifferences", str(len(rescore["differences"])), "results/analysis/viseval_rescore.json, differences")

    def attempts(rows: list[dict]) -> list[float]:
        return [float(row["attempts"]) for row in rows if row.get("attempts") is not None]

    def walls(rows: list[dict]) -> list[float]:
        return [float(row["wall_seconds"]) for row in rows if row.get("wall_seconds") is not None]

    batches = (
        ("Framework", framework, None),
        ("PiVisEval", pi_vis, "viseval150"),
        ("PiCorpus", pi_corpus, "corpus54"),
    )
    for stem, rows, experiment in batches:
        values = attempts(rows)
        for field in ("mean", "median", "max"):
            macros.add(f"Exec{field.title()}{stem}", _stat(values, field), f"records, attempts, {field}")
        first = sum(1 for row in rows if _first_pass(row))
        macros.add(f"FirstPass{stem}", _frac(first, len(rows)), "records, shippable and attempts == 1")
        if experiment:
            failed = [_pi_failed_before(experiment, row["item_id"]) for row in rows]
            for field in ("mean", "median", "max"):
                macros.add(f"FailedExec{field.title()}{stem}", _stat(failed, field), "Pi events.jsonl, failed chart.py runs before the last")
            zero = sum(1 for value in failed if value == 0)
            macros.add(f"FailedExecZero{stem}", _frac(zero, len(rows)), "Pi events.jsonl, items with zero failed chart.py runs before the last")
        else:
            regen = [float(row["regenerations"]) for row in rows if row.get("regenerations") is not None]
            for field in ("mean", "median", "max"):
                macros.add(f"Regen{field.title()}{stem}", _stat(regen, field), f"viseval150/framework records, regenerations, {field}")
            round_counts: dict[int, int] = {}
            round_two: list[str] = []
            for row in rows:
                rnd = row.get("reliability_round")
                if rnd is None:
                    raise SystemExit(f"missing reliability round {row.get('item_id')}")
                rnd = int(rnd)
                round_counts[rnd] = round_counts.get(rnd, 0) + 1
                if rnd == 2:
                    round_two.append(row["item_id"])
            if set(round_counts) != {1, 2}:
                raise SystemExit(f"reliability rounds {round_counts}")
            macros.add(
                "ReliabilityRoundsFramework",
                _dist([row.get("reliability_round") for row in rows]),
                "viseval150/framework records, reliability_round",
            )
            macros.add("ReliabilityRoundOneFramework", _frac(round_counts[1], len(rows)), "viseval150/framework records, reliability_round 1")
            macros.add("ReliabilityRoundTwoFramework", _frac(round_counts[2], len(rows)), "viseval150/framework records, reliability_round 2")
            if len(round_two) != 1:
                raise SystemExit(f"round 2 items {round_two}")
            macros.add("ReliabilityRoundTwoItem", round_two[0], "viseval150/framework records, the item whose reliability_round is 2")
            round_two_row = next(row for row in rows if row["item_id"] == round_two[0])
            if round_two_row.get("shippable") is True:
                shipped = "shipped"
            elif round_two_row.get("shippable") is False:
                shipped = "did not ship"
            else:
                raise SystemExit(f"round 2 shippable {round_two_row.get('shippable')}")
            macros.add("ReliabilityRoundTwoShipped", shipped, "viseval150/framework records, shippable on the round-2 item")
        for field in ("mean", "median", "max"):
            macros.add(f"Wall{field.title()}{stem}", _stat(walls(rows), field, digits=1), f"records, wall_seconds, {field}")
        listed = [_chart_cost(row, False) for row in rows]
        billed = [float(row["billed_cost"]) for row in rows]
        uncached = [_chart_cost(row, True) for row in rows]
        cache = sum(int(row["tokens"]["chart"]["cache_read"]) + int(row["tokens"]["run_summary"]["cache_read"]) for row in rows)
        macros.add(f"ListCost{stem}", _money(sum(listed)), "chart tokens priced with prices.yaml input and cache_read rates")
        macros.add(f"ListCostPerItem{stem}", _money(statistics.fmean(listed), 3), "mean per item of the chart list price")
        macros.add(f"BilledCost{stem}", _money(sum(billed)), "records, billed_cost")
        macros.add(f"BilledCostPerItem{stem}", _money(statistics.fmean(billed), 3), "mean per item of billed_cost")
        macros.add(f"UncachedCost{stem}", _money(sum(uncached)), "chart tokens, cache_read priced at the input rate")
        macros.add(f"UncachedCostPerItem{stem}", _money(statistics.fmean(uncached), 3), "mean per item of the uncached-equivalent chart cost")
        macros.add(f"CacheRead{stem}", _int(cache), "records, tokens.chart.cache_read plus tokens.run_summary.cache_read")

    macros.add("PaceWaitSeconds", f"{paired['pace_wait_seconds']:.1f}", "results/analysis/paired_runs.json, pace_wait_seconds")
    macros.add("PaceRequests", _int(paired["pace_requests"]), "results/analysis/paired_runs.json, pace_requests")
    infra = sum(1 for rows in loaded.values() for row in rows if _infra(row))
    macros.add("InfraFailures", str(infra), "paired records, provider or transport failure")
    listed_all = sum(_chart_cost(row, False) for rows in loaded.values() for row in rows)
    billed_all = sum(float(row["billed_cost"]) for rows in loaded.values() for row in rows)
    record_list = sum(float(row["list_price_cost"]) for rows in loaded.values() for row in rows)
    macros.add("ListCostPairedBatches", _money(listed_all), "sum of chart list prices, three paired batches")
    macros.add("ListPriceRecordPairedBatches", _money(record_list), "sum of records list_price_cost, including run_summary")
    macros.add("BilledCostPairedBatches", _money(billed_all), "sum of billed_cost, three paired batches")

    recorded_names = {"codestral_1goal": "CorpusFrameworkCodestral", "claude_1goal": "CorpusFrameworkClaudeOne", "claude_5goals": "CorpusFrameworkClaudeFive"}
    for batch_id, _title, _system in RECORDED_BATCHES:
        rows = recorded[batch_id]
        stem = recorded_names[batch_id]
        attempt_values = [float(row["total_attempts"]) for row in rows if row["total_attempts"]]
        regen_values = [float(row["regeneration_count"]) for row in rows if row["regeneration_count"] != ""]
        first = sum(1 for row in rows if _truthy(row["first_pass_success"]))
        scaffold = sum(1 for row in rows if _truthy(row["scaffold"]))
        macros.add(stem + "Rounds", _dist([row["reliability_round"] or None for row in rows]), f"recorded CSV {batch_id}, reliability_round")
        for field in ("mean", "median", "max"):
            macros.add(f"{stem}Attempts{field.title()}", _stat(attempt_values, field), f"recorded CSV {batch_id}, total_attempts, {field}")
            macros.add(f"{stem}Regen{field.title()}", _stat(regen_values, field), f"recorded CSV {batch_id}, regeneration_count, {field}")
        macros.add(stem + "FirstPass", _frac(first, len(rows)), f"recorded CSV {batch_id}, first_pass_success; not the new executions definition")
        macros.add(stem + "Scaffold", _frac(scaffold, len(rows)), f"recorded CSV {batch_id}, scaffold")
        later = [row for row in rows if row["reliability_round"] in {"2", "3"}]
        recovered = [row for row in later if not _truthy(row["ver_ship_fail"])]
        missed = [row for row in later if _truthy(row["ver_ship_fail"])]
        if any(row["dataset"] != "us-10m.json" for row in missed):
            raise SystemExit(f"{batch_id} unrecovered {[row['dataset'] for row in missed]}")
        macros.add(stem + "Later", str(len(later)), f"recorded CSV {batch_id}, reliability_round 2 or 3")
        macros.add(stem + "Recovered", str(len(recovered)), f"recorded CSV {batch_id}, round 2 or 3 and ver_ship_fail false")
    hard = [row for row in recorded["codestral_1goal"] if _truthy(row["ver_ship_fail"])]
    claude_hard = [
        row for row in recorded["claude_5goals"]
        if _truthy(row["ver_ship_fail"]) and row["dataset"] == "us-10m.json" and not _api_error(row)
    ]
    if [row["dataset"] for row in hard] != ["us-10m.json"] or len(claude_hard) != 2:
        raise SystemExit(f"hard input {[row['dataset'] for row in hard]} claude {len(claude_hard)}")
    by_goal = {row["goal_index"]: row for row in claude_hard}
    goal0, goal2 = by_goal["0"], by_goal["2"]
    if goal0["reliability_round"] != "2" or "boost_retries_fence" not in goal0["strategies"]:
        raise SystemExit(f"claude goal 0 did not reach a later round {goal0['reliability_round']} {goal0['strategies']}")
    # Round 1 then final_fallback_failed is the loop's budget break. Five attempts is under the attempt cap.
    if goal2["reliability_round"] != "1" or goal2["strategies"] != "standard;final_fallback_failed" or int(goal2["total_attempts"]) >= 24:
        raise SystemExit(f"claude goal 2 stop {goal2['reliability_round']} {goal2['strategies']} {goal2['total_attempts']}")
    macros.add("HardInputFile", "us-10m.json", "recorded CSV codestral_1goal, the non-shippable file; claude_5goals has two code failures on it")

    classes = _diagnosis_classes()
    class_names = {
        "a": "A",
        "d": "D",
        "syntax": "Syntax",
        "invalid": "Invalid",
        "check:chart type check": "ChartType",
        "check:chart type check,data check": "ChartTypeData",
        "check:chart type check,order check": "ChartTypeOrder",
        "check:data check": "Data",
        "check:deconstruction": "Deconstruction",
        "check:order check": "Order",
    }
    for (system, clazz), count in sorted(classes.items()):
        side = "Framework" if system == "framework" else "Pi"
        macros.add(f"Diag{side}{class_names[clazz]}", str(count), "facts.json recomputed: non-matplotlib is a, validity false on matplotlib is invalid")
    macros.add("DiagCharts", str(sum(classes.values())), "facts.json rows with record legality false or validity false")
    chart_type_keys = (
        "check:chart type check",
        "check:chart type check,data check",
        "check:chart type check,order check",
    )
    order_keys = (
        "check:order check",
        "check:chart type check,order check",
    )

    def _class_sum(system: str, keys: tuple[str, ...]) -> int:
        return sum(classes[(system, key)] for key in keys)

    macros.add("DiagFrameworkChartTypeSum", str(_class_sum("framework", chart_type_keys)), "facts.json, three chart-type rows summed")
    macros.add("DiagPiChartTypeSum", str(_class_sum("pi", chart_type_keys)), "facts.json, three chart-type rows summed")
    macros.add("DiagFrameworkOrderSum", str(_class_sum("framework", order_keys)), "facts.json, order plus chart-type-and-order")
    macros.add("DiagPiOrderSum", str(_class_sum("pi", order_keys)), "facts.json, order plus chart-type-and-order")
    _diagnosis_sums(macros, classes)
    _protocol_macros(macros, recorded, loaded)
    _lida_reengineered_macros(macros)
    _corpus_kind_macros(macros, recorded)
    _model_call_macros(macros, loaded)
    _pi_corpus_failure_macros(macros, pi_corpus)

    n_discordant, n_empty, proposed = _proposed_counts()
    macros.add("DiscordantItems", str(n_discordant), "discordant_items.csv, row count")
    macros.add("HandLabelEmpty", str(n_empty), "discordant_items.csv, hand_label empty")
    proposed_names = {
        "styling artifact": "ProposedStylingArtifact",
        "changed request": "ProposedChangedRequest",
        "wrong aggregation": "ProposedWrongAggregation",
        "other": "ProposedOther",
        "order ignored": "ProposedOrderIgnored",
        "wrong field": "ProposedWrongField",
    }
    if set(proposed) != set(proposed_names):
        raise SystemExit(f"proposed labels {sorted(proposed)}")
    for label, name in proposed_names.items():
        macros.add(name, str(proposed[label]), "discordant_items.csv, proposed_label; not a confirmed hand label")

    macros.write(PAPER / "numbers.tex")
    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    (PAPER / "tables/corpus.tex").write_text(_corpus_table(corpus_rows), encoding="utf-8")
    (PAPER / "tables/viseval.tex").write_text(_viseval_table(), encoding="utf-8")
    (PAPER / "tables/repair_cost.tex").write_text(_repair_table(), encoding="utf-8")
    (PAPER / "tables/corpus_aaai.tex").write_text(_corpus_table_aaai(corpus_rows), encoding="utf-8")
    (PAPER / "tables/repair_cost_aaai.tex").write_text(_repair_table_aaai(), encoding="utf-8")
    print("wrote numbers.tex tables/corpus.tex tables/viseval.tex tables/repair_cost.tex tables/corpus_aaai.tex tables/repair_cost_aaai.tex")


def _use(name: str) -> str:
    # The empty group ends the control word, so a following normal space is kept ("1/53 (Wilson").
    return "\\" + name + "{}"


def _corpus_table(rows: list[tuple[str, str]]) -> str:
    body = []
    for title, stem in rows:
        body.append(
            f"{title} & {_use(stem)} & {_use(stem + 'CI')} & {_use(stem + 'NoAPI')} & {_use(stem + 'NoAPICI')} \\\\"
        )
    return "\n".join([
        "% Generated by evaluation/analysis/paper_tables.py. Do not edit.",
        "\\begin{center}",
        "\\centering",
        "{\\small",
        "\\setlength{\\tabcolsep}{1mm}",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Batch & Raw & Wilson & No API error & Wilson \\\\",
        "\\midrule",
        *body,
        "\\bottomrule",
        "\\end{tabular}",
        "}",
        "\\captionof{table}{Non-shippable rate. Not a VisEval rate. Wilson columns are 95\\% intervals, in percent. "
        "The like-for-like comparison is the two Codestral rows. "
        "The Claude rows are the framework on a second model, not a comparison with the baseline. "
        "The corpus comparison is unpaired.}",
        "The one JavaScript chart the baseline cannot emit is us-employment.csv, which shipped. "
        f"Dropping it leaves {_use('CorpusNSRCodestralNoJS')} "
        f"(Wilson {_use('CorpusNSRCodestralNoJSCI')}) and {_use('CorpusNSRPiCodestralNoJS')} "
        f"(Wilson {_use('CorpusNSRPiCodestralNoJSCI')}). "
        f"The five-goal JavaScript chart leaves {_use('CorpusNSRClaudeFiveNoJS')} "
        f"(Wilson {_use('CorpusNSRClaudeFiveNoJSCI')}). "
        "The one-goal Claude row has no JavaScript item.",
        "\\label{tab:corpus}",
        "\\end{center}",
        "",
    ])


def _corpus_table_aaai(rows: list[tuple[str, str]]) -> str:
    """One-column AAAI layout of the corpus table: same macros and values as _corpus_table."""
    body = [
        f"{title} & {_use(stem)} & {_use(stem + 'CI')} & {_use(stem + 'NoAPI')} \\\\"
        for title, stem in rows
    ]
    return "\n".join([
        "% Generated by evaluation/analysis/paper_tables.py (AAAI one-column layout). Do not edit.",
        "\\begin{center}",
        "\\centering",
        "{\\small",
        "\\setlength{\\tabcolsep}{1mm}",
        "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{30mm}rrr@{}}",
        "\\toprule",
        "Batch & Raw & Wilson & No API error \\\\",
        "\\midrule",
        *body,
        "\\bottomrule",
        "\\end{tabular}",
        "}",
        "\\captionof{table}{Non-shippable rate on the corpus; not a VisEval rate. Wilson 95\\% intervals in percent. "
        "The like-for-like comparison is the two Codestral rows; the Claude rows are the framework on a second model. The corpus comparison is unpaired. "
        f"Without the one JavaScript item (us-employment.csv, which shipped), the rates are {_use('CorpusNSRCodestralNoJS')} "
        f"for the framework with Codestral and {_use('CorpusNSRPiCodestralNoJS')} for the baseline.}}",
        "\\label{tab:corpus}",
        "\\end{center}",
        "",
    ])


def _repair_table_aaai() -> str:
    """One-column AAAI layout of the repair and cost table: same macros as _repair_table, means only."""
    def row(title: str, stem: str) -> str:
        return " & ".join([
            title, _use("ExecMean" + stem), _use("FirstPass" + stem), _use("UncachedCost" + stem), _use("WallMean" + stem),
        ]) + " \\\\"

    return "\n".join([
        "% Generated by evaluation/analysis/paper_tables.py (AAAI one-column layout). Do not edit.",
        "\\begin{center}",
        "\\centering",
        "{\\small",
        "\\setlength{\\tabcolsep}{1mm}",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Batch & Executions & First pass & Uncached & Wall time (s) \\\\",
        "\\midrule",
        row("Framework", "Framework"),
        row("Pi VisEval", "PiVisEval"),
        row("Pi corpus", "PiCorpus"),
        "\\bottomrule",
        "\\end{tabular}",
        "}",
        "\\captionof{table}{Repair and cost. Executions and wall time are means per item. "
        "First pass means shippable on one execution. Uncached is the batch cost in dollars with cache-read tokens priced at the input rate; "
        f"billed cost was {_use('BilledCostPairedBatches')} dollars on the free tier.}}",
        "\\label{tab:repair}",
        "\\end{center}",
        "",
    ])


def _vis_cells(fw: str, pi: str) -> str:
    return f"& {_use(fw)} & {_use(fw + 'CI')} & {_use(pi)} & {_use(pi + 'CI')} \\\\"


def _viseval_table() -> str:
    return "\n".join([
        "% Generated by evaluation/analysis/paper_tables.py. Do not edit.",
        "\\begin{center}",
        "\\centering",
        "{\\small",
        "\\setlength{\\tabcolsep}{1mm}",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "& \\multicolumn{2}{c}{Framework} & \\multicolumn{2}{c}{Pi} \\\\",
        "Metric & Rate & Wilson & Rate & Wilson \\\\",
        "\\midrule",
        "\\multicolumn{5}{@{}l}{\\textit{Primary}} \\\\",
        "Validity " + _vis_cells("VisValidity", "VisPiValidity"),
        "Legality " + _vis_cells("VisLegality", "VisPiLegality"),
        "Layout " + _vis_cells("VisLayout", "VisPiLayout"),
        "\\midrule",
        f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{Excluding non-Matplotlib output ({_use('NonMatplotlibFramework')}{{}} framework, {_use('NonMatplotlibPi')}{{}} Pi)}}}} \\\\",
        "Validity " + _vis_cells("VisNoMplValidity", "VisPiNoMplValidity"),
        "Legality " + _vis_cells("VisNoMplLegality", "VisPiNoMplLegality"),
        "Layout " + _vis_cells("VisNoMplLayout", "VisPiNoMplLayout"),
        "\\midrule",
        "\\multicolumn{5}{@{}>{\\raggedright\\arraybackslash}p{68mm}@{}}{\\textit{Decoration failures (class d) counted as legal; layout not rescored}} \\\\",
        "Legality " + _vis_cells("VisClassDLegality", "VisPiClassDLegality"),
        "Layout " + _vis_cells("VisClassDLayout", "VisPiClassDLayout"),
        "\\bottomrule",
        "\\end{tabular}",
        "}",
        "\\captionof{table}{VisEval validity, legality, and layout. Wilson columns are 95\\% intervals, in percent. "
        "The middle block drops non-Matplotlib output. "
        "The last block counts decoration failures as legal and does not rerun layout.}",
        "\\label{tab:viseval}",
        "\\end{center}",
        "",
    ])


def _inline(*parts: str) -> str:
    # mean / median / max on one line, so the table fits a single-column page without stacked cells.
    return " / ".join(parts)


def _repair_table() -> str:
    def row(title: str, stem: str, repairs: str) -> str:
        return " & ".join([
            title,
            _inline(_use("ExecMean" + stem), _use("ExecMedian" + stem), _use("ExecMax" + stem)),
            _use("FirstPass" + stem),
            repairs,
            _use("ListCost" + stem),
            _use("UncachedCost" + stem),
            _inline(_use("WallMean" + stem), _use("WallMedian" + stem), _use("WallMax" + stem)),
        ]) + " \\\\"

    return "\n".join([
        "% Generated by evaluation/analysis/paper_tables.py. Do not edit.",
        "\\begin{center}",
        "\\centering",
        "{\\small",
        "\\setlength{\\tabcolsep}{1mm}",
        "\\begin{tabular}{@{}lrrrrrr@{}}",
        "\\toprule",
        "Batch & Executions & First pass & Repairs & List & Uncached & Wall time (s) \\\\",
        "\\midrule",
        row("Framework", "Framework", _use("RegenMeanFramework")),
        row("Pi VisEval", "PiVisEval", _use("FailedExecMeanPiVisEval")),
        row("Pi corpus", "PiCorpus", _use("FailedExecMeanPiCorpus")),
        "\\bottomrule",
        "\\end{tabular}",
        "}",
        "\\captionof{table}{Executions and wall time are mean / median / max. "
        "First pass means shippable on one execution. "
        "Repairs are framework regenerations, or, for the baseline, failed \\texttt{chart.py} runs before the last. "
        "A failed run exited non-zero or printed an error; a warning with exit code 0 is not a failure. "
        f"Items with none: {_use('FailedExecZeroPiVisEval')} on VisEval and {_use('FailedExecZeroPiCorpus')} on the corpus. "
        "List and uncached are batch costs in dollars. Uncached prices cache-read tokens at the input rate. "
        f"Pacing wait {_use('PaceWaitSeconds')}{{}} seconds across {_use('PaceRequests')}{{}} requests is excluded.}}",
        "\\label{tab:repair}",
        "\\end{center}",
        "",
    ])


def main() -> None:
    self_check()
    needed = {
        "corpus54/pi": 54,
        "viseval150/framework": 150,
        "viseval150/pi": 150,
    }
    loaded = {
        "corpus54/pi": _new("corpus54", "pi"),
        "viseval150/framework": _new("viseval150", "framework"),
        "viseval150/pi": _new("viseval150", "pi"),
    }
    short = {key: len(rows) for key, rows in loaded.items() if len(rows) != needed[key]}
    if short:
        raise SystemExit(f"paired incomplete {short}")
    recorded = {bid: _csv(bid) for bid, _title, _system in RECORDED_BATCHES}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "table2.md").write_text(table2(recorded, loaded["corpus54/pi"]), encoding="utf-8")
    (OUT / "viseval.md").write_text(viseval(loaded["viseval150/framework"], loaded["viseval150/pi"]), encoding="utf-8")
    (OUT / "repair.md").write_text(
        repair(recorded, [
            ("Pi corpus Codestral", loaded["corpus54/pi"], "corpus54"),
            ("Framework VisEval Codestral", loaded["viseval150/framework"], None),
            ("Pi VisEval Codestral", loaded["viseval150/pi"], "viseval150"),
        ]),
        encoding="utf-8",
    )
    print("wrote table2.md viseval.md repair.md")
    write_latex(recorded, loaded)


if __name__ == "__main__":
    main()
