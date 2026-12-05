#!/usr/bin/env python3
"""Write archive/evaluation_notes/docs/PARITY.md from the parity decisions and the paired records. No API calls."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "evaluation/analysis"))
sys.path.insert(0, str(REPO / "evaluation/tools"))

from paper_tables import _chart_cost, _fmt_rate, _new  # noqa: E402

OUT = REPO / "docs/parity.generated.md"


def _load() -> dict[str, list[dict]]:
    return {
        "corpus54": _new("corpus54", "pi"),
        "framework": _new("viseval150", "framework"),
        "pi": _new("viseval150", "pi"),
    }


def _tokens(rows: list[dict]) -> dict[str, int]:
    total = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    for row in rows:
        for side in ("chart", "run_summary"):
            for key in total:
                total[key] += int(row["tokens"][side][key])
    return total


def _money(rows: list[dict], uncached: bool) -> float:
    return sum(_chart_cost(row, uncached) for row in rows)


def _flag(rows: list[dict], field: str) -> int:
    return sum(1 for row in rows if row.get(field))


def main() -> None:
    data = _load()
    all_rows = [row for rows in data.values() for row in rows]
    versions = sorted({row["model_version"] for row in all_rows})
    models = sorted({row["model"] for row in all_rows})
    providers = sorted({row["provider"] for row in all_rows})
    corpus_goals = sum(1 for row in data["corpus54"] if row.get("goal_index") is not None)
    stops = {
        name: dict(Counter(row.get("stop_reason") for row in rows))
        for name, rows in data.items()
    }
    paired = json.loads((REPO / "results/analysis/paired_runs.json").read_text(encoding="utf-8"))
    agents = paired.get("framework_agents") or {}
    fw_tok = _tokens(data["framework"])
    pi_tok = _tokens(data["pi"])
    corpus_tok = _tokens(data["corpus54"])
    us = next(row for row in data["corpus54"] if row["item_id"] == "us-employment.csv")
    corpus_bad = sum(1 for row in data["corpus54"] if not row["shippable"])
    corpus_no_js = [row for row in data["corpus54"] if row["item_id"] != "us-employment.csv"]
    corpus_no_js_bad = sum(1 for row in corpus_no_js if not row["shippable"])
    lines = [
        "# PARITY",
        "",
        "One row per the parity decisions doc dimension. paired figures are computed from the Codestral run records. Settings that the records do not store cite the parity notes or the runner.",
        "",
        "| Dimension | What paired shows | Evidence |",
        "| --- | --- | --- |",
        f"| Model and provider | {', '.join(providers)} / {', '.join(models)}, version {', '.join(versions)}. Framework agents not on Codestral: {len(agents.get('not_codestral') or [])}. | `results/corpus54/pi/`, `results/viseval150/{framework,pi}/`, `results/analysis/paired_runs.json` |",
        "| Temperature | Not stored on the paired records. neither side sends temperature; the captured Codestral request omits it. | `evaluation/PI_FEASIBILITY.md`, the parity decisions doc |",
        f"| Thinking | `thinking_wire` is set on {_flag(all_rows, 'thinking_wire')} of {len(all_rows)} paired records. Codestral has no Claude thinking control. The Claude sensitivity row is a later sensitivity row. | paired records; the parity decisions doc |",
        "| Max output tokens per call | Pi's isolated agent dir sets codestral-latest maxTokens to 16384, the framework's code-generation cap, not above it. | `evaluation/runners/pi_corpus.py`, the parity decisions doc |",
        f"| Per-item budget | Pi caps stay 24 chart.py executions, 180s, and 30 calls (`evaluation/baseline_pi/run_item.py`). paired stop reasons: corpus54 {stops['corpus54']}; VisEval Pi {stops['pi']}; VisEval framework {stops['framework']}. The framework used its own reliability loop. | paired records; the parity decisions doc |",
        "| Request retries on API errors | Pi agent dir: retry.enabled false, provider maxRetries 2. The framework code does not add its own retry loop. | `evaluation/runners/pi_corpus.py`, the parity decisions doc |",
        "| Run-level retries | corpus54 has none. VisEval allows up to 3 on a provider error. Chart failures are recorded. paired infrastructure failures: none (`evaluation/analysis/repair.md`). | the parity decisions doc paired records |",
        f"| Goal information | corpus54 records with a goal index: {corpus_goals} of {len(data['corpus54'])}. Pi corpus54 gets the data file and the explore template, no goal text. VisEval gives both systems the VisEval query plus Use matplotlib. | the parity decisions doc; paired records; `evaluation/tools/pi_templates/` |",
        "| Data access | Each item is one file. Pi's copy is in a fresh work folder. | `evaluation/runners/viseval_pi.py`, `evaluation/runners/viseval_framework.py` |",
        f"| Language and output contract | Pi templates require Python chart.py. Pi cannot emit the two JavaScript charts in the recorded framework runs (Mistral 54x1 us-employment.csv; Claude 54x5 flights-airport.csv goal 4). Pi corpus54 NSR is {_fmt_rate(corpus_bad, len(data['corpus54']))}. Dropping us-employment.csv leaves {_fmt_rate(corpus_no_js_bad, len(corpus_no_js))}. That item's shippable flag is {us['shippable']}. | `evaluation/PI_FEASIBILITY.md`; `evaluation/analysis/table2.md` |",
        f"| Seeing the rendered chart | `image_block` is true on {_flag(all_rows, 'image_block')} records. The pacing proxy counted {paired.get('provider_image_blocks')} provider image blocks. Pi tools are read, bash, edit, write, with images.blockImages true. | paired records; `results/analysis/paired_runs.json`; the parity decisions doc |",
        f"| Installing packages or network use | `flagged_shell` is true on {_flag(all_rows, 'flagged_shell')} records. Pi bash is scanned for pip, uv, conda, curl, wget, and git clone. | paired records; `evaluation/baseline_pi/run_item.py` |",
        "| Python environment | Pi chart runs and the delivery test use the same interpreter as the framework. | the parity decisions doc; `evaluation/PI_FEASIBILITY.md` |",
        "| Final delivery check | Pi is shippable only when chart.py passes the framework execution check and the sandbox keeps a PNG. The preamble imports pyplot, assigns a no-op to close, and then the chart script runs, so a later import of pyplot still sees that no-op. The scored image is the sandbox PNG. | the parity decisions doc; `evaluation/tools/delivery.py` |",
        _cache_row(fw_tok, pi_tok, corpus_tok, data),
        "| System prompt and agent loop | Not matched. Pi keeps its own prompt and loop. | the parity decisions doc |",
        "",
        "## VisEval defects",
        "",
        "VisEval is unmodified. The runner works around the three defects in the parity decisions doc.",
        "",
        "| Defect | Workaround | Where |",
        "| --- | --- | --- |",
        "| A failed generation (`code=None`) is scored as a pass | The scorer receives code that raises when there is no code | `evaluation/runners/score_vis.py` |",
        "| Judge errors are silently scored 0 | The judge is off for these results. No readability column is reported | `evaluation/analysis/viseval.md` |",
        "| `score()` crashes when nothing passes | Validity, legality, and layout are taken from the detail records | `evaluation/runners/score_vis.py` |",
        "",
        "## Delivery preamble",
        "",
        "The delivery preamble in `evaluation/tools/delivery.py` replaces `matplotlib.pyplot.close` with a no-op before the chart script runs. A Codestral script that closed the figure after `savefig` produced a sandbox PNG only with that preamble (recorded size 24405 in the delivery check).",
        "",
        "## Cache split",
        "",
        "Billed cost is the free-plan field on the record and is 0. Uncached-equivalent prices cache-read tokens at the normal input rate. The token column sums chart and run_summary. The price columns use chart tokens only.",
        "",
        _cache_table(data, fw_tok, pi_tok, corpus_tok),
        "",
        "Mistral applies prompt caching automatically, so both systems have cache-read tokens on Codestral and the uncached-equivalent column is higher than the list price. On Anthropic, a cache read happens only when the caller marks the prompt. Pi marks it and the framework does not, which is the split that will show up on the later Claude runs.",
        "",
        "## Goal information on corpus54",
        "",
        "The recorded framework corpus54 row is dataset-explore: the data file and an empty request. Pi corpus54 uses `evaluation/tools/pi_templates/explore.txt` and no goal text. Giving Pi the framework's generated goal would give Pi information the framework never had. E2 is not in paired. On VisEval both systems receive the same VisEval query plus Use matplotlib.",
        "",
        f"Pacing wait is stored separately from wall time. paired proxy wait was {paired.get('pace_wait_seconds')} seconds across {paired.get('pace_requests')} requests (`results/analysis/paired_runs.json`).",
        "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(OUT)


def _cache_row(fw: dict, pi: dict, corpus: dict, data: dict) -> str:
    billed = sum(row["billed_cost"] for rows in data.values() for row in rows)
    return (
        f"| Prompt caching | Mistral caches prompts for both systems without a caller mark. "
        f"Framework cache_read tokens {fw['cache_read']}; "
        f"Pi VisEval {pi['cache_read']}; Pi corpus54 {corpus['cache_read']}. "
        f"cache_write is {fw['cache_write'] + pi['cache_write'] + corpus['cache_write']}. "
        f"On Anthropic, caching happens only when the caller marks it: Pi does, the framework does not. "
        f"That split matters for the later Claude runs. "
        f"Billed ${billed:.6f}. | paired records; `evaluation/config/prices.yaml`; the parity decisions doc |"
    )


def _cache_table(data: dict, fw: dict, pi: dict, corpus: dict) -> str:
    rows = [
        ("Framework VisEval", data["framework"], fw),
        ("Pi VisEval", data["pi"], pi),
        ("Pi corpus", data["corpus54"], corpus),
    ]
    lines = [
        "| Batch | cache_read tokens | Chart list price | Billed | Uncached-equivalent |",
        "| --- | --- | --- | --- | --- |",
    ]
    for title, records, tokens in rows:
        billed = sum(row["billed_cost"] for row in records)
        lines.append(
            f"| {title} | {tokens['cache_read']} | ${_money(records, False):.6f} | ${billed:.6f} | ${_money(records, True):.6f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
