#!/usr/bin/env python3
"""VisEval Pi runner. Same viseval150 items as the framework runner. Layout check on, no judge."""

from __future__ import annotations

import json
from pathlib import Path

from pilot_common import finish, library_of, viseval150_items, viseval150_spec, score_vis
from pi_corpus import run_pi_item

EXPERIMENT = "viseval150"


def run_item(item_id: str, out: Path, pacer, isolation) -> dict:
    spec = viseval150_spec(item_id)
    record = run_pi_item(
        item_id,
        Path(spec["tables"][0]),
        "viseval.txt",
        spec["nl_queries"][0],
        out,
        pacer,
        isolation,
        EXPERIMENT,
    )
    code = ""
    chart = out / "work" / "chart.py"
    if chart.is_file():
        code = chart.read_text(encoding="utf-8")
    record["vis_eval"] = score_vis(code, spec, out / "viseval")
    record["library"] = library_of(code)
    record["scaffold"] = False
    return finish(record)


def item_ids(limit: int) -> list[str]:
    return viseval150_items(limit)
