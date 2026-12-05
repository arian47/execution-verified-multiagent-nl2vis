#!/usr/bin/env python3
"""Validate one run record. No other behavior."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schema" / "run_record.json"


def _type_ok(value, spec) -> bool:
    kinds = spec if isinstance(spec, list) else [spec]
    checks = {
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "object": lambda v: isinstance(v, dict),
        "null": lambda v: v is None,
    }
    return any(checks[k](value) for k in kinds)


def validate(record: dict) -> list[str]:
    """Return a list of errors. Empty means the record is valid."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    errors: list[str] = []
    if not isinstance(record, dict):
        return ["record is not an object"]
    for key in schema["required"]:
        if key not in record:
            errors.append(f"missing {key}")
    extra = set(record) - set(schema["properties"])
    for key in sorted(extra):
        errors.append(f"unknown {key}")
    for key, spec in schema["properties"].items():
        if key not in record:
            continue
        value = record[key]
        if key in ("vis_eval", "tokens"):
            continue
        if not _type_ok(value, spec["type"]):
            errors.append(f"bad type {key}")
        if spec["type"] == "string" and "minLength" in spec and not value:
            errors.append(f"empty {key}")
    vis = record.get("vis_eval")
    if "vis_eval" in record and vis is not None:
        if not isinstance(vis, dict):
            errors.append("bad type vis_eval")
        else:
            for part in ("validity", "legality", "layout"):
                if part not in vis or not _type_ok(vis[part], ["boolean", "null"]):
                    errors.append(f"bad vis_eval.{part}")
    tokens = record.get("tokens")
    if isinstance(tokens, dict):
        for side in ("chart", "run_summary"):
            block = tokens.get(side)
            if not isinstance(block, dict):
                errors.append(f"bad tokens.{side}")
                continue
            for part in ("input", "output", "cache_read", "cache_write"):
                if part not in block or not _type_ok(block[part], "integer"):
                    errors.append(f"bad tokens.{side}.{part}")
    elif "tokens" in record:
        errors.append("bad type tokens")
    scored = isinstance(record.get("shippable"), bool)
    if isinstance(vis, dict):
        scored = scored or all(isinstance(vis.get(p), bool) for p in ("validity", "legality", "layout"))
    if "shippable" in record and "vis_eval" in record and not scored:
        errors.append("need shippable or vis_eval rates")
    return errors


def main() -> None:
    record = json.loads(sys.stdin.read())
    errors = validate(record)
    if errors:
        print("\n".join(errors))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
