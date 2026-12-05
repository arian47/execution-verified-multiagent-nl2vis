#!/usr/bin/env python3
"""Shared record, price, and evaluation-model routing for the paired-batch runners."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "evaluation/tools"))

from paths import repo_root  # noqa: E402

import yaml  # noqa: E402
from batch import QuotaStop, code_version  # noqa: E402

REPO = repo_root()
TOOLS = REPO / "evaluation/tools"
PRICES = yaml.safe_load((REPO / "evaluation/config/prices.yaml").read_text())["codestral-latest"]
PROVIDER = yaml.safe_load((REPO / "evaluation/config/providers.yaml").read_text())["mistral"]
DATA = REPO / "data/vega_datasets"
CORPUS = REPO / "data/corpus54.txt"
VISEVAL150 = REPO / "data/viseval150"
ZERO = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
_SECRET = re.compile(r"(sk-[A-Za-z0-9_\-]{8,}|[A-Za-z0-9]{20,})")


def load_env() -> None:
    from dotenv import dotenv_values

    for path in (REPO / ".env", REPO / "backend/.env"):
        if not path.is_file():
            continue
        for key, value in dotenv_values(path).items():
            if value and key not in os.environ:
                os.environ[key] = value


def redact(text: str) -> str:
    return _SECRET.sub("[redacted]", text or "")[:500]


def is_quota(text: str) -> bool:
    low = (text or "").lower()
    needles = ("rate limit", "rate_limit", "too many requests", "quota", "insufficient", "credit balance", "billing")
    return "429" in low or any(needle in low for needle in needles)


def is_server(text: str) -> bool:
    low = (text or "").lower()
    needles = ("overload", "529", "503", "502", "500", "timeout", "timed out", "connection", "unavailable")
    return any(needle in low for needle in needles)


def list_price(tokens: dict) -> float:
    """input is non-cached. cache_read uses the cached-input rate. cache_write has no listed rate."""
    total = 0.0
    for side in ("chart", "run_summary"):
        block = tokens[side]
        total += block["input"] * PRICES["input"]
        total += block["cache_read"] * PRICES["cache_read"]
        total += block["output"] * PRICES["output"]
        if block["cache_write"]:
            raise RuntimeError("cache_write tokens have no price in prices.yaml")
    return total / 1_000_000


def model_version(seen: list[str]) -> str:
    for name in seen:
        if name and name != "codestral-latest":
            return name
    return str(PROVIDER["model_version"])


def library_of(code: str) -> str:
    low = (code or "").lower()
    found = []
    if "seaborn" in low or "sns." in low:
        found.append("seaborn")
    if "matplotlib" in low or "pyplot" in low:
        found.append("matplotlib")
    if "plotly" in low:
        found.append("plotly")
    return "+".join(found) if found else ("none" if not code.strip() else "other")


def empty_record(experiment: str, system: str, item_id: str) -> dict:
    version = code_version()
    return {
        "experiment": experiment,
        "system": system,
        "provider": "mistral",
        "model": "codestral-latest",
        "model_version": str(PROVIDER["model_version"]),
        "plan": "free",
        "billed_cost": float(PROVIDER["billed_cost"]),
        "item_id": item_id,
        "goal_index": None,
        "git_head": version["git_head"],
        "backend_diff_empty": version["backend_diff_empty"],
        "shippable": None,
        "vis_eval": None,
        "failure_cause": None,
        "reliability_round": None,
        "attempts": None,
        "regenerations": None,
        "first_pass": None,
        "scaffold": None,
        "library": None,
        "wall_seconds": 0.0,
        "rate_limit_wait_seconds": 0.0,
        "tokens": {"chart": dict(ZERO), "run_summary": dict(ZERO)},
        "list_price_cost": 0.0,
        "image_block": False,
        "flagged_shell": False,
        "thinking_wire": None,
        "stop_reason": None,
        "capture_redo": None,
    }


def finish(record: dict) -> dict:
    record["list_price_cost"] = list_price(record["tokens"])
    return record


def corpus_items(limit: int | None = None) -> list[str]:
    names = [
        line.strip()
        for line in CORPUS.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    return names if limit is None else names[:limit]


def viseval150_items(limit: int | None = None) -> list[str]:
    chosen = json.loads((VISEVAL150 / "visEval.json").read_text(encoding="utf-8"))

    def key(item_id: str):
        return (int(item_id.split("@")[0]), item_id)

    names = sorted(chosen, key=key)
    return names if limit is None else names[:limit]


def viseval150_spec(item_id: str) -> dict:
    spec = dict(json.loads((VISEVAL150 / "visEval.json").read_text(encoding="utf-8"))[item_id])
    spec["id"] = item_id
    db = spec["db_id"]
    words = spec["vis_query"]["VQL"].lower().split()
    tables = json.loads((VISEVAL150 / "databases/db_tables.json").read_text(encoding="utf-8"))
    spec["tables"] = [
        str(VISEVAL150 / "databases" / db / f"{name}.csv")
        for name in tables[db]
        if name.lower() in words
    ]
    return spec


def apply_evaluation_routing() -> None:
    """Set in-memory llm_routing from evaluation/config/providers.yaml. Does not write config.yaml.

    Paired Codestral batches use mistral / codestral-latest (version codestral-2508 in providers.yaml).
    Per-agent model overrides are cleared so every agent follows the batch default.
    """
    from agentic.core.config import cache

    routing = cache.load_config()["llm_routing"]
    routing["default_provider"] = str(PROVIDER.get("default_provider") or "mistral")
    routing["default_model"] = str(PROVIDER.get("model_alias") or PROVIDER.get("default_model") or "codestral-latest")
    routing["agents"] = {}


def raise_quota(text: str) -> None:
    if is_quota(text):
        raise QuotaStop(redact(text))


def score_vis(code: str, spec: dict, logs: Path) -> dict:
    """Layout check on, no judge. The VisEval environment has Cairo and Selenium."""
    import shutil
    import subprocess

    venv = REPO / "third_party/viseval/.venv/bin/python"
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    # Homebrew cairo is often outside the default dyld search path on macOS.
    if sys.platform == "darwin":
        lib_dirs = []
        brew = shutil.which("brew")
        if brew:
            try:
                prefix = subprocess.check_output([brew, "--prefix"], text=True).strip()
                lib_dirs.append(str(Path(prefix) / "lib"))
            except subprocess.CalledProcessError:
                pass
        for candidate in ("/opt/homebrew/lib", "/usr/local/lib"):
            if candidate not in lib_dirs:
                lib_dirs.append(candidate)
        existing = env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
        parts = [p for p in lib_dirs if Path(p).is_dir()]
        if existing:
            parts.append(existing)
        if parts:
            env["DYLD_FALLBACK_LIBRARY_PATH"] = ":".join(parts)
    proc = subprocess.run(
        [str(venv), str(Path(__file__).resolve().parent / "score_vis.py")],
        input=json.dumps({"code": code, "spec": spec, "logs": str(logs)}),
        text=True,
        capture_output=True,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(redact(proc.stderr[-2000:] or proc.stdout[-2000:]))
    return json.loads(proc.stdout)
