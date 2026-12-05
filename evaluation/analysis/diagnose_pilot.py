#!/usr/bin/env python3
"""Offline VisEval legality diagnosis. No API calls. Does not change runners."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "evaluation/runners"))
sys.path.insert(0, str(REPO / "third_party/viseval"))
sys.path.insert(0, str(REPO / "evaluation/tools"))

from execute_vis import EPILOGUE, PREAMBLE, execute  # noqa: E402
from pilot_common import viseval150_items, viseval150_spec  # noqa: E402
from viseval.evaluate import Evaluator  # noqa: E402

RECORDS_FW = REPO / "results/viseval150/framework"
RECORDS_PI = REPO / "results/viseval150/pi"
FW = REPO / "archive/runs/viseval150_work/framework/codestral-latest"
PI = REPO / "archive/runs/viseval150_work/pi/codestral-latest"
OUT = REPO / "results/analysis/pilot_diagnosis"
DROP_KW = {
    "autopct", "explode", "colors", "color", "palette", "edgecolor", "facecolor",
    "linewidth", "alpha", "marker", "markerfacecolor", "markeredgecolor", "markersize",
    "fontsize", "fontname", "fontweight", "startangle", "wedgeprops", "pad", "labelpad",
    "width",
}
DROP_CALLS = {
    "title", "set_title", "suptitle", "grid", "annotate", "text", "bar_label",
    "set_facecolor", "update_layout", "update_traces",
}


def _load_extract():
    path = REPO / "backend/pipeline_runs/summary.py"
    spec = importlib.util.spec_from_file_location("pipeline_summary_extract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._extract_candidate_code


_extract_candidate_code = _load_extract()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def latest_doc(item: str) -> tuple[int, dict]:
    found = []
    for path in (FW / "delivery/pipeline_runs").glob(f"viseval150-{item}-*/*.json"):
        stamp = int(path.parent.name.rsplit("-", 1)[-1])
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("status") == "complete":
            found.append((stamp, doc))
    return max(found)


def thought_segments(doc: dict) -> list[tuple[str, str]]:
    segments = []
    current = None
    buf: list[str] = []

    def flush():
        if current and buf:
            segments.append((current, "".join(buf)))

    for event in doc.get("events") or []:
        if event.get("kind") == "status":
            flush()
            buf = []
            current = event.get("agent")
        elif event.get("kind") == "thought" and event.get("chunk"):
            buf.append(event["chunk"])
    flush()
    return segments


def json_blocks(text: str) -> list[dict]:
    rows = []
    for part in text.split("```"):
        body = part.strip()
        if body.startswith("json"):
            body = body[4:].strip()
        if not body.startswith("{"):
            continue
        try:
            rows.append(json.loads(body))
        except json.JSONDecodeError:
            continue
    return rows


def code_strings(obj, found=None) -> list[str]:
    found = found if found is not None else []
    if isinstance(obj, str) and "import " in obj and len(obj) > 40:
        found.append(obj)
    elif isinstance(obj, dict):
        for value in obj.values():
            code_strings(value, found)
    elif isinstance(obj, list):
        for value in obj:
            code_strings(value, found)
    return found


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return ""


class _Strip(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        node.keywords = [kw for kw in node.keywords if kw.arg not in DROP_KW]
        return node

    def visit_Expr(self, node):
        self.generic_visit(node)
        call = node.value
        if isinstance(call, ast.Call) and _call_name(call.func) in DROP_CALLS:
            return None
        return node


def strip_decor(code: str) -> str:
    tree = ast.parse(code)
    tree = _Strip().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def figure_info(code: str, table: Path) -> dict:
    """Same preamble as execute(); record every matplotlib figure before the last-one save."""
    probe = """\
import json as _json
_nums = list(plt.get_fignums())
_rows = []
for _n in _nums:
    _fig = plt.figure(_n)
    _axes = []
    for _ax in _fig.axes:
        _axes.append({"title": _ax.get_title(), "xlabel": _ax.get_xlabel(), "ylabel": _ax.get_ylabel()})
    _rows.append({"num": int(_n), "n_axes": len(_fig.axes), "axes": _axes})
open("_figs.json", "w", encoding="utf-8").write(_json.dumps({"count": len(_nums), "saved_num": int(_nums[-1]) if _nums else None, "figs": _rows}))
"""
    tmp = Path(tempfile.mkdtemp(prefix="fig-probe-"))
    try:
        (tmp / table.name).write_bytes(table.read_bytes())
        script = tmp / "_chart.py"
        script.write_text(PREAMBLE + "\n" + code + "\n" + probe + "\n" + EPILOGUE, encoding="utf-8")
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=tmp,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
        )
        info_path = tmp / "_figs.json"
        if info_path.is_file():
            info = json.loads(info_path.read_text(encoding="utf-8"))
        else:
            info = {"count": 0, "saved_num": None, "figs": []}
        info["returncode"] = proc.returncode
        info["error"] = (proc.stderr or proc.stdout or "")[-400:]
        return info
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def score_code(code: str, spec: dict) -> dict:
    context = {"tables": spec["tables"], "library": "matplotlib"}
    evaluator = Evaluator()
    folder = Path(tempfile.mkdtemp(prefix="score-"))
    try:
        checks = evaluator.validity_check(code, context, _Agent(), str(folder / "chart.svg"))
        passed = all(row.answer for row in checks)
        if passed:
            ground = {
                "chart": spec["chart"],
                "vis_obj": spec["vis_obj"],
                "meta_info": spec["query_meta"][0],
            }
            checks += evaluator.legality_check(context, ground)
        svg = context.get("svg_string") or ""
        return {
            "checks": [{"aspect": row.aspect, "answer": bool(row.answer), "rationale": row.rationale} for row in checks],
            "svg": svg,
            "validity": all(row.answer for row in checks if row.aspect in ("code execution", "surface-form check")) if checks else False,
            "legality": (
                all(row.answer for row in checks if row.aspect in ("deconstruction", "chart type check", "data check", "order check"))
                if any(row.aspect == "deconstruction" for row in checks)
                else None
            ),
        }
    finally:
        import shutil
        shutil.rmtree(folder, ignore_errors=True)


class _Agent:
    def execute(self, source, context, log_name=None):
        return execute(source, context, log_name)


def save_pair(folder: Path, stem: str, svg: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if not svg:
        return
    (folder / f"{stem}.svg").write_text(svg, encoding="utf-8")
    import cairosvg
    cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=str(folder / f"{stem}.png"))


def one_system(code: str, spec: dict, table: Path, folder: Path, stem: str, rescore: bool) -> dict:
    scored = score_code(code, spec)
    save_pair(folder, stem, scored["svg"])
    figs = figure_info(code, table)
    row = {
        "code": code,
        "checks": scored["checks"],
        "validity": scored["validity"],
        "legality": scored["legality"],
        "svg_chars": len(scored["svg"]),
        "figures": {k: figs[k] for k in ("count", "saved_num", "figs", "returncode")},
        "figure_error": figs.get("error") if figs.get("count") == 0 else "",
    }
    if rescore and (scored["legality"] is False or scored["validity"] is False):
        try:
            stripped = strip_decor(code)
        except SyntaxError as exc:
            row["strip_error"] = f"{type(exc).__name__}: {exc}"
            row["legality_flipped"] = False
            return row
        again = score_code(stripped, spec)
        row["stripped_code"] = stripped
        row["stripped_checks"] = again["checks"]
        row["stripped_legality"] = again["legality"]
        row["stripped_validity"] = again["validity"]
        row["legality_flipped"] = again["legality"] is True
    return row


def main() -> None:
    items = viseval150_items(10)
    report = []
    for item in items:
        spec = viseval150_spec(item)
        table = Path(spec["tables"][0])
        query = spec["nl_queries"][0]
        framework_request = query + " Use matplotlib."
        stamp, doc = latest_doc(item)
        final = doc["final"]
        extracted = _extract_candidate_code(final)
        response = str(final.get("response_text") or "")
        segments = thought_segments(doc)
        planner = next((text for agent, text in segments if agent == "planner"), "")
        stylist = next((text for agent, text in segments if agent == "stylist"), "")
        workers = [text for agent, text in segments if agent == "worker_coder"]
        worker_codes = []
        for text in workers:
            for block in json_blocks(text):
                worker_codes.extend(code_strings(block))
        pi_prompt = (PI / "work" / item / "prompt.txt").read_text(encoding="utf-8")
        pi_code = (PI / "work" / item / "work" / "chart.py").read_text(encoding="utf-8")
        pi_table = PI / "work" / item / "work" / table.name
        goal = (doc["final"].get("pipeline_summary") or {}).get("visualization_goal") or {}
        summary = doc["final"].get("pipeline_summary") or {}
        folder = OUT / item.replace("/", "_")
        # Rescore the charts that failed legality in the saved pilot, plus any this pass marks illegal.
        fw = one_system(response, spec, table, folder, "framework", True)
        pi = one_system(pi_code, spec, table, folder, "pi", True)
        report.append({
            "item": item,
            "chart": spec["chart"],
            "query": query,
            "framework_request": framework_request,
            "pi_prompt": pi_prompt,
            "query_in_both": framework_request in pi_prompt and query in pi_prompt,
            "table": str(table),
            "table_sha256": sha256(table),
            "pi_table_sha256": sha256(pi_table) if pi_table.is_file() else None,
            "pi_table_name": table.name,
            "doc_stamp": stamp,
            "effective_request": summary.get("effective_request"),
            "goal": {
                "headline": goal.get("headline"),
                "user_request": goal.get("user_request"),
                "visualization": goal.get("visualization"),
                "question_preview": goal.get("question_preview"),
                "question_truncated": goal.get("question_truncated"),
            },
            "planner": planner,
            "stylist": stylist,
            "extract_equals_response": extracted.strip() == response.strip(),
            "extract_len": len(extracted),
            "response_len": len(response),
            "final_has_code_field": bool(str(final.get("code") or "").strip()),
            "worker_code_count": len(worker_codes),
            "worker_matches_response": [code.strip() == response.strip() for code in worker_codes],
            "worker_codes": worker_codes,
            "vis_obj_sort": (spec.get("vis_obj") or {}).get("sort"),
            "stacked_bar": (spec.get("query_meta") or [{}])[0].get("stacked_bar"),
            "framework": {k: v for k, v in fw.items() if k != "code"},
            "pi": {k: v for k, v in pi.items() if k != "code"},
            "framework_code": response,
            "pi_code": pi_code,
        })
        print(item, "fw", fw["validity"], fw["legality"], "pi", pi["validity"], pi["legality"], "figs", fw["figures"]["count"], pi["figures"]["count"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "facts.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT / "facts.json")


if __name__ == "__main__":
    main()
