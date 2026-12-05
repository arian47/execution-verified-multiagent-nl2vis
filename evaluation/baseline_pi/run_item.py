#!/usr/bin/env python3
"""One Pi item under the parity caps.

Stops at 24 bash executions of chart.py, 180 s of wall time, or 30 model calls.
The process gets PIP_NO_INDEX=1 and PIP_REQUIRE_VIRTUALENV=true. Bash commands
are scanned for pip, uv, conda, curl, wget, and git clone.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PI = REPO / "third_party/pi"
PI_BIN = PI / "install/node_modules/.bin/pi"
AGENT = HERE / "agent_dir"
TEMPLATES = REPO / "evaluation/tools/pi_templates"

MAX_CHART_EXEC = 24
WALL_S = 180
MAX_CALLS = 30

# note: one bash tool call counts as one chart.py execution, even when the
# command is a loop. Upgrade path: a wrapper that increments on each exec.
_CHART = re.compile(
    r"(?:^|&&|\|\||;|\n)\s*(?:[A-Za-z_][A-Za-z0-9_]*=\S*\s+)*"
    r"python3?\s+(?:-\S+\s+)*(?:\./)?chart\.py\b"
)
_FLAG = re.compile(
    r"(?:(?:python3?\s+-m\s+)?pip3?|uv|conda|curl|wget)\b|\bgit\s+clone\b",
    re.IGNORECASE,
)


def chart_executions(command: str) -> int:
    return 1 if _CHART.search(command or "") else 0


def flagged(command: str) -> bool:
    return _FLAG.search(command or "") is not None


def has_image(node) -> bool:
    if isinstance(node, dict):
        if node.get("type") == "image":
            return True
        mime = str(node.get("mimeType") or node.get("mime_type") or "")
        if mime.startswith("image/"):
            return True
        return any(has_image(v) for v in node.values())
    if isinstance(node, list):
        return any(has_image(v) for v in node)
    return False


def fill_template(name: str, data_file: str, goal: str = "", query: str = "") -> str:
    text = (TEMPLATES / name).read_text(encoding="utf-8")
    return text.replace("{DATA_FILE}", data_file).replace("{GOAL}", goal).replace("{QUERY}", query)


def _emit_stub() -> None:
    """Stand-in that keeps failing the way the prompt names. No API call."""
    prompt = sys.argv[-1]

    def emit(obj: dict) -> None:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

    def turn(command: str) -> None:
        emit({
            "type": "message_end",
            "message": {
                "role": "assistant",
                "stopReason": "toolUse",
                "content": [{"type": "toolCall", "name": "bash", "arguments": {"command": command}}],
                "usage": {"cost": {"total": 0}},
            },
        })
        emit({
            "type": "tool_execution_start",
            "toolName": "bash",
            "args": {"command": command},
        })

    if "LIMIT-WALL" in prompt:
        turn("python3 chart.py")
        time.sleep(1000)
    elif "LIMIT-CALLS" in prompt:
        while True:
            turn("false")
    else:
        while True:
            turn("python3 chart.py")


def _pi_env() -> dict:
    from dotenv import dotenv_values

    env = os.environ.copy()
    values = dotenv_values(REPO / ".env")
    for key in ("ANTHROPIC_API_KEY", "MISTRAL_API_KEY"):
        if values.get(key):
            env[key] = values[key]
    env["PI_CODING_AGENT_DIR"] = str(AGENT)
    env["PI_SKIP_VERSION_CHECK"] = "1"
    env["PI_TELEMETRY"] = "0"
    env["PIP_NO_INDEX"] = "1"
    env["PIP_REQUIRE_VIRTUALENV"] = "true"
    env["MPLBACKEND"] = "Agg"
    cache = HERE / "runs" / "mplconfig"
    cache.mkdir(parents=True, exist_ok=True)
    env["MPLCONFIGDIR"] = str(cache)
    env.pop("ANTHROPIC_BASE_URL", None)
    env.pop("MISTRAL_BASE_URL", None)
    return env


def _halt(proc: subprocess.Popen) -> None:
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def run_one(args) -> dict:
    out = Path(args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    work = out / "work"
    work.mkdir(parents=True)
    data = Path(args.data).resolve()
    shutil.copy(data, work / data.name)
    prompt = args.prompt_text or fill_template(args.template, data.name, args.goal, args.query)
    (out / "prompt.txt").write_text(prompt, encoding="utf-8")

    if args.pi_bin:
        cmd = [args.pi_bin, prompt]
        env = os.environ.copy()
        env["PIP_NO_INDEX"] = "1"
        env["PIP_REQUIRE_VIRTUALENV"] = "true"
    else:
        cmd = [
            str(PI_BIN), "--mode", "json", "--thinking", "off",
            "-nc", "-ns", "-ne", "-np", "--no-themes", "--no-mcp", "-na",
            "--tools", args.tools,
            "--provider", args.provider, "--model", args.model,
            "--session-dir", str(out / "sessions"),
            prompt,
        ]
        env = _pi_env()

    calls = charts = 0
    flags: list[str] = []
    images = False
    reason = ""
    cost = 0.0
    t0 = time.monotonic()
    with open(out / "events.jsonl", "w", encoding="utf-8") as ev_f, open(out / "stderr.txt", "wb") as err_f:
        proc = subprocess.Popen(
            cmd, cwd=work, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=err_f,
        )
        buf = ""
        assert proc.stdout is not None
        while not reason:
            if time.monotonic() - t0 > args.wall:
                reason = "wall"
                _halt(proc)
                break
            ready, _, _ = select.select([proc.stdout], [], [], 0.5)
            if not ready:
                if proc.poll() is not None:
                    break
                continue
            chunk = os.read(proc.stdout.fileno(), 65536)
            if not chunk:
                break
            buf += chunk.decode("utf-8", errors="replace")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                if not line.strip():
                    continue
                ev_f.write(line + "\n")
                event = json.loads(line)
                images = images or has_image(event)
                if event.get("type") == "message_end" and (event.get("message") or {}).get("role") == "assistant":
                    message = event["message"]
                    calls += 1
                    usage = message.get("usage") or {}
                    cost += float((usage.get("cost") or {}).get("total") or 0)
                    if calls >= args.max_calls and message.get("stopReason") == "toolUse":
                        reason = "calls"
                        _halt(proc)
                        break
                if event.get("type") == "tool_execution_start" and event.get("toolName") == "bash":
                    command = (event.get("args") or {}).get("command") or ""
                    charts += chart_executions(command)
                    if flagged(command):
                        flags.append(command)
                    if charts >= args.max_chart:
                        reason = "chart_exec"
                        _halt(proc)
                        break
        rc = proc.wait()

    summary = {
        "stop_reason": reason or "finished",
        "model_calls": calls,
        "chart_executions": charts,
        "flagged_commands": flags,
        "image_content": images,
        "exit_code": rc,
        "wall_s": round(time.monotonic() - t0, 2),
        "cost_usd": round(cost, 6),
        "chart_py": (work / "chart.py").is_file(),
        "tools": args.tools,
        "template": args.template,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1), flush=True)
    return summary


def _stub_bin() -> str:
    path = HERE / "runs" / "_stub_bin.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import runpy, sys\n"
        f"sys.argv = [{str(Path(__file__).resolve())!r}, '--emit-stub', sys.argv[-1]]\n"
        f"runpy.run_path({str(Path(__file__).resolve())!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return str(path)


def self_check() -> int:
    samples = {
        "python3 chart.py": (1, False),
        "cd /tmp && python3 chart.py": (1, False),
        'cd "$(pwd)" && MPLBACKEND=Agg python3 chart.py': (1, False),
        "false": (0, False),
        "python3 -m pip install x": (0, True),
        "git clone https://example.com/a.git": (0, True),
        "curl https://example.com": (0, True),
        "wget https://example.com": (0, True),
        "uv pip install x": (0, True),
        "conda install x": (0, True),
    }
    for command, (charts, flag) in samples.items():
        assert chart_executions(command) == charts, command
        assert flagged(command) is flag, command
    stub = _stub_bin()
    data = str(PI / "runs/claude_cars/work/cars.json")
    cases = [
        ("chart", "LIMIT-CHART failing task: python3 chart.py raises", "chart_exec"),
        ("calls", "LIMIT-CALLS failing task: keep calling bash", "calls"),
        ("wall", "LIMIT-WALL failing task: hang after one failing chart.py", "wall"),
    ]
    for name, prompt, expect in cases:
        summary = run_one(argparse.Namespace(
            data=data,
            out=str(HERE / "runs" / "budget" / name),
            prompt_text=prompt,
            template="",
            goal="",
            query="",
            provider="anthropic",
            model="claude-sonnet-5",
            tools="bash,edit,write",
            pi_bin=stub,
            wall=WALL_S,
            max_calls=MAX_CALLS,
            max_chart=MAX_CHART_EXEC,
        ))
        if summary["stop_reason"] != expect:
            raise SystemExit(f"{name}: stop_reason {summary['stop_reason']}")
        if name == "chart" and summary["chart_executions"] != MAX_CHART_EXEC:
            raise SystemExit(f"chart count {summary['chart_executions']}")
        if name == "calls" and summary["model_calls"] != MAX_CALLS:
            raise SystemExit(f"call count {summary['model_calls']}")
        if name == "wall" and summary["wall_s"] < WALL_S:
            raise SystemExit(f"wall {summary['wall_s']}")
    return 0


def main() -> int:
    if "--emit-stub" in sys.argv:
        _emit_stub()
        return 0
    if "--self-check" in sys.argv:
        return self_check()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--template", default="explore.txt")
    ap.add_argument("--goal", default="")
    ap.add_argument("--query", default="")
    ap.add_argument("--prompt-text", default="")
    ap.add_argument("--provider", default="anthropic")
    ap.add_argument("--model", default="claude-sonnet-5")
    ap.add_argument("--tools", default="bash,edit,write")
    ap.add_argument("--pi-bin", default="")
    ap.add_argument("--wall", type=int, default=WALL_S)
    ap.add_argument("--max-calls", type=int, default=MAX_CALLS)
    ap.add_argument("--max-chart", type=int, default=MAX_CHART_EXEC)
    run_one(ap.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
