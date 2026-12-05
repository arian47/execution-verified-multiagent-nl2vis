"""File sections, session history, codegen compaction, and stage ordering."""

from __future__ import annotations

import os
from typing import Any, Dict, List

STAGE_ORDER = [
    "router",
    "init",
    "chat",
    "probing",
    "metadata",
    "planner",
    "stylist",
    "codegen",
]


def session_core_points(history: List[Dict[str, Any]], *, max_chars: int = 1600) -> str:
    parts: List[str] = []
    for turn in (history or [])[-8:]:
        role = str(turn.get("role") or "")
        txt = ""
        for p in (turn.get("parts") or []):
            if isinstance(p, dict) and p.get("text"):
                txt += str(p.get("text")) + "\n"
        txt = txt.strip()
        if not txt:
            continue
        head = "USER" if role == "user" else "MODEL"
        parts.append(f"{head}: {txt}")
    joined = "\n".join(parts).strip()
    from agent_framework.quality.context_budget import synthesize_text_sync

    return synthesize_text_sync(
        joined,
        purpose="session history core points for the pipeline",
        target_chars=max_chars,
    )


def compact_codegen_text(text: Any, *, max_chars: int = 1600) -> str:
    from agent_framework.quality.context_budget import synthesize_code_sync

    return synthesize_code_sync(
        text,
        purpose="visualization source for chat context",
        target_chars=max_chars,
    )


def _file_dict_has_payload(f: Dict[str, Any]) -> bool:
    if not isinstance(f, dict):
        return False
    name = str(f.get("name", "")).strip()
    if not name:
        return False
    if f.get("on_disk"):
        return True
    if str(f.get("content", "")).strip():
        return True
    if f.get("content_base64"):
        return True
    return False


def resolve_conversation_files(
    files: List[Dict[str, Any]],
    history: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Merge request files with the latest file attachments recorded on user turns.

    When the client sends no files on a follow-up message, rehydrate ``on_disk``
    references from conversation history if the file still exists under the data dir.
    """
    incoming = [f for f in (files or []) if isinstance(f, dict) and _file_dict_has_payload(f)]
    if incoming:
        return incoming

    from execution.sandbox import get_data_dir

    data_dir = get_data_dir()
    seen: set[str] = set()
    resolved: List[Dict[str, Any]] = []

    for turn in reversed(history or []):
        if str(turn.get("role") or "") != "user":
            continue
        turn_files = turn.get("files")
        if not isinstance(turn_files, list):
            continue
        for meta in turn_files:
            if not isinstance(meta, dict):
                continue
            name = str(meta.get("name") or "").strip()
            if not name or name in seen:
                continue
            entry: Dict[str, Any] = {"name": name}
            if meta.get("on_disk"):
                path = os.path.join(data_dir, os.path.basename(name))
                if not os.path.isfile(path):
                    continue
                entry["on_disk"] = True
                if meta.get("size") is not None:
                    entry["size"] = meta.get("size")
            elif str(meta.get("content") or "").strip():
                entry["content"] = meta.get("content")
            else:
                continue
            seen.add(name)
            resolved.append(entry)
        if resolved:
            break

    return resolved


def build_file_section(files: List[Dict[str, Any]]) -> str:
    if not files:
        return ""
    file_section = "Attached Files Details:\n"
    file_section += (
        "NOTE: All attached files are available in the working directory. "
        "Reference them by exact filename only.\n\n"
    )
    for f in files:
        name = f.get("name", "unknown")
        if f.get("on_disk"):
            size = f.get("size")
            size_note = f"{size} bytes" if size is not None else "on disk"
            preview = f"[on disk: {size_note}]"
        else:
            content = f.get("content", "")
            preview = content[:500] + "..." if len(content) > 500 else content
        file_section += f"- {name}\nPreview:\n{preview}\n\n"
    return file_section


def build_file_gate(files: List[Dict[str, Any]]) -> Dict[str, Any]:
    file_gate = {
        "files_count": len(files or []),
        "with_name": 0,
        "with_content_key": 0,
        "with_nonempty_content": 0,
    }
    for f in files or []:
        if not isinstance(f, dict):
            continue
        if str(f.get("name", "")).strip():
            file_gate["with_name"] += 1
        if "content" in f or f.get("on_disk"):
            file_gate["with_content_key"] += 1
            if f.get("on_disk") or str(f.get("content", "")).strip():
                file_gate["with_nonempty_content"] += 1
    return file_gate


def stages_for_intent(intent: str) -> List[str]:
    if intent == "chat":
        return ["router", "init", "chat"]
    if intent in ("dataset_with_goal", "dataset_explore"):
        return ["router", "init", "probing", "metadata", "planner", "stylist", "codegen"]
    return ["router", "init", "planner", "stylist", "codegen"]
