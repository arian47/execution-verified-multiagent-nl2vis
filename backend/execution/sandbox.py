"""Python sandbox helpers: data files, capture inference, preview hints."""

from __future__ import annotations

import os
import re
import shutil
from typing import Any, Dict, List, Optional

VIZ_KEYWORDS = [
    "matplotlib",
    "pyplot",
    "plt.",
    "seaborn",
    "sns.",
    "plotly",
    "px.",
    "go.figure",
    "go.scatter",
    "make_subplots",
    ".plot(",
    ".bar(",
    ".hist(",
    ".scatter(",
    ".show()",
    "imshow(",
    "savefig(",
]

_DATA_FILE_PATTERNS = [
    re.compile(r"""pd\.read_csv\s*\(\s*['"]([^'"]+)['"]""", re.IGNORECASE),
    re.compile(r"""pd\.read_json\s*\(\s*['"]([^'"]+)['"]""", re.IGNORECASE),
    re.compile(r"""pd\.read_excel\s*\(\s*['"]([^'"]+)['"]""", re.IGNORECASE),
    re.compile(r"""read_csv\s*\(\s*['"]([^'"]+)['"]""", re.IGNORECASE),
    re.compile(r"""read_json\s*\(\s*['"]([^'"]+)['"]""", re.IGNORECASE),
]


def backend_dir() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_data_dir() -> str:
    from tools.paths import get_uploads_dir

    return str(get_uploads_dir())


def sample_data_search_roots() -> List[str]:
    repo_root = os.path.dirname(backend_dir())
    return [
        os.path.join(repo_root, "sample_datasets", "vega_datasets"),
        os.path.join(repo_root, "sample_datasets"),
    ]


def materialize_sample_data_file(data_dir: str, filename: str) -> bool:
    """Copy a known sample dataset into backend/data when referenced by user code."""
    for root in sample_data_search_roots():
        src = os.path.join(root, filename)
        if not os.path.isfile(src):
            continue
        os.makedirs(data_dir, exist_ok=True)
        dst = os.path.join(data_dir, filename)
        if not os.path.isfile(dst):
            shutil.copy2(src, dst)
        return True
    return False


def extract_referenced_filenames(code: str) -> List[str]:
    names: List[str] = []
    for pat in _DATA_FILE_PATTERNS:
        for match in pat.findall(code or ""):
            base = os.path.basename(str(match).strip())
            if base and base not in names:
                names.append(base)
    return names


def ensure_referenced_data_files(code: str, data_dir: str, written: List[str]) -> List[str]:
    """Resolve referenced filenames from request, data_dir, or bundled sample_datasets."""
    materialized: List[str] = []
    for name in extract_referenced_filenames(code):
        if name in written:
            continue
        path = os.path.join(data_dir, name)
        if os.path.isfile(path):
            continue
        if materialize_sample_data_file(data_dir, name):
            materialized.append(name)
    return materialized


def is_viz_code(code: str) -> bool:
    low = (code or "").lower()
    return any(kw in low for kw in VIZ_KEYWORDS)


def list_data_dir_files(data_dir: str, *, limit: int = 30) -> List[str]:
    try:
        return sorted(
            f for f in os.listdir(data_dir)
            if os.path.isfile(os.path.join(data_dir, f))
        )[:limit]
    except OSError:
        return []


def missing_referenced_files(code: str, data_dir: str, written: List[str]) -> List[str]:
    missing: List[str] = []
    for name in extract_referenced_filenames(code):
        if name in written:
            continue
        path = os.path.join(data_dir, name)
        if not os.path.isfile(path):
            missing.append(name)
    return missing


def sync_data_files(data_dir: str, data_files: List[Dict[str, Any]]) -> List[str]:
    """Write inline data files into uploads dir before execution; skip when already on disk."""
    import base64

    written: List[str] = []
    if not data_files:
        return written
    os.makedirs(data_dir, exist_ok=True)
    for item in data_files:
        if not isinstance(item, dict):
            continue
        name = os.path.basename(str(item.get("name") or "").strip())
        if not name or ".." in name or "/" in name or "\\" in name:
            continue
        path = os.path.join(data_dir, name)
        if item.get("on_disk") and os.path.isfile(path):
            written.append(name)
            continue
        if os.path.isfile(path) and item.get("on_disk"):
            written.append(name)
            continue
        content_b64 = item.get("content_base64")
        if content_b64 is not None and str(content_b64).strip():
            raw = base64.b64decode(str(content_b64))
            with open(path, "wb") as fh:
                fh.write(raw)
            written.append(name)
            continue
        content = item.get("content")
        if content is None:
            if os.path.isfile(path):
                written.append(name)
            continue
        if os.path.isfile(path) and item.get("on_disk"):
            written.append(name)
            continue
        text = content if isinstance(content, str) else str(content)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        written.append(name)
    return written


def extract_stderr_exception_message(error: str) -> str:
    """Pull a user-facing message from a Python traceback in stderr."""
    if not error:
        return ""
    lines = [ln.strip() for ln in error.strip().splitlines() if ln.strip()]
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i]
        if re.match(r"^[A-Za-z]\w*(Error|Exception):", line):
            if line.endswith(":"):
                tail = []
                for j in range(i + 1, min(i + 5, len(lines))):
                    nxt = lines[j]
                    if nxt.startswith("File "):
                        break
                    tail.append(nxt)
                    if len(" ".join(tail)) > 350:
                        break
                if tail:
                    return f"{line} {' '.join(tail)}"[:500]
            return line[:500]
        if line.startswith("FileNotFoundError") or line.startswith("ModuleNotFoundError"):
            return line[:500]
    return lines[-1][:500] if lines else ""


def specific_plotly_hint(error: str) -> str:
    raw = str(error or "")
    low = raw.lower()
    if "the 'specs' argument to make_subplots must be a 2d list" in low:
        row_col = re.search(r"dimensions\s*\((\d+)\s*x\s*(\d+)\)", raw, flags=re.IGNORECASE)
        expected = f"{row_col.group(1)} x {row_col.group(2)}" if row_col else "rows x cols"
        return (
            "Invalid Plotly subplot specs: `make_subplots(specs=...)` shape does not match "
            f"`rows/cols` (expected {expected}). Ensure each specs row has exactly `cols` entries."
        )
    if "invalid value of type 'builtins.str' received for the 'color' property of scatter.marker" in low:
        received = re.search(r"received value:\s*'([^']+)'", raw, flags=re.IGNORECASE)
        sample = received.group(1) if received else "category_value"
        return (
            "Plotly marker color error: categorical label "
            f"`{sample}` was passed to `marker.color` as a single color. "
            "Use a real CSS color (e.g. `royalblue`) or map category labels to colors; "
            "for category-based coloring, pass numeric codes with a colorscale."
        )
    return ""


def infer_capture_mode(images: List[str]) -> str:
    if not images:
        return "none"
    first = str(images[0])
    if first.startswith("data:image/"):
        return "png"
    if first.startswith("data:text/html"):
        if "plotly" in first[:200].lower() or len(first) > 500_000:
            return "html_inline" if "include" not in first else "html_cdn"
        return "html_cdn"
    return "unknown"


def infer_capture_mode_artifacts(artifacts: List[Dict[str, Any]]) -> str:
    if not artifacts:
        return "none"
    has_png = any(str(a.get("mime") or "").startswith("image/") for a in artifacts)
    if has_png:
        return "png"
    has_html = any(str(a.get("mime") or "") == "text/html" for a in artifacts)
    if has_html:
        inline = any((a.get("meta") or {}).get("html_mode") == "inline" for a in artifacts)
        return "html_inline" if inline else "html_cdn"
    return "unknown"


def artifact_byte_size(images: List[str]) -> int:
    if not images:
        return 0
    return len(str(images[0]).encode("utf-8", errors="ignore"))


def artifact_byte_size_total(artifacts: List[Dict[str, Any]]) -> int:
    total = 0
    for artifact in artifacts:
        try:
            total += int(artifact.get("bytes") or 0)
        except (TypeError, ValueError):
            pass
    return total


def legacy_images_from_artifacts(artifacts: List[Dict[str, Any]]) -> List[str]:
    out: List[str] = []
    for artifact in artifacts:
        data_url = artifact.get("data_url")
        if isinstance(data_url, str) and data_url.startswith("data:"):
            out.append(data_url)
    return out


def normalize_captured_payload(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        out: List[Dict[str, Any]] = []
        for i, src in enumerate(payload):
            if not isinstance(src, str):
                continue
            mime = "application/octet-stream"
            if src.startswith("data:image/png"):
                mime = "image/png"
            elif src.startswith("data:image/"):
                mime = "image/unknown"
            elif src.startswith("data:text/html"):
                mime = "text/html"
            out.append(
                {
                    "id": f"legacy-{i + 1}",
                    "kind": "html" if mime == "text/html" else "image",
                    "mime": mime,
                    "title": f"artifact_{i + 1}",
                    "page_index": i + 1,
                    "bytes": len(src.encode("utf-8", errors="ignore")),
                    "data_url": src,
                    "meta": {"source": "legacy_images"},
                }
            )
        return out
    if isinstance(payload, dict):
        artifacts = payload.get("artifacts")
        if isinstance(artifacts, list):
            normalized: List[Dict[str, Any]] = []
            for i, item in enumerate(artifacts):
                if not isinstance(item, dict):
                    continue
                data_url = item.get("data_url")
                if not isinstance(data_url, str) or not data_url.startswith("data:"):
                    continue
                mime = str(item.get("mime") or "application/octet-stream")
                normalized.append(
                    {
                        "id": str(item.get("id") or f"artifact-{i + 1}"),
                        "kind": str(item.get("kind") or ("html" if mime == "text/html" else "image")),
                        "mime": mime,
                        "title": str(item.get("title") or f"artifact_{i + 1}"),
                        "page_index": int(item.get("page_index") or (i + 1)),
                        "bytes": int(item.get("bytes") or len(data_url.encode("utf-8", errors="ignore"))),
                        "data_url": data_url,
                        "meta": item.get("meta") or {},
                    }
                )
            return normalized
    return []


def build_preview_hint(
    *,
    is_viz: bool,
    images: List[str],
    error: str,
    output: str,
    data_dir: str,
    missing_files: Optional[List[str]] = None,
    capture_mode: str = "none",
) -> tuple[bool, str]:
    if images:
        if capture_mode == "html_inline":
            return True, (
                "Chart captured as HTML (Kaleido PNG export unavailable). "
                "Install Chrome/kaleido for faster previews."
            )
        return True, ""

    combined = f"{error or ''}\n{output or ''}"
    if missing_files:
        listing = ", ".join(list_data_dir_files(data_dir)) or "(empty)"
        return False, (
            f"Data file(s) not found: {', '.join(missing_files)}. "
            "Upload via chat, open the CSV in the editor, or place files in backend/data. "
            f"Present: {listing}"
        )
    if not is_viz:
        if error.strip():
            return False, extract_stderr_exception_message(error) or "Python execution failed."
        return False, ""

    if "FileNotFoundError" in combined or "No such file" in combined:
        try:
            names = sorted(
                f for f in os.listdir(data_dir)
                if os.path.isfile(os.path.join(data_dir, f))
            )[:20]
        except OSError:
            names = []
        listing = ", ".join(names) if names else "(empty)"
        return False, (
            "Data file not found. Upload via chat or ensure the filename matches "
            f"backend/data. Files present: {listing}"
        )
    specific = specific_plotly_hint(error)
    if specific:
        return False, specific
    if "Plotly HTML fallback failed" in combined:
        return False, (
            "Plotly chart could not be exported. Install kaleido and Chrome "
            "(see DOCKER.md) or simplify the figure."
        )
    if "Plotly capture failed" in combined and "data:text/html" not in combined:
        return False, (
            "Plotly PNG export failed and HTML fallback did not run. "
            "Try: pip install kaleido && python -m kaleido get_chrome"
        )
    if error.strip():
        msg = extract_stderr_exception_message(error)
        if msg:
            return False, msg
    if "ImportError" in combined or "ModuleNotFoundError" in combined:
        return False, "Missing Python package for visualization. Check console for import errors."
    return False, (
        "No visualization captured. Call fig.show() or plt.show(), or check that the script "
        "completed without errors."
    )
