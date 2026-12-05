#!/usr/bin/env python3
"""Install third-party pins used by the evaluation (Pi 1.3.0, VisEval 55162fa).

No API calls to model providers. Creates third_party/ (gitignored).
Verifies SHA-256 of the 54 corpus files and reports matches against
vega-datasets release tags and LIDA sample data when network is available.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from paths import repo_root  # noqa: E402

REPO = repo_root()
TP = REPO / "third_party"
VISEVAL_COMMIT = "55162fac5765d8873180d962cce7e20e75b2c092"
PI_PKG = "@earendil-works/pi-coding-agent@1.3.0"
VEGA_REPO = "https://github.com/vega/vega-datasets.git"
LIDA_REPO = "https://github.com/microsoft/lida.git"


def run(cmd: list[str], **kwargs) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, **kwargs)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_vega_local() -> int:
    manifest = REPO / "data/vega_datasets.sha256"
    root = REPO / "data/vega_datasets"
    bad = 0
    n = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        n += 1
        digest, rel = line.split(None, 1)
        path = root / rel
        if not path.is_file():
            print("MISSING", rel)
            bad += 1
            continue
        got = _sha(path)
        if got != digest:
            print("MISMATCH", rel)
            bad += 1
    print(f"vega sha256 local: {bad} mismatches of {n}")
    return bad


def _collect_hashes(root: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    if not root.is_dir():
        return found
    for path in root.rglob("*"):
        if path.is_file():
            found[path.name] = _sha(path)
            found[str(path.relative_to(root)).replace("\\", "/")] = _sha(path)
    return found


def report_upstream_matches() -> None:
    """Compare local corpus hashes to every vega-datasets tag and to LIDA samples."""
    local = {}
    for line in (REPO / "data/vega_datasets.sha256").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        local[name] = digest

    with tempfile.TemporaryDirectory(prefix="vega-lida-check-") as tmp:
        tmp_path = Path(tmp)
        vega = tmp_path / "vega-datasets"
        lida = tmp_path / "lida"
        try:
            run(["git", "clone", "--quiet", VEGA_REPO, str(vega)])
            tags = [
                t.strip()
                for t in subprocess.check_output(
                    ["git", "-C", str(vega), "tag", "--list"], text=True
                ).splitlines()
                if t.strip()
            ]
            tag_hits: dict[str, list[str]] = {name: [] for name in local}
            for tag in tags:
                for name, digest in local.items():
                    matched = False
                    for rel in (f"data/{name}", name):
                        try:
                            blob = subprocess.check_output(
                                ["git", "-C", str(vega), "show", f"{tag}:{rel}"],
                                stderr=subprocess.DEVNULL,
                            )
                        except subprocess.CalledProcessError:
                            continue
                        if hashlib.sha256(blob).hexdigest() == digest:
                            tag_hits[name].append(f"vega-datasets@{tag}")
                            matched = True
                            break
                    if matched:
                        continue
            run(["git", "clone", "--quiet", "--depth", "1", LIDA_REPO, str(lida)])
            lida_maps = _collect_hashes(lida)
        except subprocess.CalledProcessError as exc:
            print("upstream match report skipped:", exc)
            return

        print("vega/lida match report (local corpus file -> sources):")
        for name, digest in sorted(local.items()):
            hits = list(tag_hits.get(name, []))
            if lida_maps.get(name) == digest:
                hits.append("lida-sample")
            if hits:
                print(f"  MATCH {name}: {', '.join(hits)}")
            else:
                print(f"  AS-USED {name}: no matching vega-datasets tag or LIDA sample hash")


def setup_pi() -> None:
    dest = TP / "pi"
    dest.mkdir(parents=True, exist_ok=True)
    run(["npm", "install", "--prefix", str(dest), "--ignore-scripts", PI_PKG])


def setup_viseval() -> None:
    dest = TP / "viseval"
    if not (dest / ".git").is_dir():
        dest.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "https://github.com/microsoft/VisEval.git", str(dest)])
    run(["git", "-C", str(dest), "fetch", "--all"])
    run(["git", "-C", str(dest), "checkout", VISEVAL_COMMIT])
    venv = dest / ".venv"
    if not (venv / "bin" / "python").is_file():
        run([sys.executable, "-m", "venv", str(venv)])
    pip = str(venv / "bin" / "pip")
    run([pip, "install", "--upgrade", "pip"])
    run([pip, "install", "-r", str(REPO / "requirements-viseval.txt")])
    data = dest / "data" / "visEval_dataset"
    zipped = dest / "viseval_dataset.zip"
    if not data.is_dir() and zipped.is_file():
        run(["unzip", "-q", "-o", str(zipped), "-d", str(dest / "data")])
    db = REPO / "data/viseval150/databases"
    src = data / "databases"
    if src.is_dir():
        if db.is_symlink() or db.exists():
            if db.is_symlink() or db.is_file():
                db.unlink()
            else:
                shutil.rmtree(db)
        shutil.copytree(src, db)
        print("copied", src, "->", db)


def main() -> None:
    TP.mkdir(parents=True, exist_ok=True)
    bad = check_vega_local()
    report_upstream_matches()
    setup_pi()
    setup_viseval()
    run([sys.executable, "-m", "pip", "install", "-r", str(REPO / "requirements.txt")])
    run([sys.executable, "-m", "pip", "install", "-r", str(REPO / "requirements-experiments.txt")])
    if bad:
        raise SystemExit(f"vega hash check failed ({bad})")
    print("setup done")


if __name__ == "__main__":
    main()
