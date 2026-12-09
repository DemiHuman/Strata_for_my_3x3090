#!/usr/bin/env python3
"""Install a locally built Strata engine binary into this computer's Strata tree.

The shipped engine package is signed; a binary built here is not.  This tool puts the binary where the package
lives, rewrites the manifest entry (sha256 and bytes) so the package is consistent, and says how to start Strata
so that this one component's signature is not checked (STRATA_ALLOW_LOCAL_ENGINE=1, see docs/LOCAL_ENGINE_GSQ_RCO.md).

    python3 tools/install_local_engine.py --binary build-q4lite/strata --shape q4_lite

The old binary is kept beside the new one as <entrypoint>.orig.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_HOME = Path(os.environ.get("STRATA_HOME") or (Path.home() / ".local" / "share" / "strata"))
ENV_LOCAL_ENGINE = "STRATA_ALLOW_LOCAL_ENGINE"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def engine_dirs(home: Path, shape: str) -> list[Path]:
    """Every installed engine directory of a shape, newest build last."""
    base = home / "components" / "shapes" / shape / "engine"
    if not base.is_dir():
        return []
    return sorted((d for d in base.iterdir() if (d / "engine-component.json").is_file()),
                  key=lambda d: d.stat().st_mtime)


def install(binary: Path, home: Path = DEFAULT_HOME, shape: str = "q4_lite",
            entrypoint: str | None = None, quiet: bool = False) -> dict:
    """Put `binary` in place of the shape's entrypoint and rewrite its manifest entry.  Returns a summary dict."""
    if not binary.is_file():
        raise SystemExit(f"install_local_engine: no such binary: {binary}")
    dirs = engine_dirs(home, shape)
    if not dirs:
        raise SystemExit(f"install_local_engine: no installed engine for shape {shape!r} under {home}")
    target = dirs[-1]
    manifest_path = target / "engine-component.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = entrypoint or manifest.get("entrypoint") or "strata"
    dest = target / entry
    if dest.is_file() and not (target / f"{entry}.orig").is_file():
        shutil.copy2(dest, target / f"{entry}.orig")
    shutil.copy2(binary, dest)
    dest.chmod(0o755)
    digest, size = sha256_of(dest), dest.stat().st_size
    changed = 0
    for f in manifest.get("files", []):
        if f.get("path") == entry:
            f["sha256"], f["bytes"] = digest, size
            changed += 1
    if not changed:
        manifest.setdefault("files", []).append({"path": entry, "sha256": digest, "bytes": size})
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    geometry = None
    try:
        out = subprocess.run([str(dest), "--geometry"], capture_output=True, text=True, timeout=60)
        geometry = (out.stdout or "").strip().splitlines()[0] if out.stdout else None
    except (OSError, subprocess.SubprocessError):
        pass
    if not quiet:
        print(f"  installed: {dest}")
        print(f"  manifest:  {manifest_path} ({changed or 1} entry updated, {size} bytes, sha256 {digest[:16]}…)")
        if geometry and geometry != shape:
            print(f"  WARNING: the binary says --geometry {geometry!r}, not {shape!r}")
        print(f"  start Strata with {ENV_LOCAL_ENGINE}=1 so this one component's signature is not checked")
    return {"dir": target, "binary": dest, "manifest": manifest_path, "sha256": digest, "bytes": size, "geometry": geometry}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="install a locally built engine binary into Strata")
    ap.add_argument("--binary", required=True, help="the built engine binary (e.g. build-q4lite/strata)")
    ap.add_argument("--shape", default="q4_lite", help="the model shape (default q4_lite)")
    ap.add_argument("--home", default=str(DEFAULT_HOME), help="Strata's data folder (default: STRATA_HOME or ~/.local/share/strata)")
    ap.add_argument("--entrypoint", default=None, help="the program name inside the package (default: the manifest's)")
    a = ap.parse_args(argv)
    install(Path(a.binary), Path(a.home), a.shape, a.entrypoint)
    return 0


if __name__ == "__main__":
    sys.exit(main())
