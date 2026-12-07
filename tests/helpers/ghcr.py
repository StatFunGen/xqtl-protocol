"""Download files from public packages of the GitHub Container Registry (ghcr.io), without a login.

The protocol publishes large test files as OCI artifacts on ghcr.io (``oras push``), one layer per file, so the
digest of a layer is the SHA-256 of its file. ``fetch`` downloads files by that digest with an anonymous pull token,
which public packages accept from anyone, including the CI runs of pull requests from forks, which get no secrets.
Each download is checked against its SHA-256, and files already in the destination with the right SHA-256 are kept,
so a cache folder downloads them once.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path

REGISTRY = "https://ghcr.io"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_sha256sums(path: Path) -> dict[str, str]:
    """{file name: SHA-256} from a file in the format of sha256sum."""
    return {name: digest for digest, name in (line.split() for line in path.read_text().splitlines() if line.strip())}


def fetch(package: str, files: dict[str, str], dest: Path, timeout: int = 600) -> Path:
    """Download ``files`` ({file name: SHA-256}) of the public ghcr.io ``package`` (e.g.
    "statfungen/xqtl-protocol/sceems-chrombpnet-test") into ``dest``, keeping files already there with the right
    SHA-256; returns ``dest``."""
    dest.mkdir(parents=True, exist_ok=True)
    missing = {name: digest for name, digest in files.items()
               if not ((dest / name).is_file() and sha256(dest / name) == digest)}
    if not missing:
        return dest
    with urllib.request.urlopen(f"{REGISTRY}/token?scope=repository:{package}:pull", timeout=60) as r:
        token = json.load(r)["token"]
    for name, digest in missing.items():
        request = urllib.request.Request(f"{REGISTRY}/v2/{package}/blobs/sha256:{digest}")
        # the registry redirects to a signed URL on another host, which must not receive the token
        request.add_unredirected_header("Authorization", f"Bearer {token}")
        part = dest / f"{name}.{os.getpid()}.part"
        with urllib.request.urlopen(request, timeout=timeout) as r, open(part, "wb") as fh:
            shutil.copyfileobj(r, fh, 1 << 20)
        got = sha256(part)
        if got != digest:
            part.unlink()
            raise RuntimeError(f"{package}: {name} downloaded with SHA-256 {got}, expected {digest}")
        os.replace(part, dest / name)                # complete files only, also with parallel test workers
    return dest
