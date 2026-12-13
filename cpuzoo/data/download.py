from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path


def download(url: str, dest: Path, sha256: str | None = None, retries: int = 3, max_bytes: int | None = None) -> Path:
    """Download ``url`` to ``dest`` (atomic rename) unless it already exists.

    ``max_bytes`` fetches only the first bytes of the file (HTTP Range), for corpora far
    larger than a CPU training budget can consume."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for _ in range(retries):
        try:
            print(f"downloading {url} -> {dest}", flush=True)
            headers = {"User-Agent": "cpu-model-zoo"}
            if max_bytes:
                headers["Range"] = f"bytes=0-{max_bytes - 1}"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                if max_bytes:  # also correct if the server ignores Range
                    left = max_bytes
                    while left > 0:
                        chunk = r.read(min(1 << 20, left))
                        if not chunk:
                            break
                        f.write(chunk)
                        left -= len(chunk)
                else:
                    shutil.copyfileobj(r, f)
            if sha256:
                h = hashlib.sha256(tmp.read_bytes()).hexdigest()
                if h != sha256:
                    raise IOError(f"checksum mismatch for {url}: {h}")
            tmp.rename(dest)
            return dest
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise RuntimeError(f"failed to download {url}: {last_err}")
