"""Download the test split of SICE Part 1 (Cai, Gu, Zhang 2018) into data/sice:
47 scenes, each with three to five real under-exposed shots (low1.jpg ...) and
the reference (label.jpg), about 255 MB.

Source: the Hugging Face copy okhater/SICE (Apache-2.0 card; built from SICE
Part 1). The dataset revision is pinned, and every file's SHA-256 is checked
against the hash in the repository listing.

usage: .venv/bin/python tools/download_sice_test.py"""

import hashlib
import json
import urllib.request
from pathlib import Path

REPO = "okhater/SICE"
API = f"https://huggingface.co/api/datasets/{REPO}"
OUT = Path(__file__).resolve().parents[1] / "data" / "sice"


def _get(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def main():
    revision = json.loads(_get(API))["sha"]
    files = [f for f in json.loads(_get(f"{API}/tree/{revision}?recursive=true"))
             if f.get("type") == "file" and f["path"].startswith("test/samples/")]
    lines = []
    for f in sorted(files, key=lambda f: f["path"]):
        target = OUT / f["path"].removeprefix("test/samples/")
        expected = f.get("lfs", {}).get("oid")
        if not (target.exists() and expected and hashlib.sha256(target.read_bytes()).hexdigest() == expected):
            data = _get(f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{f['path']}")
            digest = hashlib.sha256(data).hexdigest()
            if expected and digest != expected:
                raise RuntimeError(f"hash mismatch for {f['path']}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        lines.append(f"{expected}  {target.relative_to(OUT)}")
    (OUT / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    (OUT / "REVISION").write_text(f"{REPO} {revision}\n")
    scenes = sorted(p.name for p in OUT.iterdir() if p.is_dir())
    print(f"SICE test: {len(scenes)} scenes, {len(files)} files, revision {revision[:12]}")


if __name__ == "__main__":
    main()
