"""Download SICE Part 2 (Cai, Gu, Zhang 2018) into data/sice2: the shots that
Zero-DCE was tested on, with their reference images.

Source: the original Part 2 archive (Dataset_Part2.rar, 4.9 GB, 229 sequences)
as shared on Google Drive by the PSENet authors
(github.com/VinAIResearch/PSENet-Image-Enhancement). The links of the original
release (goo.gl, Baidu) no longer resolve or need an account. No checksum is
published, so the SHA-256 below is that of the copy we used, and every run
checks it.

Shots (Guo et al. 2020): the images darker than a sequence's middle exposure,
the first floor((n - 1) / 2) of n. That is three of seven and four of nine, as
the Zero-DCE paper states; the copy also has sequences of 5, 6 and 8 images,
and the rule gives the paper's 767 shots. They are extracted to
data/sice2/<sequence>/<k>.JPG with the references in data/sice2/Label/, and
data/sice2/SHA256SUMS records every extracted file.

usage: .venv/bin/python -I tools/download_sice_part2.py [path to an already downloaded Dataset_Part2.rar]"""

import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

URL = "https://drive.usercontent.google.com/download?id=16VoHNPAZ5Js19zspjFOsKiGRrfkDgHoN&export=download&confirm=t"
SHA256 = "107bc7a8e321d1647439d8f271c4464763e4a1ab76939280854f19fbfe51e729"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sice2"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def selected(members):
    """archive members to extract: the darker half of every sequence and every label."""
    sequences, labels = {}, []
    for m in members:
        parts = m.split("/")
        if len(parts) == 3 and parts[0] == "Dataset_Part2" and parts[2]:
            if parts[1] == "Label":
                labels.append(m)
            else:
                sequences.setdefault(parts[1], []).append(m)
    shots = []
    for files in sequences.values():
        files = sorted(files, key=lambda m: int(m.rsplit("/", 1)[1].split(".")[0]))
        shots += files[:(len(files) - 1) // 2]
    return shots, labels


def main():
    archive = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "sice2_raw" / "Dataset_Part2.rar"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=600) as r, open(archive, "wb") as f:
            for block in iter(lambda: r.read(1 << 20), b""):
                f.write(block)
    digest = _sha256(archive)
    if digest != SHA256:
        raise RuntimeError(f"{archive}: SHA-256 {digest} is not the copy this study used")
    members = subprocess.run(["tar", "-tf", str(archive)], check=True, capture_output=True,
                             text=True).stdout.splitlines()
    shots, labels = selected(members)
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xf", str(archive), "-C", str(OUT), "--strip-components", "1", *shots, *labels],
                   check=True)
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name not in ("SHA256SUMS", "SOURCE"))
    (OUT / "SHA256SUMS").write_text("".join(f"{_sha256(p)}  {p.relative_to(OUT)}\n" for p in files))
    (OUT / "SOURCE").write_text(f"Dataset_Part2.rar sha256 {SHA256}\n{URL}\n")
    print(f"SICE Part 2: {len(shots)} shots of {len(labels)} sequences into {OUT}")


if __name__ == "__main__":
    main()
