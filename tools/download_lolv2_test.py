"""Download only the two test folders of LOL-v2 (Yang et al. 2021) into
data/lolv2, without fetching the whole 1 GB archive: the zip's central
directory and the wanted members are read with HTTP range requests.

The archive is the copy linked from the Retinexformer repository
(github.com/caiyuanhao1998/Retinexformer). Each extracted file's CRC is
checked by zipfile, and a sha256 list is written next to the images.

With --tune it fetches instead the 40 synthetic training pairs of the fifth
amendment (docs/variants_and_protocol.md): the sorted names of
Synthetic/Train/Low, permuted with numpy.random.default_rng(2026), first 40,
into data/lolv2/synthetic_train (about 20 MB).

usage: .venv/bin/python tools/download_lolv2_test.py [--tune]"""

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

URL = "https://drive.usercontent.google.com/download?id=1Ou9EljYZW8o5dbDCf9R34FS8Pd8kEp2U&export=download&confirm=t"
WANTED = {"LOLv2/Real_captured/Test/": "real", "LOLv2/Synthetic/Test/": "synthetic"}
OUT = Path(__file__).resolve().parents[1] / "data" / "lolv2"
TRAIN = "LOLv2/Synthetic/Train/"
N_TUNE = 40
TUNE_SEED = 2026


class RangeFile(io.RawIOBase):
    """read-only, seekable view of a remote file through range requests."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"})) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size or len(buf) == 0:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req) as r:
            data = r.read()
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def tune_names(archive):
    """the 40 synthetic training pairs of the fifth amendment."""
    names = sorted(i.filename[len(TRAIN + "Low/"):] for i in archive.infolist()
                   if i.filename.startswith(TRAIN + "Low/") and not i.is_dir())
    order = np.random.default_rng(TUNE_SEED).permutation(len(names))
    return sorted(names[k] for k in order[:N_TUNE])


def download_tune(archive):
    out = OUT / "synthetic_train"
    lines = []
    for name in tune_names(archive):
        for folder in ("Low", "Normal"):
            data = archive.read(f"{TRAIN}{folder}/{name}")  # raises on a CRC mismatch
            target = out / folder.lower() / name.lower()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            lines.append(f"{hashlib.sha256(data).hexdigest()}  {target.relative_to(out)}")
    (out / "SHA256SUMS").write_text("\n".join(sorted(lines, key=lambda s: s.split()[1])) + "\n")
    print(f"LOL-v2 synthetic train (tune): {len(list((out / 'low').glob('*.png')))} pairs in {out}")


def main():
    archive = zipfile.ZipFile(io.BufferedReader(RangeFile(URL), buffer_size=1 << 22))
    if "--tune" in sys.argv[1:]:
        download_tune(archive)
        return
    lines = []
    for info in archive.infolist():
        prefix = next((p for p in WANTED if info.filename.startswith(p)), None)
        if prefix is None or info.is_dir():
            continue
        target = OUT / WANTED[prefix] / info.filename[len(prefix):].lower()  # low/, normal/
        target.parent.mkdir(parents=True, exist_ok=True)
        data = archive.read(info)  # raises on a CRC mismatch
        target.write_bytes(data)
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {target.relative_to(OUT)}")
    (OUT / "SHA256SUMS").write_text("\n".join(sorted(lines, key=lambda s: s.split()[1])) + "\n")
    for name in WANTED.values():
        print(f"LOL-v2 {name}: {len(list((OUT / name / 'low').glob('*.png')))} low, "
              f"{len(list((OUT / name / 'normal').glob('*.png')))} normal images")


if __name__ == "__main__":
    main()
