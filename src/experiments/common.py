"""Output folders, parallel map and table writing shared by the experiments."""

import csv
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# LOWLIGHT_RESULTS names another output folder, so a study on another pipeline setting keeps its own files
RESULTS = ROOT / os.environ.get("LOWLIGHT_RESULTS", "results")


def out_dir(name):
    d = RESULTS / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _init_worker():
    # one thread per process; the parallelism is across images
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"


def parallel_map(fn, items, workers, label=""):
    """map fn over items with a process pool, printing progress."""
    items = list(items)
    results = [None] * len(items)
    start = time.time()
    if workers <= 1:
        for k, item in enumerate(items):
            results[k] = fn(item)
            _progress(label, k + 1, len(items), start)
        return results
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker) as pool:
        for done, (k, res) in enumerate(pool.imap_unordered(_indexed, [(fn, k, it) for k, it in enumerate(items)]), 1):
            results[k] = res
            _progress(label, done, len(items), start)
    return results


def _indexed(args):
    fn, k, item = args
    return k, fn(item)


def _progress(label, done, total, start):
    if done == total or done % max(1, total // 20) == 0:
        print(f"  {label} {done}/{total} ({time.time() - start:.0f} s)", flush=True)


def write_csv(path, rows):
    rows = list(rows)
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def format_table(header, rows, floatfmt="{:.4f}"):
    """plain-text table with right-aligned columns."""
    cells = [[str(h) for h in header]]
    for r in rows:
        cells.append([floatfmt.format(v) if isinstance(v, float) else str(v) for v in r])
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]
    lines = ["  ".join(c.rjust(w) for c, w in zip(row, widths)) for row in cells]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


class Tee:
    """copy stdout to a log file for the duration of an experiment."""

    def __init__(self, path):
        self.file = open(path, "w")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def __enter__(self):
        sys.stdout = self
        return self

    def __exit__(self, *exc):
        sys.stdout = self.stdout
        self.file.close()
