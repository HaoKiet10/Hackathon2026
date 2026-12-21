"""Run a solver over many input files, check every result, and summarise.

Usage:  python scripts/evaluate.py [val|quick|train|<folder>] [--solver baseline] [--out DIR] [--limit 50]
The default input is the validation split (validation/val.txt, 32 files). A split name reads its
list from validation/ and the files from dataset/train. Writes <out>/<name>.json per input and
<out>/results.csv (default out/<solver>_<split>), prints a summary.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import statistics as st
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nesting.checker import check  # noqa: E402
from nesting.geometry import load_problem  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "quick", "tune")


def input_files(source: str) -> list[Path]:
    if source in SPLITS:
        names = (ROOT / "validation" / f"{source}.txt").read_text(encoding="utf-8").split()
        train = ROOT / "dataset" / "train"
        if not train.exists():
            sys.exit(f"{train} not found: clone the dataset first (see README)")
        return [train / n for n in names]
    return sorted(Path(source).glob("*.json"))


def run_one(args):
    path, solver_name, out_dir, time_limit = args
    solver = importlib.import_module(f"nesting.{solver_name}")
    problem = load_problem(path)
    t0 = time.perf_counter()
    sol = solver.solve(problem, time_limit)
    secs = time.perf_counter() - t0
    out_path = Path(out_dir) / Path(path).name
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(sol, f)
    rep = check(problem, sol)
    return {
        "file": Path(path).name, "n": rep.n, "area_bound": problem.area_upper_bound,
        "waste_area": round(rep.waste_area, 2), "utilization": round(rep.utilization, 5),
        "valid": rep.valid, "errors": len(rep.errors), "seconds": round(secs, 3),
        "min_gap": rep.min_gap, "min_edge_margin": rep.min_edge_margin,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", default="val", help="train | val | quick | tune | a folder of inputs")
    ap.add_argument("--solver", default="baseline")
    ap.add_argument("--out", default=None, help="default out/<solver>_<source>")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--time-limit", type=float, default=100.0)
    ap.add_argument("--workers", type=int, default=0, help="0 = one per CPU")
    a = ap.parse_args()
    files = input_files(a.source)
    if a.out is None:
        a.out = str(ROOT / "out" / f"{a.solver}_{Path(a.source).name}")
    if a.limit:
        files = files[: a.limit]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), a.solver, a.out, a.time_limit) for f in files]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers or None) as ex:
        rows = list(ex.map(run_one, jobs, chunksize=4))
    with open(Path(a.out) / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    util = [r["utilization"] for r in rows]
    gap_to_bound = [r["area_bound"] - r["n"] for r in rows]
    print(f"files: {len(rows)}  wall time: {time.perf_counter() - t0:.1f}s")
    print(f"valid: {sum(r['valid'] for r in rows)}/{len(rows)}")
    print(f"total sets: {sum(r['n'] for r in rows)}")
    print(f"total WA: {sum(r['waste_area'] for r in rows):,.0f} mm2")
    print(f"utilization: mean {st.mean(util):.4f}  median {st.median(util):.4f}  min {min(util):.4f}  max {max(util):.4f}")
    print(f"sets below area bound: mean {st.mean(gap_to_bound):.2f}  max {max(gap_to_bound)}")
    secs = [r["seconds"] for r in rows]
    print(f"seconds per file: mean {st.mean(secs):.2f}  max {max(secs):.2f}")
    print(f"min gap seen: {min(r['min_gap'] for r in rows if r['min_gap'] is not None):.6f}  "
          f"min edge margin: {min(r['min_edge_margin'] for r in rows if r['min_edge_margin'] is not None):.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
