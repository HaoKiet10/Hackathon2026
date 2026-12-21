"""Pick the fixed train / validation split of the 1000 training files.

    python scripts/make_splits.py    # writes validation/{train,val,quick}.txt from out/baseline/results.csv

Validation: the files are sorted by baseline utilisation (a proxy for how hard a file is) and cut
into 32 equal bins; one file is drawn from each bin with a fixed seed, so the set spans easy to
hard. The hardest file is always included. quick.txt is every 4th validation file (8 files).
Training: the other 968 files. Tune and fit anything learned on train only; compare versions on
val. tune.txt: 32 training files picked from train the same way (own seed), for tuning solver
settings at the real time limit. The lists are committed, so this only needs re-running to change
the split.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "validation"
N_VAL = 32
QUICK_EVERY = 4
SEED = 2026
TUNE_SEED = 2027


def select(results_csv: Path, among: set[str] | None = None, seed: int = SEED) -> list[str]:
    rows = list(csv.DictReader(open(results_csv, encoding="utf-8")))
    if among is not None:
        rows = [r for r in rows if r["file"] in among]
    rows.sort(key=lambda r: (float(r["utilization"]), r["file"]))
    rng = random.Random(seed)
    picked = []
    for b in range(N_VAL):
        lo = b * len(rows) // N_VAL
        hi = (b + 1) * len(rows) // N_VAL
        picked.append(rows[lo]["file"] if b == 0 else rng.choice(rows[lo:hi])["file"])
    return picked  # hardest (lowest baseline utilisation) first


def write_list(path: Path, names: list[str]) -> None:
    path.write_text("".join(n + "\n" for n in names), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=str(ROOT / "out" / "baseline" / "results.csv"))
    a = ap.parse_args(argv)
    all_files = sorted(r["file"] for r in csv.DictReader(open(a.results, encoding="utf-8")))
    val = select(Path(a.results))
    train = [f for f in all_files if f not in set(val)]
    SPLITS.mkdir(exist_ok=True)
    write_list(SPLITS / "val.txt", val)
    write_list(SPLITS / "quick.txt", val[::QUICK_EVERY])
    write_list(SPLITS / "train.txt", train)
    tune = select(Path(a.results), among=set(train), seed=TUNE_SEED)
    write_list(SPLITS / "tune.txt", tune)
    print(f"train {len(train)}  val {len(val)}  quick {len(val[::QUICK_EVERY])}  tune {len(tune)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
