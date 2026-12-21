"""Check saved benchmark layouts with the Hackathon2026 validator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = PROJECT / "dataset" / "train"
sys.path.insert(0, str(PROJECT))
from nesting.checker import check
from nesting.geometry import load_problem


def audit(row, output, data):
    name, dataset = row["strategy"], row["dataset_id"]
    problem = load_problem(data / (dataset+".json"))
    path = output / "artifacts" / name / dataset / "solution.json"
    report = check(problem, json.loads(path.read_text(encoding="utf-8")))
    if (not report.valid or report.n_strict != row["complete_sets"]
            or abs(report.utilization - row["fabric_utilization"]) > 1e-9):
        raise ValueError(f"{name} {dataset} failed cross-check, {report.to_dict()}")
    return name, dataset, report.n_strict, report.utilization, report.min_gap, report.min_edge_margin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="benchmark directory with saved solutions")
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    rows = json.loads((args.output / "results.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor(max_workers=min(6, len(rows))) as pool:
        checked = list(pool.map(partial(audit, output=args.output, data=args.data), rows))
    with (args.output / "cross-check.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["strategy", "dataset_id", "sets", "utilization", "minimum_gap", "edge_margin"])
        writer.writerows(checked)
    print(len(checked), "layouts verified")


if __name__ == "__main__":
    main()
