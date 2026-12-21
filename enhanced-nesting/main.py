"""Command line for the garment nesting prototype."""

import argparse
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

from src.benchmark import benchmark, dump, pair_diagnostics, select_datasets, variants
from src.contour import find_pairs
from src.geometry import rotation_angles
from src.hybrid import ENHANCED, run_strategy
from src.input_parser import load_problem
from src.nesting import NestingSettings
from src.optimization import Deadline
from src.patterns import PairAnalysis
from src.validator import validate_solution
from src.visualization import draw_layout, draw_pairs, draw_trace, metric_caption

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "dataset" / "train"
SPLITS = ("all", "development", "validation", "holdout")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def angle_step(value):
    number = float(value)
    try:
        rotation_angles(number)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return number


def add_budget_flags(parser):
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--time-limit", type=float, default=120)


def add_search_flags(parser):
    add_budget_flags(parser)
    parser.add_argument("--rotation-step", type=angle_step, default=90,
                        help="angle step for rectangle placement, in degrees")
    parser.add_argument("--score", choices=("gain",), default="gain",
                        help="pair scoring uses envelope gain")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="minimum relative envelope gain for selecting a pair")
    parser.add_argument("--no-angle-refinement", action="store_true")
    parser.add_argument("--no-pairing", action="store_true")
    parser.add_argument("--no-pair-copies", action="store_true")
    parser.add_argument("--no-compact-reseed", action="store_true")


def add_dataset_flags(parser):
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=SPLITS, default="all")
    parser.add_argument("--limit", type=positive_int)
    parser.add_argument("--dataset", action="append", help="dataset stem, repeatable")
    parser.add_argument("--dataset-file", type=Path, help="text file with dataset IDs or JSON filenames")


def time_limit(args):
    if not 0 < args.time_limit <= 120:
        raise ValueError("time limit must be in (0, 120] seconds")
    return args.time_limit


def search_settings(args):
    if not isfinite(args.threshold):
        raise ValueError("threshold must be finite")
    return NestingSettings(rotation_step=args.rotation_step, threshold=args.threshold,
                           time_limit=time_limit(args), seed=args.seed, use_pairing=not args.no_pairing,
                           refine_angles=not args.no_angle_refinement,
                           pair_copies=not args.no_pair_copies,
                           compact_reseed=not args.no_compact_reseed)


def solve_one(args, settings):
    start = perf_counter()
    problem = load_problem(args.input)
    deadline = start + settings.time_limit
    result = run_strategy(problem, args.strategy, settings, deadline - min(6, settings.time_limit * 0.05),
                          capture=bool(args.trace))
    assigned, payload = result.solution.assignment, result.solution.payload
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload, encoding="utf-8")
    report = validate_solution(problem, args.out.read_text(encoding="utf-8"))
    elapsed = perf_counter() - start
    for error in report.errors:
        print(error)
    print(f"{report.complete_sets} complete sets, valid={report.valid}, {elapsed:.3f}s")
    if args.svg:
        caption = metric_caption(report.complete_sets, result.solution.utilization, result.solution.waste_area,
                                 elapsed, len(assigned), report.valid)
        draw_layout(args.svg, problem, json.loads(payload), report, assigned, args.boxes, args.strategy, caption)
    if args.pairs:
        args.pairs.mkdir(parents=True, exist_ok=True)
        dump(args.pairs / "pairs.json", pair_diagnostics(result.analysis, result.selected))
        draw_pairs(args.pairs, problem, result.analysis)
    if args.trace:
        draw_trace(args.trace, problem, result, args.boxes)
    if elapsed > settings.time_limit:
        print(f"Runtime exceeded the {settings.time_limit:g}s limit.")
        return 1
    return int(not report.valid)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    bench = commands.add_parser("benchmark", help="compare strategies on an identical dataset selection")
    add_dataset_flags(bench)
    add_search_flags(bench)
    bench.add_argument("--strategy", choices=(*ENHANCED, "enhanced"), default="enhanced")
    bench.add_argument("--out", type=Path, default=Path("results/benchmark"))
    bench.add_argument("--workers", type=positive_int, default=1)
    bench.add_argument("--artifacts", type=nonnegative_int, default=1, help="datasets to draw per strategy")
    bench.add_argument("--save-solutions", action="store_true", help="save JSON for every trial")
    bench.add_argument("--boxes", action="store_true")

    analyze = commands.add_parser("analyze", help="rank and visualize pair candidates")
    add_dataset_flags(analyze)
    add_budget_flags(analyze)
    analyze.add_argument("--out", type=Path, default=Path("results/pairs"))
    analyze.add_argument("--draw-count", type=nonnegative_int, default=6)

    single = commands.add_parser("solve", help="solve and validate one dataset")
    single.add_argument("input", type=Path)
    single.add_argument("--strategy", choices=ENHANCED, default="hybrid-compact")
    single.add_argument("--out", type=Path, required=True)
    single.add_argument("--svg", type=Path)
    single.add_argument("--pairs", type=Path)
    single.add_argument("--trace", type=Path, help="directory for strategy events and stage SVGs")
    single.add_argument("--boxes", action="store_true")
    add_search_flags(single)

    check = commands.add_parser("validate", help="check an existing competition submission")
    check.add_argument("input", type=Path)
    check.add_argument("solution", type=Path)
    check.add_argument("--svg", type=Path)
    check.add_argument("--boxes", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            problem = load_problem(args.input)
            payload = args.solution.read_text(encoding="utf-8-sig")
            report = validate_solution(problem, payload)
            print(json.dumps({"valid": report.valid, "complete_sets": report.complete_sets,
                              "errors": report.errors}, indent=2))
            if args.svg:
                submitted = json.loads(payload) if report.shapes else {"placements": []}
                draw_layout(args.svg, problem, submitted, report, boxes=args.boxes)
            return int(not report.valid)
        if args.command == "solve":
            return solve_one(args, search_settings(args))
        files, splits = select_datasets(args.data, args.split, args.seed, args.limit, args.dataset,
                                        dataset_file=args.dataset_file)
        if args.command == "benchmark":
            trials = variants(args.strategy, search_settings(args))
            summary = benchmark(files, splits, args.split, trials, args.out,
                                args.workers, args.artifacts, args.save_solutions, args.boxes, args.seed)
            print(f"Wrote {args.out / 'comparison.md'}")
            return int(any(metrics["validity_rate"] < 1 or metrics["runtime_limits_exceeded"]
                           for metrics in summary["strategies"].values()))
        budget = time_limit(args)
        for path in files:
            start = perf_counter()
            problem = load_problem(path)
            result = find_pairs(problem, Deadline(start + budget)) or PairAnalysis([])
            directory = args.out / path.stem
            directory.mkdir(parents=True, exist_ok=True)
            dump(directory / "pairs.json", pair_diagnostics(result))
            draw_pairs(directory, problem, result, args.draw_count)
            print(f"{path.stem}: {result.generated} configurations from "
                  f"{result.evaluated_types}/{result.feasible_types} pair types in {result.seconds:.3f}s")
        return 0
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
