"""Reproducible dataset selection, paired trials, profiling, and reports."""

from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
from itertools import repeat
import json
from pathlib import Path
import random
from statistics import fmean, median
from time import perf_counter

from .hybrid import ENHANCED, run_strategy
from .input_parser import load_problem
from .visualization import draw_comparison, draw_layout, draw_pairs, draw_trace, metric_caption


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8")


def make_split(files, seed):
    shuffled = sorted(files)
    random.Random(seed).shuffle(shuffled)
    size = len(shuffled)
    dev = (size * 70 + 50) // 100
    end_val = (size * 85 + 50) // 100
    return {"development": shuffled[:dev], "validation": shuffled[dev:end_val], "holdout": shuffled[end_val:]}


def select_datasets(data, split, seed, limit=None, requested=None, *, dataset_file=None):
    files = sorted(path for path in Path(data).glob("*.json") if path.is_file())
    if not files:
        raise ValueError(f"no JSON datasets in {data}")
    splits = make_split(files, seed)
    eligible = files if split == "all" else splits[split]
    if dataset_file is not None:
        names = dataset_file.read_text(encoding="utf-8-sig").split()
        if not names:
            raise ValueError(f"empty dataset list in {dataset_file}")
        manifest_ids = [name.removesuffix(".json") for name in names]
        requested = list(requested or ()) + manifest_ids
    if requested:
        wanted = set(requested)
        available = {path.stem for path in eligible}
        if missing := wanted - available:
            raise ValueError(f"dataset IDs absent from split {split}: {', '.join(sorted(missing))}")
        eligible = [path for path in eligible if path.stem in wanted]
    if limit is not None:
        eligible = eligible[:limit]
    if not eligible:
        raise ValueError(f"no selected datasets in split {split}")
    return eligible, {key: [path.stem for path in group] for key, group in splits.items()}


def variants(strategy, settings):
    names = ENHANCED if strategy == "enhanced" else (strategy,)
    if any(name not in ENHANCED for name in names):
        raise ValueError(f"unknown strategy {strategy!r}")
    return tuple((name, name, settings) for name in names)


def pair_diagnostics(analysis, selected=()):
    return {
        "quantity_feasible_pair_types": analysis.feasible_types,
        "evaluated_pair_types": analysis.evaluated_types,
        "candidate_distance_checks": analysis.distance_checks,
        "valid_candidate_contacts": analysis.valid_contacts,
        "groups": [[pattern.as_dict() for pattern in group] for group in analysis.groups],
        "selected": [{**pattern.as_dict(), "instances_per_set": count} for pattern, count in selected],
    }


def run_dataset(path, trials, out, save_solutions, show_artifacts, show_boxes):
    trial_rows = []
    compared_layouts = []
    for label, strategy, settings in trials:
        start = perf_counter()
        problem = load_problem(path)
        loaded = perf_counter()
        deadline = start + settings.time_limit
        # Reserve part of the budget for serialization and independent validation.
        cutoff = deadline - min(6.0, settings.time_limit * 0.05)
        result = run_strategy(problem, strategy, settings, cutoff, capture=show_artifacts)
        solution = result.solution
        assigned, encoded, report = solution.assignment, solution.payload, solution.validation
        finished = perf_counter()
        runtime = finished - start
        scored_sets = report.complete_sets if finished <= deadline else 0
        selected = result.selected
        paired_per_set = sum(2 * count for _, count in selected)
        pair_area_delta = sum(count * (pattern.envelope_area -
                              pattern.envelope_area / (1 - pattern.envelope_gain))
                              for pattern, count in selected)
        used_pairs = sum(len(unit.members) for unit in result.layout.units if len(unit.members) > 1)
        row = {
            "dataset_id": path.stem, "strategy": label, "complete_sets": scored_sets,
            "waste_area": problem.fabric_area - scored_sets * problem.set_area,
            "fabric_utilization": scored_sets * problem.set_area / problem.fabric_area,
            "runtime_seconds": runtime, "valid": report.valid, "validation_errors": report.errors,
            "runtime_limit_exceeded": finished > deadline, "search_budget_reached": finished >= cutoff,
            "area_bound": problem.area_bound, "piece_types": len(problem.pieces),
            "pieces_per_set": sum(piece.quantity for piece in problem.pieces),
            "placed_before_trimming": solution.placed_before_trimming,
            "pieces_exported": len(assigned),
            "number_of_iterations": result.profile["packing_attempts"],
            "initial_score": result.initial_score, "final_score": scored_sets,
            "improvement": scored_sets - result.initial_score, "pairing_enabled": result.pairing_enabled,
            "paired_pieces_exported": used_pairs,
            "selected_substrategies": [event["name"] for event in result.events],
            "stage_events": result.events,
            "pair_patterns_generated": result.analysis.generated,
            "pair_patterns_selected": len(selected), "paired_pieces_per_set": paired_per_set,
            "pair_envelope_area_delta_mm2_per_set": pair_area_delta,
            "pair_envelope_gain_mean": fmean([p.envelope_gain for p, _ in selected],
                                             weights=[count for _, count in selected]) if selected else None,
            "pair_types_feasible": result.analysis.feasible_types,
            "pair_types_evaluated": result.analysis.evaluated_types,
            "pair_distance_checks": result.analysis.distance_checks,
            "load_seconds": loaded - start, "export_seconds": solution.export_seconds,
            "validation_seconds": solution.validation_seconds,
        }
        row.update({key: value for key, value in result.profile.items() if key not in row})
        trial_rows.append(row)
        if save_solutions or show_artifacts:
            destination = out / "artifacts" / label / path.stem
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "solution.json").write_text(encoded, encoding="utf-8")
            dump(destination / "pairs.json", pair_diagnostics(result.analysis, selected))
            if show_artifacts:
                caption = metric_caption(scored_sets, row["fabric_utilization"], row["waste_area"],
                                         runtime, len(assigned), report.valid)
                draw_layout(destination / "layout.svg", problem, json.loads(encoded), report,
                            assigned, show_boxes, f"{path.stem} · {label}", caption)
                draw_pairs(destination, problem, result.analysis)
                draw_trace(destination / "stages", problem, result, show_boxes)
                compared_layouts.append((label, destination / "layout.svg", caption))
    if len(compared_layouts) > 1:
        draw_comparison(out / "comparisons" / f"{path.stem}.svg", path.stem, compared_layouts)
    return trial_rows


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["strategy"], []).append(row)
    summary = {"strategies": {}}
    best_counts, winners = {}, {}
    for row in rows:
        if row["valid"] and not row["runtime_limit_exceeded"]:
            name = row["dataset_id"]
            best_counts[name] = max(best_counts.get(name, 0), row["complete_sets"])
            candidate = (row["complete_sets"], -row["waste_area"], -row["runtime_seconds"])
            if name not in winners or candidate > winners[name][0]:
                winners[name] = (candidate, row["strategy"])
    for strategy, group in groups.items():
        def extreme(select):
            row = select(group, key=lambda item: item["fabric_utilization"])
            return {key: row[key] for key in ("dataset_id", "fabric_utilization", "complete_sets")}

        summary["strategies"][strategy] = {
            "datasets": len(group),
            "best": extreme(max), "worst": extreme(min),
            "total_waste_area": sum(row["waste_area"] for row in group),
            "average_waste_area": fmean(row["waste_area"] for row in group),
            "average_complete_sets": fmean(row["complete_sets"] for row in group),
            "total_complete_sets": sum(row["complete_sets"] for row in group),
            "average_fabric_utilization": fmean(row["fabric_utilization"] for row in group),
            "median_fabric_utilization": median(row["fabric_utilization"] for row in group),
            "datasets_at_best_sets": sum(row["valid"] and not row["runtime_limit_exceeded"] and
                                         row["complete_sets"] == best_counts.get(row["dataset_id"])
                                         for row in group),
            "dataset_wins": sum(name == strategy for _, name in winners.values()),
            "average_runtime_seconds": fmean(row["runtime_seconds"] for row in group),
            "max_runtime_seconds": max(row["runtime_seconds"] for row in group),
            "validity_rate": fmean(row["valid"] for row in group),
            "runtime_limits_exceeded": sum(row["runtime_limit_exceeded"] for row in group),
            "average_pair_seconds": fmean(row["pair_seconds"] for row in group),
            "average_nesting_seconds": fmean(row["nesting_seconds"] for row in group),
        }
    return summary


def write_reports(out, rows, metadata):
    summary = summarize(rows)
    dump(out / "results.json", rows)
    dump(out / "summary.json", {**metadata, **summary})
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as file:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                          for key, value in row.items()} for row in rows)
    lines = ["# Benchmark comparison", "",
             f"Split **{metadata['split']}**, seed **{metadata['seed']}**, "
             f"**{len(metadata['dataset_ids'])}** datasets. Runtime includes reading, search, export and validation.",
             "",
             "| Strategy | Total sets | Mean utilization | Median utilization | Total waste (mm²) | Mean runtime (s) | Valid | Wins by score and runtime |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, metrics in summary["strategies"].items():
        lines.append(f"| {name} | {metrics['total_complete_sets']} | "
                     f"{metrics['average_fabric_utilization']:.2%} | {metrics['median_fabric_utilization']:.2%} | "
                     f"{metrics['total_waste_area']:,.0f} | {metrics['average_runtime_seconds']:.3f} | "
                     f"{metrics['validity_rate']:.1%} | {metrics['dataset_wins']} |")
    lines += ["", "| Strategy | Best utilization (dataset, sets) | Worst utilization (dataset, sets) |",
              "|---|---|---|"]
    for name, metrics in summary["strategies"].items():
        parts = [f"{item['fabric_utilization']:.2%} ({item['dataset_id']}, {item['complete_sets']})"
                 for item in (metrics["best"], metrics["worst"])]
        lines.append(f"| {name} | {parts[0]} | {parts[1]} |")
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def benchmark(files, splits, split, requested_trials, out, workers=1, artifacts=1,
              save_solutions=False, boxes=False, seed=2026):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "splits.json", splits)
    metadata = {"split": split, "seed": seed, "dataset_ids": [p.stem for p in files],
                "workers": workers, "parameters": {label: asdict(settings)
                                                   for label, _, settings in requested_trials}}
    arguments = (files, repeat(requested_trials), repeat(out), repeat(save_solutions),
                 (index < artifacts for index in range(len(files))), repeat(boxes))

    def collect(pending):
        rows = []
        for batch in pending:
            rows.extend(batch)
            print(batch[0]["dataset_id"] + "  " + "  ".join(
                f"{row['strategy']}={row['complete_sets']} ({row['runtime_seconds']:.2f}s)"
                for row in batch), flush=True)
        return rows

    if workers == 1:
        rows = collect(map(run_dataset, *arguments))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = collect(pool.map(run_dataset, *arguments))
    return write_reports(out, rows, metadata)
