import json
from pathlib import Path
import tempfile
import unittest
from xml.etree import ElementTree

from src.benchmark import benchmark, make_split, select_datasets, variants
from src.hybrid import ENHANCED
from src.input_parser import problem_from_dict
from src.nesting import NestingSettings
from src.validator import validate_solution
from src.visualization import draw_layout


class BenchmarkTests(unittest.TestCase):
    def test_split_is_disjoint_and_reproducible(self):
        files = [Path(f"set_{i:06d}.json") for i in range(1000)]
        split = make_split(files, 2026)
        self.assertEqual([len(group) for group in split.values()], [700, 150, 150])
        self.assertEqual(len(set().union(*split.values())), 1000)
        self.assertEqual(make_split(list(reversed(files)), 2026), split)
        self.assertNotEqual(make_split(files, 2027), split)

    def test_dataset_file_selects_ids_and_rejects_empty_lists(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("a", "b", "c", "d"):
                (root / f"{name}.json").touch()
            manifest = root / "cases.txt"
            manifest.write_text("c.json\n\na\n", encoding="utf-8-sig")
            files, _ = select_datasets(root, "all", 2026, requested=["d"], dataset_file=manifest)
            self.assertEqual([p.stem for p in files], ["a", "c", "d"])
            manifest.write_text("missing.json\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "absent from split all: missing"):
                select_datasets(root, "all", 2026, dataset_file=manifest)
            manifest.write_text("\n \n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "empty dataset list"):
                select_datasets(root, "all", 2026, dataset_file=manifest)

    def test_paired_reports_and_artifacts(self):
        fixture = {"L": 11, "W": 9, "pieces": [
            {"id": "c", "radius": 1, "quantity": 2},
            {"id": "p<&", "vertices": [[0, 0], [2, 0], [1, 2]], "quantity": 1},
        ]}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("a", "b"):
                (root / f"{name}.json").write_text(json.dumps(fixture), encoding="utf-8")
            files, splits = select_datasets(root, "all", 4)
            result_dir = root / "out"
            summary = benchmark(files, splits, "all", variants("enhanced", NestingSettings(time_limit=5, compact_reseed=False)),
                                result_dir, artifacts=1, boxes=True, seed=4)
            self.assertEqual(tuple(summary["strategies"]), ENHANCED)
            for metrics in summary["strategies"].values():
                self.assertEqual(metrics["datasets"], 2)
                self.assertEqual(metrics["validity_rate"], 1)
            self.assertTrue((result_dir / "results.csv").is_file())
            self.assertTrue((result_dir / "comparison.md").is_file())
            for path in (result_dir / "artifacts").rglob("*.svg"):
                ElementTree.parse(path)
            ElementTree.parse(result_dir / "comparisons" / "a.svg")

    def test_svg_highlights_gap_violation(self):
        problem = problem_from_dict({"L": 10, "W": 8, "pieces": [
            {"id": "c", "radius": 1, "quantity": 1}]})
        submitted = {"placements": [
            {"set_id": 1, "piece_id": "c", "center": [2, 2]},
            {"set_id": 2, "piece_id": "c", "center": [4.5, 2]},
        ]}
        report = validate_solution(problem, submitted)
        self.assertFalse(report.valid)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "invalid.svg"
            draw_layout(path, problem, submitted, report)
            svg = ElementTree.parse(path)
            circles = svg.findall("{http://www.w3.org/2000/svg}circle")
            self.assertEqual([circle.attrib["stroke"] for circle in circles], ["#a01818", "#a01818"])
