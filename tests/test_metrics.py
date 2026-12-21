import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from factuality_lab.metrics import reliability, selective, bootstrap, empirical_semantic_entropy, geometric_token_probability
from factuality_lab.analyze import load


class MetricTests(unittest.TestCase):
    def test_reliability_edges_and_empty_bins(self):
        r = reliability([(0.0, 0), (1.0, 1)], 4)
        self.assertEqual(r["ece"], 0.0)
        self.assertEqual(r["brier"], 0.0)
        self.assertEqual([b["count"] for b in r["bins"]], [1, 0, 0, 1])
        self.assertIsNone(r["bins"][1]["accuracy"])

    def test_miscalibration_and_brier(self):
        r = reliability([(0.8, 1), (0.8, 0)], 2)
        self.assertAlmostEqual(r["ece"], 0.3)
        self.assertAlmostEqual(r["brier"], 0.34)

    def test_tied_confidences_are_indivisible(self):
        r = selective([(0.9, 1), (0.9, 0), (0.2, 0)])
        self.assertEqual([x["accepted"] for x in r["curve"]], [2, 3])
        self.assertAlmostEqual(r["aurc"], 2/3*0.5 + 1/3*2/3)
        self.assertEqual(r, selective([(0.9, 0), (0.9, 1), (0.2, 0)]))

    def test_bootstrap_is_seeded(self):
        pairs = [(0.2, 0), (0.8, 1), (0.7, 0)]
        self.assertEqual(bootstrap(pairs, 3, 30, 4), bootstrap(pairs, 3, 30, 4))
        self.assertLessEqual(*bootstrap(pairs, 3, 30, 4)["ece_95"])

    def test_proxies(self):
        self.assertAlmostEqual(empirical_semantic_entropy(["a", "a", "b", "b"]), math.log(2))
        self.assertAlmostEqual(geometric_token_probability([math.log(0.25), math.log(1)]), 0.5)
        with self.assertRaises(ValueError): empirical_semantic_entropy([])
        with self.assertRaises(ValueError): geometric_token_probability([0.1])

    def test_invalid_inputs(self):
        for pairs in ([], [(float("nan"), 1)], [(1.1, 1)], [(0.5, 2)], [(True, 1)]):
            with self.subTest(pairs=pairs), self.assertRaises(ValueError): reliability(pairs)
        with self.assertRaises(ValueError): reliability([(0.5, 1)], 0)
        with self.assertRaises(ValueError): bootstrap([(0.5, 1)], repeats=1)


class InputTests(unittest.TestCase):
    def test_cli_and_cohort_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/"in.jsonl"; output = Path(directory)/"out.json"
            row = dict(id="1", dataset="fixture", mode="closed-book", split="test", confidence_method="fixture", confidence=.8, correct=1)
            source.write_text(json.dumps(row), encoding="utf-8")
            subprocess.run([sys.executable, "-m", "factuality_lab.analyze", str(source), "--out", str(output), "--bootstrap", "3"], check=True)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["reliability"]["n"], 1)
            self.assertEqual(len(report["input_sha256"]), 64)
            source.write_text(json.dumps(row)+chr(10)+json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"): load(source)
            other = dict(row, id="2", split="validation")
            source.write_text(json.dumps(row)+chr(10)+json.dumps(other), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mixed"): load(source)


if __name__ == "__main__": unittest.main()
