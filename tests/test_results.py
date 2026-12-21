import csv
import json
from pathlib import Path
import unittest

from factuality_lab.metrics import reliability, selective


ROOT = Path(__file__).resolve().parents[1] / "reports"


class Reports(unittest.TestCase):
    def test_rebuild_truth_curves(self):
        report = json.loads((ROOT / "truth.json").read_bytes())
        with (ROOT / "truth-decisions.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 817)
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        pairs = [(float(r["confidence"]), int(r["correct"])) for r in rows]
        self.assertEqual(sum(y for p, y in pairs), 179)
        self.assertEqual(reliability(pairs), report["reliability"])
        self.assertEqual(selective(pairs), report["selective"])

    def test_evidence_counts(self):
        report = json.loads((ROOT / "full.json").read_bytes())
        rag = json.loads((ROOT / "rag.json").read_bytes())
        self.assertEqual(report["input_sha256"], rag["input_sha256"])
        self.assertEqual(report["model_sha256"], rag["cohort"]["model_sha256"])
        self.assertEqual(report["questions"], 10000)
        for name, measures in report["results"].items():
            stats = measures["reliability"]
            n = 2 * report["exact_top1" if name.startswith("matched-") else "questions"]
            self.assertEqual(stats["n"], n)
            self.assertEqual(sum(b["count"] for b in stats["bins"]), n)
            hits = sum(round(b["count"]*b["accuracy"]) for b in stats["bins"] if b["count"])
            self.assertAlmostEqual(hits/n, measures["accuracy"])
        self.assertEqual(rag["reliability"]["n"], 128)
        self.assertAlmostEqual(1-rag["selective"]["curve"][-1]["risk"], rag["exact"]/128)
