import json
import tempfile
import unittest
from pathlib import Path
from factuality_lab.analyze import load
from factuality_lab.mc1 import fingerprint_model


class ProvenanceTests(unittest.TestCase):
    def test_fingerprint_changes_with_weights_and_ignores_unrelated(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "config.json").write_text("{}")
            (p / "weights.bin").write_bytes(b"abc")
            first = fingerprint_model(p)
            (p / "unrelated.tmp").write_text("ignored")
            self.assertEqual(first, fingerprint_model(p))
            (p / "weights.bin").write_bytes(b"abd")
            self.assertNotEqual(first, fingerprint_model(p))
    def test_mixed_and_missing_model_rejected(self):
        row = dict(id="a", dataset="d", mode="closed", split="test", confidence_method="c", confidence=0.5, correct=1, model="m")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "data.jsonl"
            for second in (dict(row, id="b", model="other"), {k:v for k,v in dict(row, id="b").items() if k != "model"}):
                p.write_text(json.dumps(row) + "\n" + json.dumps(second) + "\n")
                with self.assertRaises(ValueError): load(p)
            p.write_text(json.dumps(row) + "\n")
            self.assertEqual(load(p)[1]["model"], "m")


if __name__ == "__main__": unittest.main()
