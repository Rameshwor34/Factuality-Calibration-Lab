import sys
import tempfile
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch
from factuality_lab.mc1 import score_option

class MergeTokenizer:
    def encode(self, value, add_special_tokens=False):
        return {"P": [1], " C": [2], "P C": [3]}[value]

class SafetyTests(unittest.TestCase):
    def test_token_boundary_merge_rejected(self):
        with patch.dict(sys.modules, {"torch": object()}):
            with self.assertRaisesRegex(ValueError, "boundary"):
                score_option(None, MergeTokenizer(), "P", "C", "cpu", 20)

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "output.jsonl"
            out.write_text("keep", encoding="utf-8")
            cmd = [sys.executable, "-m", "factuality_lab.mc1", "examples/mc1-synthetic.jsonl", "--out", str(out), "--model", "missing", "--model-id", "test", "--dataset", "synthetic"]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("output already exists", result.stderr)
            self.assertEqual(out.read_text(encoding="utf-8"), "keep")
