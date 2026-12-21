import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class AnalyzeOutputTests(unittest.TestCase):
    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "report.json"
            out.write_text("keep", encoding="utf-8")
            result = subprocess.run([sys.executable, "-m", "factuality_lab.analyze", str(ROOT / "examples" / "synthetic.jsonl"), "--out", str(out)], cwd=ROOT, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("output already exists", result.stderr)
            self.assertEqual(out.read_text(encoding="utf-8"), "keep")

if __name__ == "__main__":
    unittest.main()
