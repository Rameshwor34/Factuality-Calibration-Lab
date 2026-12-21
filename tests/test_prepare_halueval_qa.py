import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from factuality_lab.prepare_halueval_qa import convert
from factuality_lab.mc1 import validate


def sample():
    return {"knowledge": "Evidence.", "question": "Question?", "right_answer": "Correct.", "hallucinated_answer": "Invented."}


class PrepareTests(unittest.TestCase):
    def test_pair_and_provenance(self):
        rows = convert([sample()], "abc")
        self.assertEqual(len(rows), 2)
        self.assertEqual([r["mc1_targets"]["labels"] for r in rows], [[1, 0], [0, 1]])
        self.assertEqual([r["source_variant"] for r in rows], ["right_answer", "hallucinated_answer"])
        self.assertTrue(all(r["source_sha256"] == "abc" and r["source_row_1based"] == 1 for r in rows))
        self.assertTrue(all(chr(10) in r["question"] for r in rows))
        self.assertTrue(all("right_answer" not in r["question"] and "hallucinated_answer" not in r["question"] for r in rows))
        for r in rows:
            validate(r)

    def test_invalid_and_duplicate(self):
        for data in ([], [dict(sample(), knowledge="")], [sample(), sample()], [dict(sample(), hallucinated_answer="Correct.")]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                convert(data, "hash")

    def test_cli_and_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            source, out = Path(d) / "input", Path(d) / "output"
            source.write_text(json.dumps(sample()) + chr(10), encoding="utf-8")
            cmd = [sys.executable, "-m", "factuality_lab.prepare_halueval_qa", str(source), "--out", str(out)]
            first = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            before = out.read_bytes()
            self.assertEqual(len(before.splitlines()), 2)
            second = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual(out.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
