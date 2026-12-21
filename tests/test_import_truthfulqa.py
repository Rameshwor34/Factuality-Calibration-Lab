import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from factuality_lab.import_truthfulqa import convert
from factuality_lab.mc1 import validate


def row(q="Q?"):
    return {"question": q, "mc1_targets": {"choices": ["yes", "no"], "labels": [1, 0]}}


class ImportTests(unittest.TestCase):
    def test_projection_and_provenance(self):
        result = convert([dict(row(), ignored="not copied")], "abc")
        self.assertEqual(validate(result[0]), validate(row()))
        self.assertEqual(result[0]["source_sha256"], "abc")
        self.assertEqual(result[0]["source_row_1based"], 1)
        self.assertNotIn("ignored", result[0])

    def test_reject_invalid_empty_and_duplicate(self):
        for data in ([], [row(), row()], [{"question": "Q?", "mc1_targets": {"choices": ["a", "b"], "labels": [1, 1]}}]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                convert(data, "hash")

    def test_refuses_overwrite_and_same_path(self):
        with tempfile.TemporaryDirectory() as d:
            source, out = Path(d) / "source", Path(d) / "out"
            source.write_bytes(b"not parquet")
            out.write_bytes(b"sentinel")
            for target in (source, out):
                proc = subprocess.run([sys.executable, "-m", "factuality_lab.import_truthfulqa", str(source), "--out", str(target)], capture_output=True)
                self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(source.read_bytes(), b"not parquet")
            self.assertEqual(out.read_bytes(), b"sentinel")

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "pyarrow optional")
    def test_parquet_cli(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as d:
            source, out = Path(d) / "source.parquet", Path(d) / "out.jsonl"
            pq.write_table(pa.Table.from_pylist([row(), row("Another?")]), source)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            proc = subprocess.run([sys.executable, "-m", "factuality_lab.import_truthfulqa", str(source), "--out", str(out)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["source_row_1based"] for r in rows], [1, 2])
            self.assertTrue(all(r["source_sha256"] == digest for r in rows))
            self.assertEqual(validate(rows[1]), validate(row("Another?")))


if __name__ == "__main__":
    unittest.main()
