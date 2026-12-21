import hashlib
import json
import math
import unittest

from factuality_lab.semantic_entropy import convert


def row(**overrides):
    return dict(id="q1", dataset="fixture", split="test", cluster_protocol="manual-v1",
                groups=["one", "one"], correct=1) | overrides


def encode(*rows):
    return "\n".join(map(json.dumps, rows)).encode()


class SemanticEntropyTests(unittest.TestCase):
    def test_endpoints_and_provenance(self):
        raw = encode(row(), row(id="q2", groups=["one", "two"], correct=0))
        left, right = convert(raw, required_samples=2)
        self.assertEqual((left["confidence"], right["confidence"]), (1.0, 0.0))
        self.assertEqual(left["source_sha256"], hashlib.sha256(raw).hexdigest())

    def test_cluster_names_do_not_change_entropy(self):
        raw = encode(row(groups=["a", "a", "b"]), row(id="q2", groups=["x", "y", "y"]))
        left, right = convert(raw, required_samples=3)
        expected = -(2 / 3 * math.log(2 / 3) + 1 / 3 * math.log(1 / 3))
        self.assertAlmostEqual(left["entropy_nats"], expected)
        self.assertEqual(left["confidence"], right["confidence"])

    def test_reject_invalid_and_mixed_cohorts(self):
        for items in [(row(correct=True),), (row(groups=["one", ""]),),
                      (row(groups=["one"]),), (row(), row()),
                      (row(), row(id="q2", cluster_protocol="other"))]:
            with self.subTest(rows=items), self.assertRaises(ValueError):
                convert(encode(*items), required_samples=2)
