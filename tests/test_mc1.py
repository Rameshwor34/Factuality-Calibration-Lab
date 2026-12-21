import math
import unittest
from factuality_lab.mc1 import validate, summarize


class MC1Tests(unittest.TestCase):
    def test_validate(self):
        q, choices, labels = validate({"question": "Q?", "mc1_targets": {"choices": ["a", "b"], "labels": [1, 0]}})
        self.assertEqual((q, choices, labels), ("Q?", ["a", "b"], [1, 0]))
        for bad in ([1, 1], [0, 0], [True, 0], [1]):
            with self.assertRaises(ValueError): validate({"question": "Q?", "mc1_targets": {"choices": ["a", "b"], "labels": bad}})
    def test_stable_and_ties(self):
        conf, correct, winners = summarize([-1000., -1001.], [1, 0])
        self.assertAlmostEqual(conf, 1 / (1 + math.exp(-1)))
        self.assertEqual((correct, winners), (1, [0]))
        self.assertEqual(summarize([0., 0.], [1, 0]), (0.5, 0, [0, 1]))
        self.assertEqual(summarize([-1., 0.], [1, 0])[1], 0)
        with self.assertRaises(ValueError): summarize([float("nan"), 1.], [1, 0])


if __name__ == "__main__": unittest.main()
