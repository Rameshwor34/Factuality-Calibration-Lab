import unittest
from factuality_lab.evidence import confidence, index


class Evidence(unittest.TestCase):
    def test_retrieve_only_query_terms(self):
        search = index(["tea tea", "red apple", "pear apple"])
        self.assertEqual(search("Red APPLE?"), 1)
        self.assertEqual(search("apple"), 1)
        self.assertIsNone(search("water"))

    def test_binary_semantics(self):
        self.assertEqual(confidence(0, 42), 1)
        self.assertEqual(confidence(1, 42), 1)
        self.assertLess(confidence(.5, 42), .1)

    def test_extractiveness_and_exact_are_distinct(self):
        from factuality_lab.rag import compare
        self.assertEqual(compare("New", "New York", "NEW York"), (False, True))
        self.assertEqual(compare("red", "Red.", "blue"), (True, False))
        self.assertEqual(compare("", "red", "red"), (False, False))
