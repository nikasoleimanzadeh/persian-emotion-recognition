import unittest
from inference import normalize_persian, CLASS_NAMES, PERSIAN_NAMES
class TestPersianPreprocessing(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize_persian("  من  مي روم  "), "من می روم")
        self.assertEqual(normalize_persian("كتاب"), "کتاب")
        self.assertEqual(normalize_persian(None), "")
    def test_classes(self):
        self.assertEqual(len(CLASS_NAMES), 7)
        self.assertEqual(set(CLASS_NAMES), set(PERSIAN_NAMES))
if __name__ == "__main__": unittest.main()
