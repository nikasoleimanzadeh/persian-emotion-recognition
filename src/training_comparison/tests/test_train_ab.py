import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train_ab import make_metrics,enforce_data_invariants,LABELS

class TestAB(unittest.TestCase):
    def test_perfect(self):
        result=make_metrics(list(LABELS),list(LABELS))
        self.assertEqual(result['accuracy'],1)
        self.assertEqual(result['macro_f1'],1)
    def test_wrong(self):
        result=make_metrics(['anger','anger'],['fear','fear'])
        self.assertEqual(result['accuracy'],0)
    def test_counts(self):
        result=make_metrics(['anger','sadness','anger'],['anger','anger','anger'])
        self.assertAlmostEqual(result['accuracy'],2/3,places=5)
        self.assertEqual(result['per_class']['anger']['support'],2)
    def test_filter_subset(self):
        b=[{'text':'a','label':'anger'},{'text':'b','label':'neutral'}]
        enforce_data_invariants(b,[b[0]],[{'text':'c','label':'fear'}])
    def test_modified_labels_rejected(self):
        b=[{'text':'a','label':'anger'}]
        with self.assertRaises(ValueError):
            enforce_data_invariants(b,[{'text':'a','label':'sadness'}],[{'text':'b','label':'sadness'}])
    def test_validation_leak_rejected(self):
        b=[{'text':'a','label':'anger'}]
        with self.assertRaises(ValueError):
            enforce_data_invariants(b,b,[{'text':'a','label':'anger'}])

if __name__=='__main__':unittest.main()
