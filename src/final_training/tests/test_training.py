import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train_v8 import LABELS,clean_text,metrics,load_examples,assert_disjoint

class TrainingChecks(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(len(LABELS),7)
        self.assertEqual(len(set(LABELS)),7)
    def test_perfect(self):
        m=metrics(list(LABELS),list(LABELS))
        self.assertEqual(m['accuracy'],1)
        self.assertAlmostEqual(m['macro_f1'],1)
    def test_wrong(self):
        m=metrics(['anger','anger'],['neutral','neutral'])
        self.assertEqual(m['accuracy'],0)
    def test_persian_clean(self):
        self.assertEqual(clean_text('  يك   ناراحت  '),'یک ناراحت')
    def test_overlap_detected(self):
        with self.assertRaisesRegex(ValueError,'LEAKAGE'):
            assert_disjoint({'train':[{'text':'سلام'}],'val':[{'text':'سلام'}]})
    def test_real_data(self):
        d=Path(__file__).resolve().parents[1]/'data'
        datasets={'train':load_examples(d/'train_RELABELED.csv'),
                  'val':load_examples(d/'val_RELABELED.csv'),
                  'human':load_examples(d/'human_annotated_105_LOCAL.csv','human_label')}
        self.assertEqual(assert_disjoint(datasets),{'train':28250,'val':3531,'human':105})

if __name__=='__main__':unittest.main()
