import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_label_audit as qa

class LabelAuditTests(unittest.TestCase):
    def test_taxonomy_not_forced(self):
        self.assertEqual(qa.flag_prediction('neutral','OTHER',.99,.80),'taxonomy_unresolved')
        self.assertEqual(qa.flag_prediction('disgust','HATE',.98,.70),'taxonomy_unresolved')
    def test_confident_disagreement(self):
        self.assertEqual(qa.flag_prediction('sadness','ANGRY',.96,.59),'strong_conflict')
        self.assertEqual(qa.flag_prediction('sadness','ANGRY',.60,.30),'disagreement_uncertain')
    def test_agreement(self):
        self.assertEqual(qa.flag_prediction('anger','ANGRY',.85,.60),'strong_agreement')
        self.assertEqual(qa.flag_prediction('fear','FEAR',.55,.30),'weak_agreement')
    def test_raw_row(self):
        src={'source_row':'10','key_hash':'abc','text':'سلام','label':'anger'}
        probs={k:.001 for k in list(qa.EXACT_MAP)+['HATE','OTHER']}
        probs['ANGRY']=.994
        row=qa.create_raw_row(src,probs)
        self.assertEqual(row['flag'],'strong_agreement')
        self.assertEqual(row['source_probability_if_exact'],'0.9940000')
    def test_resume_alignment(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'partial.csv'
            with p.open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,fieldnames=qa.RAW_COLUMNS);w.writeheader()
                w.writerow({'key_hash':'abc','source_label':'anger'})
            self.assertEqual(qa.read_previous(p,[{'key_hash':'abc','label':'anger'}]),1)
            with self.assertRaises(ValueError):
                qa.read_previous(p,[{'key_hash':'different','label':'anger'}])

if __name__=='__main__':unittest.main()
