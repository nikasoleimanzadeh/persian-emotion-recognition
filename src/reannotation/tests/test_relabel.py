import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import relabel_all as r

class TestRelabel(unittest.TestCase):
    def test_real_recovery_inputs(self):
        rows=r.all_rows()
        self.assertEqual(len(rows),35313)
        self.assertEqual(len({x['key_hash'] for x in rows}),35313)
        self.assertEqual([sum(x['split']==s for x in rows) for s in r.SPLITS],[28250,3531,3532])
        self.assertTrue(all(x['original_label'] in r.LABELS for x in rows))

    def test_single_label_parser(self):
        for s in r.LABELS:
            self.assertEqual(r.parse_qwen(s),s)
        self.assertEqual(r.parse_qwen('Label: anger'), 'anger')
        self.assertIsNone(r.parse_qwen('anger / sadness'))
        self.assertIsNone(r.parse_qwen(''))
        self.assertEqual(r.parse_qwen('ترس'),'fear')

    def test_unmappable_taxonomy_never_converted_to_disgust_neutral(self):
        base={'source_row':'5','split':'train','key_hash':'abcdef','text':'test',
              'original_label':'anger'}
        for raw in ('HATE','OTHER'):
            ret=r.adjudicate(base,{'raw':raw,'probs':{raw:0.99,'HAPPY':0.01}},
                             {'label':'sadness','parse_status':'valid'})
            self.assertEqual(ret['label'],'sadness')
            self.assertEqual(ret['method'],'qwen_taxonomy_unresolved')

    def test_high_conf_teacher_override_and_missing_qwen(self):
        source={'source_row':'5','split':'train','key_hash':'abcdef','text':'test','original_label':'neutral'}
        h={'raw':'FEAR','probs':{'FEAR':0.96,'HAPPY':0.04}}
        q={'label':'sadness','parse_status':'valid'}
        self.assertEqual(r.adjudicate(source,h,q)['label'],'fear')
        self.assertEqual(r.adjudicate(source,h,{'label':'anger','parse_status':'fallback'})['label'],'fear')

    def test_complete_final_export_using_stub_model_scores(self):
        rows=r.all_rows()
        teachers={x['key_hash']:{'raw':'OTHER','probs':{'OTHER':0.90,'HAPPY':0.10}} for x in rows}
        qwen={x['key_hash']:{'label':'neutral','parse_status':'valid'} for x in rows}
        with tempfile.TemporaryDirectory() as tempdir,patch.object(r,'OUT',Path(tempdir)):
            stats=r.finalize(rows,teachers,qwen)
            self.assertEqual(stats['total'],35313)
            self.assertEqual(stats['new_label_counts'],{'neutral':35313})
            for name in ['train_RELABELED.csv','val_RELABELED.csv','test_RELABELED.csv',
                         'ALL_35313_RELABELED_WITH_AUDIT.csv','REANNOTATED_DATASET_EXPORT.zip']:
                self.assertTrue((Path(tempdir)/name).is_file(),name)
            for name,n in [('train_RELABELED.csv',28250),('val_RELABELED.csv',3531),
                           ('test_RELABELED.csv',3532)]:
                data=r.read_csv(Path(tempdir)/name)
                self.assertEqual(len(data),n)
                self.assertTrue(all(x['label'] in r.LABELS for x in data))

if __name__=='__main__':unittest.main()
