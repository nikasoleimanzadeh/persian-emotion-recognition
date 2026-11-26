import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile
from install_model import validate

LABELS = ['happiness','sadness','surprise','anger','disgust','fear','neutral']

class TestInstaller(unittest.TestCase):
    def test_model_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory)
            (d/'config.json').write_text(json.dumps({'id2label':{str(i):v for i,v in enumerate(LABELS)}, 'num_labels':7}))
            (d/'model.safetensors').write_bytes(b'fake checkpoint for contract testing only')
            (d/'tokenizer.json').write_text('{}')
            self.assertEqual(validate(d)['num_labels'],7)
            (d/'model.safetensors').unlink()
            with self.assertRaises(FileNotFoundError):
                validate(d)
    def test_wrong_labels_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory)
            (d/'config.json').write_text(json.dumps({'id2label':{str(i):'LABEL_'+str(i) for i in range(7)}}))
            (d/'model.safetensors').write_bytes(b'fake checkpoint for contract testing only')
            (d/'tokenizer.json').write_text('{}')
            with self.assertRaises(ValueError):
                validate(d)
