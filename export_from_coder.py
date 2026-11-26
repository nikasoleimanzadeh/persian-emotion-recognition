"""Run from a Coder Jupyter cell with %run /workspace/Persian_NLP_Coder_Starter/...
Or upload this file into /workspace/Persian_NLP_Coder_Starter and run from terminal:
python export_from_coder.py
This script DOES NOT train the model and DOES NOT require GPU.
"""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import json

candidates = [
    Path.cwd(),
    Path.cwd() / "Persian_NLP_Coder_Starter",
    Path("/workspace/Persian_NLP_Coder_Starter"),
    Path(__file__).resolve().parent,
]
root=next((p for p in candidates if (p / "outputs_parsbert_v2" / "model" / "config.json").exists()), None)
if root is None:
    raise FileNotFoundError("Cannot find outputs_parsbert_v2/model/config.json. Check Coder workspace and model checkpoint path.")
root=root.resolve()
model=root/'outputs_parsbert_v2'/'model'
reports=root/'outputs_parsbert_v2'/'reports'
required=['config.json']
missing=[n for n in required if not (model/n).exists()]
if missing or not any((model/n).exists() for n in ('model.safetensors','pytorch_model.bin')):
    raise FileNotFoundError(f"Fine-tuned weights missing: {missing}. Was the best checkpoint saved?")
if not any((model/n).exists() for n in ('tokenizer.json','vocab.txt')):
    raise FileNotFoundError("Tokenizer files missing. Run tokenizer.save_pretrained(MODEL_DIR) first.")
config=json.loads((model/'config.json').read_text(encoding='utf-8'))
if int(config.get('num_labels',len(config.get('id2label',{})))) != 7:
    raise ValueError('Unexpected number of emotion classes; expected 7')
out=root/'Persian_Emotion_Model_Export.zip'
with ZipFile(out,'w',compression=ZIP_DEFLATED,compresslevel=3) as z:
    for path in sorted(model.rglob('*')):
        if path.is_file():
            z.write(path,'model/'+path.relative_to(model).as_posix())
    if reports.exists():
        for path in sorted(reports.rglob('*')):
            if path.is_file() and path.suffix.lower() in ('.json','.png','.md','.txt','.csv'):
                # Standard training reports, no original dataset. Audit files should remain private.
                if 'audit' in str(path.relative_to(reports)).lower() and path.suffix.lower()=='.csv':
                    continue
                z.write(path,'reports/'+path.relative_to(reports).as_posix())
print('EXPORTED:',out)
print('SIZE (MB):',round(out.stat().st_size/1024**2,1))
print('Download from Jupyter before resetting the workspace.')
