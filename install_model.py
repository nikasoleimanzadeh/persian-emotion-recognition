"""Safe, idempotent installer for the exported fine-tuned ParsBERT checkpoint.

Usage: python install_model.py [optional-export-zip]
Place the export ZIP in the project root or pass its path explicitly.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile, BadZipFile

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'model'
EXPECTED = 'Persian_Emotion_Model_Export.zip'
LABELS = {'happiness', 'sadness', 'surprise', 'anger', 'disgust', 'fear', 'neutral'}


def validate(model_dir: Path) -> dict:
    config_path = model_dir / 'config.json'
    if not config_path.is_file():
        raise FileNotFoundError(f'Missing {config_path}')
    if not any((model_dir / name).is_file() for name in ('model.safetensors', 'pytorch_model.bin')):
        raise FileNotFoundError('Missing fine-tuned model.safetensors / pytorch_model.bin')
    if not any((model_dir / name).is_file() for name in ('tokenizer.json', 'vocab.txt')):
        raise FileNotFoundError('Missing tokenizer.json / vocab.txt')
    data = json.loads(config_path.read_text(encoding='utf-8'))
    raw = data.get('id2label') or {}
    labels = [str(raw.get(str(i), raw.get(i, ''))).lower() for i in range(7)]
    if set(labels) != LABELS or len(set(labels)) != 7:
        raise ValueError(f'This is not the expected 7-class fine-tuned checkpoint: {labels}')
    return data


def install(zip_path: Path) -> None:
    if not zip_path.exists():
        raise FileNotFoundError(f'Place {EXPECTED} beside start_windows.ps1, or pass its path here: {zip_path}')
    with tempfile.TemporaryDirectory(prefix='xpass_parsbert_') as tmp:
        staging = Path(tmp) / 'model'
        staging.mkdir()
        with ZipFile(zip_path, 'r') as archive:
            members = [m for m in archive.infolist() if not m.is_dir() and m.filename.startswith('model/')]
            if not members:
                raise ValueError('ZIP has no model/ directory. Use the Coder model export, not the app ZIP.')
            if sum(m.file_size for m in members) > 2 * 1024**3:
                raise ValueError('Uncompressed model files unexpectedly exceed 2 GiB')
            for member in members:
                relative = Path(member.filename).relative_to('model')
                if any(part in ('..', '') for part in relative.parts) or relative.is_absolute() or len(relative.parts) != 1:
                    raise ValueError(f'Unexpected checkpoint file path: {member.filename}')
                with archive.open(member) as src, (staging / relative.name).open('wb') as dst:
                    shutil.copyfileobj(src, dst)
        validate(staging)
        MODEL.mkdir(exist_ok=True)
        # Move only validated checkpoint files; don't erase anything else.
        for src in staging.iterdir():
            os.replace(src, MODEL / src.name)
        validate(MODEL)
    print('PASS: Fine-tuned ParsBERT checkpoint installed at:', MODEL)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip_path', nargs='?', default=str(ROOT / EXPECTED))
    args = parser.parse_args()
    if (MODEL / 'config.json').exists() and not Path(args.zip_path).exists():
        validate(MODEL)
        print('PASS: Existing model already installed at:', MODEL)
    else:
        install(Path(args.zip_path))
