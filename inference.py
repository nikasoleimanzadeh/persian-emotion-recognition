"""ParsBERT v2 Persian emotion inference. No network access unless MODEL_ID is configured."""
from __future__ import annotations
import os
import re
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = ROOT / "model"
CLASS_NAMES = ("happiness", "sadness", "surprise", "anger", "disgust", "fear", "neutral")
PERSIAN_NAMES = {
    "happiness": "شادی", "sadness": "غم", "surprise": "تعجب", "anger": "خشم",
    "disgust": "انزجار", "fear": "ترس", "neutral": "خنثی",
}
MAX_LENGTH = 128


def normalize_persian(value: str) -> str:
    """Same conservative text normalization used in the v2 notebook."""
    if not isinstance(value, str):
        return ""
    text = unicodedata.normalize("NFC", value)
    text = text.replace("ي", "ی").replace("ك", "ک")
    text = text.replace("\ufeff", "").replace("\u200f", "").replace("\u200e", "")
    return re.sub(r"\s+", " ", text).strip()


def model_location() -> tuple[str, bool]:
    """Local checkpoint by default; optionally fetch from HF if explicitly configured."""
    supplied = os.environ.get("PERSIAN_MODEL_ID", "").strip()
    if supplied:
        if supplied.startswith(("http://", "https://")):
            raise ValueError("PERSIAN_MODEL_ID must be a Hugging Face repository ID or local path, not a URL")
        local = Path(supplied).expanduser()
        return (str(local.resolve()), True) if local.is_dir() else (supplied, False)
    return str(DEFAULT_MODEL_DIR), True


def load_pipeline() -> tuple[Any, Any, list[str]]:
    """Load a *fine-tuned* 7-class checkpoint, never silently use pretrained weights."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    source, local = model_location()
    if local:
        checkpoint = Path(source)
        if not (checkpoint / "config.json").is_file():
            raise FileNotFoundError(
                "No exported ParsBERT model found. Extract the Coder export ZIP into "
                "this project's model/ folder (config.json and model.safetensors must be inside)."
            )
        if not any((checkpoint / file).is_file() for file in ("model.safetensors", "pytorch_model.bin")):
            raise FileNotFoundError("Model config exists but trained model weights are missing.")
    kwargs = {"local_files_only": local}
    if not local and os.getenv("HF_TOKEN"):
        kwargs["token"] = os.environ["HF_TOKEN"]
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, **kwargs)
    model = AutoModelForSequenceClassification.from_pretrained(source, **kwargs)
    if model.config.num_labels != 7:
        raise ValueError("Checkpoint must have exactly seven emotion output classes")
    raw = model.config.id2label
    labels = [str(raw.get(i, raw.get(str(i), ""))).lower() for i in range(7)]
    if set(labels) != set(CLASS_NAMES) or len(set(labels)) != 7:
        raise ValueError(f"Unexpected model class mapping {labels}; refusing to guess class order")
    model.to("cpu").eval()
    return tokenizer, model, labels


def predict(text: str, pipeline: tuple[Any, Any, list[str]]) -> dict:
    import torch
    text = normalize_persian(text)
    if not text:
        raise ValueError("Enter nonempty Persian text")
    if len(text) > 10000:
        raise ValueError("Maximum input length is 10,000 characters")
    tokenizer, model, labels = pipeline
    token_count = len(tokenizer.encode(text, add_special_tokens=True, truncation=False))
    inputs = tokenizer(text, return_tensors="pt", max_length=MAX_LENGTH, truncation=True)
    with torch.inference_mode():
        logits = model(**inputs).logits[0]
        scores = torch.softmax(logits, dim=-1).cpu().tolist()
    rank = sorted(range(7), key=lambda i: scores[i], reverse=True)
    return {
        "text": text,
        "prediction": labels[rank[0]],
        "model_score": float(scores[rank[0]]),
        "scores": {labels[i]: float(scores[i]) for i in range(7)},
        "tokens_before_truncation": token_count,
        "input_truncated": token_count > MAX_LENGTH,
    }
