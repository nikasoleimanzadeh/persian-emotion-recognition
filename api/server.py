"""Read-only Persian Emotion Recognition V8 inference API.

From the NLP repository root:
  PERSIAN_MODEL_ID=/path/to/best_model python -m uvicorn api.server:app --host 127.0.0.1 --port 8080

The API uses the existing project's inference.py contract and never retrains.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import os
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from inference import load_pipeline, predict

_pipeline: Any = None
_inference_lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    # Fail startup loudly if the checkpoint isn't available, rather than silently
    # delivering fake scores or fetching base-model weights.
    _pipeline = load_pipeline()
    yield
    _pipeline = None


app = FastAPI(title="Persian Emotion Recognition API", version="8.0.0", lifespan=lifespan,
              docs_url=None, redoc_url=None)
_origins = [s.strip() for s in os.getenv(
    "PERSIAN_ALLOWED_ORIGINS",
    "http://127.0.0.1:5173,http://localhost:5173,https://nsappliedai.com,https://www.nsappliedai.com"
).split(",") if s.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_credentials=False,
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


class TextInput(BaseModel):
    text: str = Field(min_length=1, max_length=10000)


class BatchInput(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=30)


@app.get("/health")
def health():
    return {"service": "persian-emotion-v8", "model_loaded": _pipeline is not None}


def _predict_one(text: str) -> dict:
    if _pipeline is None:
        raise HTTPException(503, "Model unavailable")
    try:
        return predict(text, _pipeline)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/predict")
def classify(request: TextInput):
    with _inference_lock:  # Bound CPU/GPU memory on concurrent requests
        return _predict_one(request.text)


@app.post("/predict/batch")
def classify_batch(request: BatchInput):
    with _inference_lock:
        return {"results": [_predict_one(text) for text in request.texts]}
