"""Web API. Loads the released model once, converts messages, stores nothing.

    SADDAVIDHI_MODEL_DIR=models/release   ONNX files from `saddavidhi export` (preferred: no PyTorch needed)
    SADDAVIDHI_CHECKPOINT=models/release/model.pt   used when no ONNX files are present

A model is only served if its files match `MANIFEST.json`, written by `saddavidhi gate`
(set SADDAVIDHI_REQUIRE_MANIFEST=0 during development).
"""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MAX_CHARS = 2000


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_manifest(model_dir: Path, required: bool) -> dict | None:
    """Refuse model files that were not released through the gate."""
    manifest_path = model_dir / "MANIFEST.json"
    if not manifest_path.exists():
        if required:
            raise RuntimeError(f"{manifest_path} is missing: release the model with `saddavidhi gate` first")
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, digest in manifest["files"].items():
        if _sha256(model_dir / name) != digest:
            raise RuntimeError(f"{name} does not match MANIFEST.json")
    return manifest


def load_converter():
    model_dir = Path(os.environ.get("SADDAVIDHI_MODEL_DIR", "models/release"))
    required = os.environ.get("SADDAVIDHI_REQUIRE_MANIFEST", "1") != "0"
    manifest = verify_manifest(model_dir, required)
    if (model_dir / "encoder.onnx").exists() or (model_dir / "encoder.int8.onnx").exists():
        from .neural.infer_onnx import OnnxConverter
        return OnnxConverter(str(model_dir)), manifest
    from .convert import Converter
    checkpoint = os.environ.get("SADDAVIDHI_CHECKPOINT", str(model_dir / "model.pt"))
    return Converter.from_checkpoint(checkpoint), manifest


class ConvertRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.converter, app.state.manifest = load_converter()
    yield


app = FastAPI(title="Saddavidhi", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    manifest = app.state.manifest or {}
    return {"status": "ok", "model_version": manifest.get("version"), "model_kind": app.state.converter.cfg.kind}


@app.post("/api/convert")
def convert(req: ConvertRequest) -> dict:
    if len(req.text.split()) > 300:
        raise HTTPException(413, "message too long")
    result = app.state.converter.convert(req.text)
    return {"input": req.text, "khmer": result.text,
            "words": [{"typed": w.typed, "output": w.output, "action": w.action, "confidence": w.confidence,
                       "alternatives": w.alternatives} for w in result.words]}
