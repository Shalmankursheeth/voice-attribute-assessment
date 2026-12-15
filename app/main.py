"""POST /analyze — take caller audio, return estimated attributes.

Privacy: multipart uploads are parsed strictly in memory (bypassing Starlette's
1 MB SpooledTemporaryFile disk spill) and bounded by MAX_UPLOAD_BYTES. Audio
bytes and waveforms are never written to disk or logged.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
import numpy as np
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import FormParser, parse_options_header

from app.audio import AudioDecodeError, assess_quality, load_audio
from app.inference import Predictor
from app.models import AnalyzeResponse, Attribute

logger = logging.getLogger("caller_attribute_api")

# 10 MB hard upload cap + 64 KB multipart header/boundary allowance.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_MULTIPART_OVERHEAD = 64 * 1024

predictor = Predictor()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load and warm up model weights once at server startup (never on bare import)."""
    if predictor.has_local_weights() or os.getenv("OFFLINE_MODE") != "1":
        await asyncio.to_thread(predictor.warmup)
    yield


app = FastAPI(title="Caller Attribute Inference", lifespan=lifespan)


def _unknown_attrs() -> dict[str, Attribute]:
    return {
        "gender": Attribute(),
        "age_bracket": Attribute(),
        "language": Attribute(),
    }


def _decode_and_assess(raw: bytes) -> tuple[np.ndarray, int, str]:
    """Decode raw audio bytes and compute quality in a worker thread."""
    wave, sr = load_audio(raw)
    quality = assess_quality(wave, sr)
    return wave, sr, quality


async def _read_audio_part_in_memory(request: Request) -> bytes:
    """Parse multipart/form-data purely in RAM and return the 'audio' bytes."""
    raw_ctype = request.headers.get("content-type", "")
    ctype_bytes, opts = parse_options_header(raw_ctype)
    ctype = ctype_bytes.decode("latin-1").lower()
    boundary = opts.get(b"boundary")
    if ctype != "multipart/form-data" or not boundary:
        raise HTTPException(status_code=400, detail="Expected multipart/form-data upload")

    content_len = request.headers.get("content-length")
    if content_len is not None:
        try:
            if int(content_len) > MAX_UPLOAD_BYTES + MAX_MULTIPART_OVERHEAD:
                raise HTTPException(status_code=413, detail="Upload exceeds size limit")
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header")

    files: dict[bytes, bytes] = {}

    def _on_field(_field: object) -> None:
        return None

    def _on_file(file_obj: object) -> None:
        field_name = getattr(file_obj, "field_name", None)
        if field_name == b"audio":
            f_stream = getattr(file_obj, "file_object", None)
            if f_stream is not None:
                f_stream.seek(0)
                files[b"audio"] = f_stream.read()

    parser = FormParser(
        ctype,
        _on_field,
        _on_file,
        boundary=boundary,
        config={"MAX_MEMORY_FILE_SIZE": MAX_UPLOAD_BYTES + MAX_MULTIPART_OVERHEAD},
    )

    total_read = 0
    try:
        async for chunk in request.stream():
            total_read += len(chunk)
            if total_read > MAX_UPLOAD_BYTES + MAX_MULTIPART_OVERHEAD:
                raise HTTPException(status_code=413, detail="Upload exceeds size limit")
            parser.write(chunk)
        parser.finalize()
    except MultipartParseError as exc:
        raise HTTPException(status_code=400, detail="Malformed multipart body") from exc
    finally:
        parser.close()

    if b"audio" not in files:
        raise HTTPException(status_code=422, detail="Missing 'audio' file field")

    audio_bytes = files.pop(b"audio")
    if len(audio_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio exceeds 10 MB limit")
    return audio_bytes


_INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(_INDEX_HTML, media_type="text/html")


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True}


@app.get("/health")
async def health() -> JSONResponse:
    if not predictor.is_loaded():
        return JSONResponse(status_code=503, content={"ok": False, "model_loaded": False})
    return JSONResponse(status_code=200, content={"ok": True, "model_loaded": True})


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: Request) -> AnalyzeResponse:
    t0 = time.perf_counter()
    contact_id = str(uuid.uuid4())
    raw = await _read_audio_part_in_memory(request)

    quality = "insufficient"
    attrs = _unknown_attrs()
    wave = None

    try:
        wave, sr, quality = await asyncio.to_thread(_decode_and_assess, raw)
        if quality != "insufficient":
            attrs = await asyncio.to_thread(predictor.predict, wave, sr, quality)
    except AudioDecodeError:
        quality = "insufficient"
        attrs = _unknown_attrs()
    finally:
        del raw
        del wave

    processing_ms = int((time.perf_counter() - t0) * 1000)
    logger.info(
        "contact_id=%s quality=%s lang=%s conf=%.3f processing_ms=%d",
        contact_id,
        quality,
        attrs["language"].prediction,
        attrs["language"].confidence,
        processing_ms,
    )

    return AnalyzeResponse(
        contact_id=contact_id,
        gender=attrs["gender"],
        age_bracket=attrs["age_bracket"],
        language=attrs["language"],
        processing_ms=processing_ms,
        audio_quality=quality,
    )
