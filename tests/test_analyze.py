"""Contract tests for /healthz and /analyze (synthetic audio by default)."""
from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
SAMPLE_WAV = Path("samples/sample.wav")


def _make_synthetic_wav(duration_s: float = 3.0, sr: int = 16000) -> bytes:
    t = np.arange(int(duration_s * sr), dtype=np.float32) / sr
    carrier = 0.6 * np.sin(2.0 * np.pi * 140.0 * t) + 0.4 * np.sin(2.0 * np.pi * 280.0 * t)
    syllable = np.maximum(0.0, np.sin(2.0 * np.pi * 2.5 * t)) ** 1.5
    pause_gate = ((t % 3.0) < 2.1).astype(np.float32)
    pcm16 = (np.clip(carrier * syllable * pause_gate * 0.12, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


def test_index_returns_html():
    res = client.get("/")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/html")
    assert "Audio is processed in memory and never saved" in res.text


def test_healthz():
    assert client.get("/healthz").json()["ok"] is True


def test_health_reflects_model_loaded(monkeypatch):
    from app.main import predictor

    monkeypatch.setattr(predictor, "is_loaded", lambda: False)
    r503 = client.get("/health")
    assert r503.status_code == 503
    assert r503.json()["ok"] is False

    monkeypatch.setattr(predictor, "is_loaded", lambda: True)
    r200 = client.get("/health")
    assert r200.status_code == 200
    assert r200.json()["ok"] is True


def test_analyze_returns_contract():
    wav_bytes = _make_synthetic_wav()
    res = client.post("/analyze", files={"audio": ("synthetic.wav", io.BytesIO(wav_bytes), "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert set(["contact_id", "gender", "age_bracket", "language", "processing_ms", "audio_quality"]) <= body.keys()
    assert body["audio_quality"] in {"good", "degraded", "insufficient"}


@pytest.mark.skipif(not SAMPLE_WAV.exists(), reason="optional local samples/sample.wav not present")
def test_analyze_optional_local_sample():
    with SAMPLE_WAV.open("rb") as fh:
        res = client.post("/analyze", files={"audio": ("sample.wav", fh, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] in {"good", "degraded", "insufficient"}
