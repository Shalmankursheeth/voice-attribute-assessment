"""In-memory tests for audio decoding, quality gating, and graceful error handling."""
from __future__ import annotations

import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.audio import TARGET_SR, AudioDecodeError, assess_quality, load_audio
from app.main import MAX_UPLOAD_BYTES, app

client = TestClient(app)


def _encode_wav_bytes(samples: np.ndarray, sr: int = TARGET_SR) -> bytes:
    pcm = np.clip(samples, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _load_sample_raw_and_wave() -> tuple[bytes, np.ndarray]:
    with open("samples/sample.wav", "rb") as fh:
        raw = fh.read()
    wave_arr, sr = load_audio(raw)
    assert sr == TARGET_SR
    return raw, wave_arr


def _active_speech_rms(clean_wave: np.ndarray, sr: int = TARGET_SR) -> float:
    win = int(0.020 * sr)
    hop = int(0.010 * sr)
    frames = np.stack([clean_wave[s : s + win] for s in range(0, len(clean_wave) - win + 1, hop)])
    frame_db = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)), 1e-5))
    speech_frames = frames[frame_db >= -50.0]
    return float(np.sqrt(np.mean(speech_frames.astype(np.float64) ** 2)))


def test_quality_synthetic_and_sample_table():
    raw, clean = _load_sample_raw_and_wave()
    rng = np.random.default_rng(42)

    assert assess_quality(clean, TARGET_SR) == "good"

    # Silence (3s) -> insufficient
    silence = np.zeros(3 * TARGET_SR, dtype=np.float32)
    w_sil, sr = load_audio(_encode_wav_bytes(silence))
    assert assess_quality(w_sil, sr) == "insufficient"

    # Very quiet (-44 dBFS speech) -> degraded
    cur_rms = float(np.sqrt(np.mean(clean.astype(np.float64) ** 2)))
    quiet = clean * ((10.0 ** (-44.0 / 20.0)) / cur_rms)
    w_quiet, sr = load_audio(_encode_wav_bytes(quiet))
    assert assess_quality(w_quiet, sr) == "degraded"

    # Clipped (10x gain, ~0.90% clipped) -> degraded; (20x gain, ~6.43% clipped) -> insufficient
    w_clip10, sr = load_audio(_encode_wav_bytes(np.clip(clean * 10.0, -1.0, 1.0)))
    assert assess_quality(w_clip10, sr) == "degraded"

    w_clip20, sr = load_audio(_encode_wav_bytes(np.clip(clean * 20.0, -1.0, 1.0)))
    assert assess_quality(w_clip20, sr) == "insufficient"

    # Pure stationary noise (3s) -> insufficient
    noise = np.clip(rng.normal(0.0, 0.08, 3 * TARGET_SR), -1.0, 1.0).astype(np.float32)
    w_noise, sr = load_audio(_encode_wav_bytes(noise))
    assert assess_quality(w_noise, sr) == "insufficient"

    # 0.5s active speech slice -> insufficient
    win_05 = int(0.5 * TARGET_SR)
    best_start = max(
        range(0, len(clean) - win_05 + 1, 1600),
        key=lambda s: float(np.mean(clean[s : s + win_05] ** 2)),
    )
    w_short, sr = load_audio(_encode_wav_bytes(clean[best_start : best_start + win_05]))
    assert assess_quality(w_short, sr) == "insufficient"

    # Truncated WAV (first 512 bytes): ffmpeg exits 0 with tiny slice -> insufficient
    w_trunc, sr = load_audio(raw[:512])
    assert assess_quality(w_trunc, sr) == "insufficient"


def test_quality_noisy_speech_mixtures():
    _, clean = _load_sample_raw_and_wave()
    rng = np.random.default_rng(42)
    speech_rms = _active_speech_rms(clean)

    expected = {
        20.0: "good",
        10.0: "degraded",
        5.0: "degraded",
        0.0: "insufficient",
    }
    for snr_db, expected_tier in expected.items():
        noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
        noise_vec = rng.normal(0.0, noise_rms, len(clean)).astype(np.float32)
        mixed = np.clip(clean + noise_vec, -1.0, 1.0)
        w_mix, sr = load_audio(_encode_wav_bytes(mixed))
        assert assess_quality(w_mix, sr) == expected_tier, f"Failed at {snr_db} dB"


def test_decode_errors_raise_audio_decode_error():
    rng = np.random.default_rng(42)
    with pytest.raises(AudioDecodeError):
        load_audio(b"")
    with pytest.raises(AudioDecodeError):
        load_audio(rng.bytes(8192))


@pytest.mark.parametrize(
    "name,payload_fn",
    [
        ("empty", lambda raw: b""),
        ("random_bytes", lambda raw: np.random.default_rng(42).bytes(8192)),
        ("truncated_wav", lambda raw: raw[:512]),
    ],
)
def test_analyze_never_500s_on_bad_inputs(name: str, payload_fn):
    with open("samples/sample.wav", "rb") as fh:
        raw = fh.read()
    bad_bytes = payload_fn(raw)
    res = client.post("/analyze", files={"audio": (f"{name}.wav", io.BytesIO(bad_bytes), "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "insufficient"
    assert body["language"]["prediction"] == "unknown"
    assert body["language"]["confidence"] == 0.0


def test_analyze_over_1mb_stays_in_memory_and_oversized_returns_413():
    # 40s of 16 kHz 16-bit mono WAV = ~1.28 MB (> Starlette's 1 MB default spool cutoff)
    _, clean = _load_sample_raw_and_wave()
    long_wave = np.tile(clean, 5)
    over_1mb = _encode_wav_bytes(long_wave)
    assert len(over_1mb) > 1_048_576

    res = client.post("/analyze", files={"audio": ("long.wav", io.BytesIO(over_1mb), "audio/wav")})
    assert res.status_code == 200
    assert res.json()["audio_quality"] == "good"

    too_big = b"\x00" * (MAX_UPLOAD_BYTES + 1024)
    res_413 = client.post("/analyze", files={"audio": ("huge.wav", io.BytesIO(too_big), "audio/wav")})
    assert res_413.status_code == 413
