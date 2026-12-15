"""In-memory tests for audio decoding, quality gating, duration capping, and errors."""
from __future__ import annotations

import io
import logging
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.audio import (
    MAX_DECODE_SEC,
    MAX_INFERENCE_SEC,
    TARGET_SR,
    AudioDecodeError,
    assess_quality,
    extract_active_speech,
    load_audio,
)
from app.main import MAX_UPLOAD_BYTES, app

client = TestClient(app)
SAMPLE_WAV = Path("samples/sample.wav")


def _make_synthetic_speech(duration_s: float, sr: int = TARGET_SR) -> np.ndarray:
    """Multi-harmonic voiced bursts with 2.5 Hz syllable envelope and periodic pauses."""
    t = np.arange(int(duration_s * sr), dtype=np.float32) / sr
    carrier = (
        0.55 * np.sin(2.0 * np.pi * 140.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 280.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 420.0 * t)
    )
    syllable = np.maximum(0.0, np.sin(2.0 * np.pi * 2.5 * t)) ** 1.5
    pause_gate = ((t % 3.0) < 2.1).astype(np.float32)
    return (carrier * syllable * pause_gate * 0.12).astype(np.float32)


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


def _active_speech_rms(clean_wave: np.ndarray, sr: int = TARGET_SR) -> float:
    win = int(0.020 * sr)
    hop = int(0.010 * sr)
    frames = np.stack([clean_wave[s : s + win] for s in range(0, len(clean_wave) - win + 1, hop)])
    frame_db = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)), 1e-5))
    speech_frames = frames[frame_db >= -50.0]
    return float(np.sqrt(np.mean(speech_frames.astype(np.float64) ** 2)))


def test_quality_synthetic_table():
    rng = np.random.default_rng(42)
    clean_raw = _encode_wav_bytes(_make_synthetic_speech(8.0))
    clean, sr = load_audio(clean_raw)
    assert sr == TARGET_SR
    assert assess_quality(clean, sr) == "good"

    # Silence (3s) -> insufficient
    silence = np.zeros(3 * TARGET_SR, dtype=np.float32)
    w_sil, sr = load_audio(_encode_wav_bytes(silence))
    assert assess_quality(w_sil, sr) == "insufficient"

    # Very quiet clean speech (-44 dBFS and -65 dBFS) -> good after level normalization
    cur_rms = float(np.sqrt(np.mean(clean.astype(np.float64) ** 2)))
    quiet_44 = clean * ((10.0 ** (-44.0 / 20.0)) / cur_rms)
    w_quiet_44, sr = load_audio(_encode_wav_bytes(quiet_44))
    assert assess_quality(w_quiet_44, sr) == "good"

    quiet_65 = clean * ((10.0 ** (-65.0 / 20.0)) / cur_rms)
    w_quiet_65, sr = load_audio(_encode_wav_bytes(quiet_65))
    assert assess_quality(w_quiet_65, sr) == "good"

    # Quiet noise / dead-mic cases -> insufficient
    dead_mic_82 = rng.normal(0.0, 10.0 ** (-82.0 / 20.0), 3 * TARGET_SR).astype(np.float32)
    w_dead, sr = load_audio(_encode_wav_bytes(dead_mic_82))
    assert assess_quality(w_dead, sr) == "insufficient"

    quiet_noise_65 = rng.normal(0.0, 10.0 ** (-65.0 / 20.0), 3 * TARGET_SR).astype(np.float32)
    w_qnoise, sr = load_audio(_encode_wav_bytes(quiet_noise_65))
    assert assess_quality(w_qnoise, sr) == "insufficient"

    room_bump_72 = rng.normal(0.0, 10.0 ** (-72.0 / 20.0), 3 * TARGET_SR).astype(np.float32)
    room_bump_72[16000:16800] += 0.002
    w_bump, sr = load_audio(_encode_wav_bytes(room_bump_72))
    assert assess_quality(w_bump, sr) == "insufficient"

    # Clipped (12x gain, ~1.62% clipped) -> degraded; (20x gain, ~6.99% clipped) -> insufficient
    w_clip_mod, sr = load_audio(_encode_wav_bytes(np.clip(clean * 12.0, -1.0, 1.0)))
    assert assess_quality(w_clip_mod, sr) == "degraded"

    w_clip_sev, sr = load_audio(_encode_wav_bytes(np.clip(clean * 20.0, -1.0, 1.0)))
    assert assess_quality(w_clip_sev, sr) == "insufficient"

    # Pure stationary noise (3s) -> insufficient
    noise = np.clip(rng.normal(0.0, 0.08, 3 * TARGET_SR), -1.0, 1.0).astype(np.float32)
    w_noise, sr = load_audio(_encode_wav_bytes(noise))
    assert assess_quality(w_noise, sr) == "insufficient"

    # 0.5s active synthetic speech slice -> insufficient
    win_05 = int(0.5 * TARGET_SR)
    best_start = max(
        range(0, len(clean) - win_05 + 1, 1600),
        key=lambda s: float(np.mean(clean[s : s + win_05] ** 2)),
    )
    w_short, sr = load_audio(_encode_wav_bytes(clean[best_start : best_start + win_05]))
    assert assess_quality(w_short, sr) == "insufficient"

    # Truncated WAV (first 512 bytes): ffmpeg exits 0 with tiny slice -> insufficient
    w_trunc, sr = load_audio(clean_raw[:512])
    assert assess_quality(w_trunc, sr) == "insufficient"


def test_quality_noisy_synthetic_mixtures():
    clean, _ = load_audio(_encode_wav_bytes(_make_synthetic_speech(8.0)))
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


def test_max_decode_duration_truncates_and_logs(caplog):
    long_raw = _encode_wav_bytes(_make_synthetic_speech(65.0))
    with caplog.at_level(logging.WARNING, logger="caller_attribute_api"):
        wave_arr, sr = load_audio(long_raw)

    assert sr == TARGET_SR
    assert wave_arr.size == int(round(MAX_DECODE_SEC * TARGET_SR))
    assert any("truncated" in rec.message.lower() for rec in caplog.records)

    res = client.post("/analyze", files={"audio": ("long65.wav", io.BytesIO(long_raw), "audio/wav")})
    assert res.status_code == 200
    assert res.json()["audio_quality"] == "good"


def test_decode_errors_raise_audio_decode_error():
    rng = np.random.default_rng(42)
    with pytest.raises(AudioDecodeError):
        load_audio(b"")
    with pytest.raises(AudioDecodeError):
        load_audio(rng.bytes(8192))


@pytest.mark.parametrize(
    "name,payload_fn",
    [
        ("empty", lambda _raw: b""),
        ("random_bytes", lambda _raw: np.random.default_rng(42).bytes(8192)),
        ("truncated_wav", lambda raw: raw[:512]),
    ],
)
def test_analyze_never_500s_on_bad_inputs(name: str, payload_fn):
    clean_raw = _encode_wav_bytes(_make_synthetic_speech(3.0))
    bad_bytes = payload_fn(clean_raw)
    res = client.post("/analyze", files={"audio": (f"{name}.wav", io.BytesIO(bad_bytes), "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "insufficient"
    assert body["language"]["prediction"] == "unknown"
    assert body["language"]["confidence"] == 0.0


def test_analyze_over_1mb_stays_in_memory_and_oversized_returns_413():
    # 40s of 16 kHz 16-bit mono WAV = ~1.28 MB (> Starlette's 1 MB default spool cutoff)
    over_1mb = _encode_wav_bytes(_make_synthetic_speech(40.0))
    assert len(over_1mb) > 1_048_576

    res = client.post("/analyze", files={"audio": ("long40.wav", io.BytesIO(over_1mb), "audio/wav")})
    assert res.status_code == 200
    assert res.json()["audio_quality"] == "good"

    too_big = b"\x00" * (MAX_UPLOAD_BYTES + 1024)
    res_413 = client.post("/analyze", files={"audio": ("huge.wav", io.BytesIO(too_big), "audio/wav")})
    assert res_413.status_code == 413


@pytest.mark.skipif(not SAMPLE_WAV.exists(), reason="optional local samples/sample.wav not present")
def test_optional_local_sample_quality():
    raw = SAMPLE_WAV.read_bytes()
    wave_arr, sr = load_audio(raw)
    assert assess_quality(wave_arr, sr) == "good"


def test_soundfile_wav_fast_path_skips_ffmpeg(monkeypatch):
    wav_bytes = _encode_wav_bytes(_make_synthetic_speech(3.0))

    def _fail_if_ffmpeg_called(*_args, **_kwargs):
        raise AssertionError("ffmpeg should not be called for 16 kHz RIFF/WAVE")

    monkeypatch.setattr("app.audio.subprocess.run", _fail_if_ffmpeg_called)
    wave_arr, sr = load_audio(wav_bytes)
    assert sr == TARGET_SR
    assert wave_arr.size == 3 * TARGET_SR
    assert assess_quality(wave_arr, sr) == "good"


def test_ffmpeg_fallback_path_decodes_compressed_and_8k_mulaw():
    wav_bytes = _encode_wav_bytes(_make_synthetic_speech(3.0))

    # 1. Compressed OGG/Opus -> must decode via ffmpeg fallback
    p_ogg = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-c:a", "libopus", "-b:a", "32k", "-f", "ogg", "pipe:1"],
        input=wav_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert p_ogg.returncode == 0 and p_ogg.stdout
    w_ogg, sr_ogg = load_audio(p_ogg.stdout)
    assert sr_ogg == TARGET_SR
    assert w_ogg.size > int(2.8 * TARGET_SR)
    assert assess_quality(w_ogg, sr_ogg) == "good"

    # 2. 8 kHz G.711 mu-law WAV -> non-target sample rate must resample via ffmpeg
    p_ulaw = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", "8000", "-c:a", "pcm_mulaw", "-f", "wav", "pipe:1"],
        input=wav_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert p_ulaw.returncode == 0 and p_ulaw.stdout
    w_ulaw, sr_ulaw = load_audio(p_ulaw.stdout)
    assert sr_ulaw == TARGET_SR
    assert abs(w_ulaw.size - 3 * TARGET_SR) <= 320
    assert assess_quality(w_ulaw, sr_ulaw) == "good"


def test_extract_active_speech_caps_at_5s_and_trims_silence():
    speech = _make_synthetic_speech(20.0)
    lead_sil = np.zeros(2 * TARGET_SR, dtype=np.float32)
    combined = np.concatenate([lead_sil, speech])
    trimmed = extract_active_speech(combined, TARGET_SR, max_sec=MAX_INFERENCE_SEC)
    assert trimmed.size == int(round(MAX_INFERENCE_SEC * TARGET_SR))
    assert float(np.sqrt(np.mean(trimmed[:1600] ** 2))) > 1e-3
