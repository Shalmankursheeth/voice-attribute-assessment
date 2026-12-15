"""Audio loading / decoding helpers and deterministic signal quality checks.

All decoding runs purely in memory via ffmpeg pipe:0 -> pipe:1 so audio bytes
never touch disk.
"""
from __future__ import annotations

import io
import logging
import subprocess

import numpy as np
import soundfile as sf

logger = logging.getLogger("caller_attribute_api")

TARGET_SR = 16000
# Bounded by measured worst-case 10.0 MB MP3 decode (184.8 ms max -> ~10x safety margin).
DECODE_TIMEOUT_SEC = 2.0
# Stop ffmpeg right after MAX_DECODE_SEC so small compressed files cannot expand into hours of PCM.
MAX_DECODE_SEC = 60.0
MAX_INFERENCE_SEC = 5.0
_FFMPEG_PROBE_MARGIN_SEC = 0.05

# Signal quality thresholds (see DECISIONS.md #3 and LIMITS.md):
# Floor at -100 dBFS (just below 16-bit PCM dynamic range) to avoid -240 dBFS
# inflation on digital-silence pauses.
EPS_FLOOR = 1e-5
FRAME_WIN_SEC = 0.020
FRAME_HOP_SEC = 0.010

MIN_DURATION_SEC = 0.8
GOOD_DURATION_SEC = 1.5

# Pre-normalization dead-mic / digital-silence floor; clean quiet speech down to
# -66 dBFS passes and is level-normalized to -23 dBFS before relative checks.
DEAD_MIC_RMS_DBFS = -75.0
TARGET_NORM_RMS_DBFS = -23.0

CLIP_AMPLITUDE = 0.99
DEGRADED_CLIP_FRAC = 0.0025   # 0.25%
INSUFFICIENT_CLIP_FRAC = 0.05  # 5.0%

ACTIVE_OFFSET_DB = 6.0
MIN_ACTIVE_SEC = 0.5
MIN_ACTIVE_RATIO = 0.15

MIN_SNR_DB = 6.0
GOOD_SNR_DB = 15.0


class AudioDecodeError(ValueError):
    """Raised when uploaded bytes cannot be decoded into a valid waveform."""


def _try_load_wav_soundfile(raw: bytes, target_sr: int) -> np.ndarray | None:
    """Fast in-process decode for RIFF/WAVE at `target_sr`; returns None to fall back to ffmpeg."""
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return None
    probe_frames = int(round((MAX_DECODE_SEC + _FFMPEG_PROBE_MARGIN_SEC) * target_sr))
    try:
        with sf.SoundFile(io.BytesIO(raw)) as fh:
            if fh.samplerate != target_sr or fh.channels <= 0:
                return None
            data = fh.read(frames=probe_frames, dtype="float32", always_2d=True)
    except (sf.LibsndfileError, ValueError, RuntimeError):
        return None

    if data.size == 0:
        return None
    wave = data.mean(axis=1, dtype=np.float32) if data.shape[1] > 1 else np.ascontiguousarray(data[:, 0], dtype=np.float32)
    if wave.size == 0 or not np.all(np.isfinite(wave)):
        return None
    return wave


def load_audio(raw: bytes, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Decode raw audio bytes in memory to a mono float32 waveform at `target_sr`."""
    if not raw:
        raise AudioDecodeError("empty audio payload")
    if target_sr <= 0:
        raise AudioDecodeError("invalid target sample rate")

    wave = _try_load_wav_soundfile(raw, target_sr)
    if wave is None:
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-vn",
            "-sn",
            "-dn",
            "-t",
            f"{MAX_DECODE_SEC + _FFMPEG_PROBE_MARGIN_SEC:.2f}",
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "pipe:1",
        ]
        try:
            proc = subprocess.run(
                cmd,
                input=raw,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=DECODE_TIMEOUT_SEC,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise AudioDecodeError("ffmpeg decode failed") from exc

        if proc.returncode != 0 or not proc.stdout:
            raise AudioDecodeError("unable to decode audio stream")

        wave = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        if wave.size == 0 or not np.all(np.isfinite(wave)):
            raise AudioDecodeError("decoded waveform is empty or non-finite")

    max_samples = int(round(MAX_DECODE_SEC * target_sr))
    if wave.size > max_samples:
        logger.warning(
            "Decoded audio exceeded %.1fs limit; truncated from %d to %d samples",
            MAX_DECODE_SEC,
            wave.size,
            max_samples,
        )
        wave = wave[:max_samples]

    return wave, target_sr


def normalize_level(wave: np.ndarray, target_rms_dbfs: float = TARGET_NORM_RMS_DBFS) -> np.ndarray:
    """Scale waveform to `target_rms_dbfs` while capping peaks below CLIP_AMPLITUDE."""
    if wave.size == 0 or not np.all(np.isfinite(wave)):
        return wave
    rms = float(np.sqrt(np.mean(wave.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(wave)))
    if rms <= 0.0 or peak <= 0.0:
        return wave
    target_rms = 10.0 ** (target_rms_dbfs / 20.0)
    gain = min(target_rms / rms, CLIP_AMPLITUDE / peak)
    return np.ascontiguousarray(wave * gain, dtype=np.float32)


def extract_active_speech(wave: np.ndarray, sr: int, max_sec: float = MAX_INFERENCE_SEC) -> np.ndarray:
    """Return up to `max_sec` of active-speech samples from normalized audio (prefix fallback)."""
    if sr <= 0 or wave.ndim != 1 or wave.size == 0:
        return wave
    norm = normalize_level(wave)
    max_samples = max(1, int(round(max_sec * sr)))
    win = max(1, int(FRAME_WIN_SEC * sr))
    hop = max(1, int(FRAME_HOP_SEC * sr))
    if norm.size < win:
        return norm[:max_samples]

    starts = list(range(0, norm.size - win + 1, hop))
    frames = np.stack([norm[s : s + win] for s in starts])
    frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, EPS_FLOOR))
    p15 = float(np.percentile(frame_db, 15))
    active_thresh_db = p15 + ACTIVE_OFFSET_DB

    sample_mask = np.zeros(norm.size, dtype=bool)
    for is_active, start in zip(frame_db >= active_thresh_db, starts):
        if is_active:
            sample_mask[start : start + win] = True

    active = norm[sample_mask]
    min_active_samples = int(round(MIN_ACTIVE_SEC * sr))
    if active.size >= min_active_samples:
        return np.ascontiguousarray(active[:max_samples], dtype=np.float32)
    return np.ascontiguousarray(norm[:max_samples], dtype=np.float32)


def assess_quality(wave: np.ndarray, sr: int) -> str:
    """Return 'good' | 'degraded' | 'insufficient' using pre-norm floor/clipping and post-norm relative metrics."""
    if sr <= 0 or wave.ndim != 1 or wave.size == 0 or not np.all(np.isfinite(wave)):
        return "insufficient"

    n = wave.size
    duration_s = n / float(sr)

    raw_rms = float(np.sqrt(np.mean(wave.astype(np.float64) ** 2)))
    raw_rms_dbfs = 20.0 * float(np.log10(max(raw_rms, EPS_FLOOR)))
    clip_frac = float(np.mean(np.abs(wave) >= CLIP_AMPLITUDE))

    if (
        duration_s < MIN_DURATION_SEC
        or raw_rms_dbfs < DEAD_MIC_RMS_DBFS
        or clip_frac >= INSUFFICIENT_CLIP_FRAC
    ):
        return "insufficient"

    norm = normalize_level(wave)
    win = max(1, int(FRAME_WIN_SEC * sr))
    hop = max(1, int(FRAME_HOP_SEC * sr))
    if n < win:
        frames = norm[None, :]
        step_s = duration_s
    else:
        starts = range(0, n - win + 1, hop)
        frames = np.stack([norm[s : s + win] for s in starts])
        step_s = hop / float(sr)

    frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, EPS_FLOOR))

    p15 = float(np.percentile(frame_db, 15))
    p90 = float(np.percentile(frame_db, 90))
    est_snr_db = p90 - p15

    active_mask = frame_db >= (p15 + ACTIVE_OFFSET_DB)
    active_s = float(np.sum(active_mask) * step_s)
    active_ratio = float(np.mean(active_mask))

    if (
        active_s < MIN_ACTIVE_SEC
        or active_ratio < MIN_ACTIVE_RATIO
        or est_snr_db < MIN_SNR_DB
    ):
        return "insufficient"

    if (
        duration_s < GOOD_DURATION_SEC
        or clip_frac >= DEGRADED_CLIP_FRAC
        or est_snr_db < GOOD_SNR_DB
    ):
        return "degraded"

    return "good"
