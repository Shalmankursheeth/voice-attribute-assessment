"""Language identification via SpeechBrain ECAPA (VoxLingua107, CPU-only, in-memory)."""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
import torch
from speechbrain.inference.classifiers import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

from app.audio import MAX_INFERENCE_SEC, extract_active_speech, normalize_level
from app.models import Attribute

MODEL_SOURCE = "speechbrain/lang-id-voxlingua107-ecapa"
DEFAULT_MODEL_DIR = Path("pretrained_models/lang-id-voxlingua107-ecapa")

# Measured optimal thread count on 12-CPU host (single + 4-way concurrency).
TORCH_NUM_THREADS = 1
WARMUP_SAMPLES = 5 * 16000

# Provisional thresholds chosen on n=48 clips across 16 kHz and 8 kHz G.711
# (see DECISIONS.md #2): degraded clips scale confidence by 0.85 and share the
# 0.60 post-scale floor (requiring >= ~0.706 raw confidence before penalty).
TEMPERATURE = 1.0
MIN_CONFIDENCE = 0.60
DEGRADED_CONFIDENCE_SCALE = 0.85
DEGRADED_MIN_CONFIDENCE = 0.60


class Predictor:
    """Thread-safe lazy/startup-warmed SpeechBrain ECAPA predictor (zero disk audio)."""

    def __init__(self, model_dir: str | Path | None = None) -> None:
        resolved = model_dir if model_dir is not None else os.getenv("PRETRAINED_MODEL_DIR", str(DEFAULT_MODEL_DIR))
        self._model_dir = Path(resolved)
        self._lock = threading.Lock()
        self._model: EncoderClassifier | None = None
        self._ind2lab: dict[int, str] = {}

    def has_local_weights(self) -> bool:
        return (self._model_dir / "hyperparams.yaml").is_file()

    def is_loaded(self) -> bool:
        return self._model is not None

    def warmup(self) -> None:
        """Load weights once (offline if cached) and run a 5s dummy warmup pass."""
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            torch.set_num_threads(TORCH_NUM_THREADS)
            source = str(self._model_dir) if self.has_local_weights() else MODEL_SOURCE
            model = EncoderClassifier.from_hparams(
                source=source,
                savedir=str(self._model_dir),
                run_opts={"device": "cpu"},
                local_strategy=LocalStrategy.COPY,
            )
            model.eval()
            ind2lab: dict[int, str] = dict(model.hparams.label_encoder.ind2lab)

            dummy = torch.zeros(1, WARMUP_SAMPLES, dtype=torch.float32)
            with torch.inference_mode():
                model.classify_batch(dummy)

            self._ind2lab = ind2lab
            self._model = model

    def predict(self, wave: np.ndarray, sr: int, quality: str = "good") -> dict[str, Attribute]:
        """Predict spoken language from an in-memory 16 kHz mono float32 waveform."""
        result = {
            "gender": Attribute(),
            "age_bracket": Attribute(),
            "language": Attribute(),
        }
        if quality == "insufficient" or sr <= 0 or wave.ndim != 1 or wave.size == 0:
            return result

        self.warmup()
        assert self._model is not None

        norm_wave = normalize_level(wave)
        clipped_wave = extract_active_speech(norm_wave, sr, max_sec=MAX_INFERENCE_SEC)
        wav_tensor = torch.from_numpy(np.ascontiguousarray(clipped_wave, dtype=np.float32)).unsqueeze(0)
        with torch.inference_mode():
            out_prob, _, _, _ = self._model.classify_batch(wav_tensor)

        probs = torch.softmax(out_prob[0] / TEMPERATURE, dim=-1)
        best_idx = int(torch.argmax(probs).item())
        conf = float(probs[best_idx].item())

        if quality == "degraded":
            conf *= DEGRADED_CONFIDENCE_SCALE
            min_conf = DEGRADED_MIN_CONFIDENCE
        else:
            min_conf = MIN_CONFIDENCE

        raw_label = self._ind2lab.get(best_idx, "unknown: Unknown")
        code = raw_label.split(":", 1)[0].strip() or "unknown"
        prediction = code if conf >= min_conf else "unknown"

        result["language"] = Attribute(prediction=prediction, confidence=round(conf, 4))
        return result
