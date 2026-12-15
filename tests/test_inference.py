"""Tests for lazy/startup Predictor loading, abstention, and quality gating."""
from __future__ import annotations

import numpy as np
import pytest

from app.audio import TARGET_SR
from app.inference import MIN_CONFIDENCE, Predictor
from app.main import predictor as app_predictor

MODEL_CACHED = app_predictor.has_local_weights()


def test_predictor_is_lazy_on_instantiation():
    p = Predictor(model_dir="nonexistent_model_dir_for_test")
    assert not p.is_loaded()
    assert not p.has_local_weights()
    # Insufficient audio must abstain without loading weights or hitting the network
    out = p.predict(np.zeros(TARGET_SR, dtype=np.float32), TARGET_SR, quality="insufficient")
    assert not p.is_loaded()
    assert out["language"].prediction == "unknown"
    assert out["language"].confidence == 0.0
    assert out["gender"].prediction == "unknown"
    assert out["age_bracket"].prediction == "unknown"


@pytest.mark.skipif(not MODEL_CACHED, reason="ECAPA weights not cached locally; skipping offline model test")
def test_ecapa_abstains_on_synthetic_tone_and_respects_degraded_scaling():
    t = np.arange(5 * TARGET_SR, dtype=np.float32) / TARGET_SR
    tone = (0.12 * np.sin(2.0 * np.pi * 140.0 * t)).astype(np.float32)

    out_good = app_predictor.predict(tone, TARGET_SR, quality="good")
    out_deg = app_predictor.predict(tone, TARGET_SR, quality="degraded")

    assert app_predictor.is_loaded()
    assert 0.0 <= out_good["language"].confidence <= 1.0
    assert 0.0 <= out_deg["language"].confidence <= 1.0
    assert out_deg["language"].confidence <= out_good["language"].confidence + 1e-4
    if out_good["language"].confidence < MIN_CONFIDENCE:
        assert out_good["language"].prediction == "unknown"
    assert out_good["gender"].prediction == "unknown"
    assert out_good["age_bracket"].prediction == "unknown"


@pytest.mark.skipif(not MODEL_CACHED, reason="ECAPA weights not cached locally; skipping offline model test")
def test_ecapa_caps_model_input_tensor_to_5s(monkeypatch):
    app_predictor.warmup()
    seen_lengths: list[int] = []
    orig_classify = app_predictor._model.classify_batch

    def _spy_classify(wav_tensor, *args, **kwargs):
        seen_lengths.append(int(wav_tensor.shape[-1]))
        return orig_classify(wav_tensor, *args, **kwargs)

    monkeypatch.setattr(app_predictor._model, "classify_batch", _spy_classify)
    long_wave = np.sin(2.0 * np.pi * 140.0 * (np.arange(12 * TARGET_SR, dtype=np.float32) / TARGET_SR)) * 0.1
    app_predictor.predict(long_wave.astype(np.float32), TARGET_SR, quality="good")
    assert seen_lengths == [5 * TARGET_SR]
