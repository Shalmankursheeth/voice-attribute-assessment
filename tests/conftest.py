"""Test configuration so pytest works cleanly offline without downloaded weights."""
from __future__ import annotations

import pytest

from app.main import predictor
from app.models import Attribute


@pytest.fixture(autouse=True)
def _stub_predictor_when_weights_missing(monkeypatch):
    """Allow contract and audio-quality tests to run offline on a fresh clone."""
    if predictor.has_local_weights() or predictor.is_loaded():
        return

    def _offline_stub(_wave, _sr, quality: str = "good"):
        return {
            "gender": Attribute(),
            "age_bracket": Attribute(),
            "language": Attribute(prediction="unknown", confidence=0.0),
        }

    monkeypatch.setattr(predictor, "predict", _offline_stub)
    monkeypatch.setattr(predictor, "warmup", lambda: None)
