# Known Limits, Assumptions & Untested Cases

Running list of weaknesses, unverified assumptions, and untested cases. All unmeasured numbers are marked `ESTIMATE`.

## Environment & Measured Baseline
- **Python on `PATH`:** `python.exe` resolves to `D:/tracing/va-venv/Scripts/python.exe` (`3.12.0` AMD64). Note that `python3.exe` resolves to the Windows Store stub (`C:/Users/91902/AppData/Local/Microsoft/WindowsApps/python3.exe`), so commands must invoke `python` (or the venv path) rather than `python3`.
- **Installed & verified packages:** `torch 2.15.0+cpu`, `torchaudio 2.11.1+cpu` (verified `MelSpectrogram` tensor execution), `speechbrain 1.1.2` (verified `EncoderClassifier` import), `fastapi 0.115.5`, `numpy 2.1.3`, `pytest 8.3.4`.
- **`ffmpeg` on `PATH`:** `ffmpeg version 9.1-full_build-www.gyan.dev` (plus `ffprobe.exe` in the same WinGet package); verified `ffmpeg -v error -i samples/sample.wav -f null -` exits `0`.
- **Starter tests (`pytest -q`):** `1 passed, 1 failed` (`1.38s`): `test_healthz` passes; `test_analyze_returns_contract` fails with `NotImplementedError` in `app/audio.py:20` (`load_audio` stub).
- **Sample file (`samples/sample.wav`):** Mono (`1` channel), `16000 Hz`, 16-bit PCM (`2` bytes/sample), `127616` frames (`7.976s`). Spoken content, language, and SNR/clipping profile have not been evaluated yet.
- **Unmeasured runtime metrics:** `speechbrain/lang-id-voxlingua107-ecapa` weights have not been downloaded or benchmarked yet; end-to-end latency, cold-start time, memory footprint, and Docker build/runtime performance are unmeasured.

## Model & Scope Limits
- **Language only:** `gender` and `age_bracket` are intentionally left as `"unknown"` (`0.0` confidence) per the single-attribute assessment scope.
- **107-language confusion & calibration:** `speechbrain/lang-id-voxlingua107-ecapa` predicts across 107 languages; closely related languages (e.g., `hi`/`ur`, `es`/`pt`, `ms`/`id`, Scandinavian or Slavic pairs) may split probability mass or misclassify without calibration/margin tuning.
- **Accents & code-switching:** Heavily accented speech (e.g., Indian English vs. Hindi) and intra-sentence code-switching (e.g., Hinglish, Spanglish) are untested and may yield unstable or overconfident predictions.
- **Short utterances:** Utterances under `~1.5–2.0s` (`ESTIMATE`) often lack sufficient phonetic/prosodic signal for reliable language ID.
- **Unverified calibration:** Temperature scaling (`T = 1.5` `ESTIMATE`) and `MIN_CONFIDENCE = 0.45` (`ESTIMATE`) are unvalidated guesses until tested on real multi-language clips.

## Audio Ingestion, Quality & Codec Limits
- **Non-seekable `pipe:0` risk:** Streaming `m4a`/`mp4` files with a trailing `moov` atom into `ffmpeg -i pipe:0` can fail on non-seekable pipes; untested across real browser `MediaRecorder` outputs (`webm/opus` on Chrome/Edge/Firefox vs. `mp4/aac` on Safari).
- **Heuristic quality detection:** Energy/percentile-SNR rules (`assess_quality`) cannot distinguish human speech from narrowband/impulsive non-speech noise (e.g., music, TV background, keyboard clicks, mic taps) and have not been tested across real VoIP/PSTN codecs (8 kHz G.711/AMR-NB upsampled to 16 kHz).
- **Multi-speaker / overlapping speech:** Overlapping callers or background voices are not separated (no diarization or source separation); the model will score the combined signal.
- **Corrupt/truncated/oversized uploads:** Graceful degradation (returning `audio_quality="insufficient"` rather than HTTP 500) and upload size limits are designed but not yet implemented or tested.

## Privacy & Operational Limits
- **Starlette `UploadFile` disk-spool default:** FastAPI/Starlette's `UploadFile` uses `SpooledTemporaryFile(max_size=1MB)` by default, meaning uploads `> 1 MB` spill to `/tmp` unless explicitly replaced with bounded in-memory reading and/or `tmpfs` in Docker. Currently unimplemented in `app/main.py`.
- **Third-party library caching/temp behavior:** Must verify `speechbrain` and `huggingface_hub` do not write audio or unexpected temp artifacts during tensor-only `classify_batch` inference.
- **Concurrency & Docker resource limits:** Multi-request concurrency, `uvicorn` worker count vs. PyTorch thread contention (`OMP_NUM_THREADS`), and offline Docker startup with pre-baked weights are untested.
- **UI & microphone permissions:** Browser `MediaRecorder` behavior over HTTP (`localhost` vs. non-HTTPS remote origins) and cross-browser MIME types are untested.
