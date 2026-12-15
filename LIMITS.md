# Known Limits, Assumptions & Untested Cases

Running list of weaknesses, unverified assumptions, and untested cases. All unmeasured numbers are marked `ESTIMATE`.

## Environment & Measured Baseline
- **Python on `PATH`:** `python.exe` resolves to `D:/tracing/va-venv/Scripts/python.exe` (`3.12.0` AMD64). Note that `python3.exe` resolves to the Windows Store stub (`C:/Users/91902/AppData/Local/Microsoft/WindowsApps/python3.exe`), so commands must invoke `python` (or the venv path) rather than `python3`.
- **Installed & verified packages:** `torch 2.15.0+cpu`, `torchaudio 2.11.1+cpu` (verified `MelSpectrogram` tensor execution), `speechbrain 1.1.2` (verified `EncoderClassifier` import), `fastapi 0.115.5`, `numpy 2.1.3`, `pytest 8.3.4`.
- **`ffmpeg` on `PATH`:** `ffmpeg version 9.1-full_build-www.gyan.dev` (plus `ffprobe.exe` in the same WinGet package); verified `ffmpeg -v error -i samples/sample.wav -f null -` exits `0`.
- **Tests (`pytest -v`):** Synthetic in-memory test suite (`tests/test_analyze.py` + `tests/test_audio_quality.py`) requires no committed audio files; local `samples/sample.wav` checks are optional (`skipif` missing).
- **Sample file (`samples/sample.wav`):** Mono (`1` channel), `16000 Hz`, 16-bit PCM (`2` bytes/sample), `127616` frames (`7.976s`). Measured signal stats: global RMS `-31.75 dBFS`, active speech `4.78s` (`60.1%`), active-frame RMS `-29.53 dBFS`, clipping `0.00%`, `p90 - p15` dynamic range `70.02 dB`. Spoken language has not been evaluated with ECAPA yet.
- **Unmeasured runtime metrics:** `speechbrain/lang-id-voxlingua107-ecapa` weights have not been downloaded or benchmarked yet; end-to-end latency, cold-start time, memory footprint, and Docker build/runtime performance are unmeasured.

## Model & Scope Limits
- **Language only:** `gender` and `age_bracket` are intentionally left as `"unknown"` (`0.0` confidence) per the single-attribute assessment scope.
- **107-language confusion & calibration:** `speechbrain/lang-id-voxlingua107-ecapa` predicts across 107 languages; closely related languages (e.g., `hi`/`ur`, `es`/`pt`, `ms`/`id`, Scandinavian or Slavic pairs) may split probability mass or misclassify without calibration/margin tuning.
- **Accents & code-switching:** Heavily accented speech (e.g., Indian English vs. Hindi) and intra-sentence code-switching (e.g., Hinglish, Spanglish) are untested and may yield unstable or overconfident predictions.
- **Short utterances:** Utterances under `~1.5–2.0s` (`ESTIMATE`) often lack sufficient phonetic/prosodic signal for reliable language ID.
- **Unverified calibration:** Temperature scaling (`T = 1.5` `ESTIMATE`) and `MIN_CONFIDENCE = 0.45` (`ESTIMATE`) are unvalidated guesses until tested on real multi-language clips.

## Audio Ingestion, Quality & Codec Limits
- **Non-seekable `pipe:0` risk:** Streaming `m4a`/`mp4` files with a trailing `moov` atom into `ffmpeg -i pipe:0` can fail on non-seekable pipes; untested across real browser `MediaRecorder` outputs (`webm/opus` on Chrome/Edge/Firefox vs. `mp4/aac` on Safari).
- **`ffmpeg` exits `0` on truncated WAV streams:** Measured a `512B` truncated WAV returning `rc=0` with `0.014s` of silence; duration/energy quality rules must catch truncated inputs rather than relying on decode failure.
- **`60.0s` decode truncation:** `load_audio` stops `ffmpeg` at `60.05s`, truncates waveforms `> 60.0s` (`960,000` samples) to `60.0s`, and logs a warning (`MAX_DECODE_SEC = 60.0`). Audio after `60s` (e.g., long IVR/hold music before a caller speaks) is ignored, and the `AnalyzeResponse` JSON contract does not currently expose a separate `truncated` boolean field.
- **`p90 - p15` is dynamic range + biased SNR:** On clean speech with digital pauses, `p90 - p15` measures dynamic range (`60–70 dB`), not acoustic SNR. On stationary noisy mixtures (`20, 10, 5, 0 dB` true active-speech SNR), `p90 - p15` measured `22.06, 12.41, 7.87, 4.20 dB` (`+2.1` to `+4.2 dB` high bias); furthermore, continuous uninterrupted speech with `< 15%` pauses would push `p15` into speech and underestimate SNR, and `thr = p15 + 6 dB` collapses active-speech detection at `0 dB` SNR (`0.25s` / `3.1%` on a `7.98s` clip).
- **Single-clip SNR tuning:** The `6 dB / 15 dB` SNR cut-offs were tuned on one speaker, one 8-second clip (`samples/sample.wav`), and one synthetic noise type (stationary white Gaussian noise), and have not been validated against ECAPA's actual accuracy at those SNRs.
- **Heuristic quality detection:** Energy/percentile-SNR rules (`assess_quality`) cannot distinguish human speech from narrowband/impulsive non-speech noise (e.g., music, TV background, keyboard clicks, mic taps) and have not been tested across real VoIP/PSTN codecs (8 kHz G.711/AMR-NB upsampled to 16 kHz).
- **Multi-speaker / overlapping speech:** Overlapping callers or background voices are not separated (no diarization or source separation); the model will score the combined signal.
- **Compressed container coverage:** `load_audio` and `/analyze` have been tested on WAV, truncated WAV, empty, and random bytes; real `webm/opus`, `mp3`, `ogg`, and `m4a` payloads are still untested.

## Privacy & Operational Limits
- **In-memory multipart parsing (`MAX_UPLOAD_BYTES = 10 MB`):** `app/main.py` bypasses Starlette's 1 MB `SpooledTemporaryFile` disk spill using `python_multipart.FormParser` with `MAX_MEMORY_FILE_SIZE` > 10 MB, verified via `> 1 MB` and `> 10 MB` (HTTP 413) tests; however, OS-level `procmon`/filesystem tracing of `ffmpeg` subprocesses and `> 10 MB` rejection in real chunked clients is not yet measured, and a temporary `bytearray`/buffer copy briefly exists in RAM while parsing.
- **Third-party library caching/temp behavior:** Must verify `speechbrain` and `huggingface_hub` do not write audio or unexpected temp artifacts during tensor-only `classify_batch` inference.
- **Concurrency & Docker resource limits:** Multi-request concurrency, `uvicorn` worker count vs. PyTorch thread contention (`OMP_NUM_THREADS`), and offline Docker startup with pre-baked weights are untested.
- **UI & microphone permissions:** Browser `MediaRecorder` behavior over HTTP (`localhost` vs. non-HTTPS remote origins) and cross-browser MIME types are untested.
