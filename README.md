# Caller Attribute Inference

## 1. What this is

This service implements **spoken language detection** from caller audio using the pretrained `speechbrain/lang-id-voxlingua107-ecapa` model (107 languages). Language ID was chosen because ECAPA-TDNN runs on CPU in a few hundred milliseconds without an autoregressive ASR decoder step (unlike Whisper, which pads inputs to 30 seconds).

`gender` and `age_bracket` are intentionally unimplemented and always return `"unknown"` (`confidence: 0.0`) to keep the scope focused on one attribute.

## 2. Run it

**Docker is the supported way to run this service.** CPU-only PyTorch (`torch==2.15.0+cpu` and `torchaudio==2.11.1+cpu`) is installed separately in the `Dockerfile` before `requirements.txt` so `speechbrain` does not pull CUDA packages, and `ffmpeg` is bundled in the image.

Start the API and UI with Docker Compose:

```bash
docker compose up
```

Internet access is required at **build time only** to install packages and bake the public `speechbrain/lang-id-voxlingua107-ecapa` weights into the image. The running container runs offline (`HF_HUB_OFFLINE=1`, `OFFLINE_MODE=1`) and needs no network access.

- **Web UI:** Open `http://localhost:8000` to record from a microphone or upload an audio file.
- **Analyze a file with `curl`:**

  ```bash
  curl -X POST http://localhost:8000/analyze -F "audio=@/path/to/your-clip.wav"
  ```

- **Run tests (`pytest`):**

  ```bash
  docker compose run --rm --no-deps api pytest -q
  ```

  (If running `pytest -q` directly on a host machine, install the CPU `torch`/`torchaudio` wheels from `Dockerfile` and `requirements.txt` first. The test suite uses synthetic in-memory audio and runs offline; the local `samples/sample.wav` test skips automatically if that file is absent.)

## 3. API

### `POST /analyze`

Accepts a `multipart/form-data` request containing an `audio` file field (max 10 MB).

Example response:

```json
{
  "contact_id": "550e8400-e29b-41d4-a716-446655440000",
  "gender": { "prediction": "unknown", "confidence": 0.0 },
  "age_bracket": { "prediction": "unknown", "confidence": 0.0 },
  "language": { "prediction": "en", "confidence": 0.9588 },
  "processing_ms": 253,
  "audio_quality": "good"
}
```

- `GET /` serves the single-page browser UI.
- `GET /health` returns `200` (`{"ok": true, "model_loaded": true}`) once startup warmup completes, or `503` while loading.
- `GET /healthz` returns `200` (`{"ok": true}`) as a basic liveness check.

#### `audio_quality` values

- `good`: Duration `>= 1.5 s`, active speech `>= 0.5 s` and `>= 15%` of frames, clipping `< 0.25%` of samples, estimated SNR (`p90 - p15`) `>= 15 dB`, and raw RMS `>= -75.0 dBFS`. Prediction runs normally.
- `degraded`: Signal is usable but short (`0.8 s` to `< 1.5 s`), mildly clipped (`0.25%` to `< 5.0%`), or noisy (`6 dB` to `< 15 dB` estimated SNR). Prediction runs, confidence is scaled by `0.85`, and predictions below `0.60` after scaling return `"unknown"`.
- `insufficient`: Empty or undecodable audio, duration `< 0.8 s`, dead-mic/digital silence (`< -75.0 dBFS` raw RMS), heavy clipping (`>= 5.0%`), active speech `< 0.5 s` or `< 15%`, or estimated SNR `< 6 dB`. Inference is skipped and `language` returns `{"prediction": "unknown", "confidence": 0.0}` with HTTP `200`.

#### Error status codes (`POST /analyze`)

- `400`: Request is not `multipart/form-data`, is missing the multipart boundary, has an invalid `Content-Length` header, or has a malformed multipart body.
- `413`: Upload exceeds the 10 MB limit (`MAX_UPLOAD_BYTES` plus 64 KB multipart overhead).
- `422`: Valid multipart request, but the required `audio` file field is missing.

## 4. How it works

1. **Decode in memory:** Multipart uploads are parsed strictly in RAM (bypassing Starlette's 1 MB disk spool) and decoded to 16 kHz mono `float32` PCM—directly via `soundfile` for 16 kHz RIFF/WAVE files, or via `ffmpeg` (`pipe:0` to `pipe:1`) for other formats/sample rates—capped at `60.0 s` (`2.0 s` decode timeout).
2. **Level-normalise:** Measure pre-normalization RMS (for the `-75.0 dBFS` dead-mic floor) and clipping fraction, then scale the waveform to `-23.0 dBFS` RMS (peak-capped at `0.99`) so quiet clean mics are not rejected.
3. **Quality gate:** Compute frame-level SNR (`p90 - p15`) and active-speech duration/ratio (`>= p15 + 6 dB`) to label the clip `good`, `degraded`, or `insufficient`. Stop and return `"unknown"` if `insufficient`.
4. **Cap to 5 s of active speech:** Extract up to `5.0 s` of active-speech samples from the normalized waveform (falling back to the first `5.0 s` if needed) to keep CPU inference fast.
5. **ECAPA:** Run `speechbrain/lang-id-voxlingua107-ecapa` on CPU (`torch.set_num_threads(1)`) in a worker thread (`asyncio.to_thread`).
6. **Confidence:** Apply softmax (`TEMPERATURE = 1.0`) to get the top ISO language code and score; multiply confidence by `0.85` when `audio_quality` is `degraded`.
7. **Abstain below 0.60:** Return the predicted language code if final confidence is `>= 0.60` (requiring `>= ~0.706` raw confidence for `degraded` audio); otherwise return `"unknown"` with the computed confidence.
