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

## 5. Results

Evaluated on `google/fleurs` clips (`idx 8..15`, `n=48`, `n=8` per language across 6 languages) at `16 kHz` and `8 kHz` G.711 μ-law (`pcm_mulaw`):

| Language | `n` | `16 kHz` gated (`>= 0.60`) | `8 kHz` G.711 gated (`>= 0.60`) | Notes |
| --- | --- | --- | --- | --- |
| `en` | 8 | `8/8` (was `3/8` pre-norm) | `6/8` (was `3/8` pre-norm) | Level norm rescued quiet mics |
| `ur` | 8 | `3/8` (was `2/8` pre-norm) | `3/8` (was `2/8` pre-norm) | Pre-fix `3/8` gated as `hi` |
| `hi` | 8 | `6/8` | `3/8` | `3/8` flipped to `ur` at `8 kHz` |
| `ta` | 8 | `7/8` | `7/8` | — |
| `te` | 8 | `8/8` | `8/8` | — |
| `bn` | 8 | `8/8` | `8/8` | — |
| **Total** | **48** | **`40/48` (`83.3%`)** | **`35/48` (`72.9%`)** | Pre-fix: `34/48` (`16 kHz`), `31/48` (`8 kHz`) |

- **Abstentions and quality flags:** After the level-normalization fix, at `16 kHz`, `n=3` clips abstained (`0.3087–0.5324`) and quality flags were `{good: 46, degraded: 2, insufficient: 0}` (up from `{good: 30, degraded: 12, insufficient: 6}` before level normalization). At `8 kHz` G.711, `n=8` clips abstained (`0.2624–0.5917`) and wrong non-unknown predictions dropped from `8` to `5` (`0.6912–0.9901`).
- **Confidence-bucket finding:** Measured **before** the level-normalization fix, raw confidence in `[0.45, 0.60)` achieved `0/3` accuracy at `16 kHz` and `2/5` at `8 kHz` (`2/8 = 25%` combined), and the `0.60` threshold was chosen from those counts. Clips in `[0.60, 0.75)` had `11/12` true positives combined, while high-confidence errors (`>= 0.60`) still occurred up to `0.9746` (`ur->hi`, `16 kHz`) and `0.9901` (`ur->hi`, `8 kHz` G.711), plus fresh-set `ta->ml` errors around `0.83` (`16 kHz`) and `0.84` (`8 kHz` G.711).
- **Provisional thresholds & evaluation caveat:** `MIN_CONFIDENCE = 0.60` and `DEGRADED_MIN_CONFIDENCE = 0.60` are provisional—they were chosen on `48` clips counted at two conditions (`16 kHz` and `8 kHz` G.711) with small bucket counts (`n=1..5` below `0.60`). Because `idx 8..15` had already exhibited the original low-RMS and `ur/hi` failure modes before the normalization fix, the post-fix check reused those clips and is **not fully independent**.
- **Live check (anecdote, `n=2`, not evidence):** One live `5 s` Chrome recording returned `"unknown"` at `0.594` (just under the `0.60` floor); the author's own `8 s` recording, uploaded through the UI, returned `"en"` at `0.998`.

### Reproduce the evaluation

Run the in-process evaluation script against a local folder containing the FLEURS `<lang>_<region>/08_*.wav` .. `15_*.wav` clips (no audio is shipped in the repo):

```bash
python eval/run_eval.py --clips-dir /path/to/fleurs-clips
```

The clips come from the Hugging Face dataset `google/fleurs` (CC-BY-4.0), using languages `hi_in`, `en_us`, `ta_in`, `te_in`, `bn_in`, and `ur_pk` (indices `8..15` of each). `--clips-dir` is required; the script runs both the `16 kHz` and `8 kHz` G.711 μ-law conditions in memory using `load_audio`, `assess_quality`, and `Predictor`.

## 6. Latency

Measured with `torch.set_num_threads(1)`, `soundfile` WAV fast path, and `5.0 s` active-speech capping:

- **Host (`uvicorn`, 12-CPU Windows host):**
  - `5 s` WAV (`35` runs): **`184.0 ms`** server median (`262 ms` p95, `361 ms` worst), down from `369.0 ms` median (`446 ms` p95) before `soundfile` and the `5 s` cap.
  - `12 s` WAV (`15` runs): **`328.0 ms`** server median (`415 ms` p95, `430 ms` worst).
  - `assess_quality` alone on a `60 s` clip (`20` runs): `33.58 ms` median (`39.43 ms` worst).
  - Cold start (offline from `pretrained_models/`): `4850.3 ms` total (`4127.3 ms` import, `238.0 ms` load, `459.6 ms` 5 s dummy warmup); RSS `442.6 / 458.2 MB` cur/peak.
- **Docker container (`voice-attribute-assessment-api`, `2.78 GB` CPU-only image):**
  - Cold start (`docker compose up -d`): `/health` returned `200` in **`5707.0 ms`** (Docker healthcheck marked `healthy` at `11201.2 ms`).
  - `5 s` WAV (`35` runs): **`253.0 ms`** server `processing_ms` median (`183 ms` min, `328 ms` p95, `383 ms` worst); client wall `273.4 ms` median (`350.6 ms` p95, `409.2 ms` worst).
  - `5.0 s` `webm/opus` (`10,343` bytes, `32 kbps`, `20` runs): **`218.0 ms`** server `processing_ms` median (`197.0 ms` min, `349.0 ms` p95, `754.0 ms` worst); client wall `240.9 ms` median (`378.2 ms` p95, `822.2 ms` worst). (An `OGG/Opus` clip took `542 ms`.)
  - **Slow first request:** In the 20-run `webm/opus` benchmark, request 1 took `754 ms` server (`822.2 ms` client wall), while runs 2–20 stayed in `197–349 ms` server (`218.7–378.2 ms` client).
- **Concurrency (`4` concurrent requests, host):** Running `4` `5 s` requests concurrently reduced total wall time from `1651.0 ms` (sequential) to `942.8 ms` (`1.75x` speedup, `596.7 / 620.6 MB` RSS), but per-request latencies were **`847.7–941.1 ms`**, exceeding the `500 ms` target under concurrent CPU load. This was measured before the `soundfile` fast path and the `5 s` cap and has not been re-measured since.

## 7. Reliability and privacy

- **Never a `500` on bad input:** Empty payloads, truncated files (e.g., a `512 B` truncated WAV), random/corrupt bytes, dead-mic silence, and undecodable streams return HTTP `200` with `audio_quality: "insufficient"` and `language: {"prediction": "unknown", "confidence": 0.0}`. Request validation errors return `400`, `413`, or `422`.
- **Size, duration, and timeout caps:** Uploads are capped at `10 MB` (`MAX_UPLOAD_BYTES` + `64 KB` multipart overhead, returning `413`). `ffmpeg` stops at `60.05 s` and `load_audio` truncates decoded audio at `60.0 s` (`MAX_DECODE_SEC`, `960,000` samples at 16 kHz) with a warning log, with a `2.0 s` decode timeout (`DECODE_TIMEOUT_SEC`, ~10x the `184.8 ms` worst-case measured `10.00 MB` MP3 decode). Inference is capped at `5.0 s` of active speech.
- **Readiness via `/health`:** `GET /health` returns `503` until `Predictor.warmup()` finishes loading and running a 5 s dummy pass at startup, then `200`. Docker Compose uses `/health` for container readiness.
- **Audio only in memory:** `app/main.py` parses multipart uploads with `python_multipart.FormParser` (`MAX_MEMORY_FILE_SIZE` > 10 MB) to bypass Starlette's `1 MB` `SpooledTemporaryFile` disk spill. Decoding runs in RAM via `soundfile` (`io.BytesIO`) or `ffmpeg pipe:0 -> pipe:1`, and request buffers (`raw`, `wave`) are deleted in `finally`. The browser UI (`app/static/index.html`) stores recorded audio only in an in-memory `Blob` dropped after each request and uses no `localStorage`, `sessionStorage`, `IndexedDB`, or external scripts/fonts. The container runs as non-root `appuser` (UID `10001`) with `/tmp` mounted as `tmpfs` (`64m,noexec,nosuid`) and no audio volumes.
- **Empty `docker diff` and `--network none` verification:** `docker diff` on the running container was empty after 37 requests and again after 20 `webm/opus` requests (with `/tmp` empty). Running the image with `docker run --network none` passed `GET /health` (`2619.0 ms`) and `POST /analyze` (`200 OK`, `147 ms`).
- **No audio in logs:** Request logs record only `contact_id`, `quality`, `lang`, `conf`, and `processing_ms`; a `60 s` truncation also logs a warning with sample counts but no audio, and raw audio bytes and waveforms are never logged.

## 8. Known limits

- **Hindi vs. Urdu confusion:** Spoken Hindi and Urdu share nearly identical phonology and everyday grammar; on `idx 8..15` (`n=8/lang`), `ur_pk` scored `3/8` (`16 kHz` and `8 kHz` G.711), and at `8 kHz` G.711 `hi_in` flipped `3/8` to `ur`.
- **Phone-audio degradation:** Narrowband/compressed audio drops accuracy on some languages (`16 kbps` MP3 dropped `ta_in` to `1/5` on `idx 3..7`; `8 kHz` G.711 dropped `hi_in` from `6/8` to `3/8` on `idx 8..15`). `AMR-NB` and live VoIP/PSTN streams remain untested.
- **Non-speech harmonic tones can get a language label:** In the `--network none` test, a synthetic `140/280/420 Hz` amplitude-modulated tone scored `"la"` at `0.62` (`0.6184`); energy heuristics cannot tell speech-like tonal synthesis or background music/TV apart from real speech.
- **Quality rules tuned on synthetic noise and one speaker:** The `6 dB / 15 dB` SNR thresholds were tuned on one speaker (the author's own recording, not included in the repo) and stationary white Gaussian noise. `p90 - p15` measures dynamic range on clean speech, reads `+2.1` to `+4.2 dB` high on noisy mixtures, and collapses active-speech detection at `0 dB` SNR; intermittent room noise between `-75` and `-50 dBFS` is amplified by normalization and relies on ECAPA abstention.
- **Tiny evaluation set (`n=8` clips per language):** Confidence thresholds were chosen on `48` clips across two conditions with small bucket counts (`n=1..5` below `0.60`), and the post-fix check reused those same clips.
- **Clean read speech only; no spontaneous call audio:** Evaluation used FLEURS read speech. Spontaneous conversational calls, background noise, overlapping speakers (no diarization), regional accents, and code-switching (e.g., Hinglish) are untested.
- **Microphone permissions & live browser codecs:** Browser recording (`getUserMedia`/`MediaRecorder`) works only on `http://localhost` or `https://` (blocked on plain remote HTTP). Tested once in desktop Chrome on Windows over `localhost`: recording (`webm/opus`) and file upload both worked end to end; Firefox, Safari (where `mp4/aac` trailing `moov` atoms can fail on `ffmpeg pipe:0`), and phones are untested.
- **First request after startup/idle is slower:** In the `20`-run `webm/opus` container benchmark, request 1 took `754 ms` server (`822.2 ms` client wall) before settling to `197–349 ms` (`218.7–378.2 ms` client).
- **`60 s` truncation is silent in JSON:** Audio past `60.0 s` is truncated with a server warning log only; the `POST /analyze` JSON response has no `truncated` field.

## 9. What I would do next with more time

- Calibrate confidence thresholds and temperature scaling on a larger, noisier independent dataset (`>= 30` clips per language).
- Evaluate real spontaneous call audio, accented speech, code-switching, and live browser `MediaRecorder` payloads (switching from `ffmpeg pipe:0` to in-memory PyAV if Safari `mp4/aac` streams fail).
- Export ECAPA to ONNX Runtime (or test quantized `faster-whisper`) to shrink the `2.78 GB` image and keep concurrent CPU latency under `500 ms`, and benchmark tight Docker `--cpus` limits.
- Add neural VAD (e.g., Silero VAD) before level normalization so non-speech harmonic tones and intermittent room noise are rejected before ECAPA inference.
- Expose a `truncated` boolean in the `POST /analyze` contract when audio exceeds `60.0 s`, and support WebSocket streaming for progressive predictions as chunks arrive.

## 10. How AI was used

Gemini CLI via the provided key wrote and edited the application code, tests, Dockerfile, and documentation. I set the direction, reviewed diffs, chose the approaches (ECAPA language ID, in-memory decoding, level normalization, and confidence abstention), and ran the checks and benchmarks.


