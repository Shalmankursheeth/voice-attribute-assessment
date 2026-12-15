# Decisions Log

All unmeasured numbers are marked `ESTIMATE`. Targets from `README.md` are marked `(README target)`.

---

## 1. Attribute Selection & Base Model: SpeechBrain ECAPA (`speechbrain/lang-id-voxlingua107-ecapa`)
- **Decision:** Implement **language detection** using `speechbrain/lang-id-voxlingua107-ecapa`, loaded lazily via `Predictor.warmup()` (invoked once at server startup in FastAPI `lifespan`, never on bare module import so offline `pytest` works without weights), set `torch.set_num_threads(1)`, offload `load_audio` + `assess_quality` and `predictor.predict` via `asyncio.to_thread()`, decode `16 kHz` RIFF/WAVE in-process via `soundfile` with `ffmpeg` fallback for compressed/non-16kHz audio (**Option A**), and cap model input to `5.0s` of active speech via `extract_active_speech` (**Option B**).
- **Alternatives rejected:**
  - `openai-whisper` (`tiny`/`base`): pads inputs to 30s and runs an ASR encoder + decoder step, risking CPU latency.
  - `faster-whisper` (`tiny`/`base` INT8) / ONNX Runtime (`onnxruntime` not installed): deferred since Option A + Option B already bring `uvicorn` median latency to `184 ms` (`5s` WAV) and `328 ms` (`12s` WAV).
  - Combining into a single `to_thread` hop (Option C): skipped (`~5.7 ms` difference).
  - Loading weights at module import (`Predictor()`): causes `pytest` on a fresh offline clone to fail attempting network downloads.
  - `torch.set_num_threads(2)` or `(4)`: slower on 5s utterances due to OpenMP synchronization overhead.
- **Evidence (measured on 12-CPU Windows host, `torch 2.15.0+cpu`, `speechbrain 1.1.2`, `soundfile 0.14.0`):**
  - *Cold-start (offline from `pretrained_models/`):* `4850.3 ms` total (`import=4127.3 ms`, `load=238.0 ms`, 5s dummy warmup `459.6 ms`). RSS: `442.6 / 458.2 MB` cur/peak. `LocalStrategy.COPY` required on Windows (`SYMLINK` fails with `WinError 1314`).
  - *Thread sweep (5s clip, 20 runs each, tested in both `1,2,4` and `4,1,2` order):*
    - `threads=1`: order `(1,2,4)` `306.4 ms` med / `390.7 ms` p95 / `443.9 ms` worst; order `(4,1,2)` **`325.8 ms` med / `401.4 ms` p95 / `423.3 ms` worst**
    - `threads=2`: order `(1,2,4)` `425.6 ms` med / `554.5 ms` p95 / `665.6 ms` worst; order `(4,1,2)` `539.2 ms` med / `712.4 ms` p95 / `742.0 ms` worst
    - `threads=4`: order `(1,2,4)` `456.1 ms` med / `579.0 ms` p95 / `607.2 ms` worst; order `(4,1,2)` `355.0 ms` med / `558.8 ms` p95 / `559.0 ms` worst
  - *4 sequential vs. 4 concurrent (`threads=1`, `asyncio.to_thread`):* `4 sequential` wall `1651.0 ms` (`[481.4, 418.9, 379.5, 371.2] ms`) vs. `4 concurrent` wall `942.8 ms` (`[941.1, 847.7, 891.3, 870.4] ms`) -> **`1.75x` real parallel speedup**, RSS `596.7 / 620.6 MB`.
  - *`assess_quality` on 60s clip (20 runs):* `min=27.10 ms`, `median=33.58 ms`, `p95=37.94 ms`, `worst=39.43 ms` — offloaded into the same `asyncio.to_thread` worker call as `load_audio`.
  - *Real `uvicorn` HTTP `POST /analyze` before vs. after Option A + Option B:*
    - Before (`ffmpeg` + uncropped): `5s` WAV (`35` runs): `369.0 ms` server med (`446 ms` p95, `456 ms` worst); `TestClient` measured `642 ms` med due to `anyio.BlockingPortal` harness overhead.
    - After (**Option A `soundfile` + Option B `5s` active-speech cap**): `5s` WAV (`35` runs) **`184.0 ms` server med (`262 ms` p95, `361 ms` worst)**; `12s` WAV (`15` runs) **`328.0 ms` server med (`415 ms` p95, `430 ms` worst)**.
  - *FLEURS crop check (`cal idx 0..2`, `n=18`, 16 kHz):* `full` (`6.2–25.4s`) `931.1 ms` med (`2287.3 ms` max), `15/18` acc; `active_only_5s` `423.6 ms` med (`496.4 ms` max), `15/18` acc; `3.0s` `300.0 ms` med, `14/18` acc; `2.0s` `188.5 ms` med, `11/18` acc.
- **What would change my mind:** Docker container CPU limits pushing `p95 > 500 ms` -> revisit ONNX Runtime export or `faster-whisper tiny` (INT8).

---

## 2. Confidence Calibration & Abstention Thresholds
- **Decision:** Map VoxLingua107 `"<code>: <Language Name>"` labels to ISO codes (`split(":", 1)[0]`), use uncalibrated softmax (`TEMPERATURE = 1.0`), apply `DEGRADED_CONFIDENCE_SCALE = 0.85`, and set **`MIN_CONFIDENCE = 0.60`** for `good` audio and **`DEGRADED_MIN_CONFIDENCE = 0.60`** (post-scale) for `degraded` audio. Keeping the `0.85` scale with a `0.60` post-scale cutoff means `degraded` clips must reach `>= 0.60 / 0.85 ≈ 0.706` raw confidence (never looser than `good`), and no prediction is emitted below `0.60` reported confidence. Skip inference entirely on `insufficient` audio (`"unknown"`, `0.0`). **Note: these thresholds were chosen on `n=48` clips counted at two conditions (`16 kHz` and `8 kHz` G.711 μ-law), so they are provisional.**
- **Alternatives rejected:**
  - Keeping `MIN_CONFIDENCE = 0.45` / `DEGRADED_MIN_CONFIDENCE = 0.55`: `[0.45, 0.60)` raw confidence achieved `0/3` (`16 kHz`) and `2/5` (`8 kHz`) accuracy (`2/8 = 25%` combined), and a `0.55` degraded cutoff would emit predictions below `0.60` reported confidence.
  - Raising threshold above `0.75`: discards true positives in `[0.60, 0.75)` (`11/12` combined) while failing to prevent overconfident `hi/ur` or `ta->ml` errors (`0.69–0.99`).
- **Evidence (`google/fleurs` `idx 8..15`, `n=48` per condition; note these same clips exhibited the low-RMS and `ur/hi` failure modes before the fix, so this after-check is not fully independent):**
  - *Before vs. After (`16 kHz`, `n=48`):* `34/48 (70.8%)` -> **`40/48 (83.3%)`** gated (`en` `3/8 -> 8/8`, `ur` `2/8 -> 3/8`, `hi` `6/8`, `ta` `7/8`, `te` `8/8`, `bn` `8/8`); quality flags `{good: 30, deg: 12, ins: 6}` -> `{good: 46, deg: 2, ins: 0}`; abstained (`n=3`, `0.3087–0.5324`).
  - *Before vs. After (`8 kHz` G.711 μ-law, `n=48`):* `31/48 (64.6%)` -> **`35/48 (72.9%)`** gated (`en` `3/8 -> 6/8`, `ur` `2/8 -> 3/8`, `hi` `3/8`, `ta` `7/8`, `te` `8/8`, `bn` `8/8`); wrong non-unknown predictions dropped `8 -> 5` (`0.6912–0.9901`); abstained (`n=8`, `0.2624–0.5917`).
- **What would change my mind:** Larger independent evaluation (`>= 30` clips/language across noisy/spontaneous speech) showing different optimal cutoffs or motivating temperature scaling.

---

## 3. Audio Quality Heuristics (`assess_quality`)
- **Decision (applied):** Measure clipping (`< 0.25%` `good`, `0.25%–5%` `degraded`, `>= 5%` `insufficient`) and a pre-normalization dead-mic floor (`raw_rms_dbfs < -75.0` -> `insufficient`) on the raw waveform; then normalize waveform level to `-23.0 dBFS` (peak-capped at `0.99`) before `assess_quality` relative frame checks (`SNR < 6 / 15 dB`, `active >= p15 + 6 dB` with `>= 0.5s` and `>= 15%`) and before `extract_active_speech` + ECAPA inference. Removed the `-50 / -38 dBFS` absolute speech RMS gates.
- **Alternatives rejected:**
  - Keeping `-50 / -38 dBFS` absolute speech RMS gates: falsely rejected `4/5` (`idx 3..7`) and `5/8` (`idx 8..15`) clean `en_us` FLEURS clips (`-58` to `-66 dBFS`) and downgraded `ur_pk` clips (`-38` to `-41 dBFS`).
- **Evidence:**
  - *FLEURS cal (`idx 0..2`, `n=18`, 16 kHz):* `15/18 (83.3%)` -> **`17/18 (94.4%)`** (`en_us idx=0` `unknown -> en 0.9588`; `en_us idx=2` `insufficient -> en 0.9995`).
  - *Synthetic edge cases (`pytest`):* `silence (3s)`, `-82 dBFS` dead-mic hum, `-65 dBFS` stationary noise, `-72 dBFS` room+bump, `pure noise (3s)`, `0.5s slice`, `clipped (20x)`, and `0 dB` noise all -> `insufficient`; `12x` clip -> `degraded`; `20/10/5 dB` mixtures -> `good/degraded/degraded`; `-44 dBFS` & `-65 dBFS` clean speech -> `good`.
- **What would change my mind:** If intermittent non-speech noise between `-75` and `-50 dBFS` (clicks/taps/fans) passes relative SNR checks in real calls -> add neural VAD (Silero VAD) before normalization.

---

## 4. Short Clips, Accents, and Code-Switching Handling
- **Decision:** Require minimum total/active duration (`ESTIMATE`: `< 0.8s` total or `< 0.5s` active speech → `insufficient`; `0.8s–1.5s` → capped at `degraded`) and rely on confidence abstention for ambiguous short, accented, or mixed-language turns.
- **Alternatives rejected:**
  - Allowing sub-second clips to return `good` predictions: short acoustic windows lack sufficient phonotactic context for 107-way language ID.
  - Hard-coding a small language allowlist prematurely: reduces utility before testing VoxLingua107's actual confusion patterns on accented speech.
- **Evidence:** Not yet measured on accented/code-switched or short clips.
  - *Risky Assumption #4 (Short Clips & Accents):* Clips `< 2.0s` (`ESTIMATE`) and accented/code-switched speech (e.g., Indian English, Hinglish) either predict accurately or drop below `MIN_CONFIDENCE` instead of producing confident wrong labels.
  - *Cheap test:* Slice `samples/sample.wav` and a few accented/mixed-language clips into `0.5s`, `1.0s`, `2.0s`, `3.0s`, and `5.0s` segments and log prediction + confidence at each duration.
- **What would change my mind:** Confident wrong predictions on `< 2.0s` (`ESTIMATE`) or accented clips → enforce a stricter confidence/margin floor for clips `< 2.0s`, cap quality at `degraded`, or map/abstain on known confused language pairs.

---

## 5. Zero-Disk Audio Ingestion & Codec Decoding (`pipe:0`)
- **Decision:** Read upload bytes strictly into bounded in-memory buffers (avoiding Starlette `UploadFile` disk spooling `> 1 MB` default) and decode `wav`/`mp3`/`ogg`/`webm`/`m4a` via `ffmpeg -i pipe:0 -f f32le -ac 1 -ar 16000 pipe:1`, with Docker `/tmp` mounted as `tmpfs` for defense-in-depth.
- **Alternatives rejected:**
  - Writing `NamedTemporaryFile` for `ffmpeg` or `speechbrain.classify_file()`: violates the strict no-audio-on-disk privacy rule.
  - `soundfile`-only decoding: cannot decode browser `webm/opus` or `mp3`/`m4a`.
- **Evidence:** Not yet tested across real browser recordings and compressed containers on this machine.
  - *Risky Assumption #5 (Codecs over `pipe:0`):* `ffmpeg` `pipe:0` reliably decodes all target formats (`wav`, `mp3`, `ogg/opus`, browser `webm/opus`, `m4a`) without requiring a seekable file on disk.
  - *Cheap test:* Pipe 1-second payloads of `wav`, `mp3`, `ogg/opus`, `webm/opus`, `m4a`, and truncated/corrupt bytes through `ffmpeg pipe:0 -> pipe:1` and verify exit behavior, decoded waveform, and zero disk writes.
- **What would change my mind:** `m4a`/`mp4` (trailing `moov` atom) or browser `webm/opus` failing on non-seekable `pipe:0` → replace `ffmpeg` CLI piping with in-memory **PyAV** (`av.open(io.BytesIO(raw))`), which supports seeking purely in RAM.

---

## 6. Bounded Decoded Duration (`MAX_DECODE_SEC = 60.0`) & Timeout (`DECODE_TIMEOUT_SEC = 2.0`)
- **Decision:** Stop `ffmpeg` at `60.05s`, truncate any waveform exceeding `MAX_DECODE_SEC = 60.0` (`960,000` samples, `~3.84 MB` `float32` at 16 kHz) with a visible `WARNING` log, and set `DECODE_TIMEOUT_SEC = 2.0`.
- **Alternatives rejected:**
  - Rejecting inputs `> 60s` with `AudioDecodeError` (`insufficient`): silently drops valid long call recordings/voicemails that could otherwise be scored on their first 60s.
  - Leaving decoded duration unbounded or `DECODE_TIMEOUT_SEC = 15.0` (`ESTIMATE`): a small low-bitrate compressed upload could expand into hours of PCM and exhaust RAM/CPU, and 15s stalls a worker far longer than needed.
- **Evidence (measured in memory via `ffmpeg` `pipe:0 -> pipe:1`):**
  - `60s` WAV (`1.92 MB`): `58.7 – 63.6 ms`
  - `65s` WAV (`2.08 MB`, truncated at `60.05s`): `61.2 – 62.7 ms`
  - `60s` MP3 (`128 kbps`, `0.96 MB`): `71.4 – 100.8 ms`
  - `60s` OGG/Opus (`64 kbps`, `0.31 MB`): `125.6 – 131.5 ms`
  - `10.00 MB` (`250s`, 48 kHz stereo `320 kbps` MP3, truncated at `60.05s`): `142.6 – 184.8 ms` (`rc=0`, clean exit)
  - Setting `DECODE_TIMEOUT_SEC = 2.0` gives `~10x` margin over the `184.8 ms` worst-case measured decode while bounding worker hangs.
- **What would change my mind:** Callers needing language ID from speech occurring after the 60s mark (e.g., 60s of hold music/IVR before a caller speaks), or Docker CPU throttling pushing worst-case `10 MB` decode above `1.0s` → switch to rejecting/sliding-window sampling after 60s or raise `DECODE_TIMEOUT_SEC`.

---

## 7. Containerization, Offline Weights & `/health` Readiness (`Dockerfile`, `docker-compose.yml`)
- **Decision:** Build on `python:3.12-slim` with `ffmpeg`, install CPU-only `torch==2.15.0+cpu` and `torchaudio==2.11.1+cpu` before pinned `requirements.txt`, bake `speechbrain/lang-id-voxlingua107-ecapa` into `/app/pretrained_models/lang-id-voxlingua107-ecapa` at build time (dropping `/root/.cache/huggingface` & `/root/.cache/pip`), set `HF_HUB_OFFLINE=1`, `OFFLINE_MODE=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, run as non-root `appuser` (UID `10001`), mount only `tmpfs` `/tmp` (no audio volumes), and gate Docker healthcheck on `GET /health` (`503` until `predictor.is_loaded()` after warmup, then `200`).
- **Alternatives rejected:**
  - Default PyPI `torch` wheel: pulls large CUDA runtime dependencies (~3+ GB extra) unused on CPU containers.
  - Downloading weights at first container startup / mounting a host volume: breaks offline `docker compose up` and introduces runtime network/cache flakiness.
  - Running as root or checking `/healthz` for readiness: `/healthz` returns `200` before `lifespan` finishes warmup, whereas `/health` gates traffic on warmup completion.
- **Evidence (measured on built `voice-attribute-assessment-api` image):**
  - *Image size:* `2.78 GB` (`torch 2.15.0+cpu`, `cuda_available: False`, `uid=10001(appuser)`).
  - *Cold start:* `/health` returned `200` in `5707.0 ms` (`docker compose up -d`); Docker healthcheck marked `healthy` in `11201.2 ms` (5s interval).
  - *5s WAV `/analyze` in container (35 runs):* server `processing_ms` **`min=183, median=253.0, p95=328, worst=383 ms`** (client wall `200.1 / 273.4 / 350.6 / 409.2 ms`); compressed `OGG/Opus` also succeeded (`542 ms`, `200 OK`).
  - *No runtime network & zero disk audio:* `docker diff` after 37 requests was completely empty (`(empty)`), `/tmp` contained zero files, and `docker run --network none` (`NetworkMode=none`) passed `/health` (`2619.0 ms`) and `POST /analyze` (`200 OK`, `147 ms`) cleanly.
- **What would change my mind:** If image size (`2.78 GB`) must shrink below `~1 GB`, switch to multi-stage build + ONNX Runtime instead of full PyTorch (`torch` + `torchaudio` + `scipy` account for most of the image size).

---

## 8. Single-Page Browser UI (`app/static/index.html`, `GET /`)
- **Decision:** Serve a self-contained single-page HTML/CSS/JS UI at `GET /` using `FileResponse("app/static/index.html", media_type="text/html")`. Use zero external scripts, zero external fonts, and zero browser storage (`localStorage`/`sessionStorage`/`IndexedDB`). Record audio via `navigator.mediaDevices.getUserMedia` + `MediaRecorder` into an in-memory `Blob` only, send field `"audio"` via same-origin `fetch("/analyze", { method: "POST", body: FormData })`, disable buttons while in flight, drop the `Blob` (`null`) and clear the file input in `finally`, display `gender`/`age_bracket` as `"not analysed"`, and map `audio_quality === "insufficient"`, `language === "unknown"`, mic errors, HTTP `400/413/422/5xx`, and network failures to plain-words messages.
- **Alternatives rejected:**
  - Mounting `StaticFiles` at `/`: shadows FastAPI API routes (`/analyze`, `/health`, `/healthz`).
  - External frontend frameworks, Google Fonts/CDNs, or browser persistence (`localStorage`/`IndexedDB`): breaks air-gapped/offline usage and risks retaining caller audio/metadata on the client.
- **Evidence (measured against rebuilt `voice-attribute-assessment-api-1` container on `http://localhost:8000`):**
  - `GET /` returned `200 OK`, `content-type: text/html; charset=utf-8` (`17,334` bytes), containing `"Audio is processed in memory and never saved"`.
  - `POST /analyze` with a `5.0s` in-memory `ffmpeg` `webm/opus` clip (`10,343` bytes, `32 kbps`, `20` runs): server `processing_ms` **`min=197.0, median=218.0, p95=349.0, worst=754.0 ms`** (client wall **`min=218.7, median=240.9, p95=378.2, worst=822.2 ms`**; run 1 was `754 ms` / `822.2 ms`, runs 2–20 were `197–349 ms` server / `218.7–378.2 ms` client); `audio_quality="good"`, `language="unknown"` (`0.4208`).
  - `docker diff voice-attribute-assessment-api-1` remained empty afterwards.
- **What would change my mind:** If live Safari `MediaRecorder` (`mp4/aac` with trailing `moov` atom) fails on `ffmpeg pipe:0` -> switch `load_audio` to in-memory PyAV (`av.open(io.BytesIO(raw))`).
