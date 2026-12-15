# Decisions Log

All unmeasured numbers are marked `ESTIMATE`. Targets from `README.md` are marked `(README target)`.

---

## 1. Attribute Selection & Base Model: SpeechBrain ECAPA (`speechbrain/lang-id-voxlingua107-ecapa`)
- **Decision:** Implement **language detection** using `speechbrain/lang-id-voxlingua107-ecapa`, loaded lazily via `Predictor.warmup()` (invoked once at server startup in FastAPI `lifespan`, never on bare module import so offline `pytest` works without weights), set `torch.set_num_threads(1)`, and offload `load_audio` + `assess_quality` and `predictor.predict` via `asyncio.to_thread()`.
- **Alternatives rejected:**
  - `openai-whisper` (`tiny`/`base`): pads inputs to 30s and runs an ASR encoder + decoder step, risking CPU latency.
  - `faster-whisper` (`tiny`/`base` INT8): viable fallback if end-to-end latency cannot meet `< 500 ms` `(README target)` with ECAPA.
  - Loading weights at module import (`Predictor()`): causes `pytest` on a fresh offline clone to fail attempting network downloads.
  - `torch.set_num_threads(2)` or `(4)`: slower on 5s utterances due to OpenMP synchronization overhead.
- **Evidence (measured on 12-CPU Windows host, `torch 2.15.0+cpu`, `speechbrain 1.1.2`):**
  - *Cold-start (offline from `pretrained_models/`):* `4850.3 ms` total (`import=4127.3 ms`, `load=238.0 ms`, 5s dummy warmup `459.6 ms`). RSS: `442.6 / 458.2 MB` cur/peak. `LocalStrategy.COPY` required on Windows (`SYMLINK` fails with `WinError 1314`).
  - *Thread sweep (5s clip, 20 runs each, tested in both `1,2,4` and `4,1,2` order):*
    - `threads=1`: order `(1,2,4)` `306.4 ms` med / `390.7 ms` p95 / `443.9 ms` worst; order `(4,1,2)` **`325.8 ms` med / `401.4 ms` p95 / `423.3 ms` worst**
    - `threads=2`: order `(1,2,4)` `425.6 ms` med / `554.5 ms` p95 / `665.6 ms` worst; order `(4,1,2)` `539.2 ms` med / `712.4 ms` p95 / `742.0 ms` worst
    - `threads=4`: order `(1,2,4)` `456.1 ms` med / `579.0 ms` p95 / `607.2 ms` worst; order `(4,1,2)` `355.0 ms` med / `558.8 ms` p95 / `559.0 ms` worst
  - *4 sequential vs. 4 concurrent (`threads=1`, `asyncio.to_thread`):* `4 sequential` wall `1651.0 ms` (`[481.4, 418.9, 379.5, 371.2] ms`) vs. `4 concurrent` wall `942.8 ms` (`[941.1, 847.7, 891.3, 870.4] ms`) -> **`1.75x` real parallel speedup**, RSS `596.7 / 620.6 MB`.
  - *`assess_quality` on 60s clip (20 runs):* `min=27.10 ms`, `median=33.58 ms`, `p95=37.94 ms`, `worst=39.43 ms` — offloaded into the same `asyncio.to_thread` worker call as `load_audio`.
  - *Direct 5s pipeline breakdown (15 runs):* `decode=62.9 ms` med (`131.5 ms` max), `quality=2.1 ms` med (`2.7 ms` max), `predict=373.5 ms` med (`477.8 ms` max), `total=431.9 ms` med (`608.1 ms` max).
  - *End-to-end `TestClient` vs. real `uvicorn` HTTP (`5s` WAV, 35 runs after warmup):* `TestClient` measured `642.0 ms` server median (`949 ms` p95, `989 ms` worst) due to `anyio.BlockingPortal` in-process overhead. Against a **real `uvicorn` HTTP server**, 35 runs measured **`369.0 ms` server median (`446 ms` p95, `456 ms` worst)** (`370.9 / 448.2 / 458.0 ms` client wall)—meeting `< 500 ms` across all 35 runs. (`torch.get_num_threads() == 1` confirmed inside `asyncio.to_thread`.)
  - *Latency optimization measurements (not yet implemented):*
    - In-process WAV decode (`soundfile` `0.058 ms` med / `0.600 ms` max; stdlib `wave` `0.071 ms` med) vs. `ffmpeg` (`62.9 ms` med / `131.5 ms` max) saves `~63 ms` with zero accuracy loss on WAV/FLAC/OGG.
    - Duration cropping (`20` runs each, 5s->4s->3s->2s): `5s` `398.4/492.1/508.5 ms`, `4s` `321.4/420.5/435.6 ms`, `3s` `218.9/314.8/329.4 ms`, `2s` `140.0/176.4/194.4 ms`; on FLEURS calibration (`n=18`, `6.2–25.4s`), `full` took `931.1 ms` med / `2287.3 ms` max (`15/18` acc), `active_only_5s` took `423.6 ms` med / `496.4 ms` max (`15/18` acc), `3s` took `300.0 ms` med (`14/18` acc), and `2s` dropped to `11/18` (`61.1%`).
    - Single `asyncio.to_thread` hop vs. two hops saved `5.7 ms` (`474.3` vs `480.0 ms`). `onnx` / `onnxruntime` not installed (`MISSING`).
- **What would change my mind:** To guarantee `< 500 ms` on long (`>5s`) clips and under load: enable in-process `soundfile` decode for WAV/FLAC/OGG, cap inference input to `5s` active-speech (`active_only_5s`), or add ONNX Runtime export.

---

## 2. Confidence Calibration & Abstention Thresholds
- **Decision:** Map VoxLingua107 `"<code>: <Language Name>"` labels to ISO codes (`split(":", 1)[0]`), use uncalibrated softmax (`TEMPERATURE = 1.0`, since `classify_batch` returns log-probs with `sum(exp(out_prob)) == 1.0`), scale confidence by `0.85` (`ESTIMATE`) on `degraded` audio, and abstain as `"unknown"` below `MIN_CONFIDENCE = 0.45` (`ESTIMATE`) for `good` or `0.55` (`ESTIMATE`) for `degraded`. Skip inference entirely on `insufficient` audio (`"unknown"`, `0.0`). *(Thresholds not yet changed pending user review of FLEURS evidence.)*
- **Alternatives rejected:**
  - Raw softmax top-1 without thresholding: outputs noisy guesses on silence/tones/ambiguous clips (tested: 5s dummy zeros scored `0.2673`, cleanly abstaining below `0.45`).
  - Keeping `TEMPERATURE = 1.5` (`ESTIMATE`) before any accuracy measurement: adds an unvalidated distortion before inspecting real-speech hit/miss logits.
- **Evidence (measured on `google/fleurs` external subset: `idx 0..2` cal `n=18`, `idx 3..7` held-out `n=30` across `hi, en, ta, te, bn, ur`):**
  - *16 kHz held-out (`n=30`):* `21/30 (70.0%)` with quality/abstention, `25/30 (83.3%)` raw top-1. `hi` `5/5`, `ta` `5/5`, `bn` `5/5`, `te` `4/5` (`1`->`ml`), `en` `1/5` (`raw 5/5`, 4 blocked by `-50 dBFS` gate), `ur` `1/5` (`raw 1/5`, `4/5` predicted `hi`). Confidence: correct `0.8099–1.0000` (med `0.9923`), wrong `0.5505–0.8289` (med `0.7417`).
  - *8 kHz phone (`300–3400 Hz`, `16 kbps` MP3, held-out `n=30`):* `17/30 (56.7%)` with quality/abstention, `22/30 (73.3%)` raw top-1. `ta` dropped to `1/5` (`4/5` predicted `ml`), `ur` `1/5` (`raw 3/5`; 2 abstained after `0.85` degraded scaling). Confidence: correct `0.6416–1.0000` (med `0.9660`), wrong `0.6511–0.8861` (med `0.6863`).
- **What would change my mind:** Evidence already shows `-50/-38 dBFS` RMS thresholds reject clean low-gain `en_us` speech and penalize `ur_pk` speech, and `ur/hi` + `8 kHz ta/ml` confusions score `0.55–0.89`; awaiting user approval before adjusting RMS/quality rules or confidence thresholds.

---

## 3. Audio Quality Heuristics (`assess_quality`)
- **Decision:** Use deterministic signal checks on 16 kHz mono float32 waveforms: duration, frame-energy VAD active speech ratio, global RMS, 90th/15th percentile RMS SNR (`p90 - p15`, floored at `eps = 1e-5` / `-100 dBFS`), and clipping fraction (`|x| >= 0.99`). Current thresholds: clipping `< 0.25%` `good`, `0.25%–5%` `degraded`, `>= 5%` `insufficient`; SNR `< 6 dB` `insufficient`, `6–15 dB` `degraded`, `>= 15 dB` `good`; RMS `< -50 dBFS` `insufficient`, `-50` to `-38 dBFS` `degraded`. Gate out `insufficient` audio before model inference.
- **Alternatives rejected:**
  - Neural VAD (e.g., Silero VAD) from the start: adds another model dependency and startup/runtime cost before testing whether simple heuristics suffice.
  - Passing all non-empty audio to ECAPA without quality gating: wastes compute and surfaces unreliable predictions on silence or noise.
- **Evidence (measured in memory against `samples/sample.wav` AND `google/fleurs`):**
  - *Clipping:* `10x` gain produced `0.90%` clipped samples (`20x` produced `6.43%`), proving the original `1%` `degraded` `ESTIMATE` was too high; lowered to `0.25%` (`degraded`) / `5.0%` (`insufficient`).
  - *Noisy mixtures (`20, 10, 5, 0 dB` true active-speech SNR):* `p90 - p15` measured `22.06 dB`, `12.41 dB`, `7.87 dB`, and `4.20 dB` respectively—systematically `+2.1` to `+4.2 dB` higher than true SNR because `p90` tracks peak speech frames rather than mean speech RMS. With `6 / 15 dB` cutoffs, `20 dB` is `good`, `10 dB` and `5 dB` are `degraded`, and `0 dB` is `insufficient`.
  - *FLEURS quiet-mic false rejections:* `4/5` held-out `en_us` clips (`-58.46` to `-66.42 dBFS` RMS, `17.16–25.93 dB` SNR, `0.8473–0.9999` raw `en` confidence) failed `MIN_RMS_DBFS = -50.0` (`insufficient`), and `5/5` held-out `ur_pk` clips (`-38.07` to `-41.03 dBFS` RMS, `18.24–26.29 dB` SNR) hit `GOOD_RMS_DBFS = -38.0` (`degraded`).
  - *Dynamic range vs. SNR & `eps` floor:* Switching `eps` from `1e-12` (`-240 dBFS`) to `1e-5` (`-100 dBFS`) produced identical pass/fail tiers across all 13 tested clips.
  - *Truncated WAV (`512B`):* `ffmpeg` exited `rc=0` returning `0.014s` of silence, confirming quality checks (not `ffmpeg` exit status alone) must catch truncated inputs.
- **What would change my mind:** Given the FLEURS false rejections on low-gain clean speech (`-58` to `-66 dBFS`, high SNR), lowering `MIN_RMS_DBFS` / `GOOD_RMS_DBFS` (or gating quiet clips primarily on SNR when RMS `>= -70 dBFS`) is warranted pending user approval.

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
