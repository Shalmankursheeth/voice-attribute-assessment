# Decisions Log

All unmeasured numbers are marked `ESTIMATE`. Targets from `README.md` are marked `(README target)`.

---

## 1. Attribute Selection & Base Model: SpeechBrain ECAPA (`speechbrain/lang-id-voxlingua107-ecapa`)
- **Decision:** Implement **language detection** using `speechbrain/lang-id-voxlingua107-ecapa` loaded once at startup (`Predictor.__init__`) and invoked on in-memory tensors under `torch.inference_mode()`.
- **Alternatives rejected:**
  - `openai-whisper` (`tiny`/`base`): pads inputs to 30s and runs an ASR encoder + decoder step, risking the `< 500 ms` on 5s chunk `(README target)` on CPU.
  - `faster-whisper` (`tiny`/`base` INT8): viable backup if ECAPA underperforms or exceeds latency budget, but adds CTranslate2 dependency and ASR overhead not needed for pure language ID.
  - Hand-crafted acoustic features (`librosa`/`openSMILE`): insufficient accuracy across many languages without training a custom classifier.
- **Evidence:** Not yet measured on this machine. Selected based on task alignment (107-language spoken LID, variable-length input, direct tensor inference without temp files).
  - *Risky Assumption #1 (CPU Latency):* End-to-end `ffmpeg` decode + ECAPA inference on a 5s clip stays `< 500 ms` `(README target)` on host CPU and inside Docker (`ESTIMATE` safety budget: median `< 400 ms`).
  - *Cheap test:* Run 1 warmup + 10 timed runs on a 5s version of `samples/sample.wav` logging decode ms and inference ms separately (host + Docker).
- **What would change my mind:** Median end-to-end latency `> 400 ms` (`ESTIMATE`) or p95 `> 500 ms` on a 5s clip → switch WAV/FLAC/OGG decoding to in-process `soundfile`/PyAV, export ECAPA to ONNX Runtime, or switch to `faster-whisper tiny` (INT8).

---

## 2. Confidence Calibration & Abstention Thresholds
- **Decision:** Apply temperature scaling (`ESTIMATE`: `T = 1.5`), a degraded-quality multiplier (`ESTIMATE`: `0.85`), and an abstention threshold (`ESTIMATE`: `MIN_CONFIDENCE = 0.45`, returning `"unknown"` below cutoff).
- **Alternatives rejected:**
  - Raw softmax top-1 without thresholding: tends to be overconfident on 107-way classification and outputs noisy guesses on ambiguous clips.
  - Returning top-1 even on `insufficient` audio: violates quality gating and misleads downstream voice agents.
- **Evidence:** Not yet measured. Values are `ESTIMATE` placeholders pending empirical logit inspection.
  - *Risky Assumption #2 (Calibration):* Temperature-scaled confidence + margin separates correct predictions from wrong/ambiguous ones.
  - *Cheap test:* Run 20–30 short public clips across 4–6 languages plus silence/noise/unsupported speech; inspect raw logits, top-1 vs. top-2 margin, and calibrated scores for hits vs. misses.
- **What would change my mind:** Wrong predictions routinely scoring `> 0.60` (`ESTIMATE`) or valid 5s clips scoring `< 0.45` (`ESTIMATE`) → refit temperature `T` empirically and gate on top-1 minus top-2 margin/entropy rather than a single threshold.

---

## 3. Audio Quality Heuristics (`assess_quality`)
- **Decision:** Use deterministic signal checks on 16 kHz mono float32 waveforms: duration, frame-energy VAD active speech ratio, global RMS, 90th/15th percentile RMS SNR (`p90 - p15`, floored at `eps = 1e-5` / `-100 dBFS`), and clipping fraction (`|x| >= 0.99`). Recommended data-backed thresholds (pending confirmation before implementation): clipping `< 0.25%` `good`, `0.25%–5%` `degraded`, `>= 5%` `insufficient`; SNR `< 6 dB` `insufficient`, `6–15 dB` `degraded`, `>= 15 dB` `good`. Gate out `insufficient` audio before model inference.
- **Alternatives rejected:**
  - Neural VAD (e.g., Silero VAD) from the start: adds another model dependency and startup/runtime cost before testing whether simple heuristics suffice.
  - Passing all non-empty audio to ECAPA without quality gating: wastes compute and surfaces unreliable predictions on silence or noise.
- **Evidence (measured in memory against `samples/sample.wav`, active-speech RMS `-29.53 dBFS`):**
  - *Clipping:* `10x` gain produced `0.90%` clipped samples (`20x` produced `6.43%`), proving the original `1%` `degraded` `ESTIMATE` was too high; lowered to `0.25%` (`degraded`) / `5.0%` (`insufficient`).
  - *Noisy mixtures (`20, 10, 5, 0 dB` true active-speech SNR):* `p90 - p15` measured `22.06 dB`, `12.41 dB`, `7.87 dB`, and `4.20 dB` respectively—systematically `+2.1` to `+4.2 dB` higher than true SNR because `p90` tracks peak speech frames rather than mean speech RMS. With a `12 dB` cutoff, `10.02 dB` true SNR (`12.41 dB` est.) passed as `good`; raising the `good` cutoff to `15.0 dB` (and `insufficient` to `6.0 dB`) flags `10 dB` (`12.41 dB`) and `5 dB` (`7.87 dB`) as `degraded`, `20 dB` (`22.06 dB`) as `good`, and `0 dB` (`4.20 dB`) as `insufficient`.
  - *Dynamic range vs. SNR & `eps` floor:* On clean/quiet speech with digital pauses, `p90 - p15` measures dynamic range (`70.02 dB` on `sample.wav`; `200.15 dB` vs. `60.15 dB` on `-44 dBFS` speech). Switching `eps` from `1e-12` (`-240 dBFS`) to `1e-5` (`-100 dBFS`) produced identical pass/fail tiers across all 13 tested clips.
  - *Truncated WAV (`512B`):* `ffmpeg` exited `rc=0` returning `0.014s` of silence, confirming quality checks (not `ffmpeg` exit status alone) must catch truncated inputs.
- **What would change my mind:** Non-stationary noise passing as `degraded`/`good`, continuous uninterrupted speech (`< 15%` pauses) falsely flagged `insufficient`, or ECAPA still performing well at `10 dB` true SNR → integrate lightweight Silero VAD / `webrtcvad` or retune the `15 dB` cutoff against ECAPA accuracy.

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
