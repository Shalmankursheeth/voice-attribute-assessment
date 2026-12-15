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
- **Decision:** Use deterministic signal checks on 16 kHz mono float32 waveforms: duration, frame-energy VAD active speech ratio, global RMS, 90th/15th percentile RMS SNR (`ESTIMATE` cutoffs: `< 5 dB` `insufficient`, `5–12 dB` `degraded`, `>= 12 dB` `good`), and clipping fraction. Gate out `insufficient` audio before model inference.
- **Alternatives rejected:**
  - Neural VAD (e.g., Silero VAD) from the start: adds another model dependency and startup/runtime cost before testing whether simple heuristics suffice.
  - Passing all non-empty audio to ECAPA without quality gating: wastes compute and surfaces unreliable predictions on silence or noise.
- **Evidence:** Not yet measured. Thresholds are `ESTIMATE`.
  - *Risky Assumption #3 (Noisy Audio):* Percentile RMS SNR + frame-energy VAD reliably separates usable speech from non-speech noise (traffic, café, fan) without rejecting quiet speech or passing loud steady noise.
  - *Cheap test:* Mix `samples/sample.wav` with synthetic noise at known SNRs (`20 dB`, `10 dB`, `3 dB` `ESTIMATE` test points), plus pure noise, clipped audio, and `-45 dBFS` speech; check `assess_quality` and ECAPA predictions.
- **What would change my mind:** Pure noise passing as `degraded`/`good`, or `10 dB` intelligible speech flagged `insufficient` → integrate lightweight Silero VAD or `webrtcvad` so SNR is measured strictly on voiced vs. unvoiced frames.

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
