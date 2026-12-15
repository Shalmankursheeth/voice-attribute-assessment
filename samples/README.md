# Sample audio

No audio ships in the repository.

- The test suite uses synthetic in-memory audio.
- The optional test in `tests/test_analyze.py` that uses a local `samples/sample.wav` is skipped automatically when the file is absent.
- The evaluation harness (`eval/run_eval.py`) uses FLEURS read-speech clips for language ID, not Common Voice; `gender` and `age_bracket` are not implemented.

If you want to run the optional local file test, place a short mono 16 kHz WAV clip at `samples/sample.wav`:

```bash
ffmpeg -i input.mp3 -ac 1 -ar 16000 samples/sample.wav
```
