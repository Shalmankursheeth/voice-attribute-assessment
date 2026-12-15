"""In-process evaluation on local FLEURS idx 8..15 clips (16 kHz & 8 kHz G.711 mu-law).

Reads clips strictly in memory, writes nothing to disk, and prints per-language
accuracy, totals, abstentions, confidence buckets, and audio_quality counts.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.audio import assess_quality, load_audio
from app.inference import Predictor

DEFAULT_CLIPS_DIR = Path("D:/tracing/eval_cache/fleurs")
IDX_MIN = 8
IDX_MAX = 15
README_BASELINES = {
    "16kHz": (40, 48),
    "8kHz_g711": (35, 48),
}


def _to_g711_mulaw_wav(raw: bytes) -> bytes:
    """Transcode audio bytes in memory to an 8 kHz mono G.711 mu-law WAV."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-vn",
        "-sn",
        "-dn",
        "-ar",
        "8000",
        "-ac",
        "1",
        "-c:a",
        "pcm_mulaw",
        "-f",
        "wav",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10.0)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg G.711 round-trip failed: {err or 'empty output'}")
    return proc.stdout


def _collect_clips(clips_dir: Path) -> list[tuple[str, Path]]:
    """Collect (expected_lang, wav_path) for idx 8..15 in <lang>_<region>/ dirs."""
    clips: list[tuple[str, Path]] = []
    for lang_dir in sorted(p for p in clips_dir.iterdir() if p.is_dir()):
        expected_lang = lang_dir.name.split("_", 1)[0].strip()
        for wav_path in sorted(lang_dir.glob("*.wav")):
            prefix = wav_path.stem.split("_", 1)[0]
            try:
                idx = int(prefix)
            except ValueError:
                continue
            if IDX_MIN <= idx <= IDX_MAX:
                clips.append((expected_lang, wav_path))
    return clips


def _bucket_name(conf: float) -> str:
    if conf < 0.45:
        return "<0.45"
    if conf < 0.60:
        return "[0.45-0.60)"
    if conf < 0.75:
        return "[0.60-0.75)"
    return "[0.75+]"


def _evaluate_condition(
    label: str,
    clips: list[tuple[str, Path]],
    predictor: Predictor,
    use_g711: bool,
) -> tuple[int, int]:
    per_lang_total: Counter[str] = Counter()
    per_lang_correct: Counter[str] = Counter()
    quality_counts: Counter[str] = Counter()
    bucket_total: Counter[str] = Counter()
    bucket_correct: Counter[str] = Counter()
    abstained = 0

    for expected_lang, wav_path in clips:
        raw = wav_path.read_bytes()
        payload = _to_g711_mulaw_wav(raw) if use_g711 else raw
        wave, sr = load_audio(payload)
        quality = assess_quality(wave, sr)
        attrs = predictor.predict(wave, sr, quality)
        lang_attr = attrs["language"]
        pred = lang_attr.prediction
        conf = float(lang_attr.confidence)

        per_lang_total[expected_lang] += 1
        quality_counts[quality] += 1
        if pred == "unknown":
            abstained += 1
        if pred == expected_lang:
            per_lang_correct[expected_lang] += 1

        bucket = _bucket_name(conf)
        bucket_total[bucket] += 1
        if pred == expected_lang:
            bucket_correct[bucket] += 1

    total = sum(per_lang_total.values())
    correct = sum(per_lang_correct.values())
    pct = (100.0 * correct / total) if total else 0.0

    print()
    print(f"=== {label} (n={total}) ===")
    print("Per-language accuracy:")
    for lang in sorted(per_lang_total):
        n_lang = per_lang_total[lang]
        c_lang = per_lang_correct[lang]
        print(f"  {lang}: {c_lang}/{n_lang} ({100.0 * c_lang / n_lang:.1f}%)")

    print(f"Total: {correct}/{total} ({pct:.1f}%) | Abstained: {abstained}")
    print(
        "Quality flags: "
        f"good={quality_counts['good']}, "
        f"degraded={quality_counts['degraded']}, "
        f"insufficient={quality_counts['insufficient']}"
    )
    print(
        "Confidence buckets (correct/total): "
        f"[0.45-0.60)={bucket_correct['[0.45-0.60)']}/{bucket_total['[0.45-0.60)']}, "
        f"[0.60-0.75)={bucket_correct['[0.60-0.75)']}/{bucket_total['[0.60-0.75)']}, "
        f"[0.75+]={bucket_correct['[0.75+]']}/{bucket_total['[0.75+]']} "
        f"(<0.45={bucket_correct['<0.45']}/{bucket_total['<0.45']})"
    )
    return correct, total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate ECAPA language ID on local FLEURS idx 8..15 clips.")
    parser.add_argument(
        "--clips-dir",
        type=Path,
        default=DEFAULT_CLIPS_DIR,
        help=f"Path to local FLEURS clips directory (default: {DEFAULT_CLIPS_DIR})",
    )
    args = parser.parse_args(argv)

    clips_dir: Path = args.clips_dir
    if not clips_dir.is_dir():
        print(f"Error: clips directory not found: {clips_dir}")
        print("Provide a valid --clips-dir containing <lang>_<region>/08_*.wav .. 15_*.wav clips.")
        return 1

    clips = _collect_clips(clips_dir)
    if not clips:
        print(f"Error: no idx {IDX_MIN}..{IDX_MAX} .wav clips found under {clips_dir}")
        return 1

    predictor = Predictor()
    if not predictor.has_local_weights():
        print(f"Error: local model weights not found at {predictor._model_dir}")
        return 1
    predictor.warmup()

    c16, n16 = _evaluate_condition("16 kHz original", clips, predictor, use_g711=False)
    c8, n8 = _evaluate_condition("8 kHz G.711 mu-law (ffmpeg pcm_mulaw)", clips, predictor, use_g711=True)

    b16_c, b16_n = README_BASELINES["16kHz"]
    b8_c, b8_n = README_BASELINES["8kHz_g711"]
    print()
    print(f"README section 5 comparison: 16 kHz {c16}/{n16} (README: {b16_c}/{b16_n}), 8 kHz G.711 {c8}/{n8} (README: {b8_c}/{b8_n})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
