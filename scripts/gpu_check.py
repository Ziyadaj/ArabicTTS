#!/usr/bin/env python
"""GPU sanity check: base XTTS v2 synthesis, Whisper large-v3 ASR, speaker encoder.

Usage: python scripts/gpu_check.py --ref some_voice.wav --out runs/gpu_check
Synthesises one Arabic sentence in the voice of --ref, transcribes it, and
prints timings, peak GPU memory, and the reference/output speaker similarity.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import soundfile as sf
import torch

from arabic_tts.config import default_xtts_dir
from arabic_tts.eval.metrics import cosine_similarity, score_text
from arabic_tts.eval.models import SpeakerEncoder, WhisperASR, XTTSSynthesizer

TEXT = "مرحبا، كيف حالك اليوم؟ هذا اختبار بسيط للنظام."


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("runs/gpu_check"))
    ap.add_argument("--base-dir", type=Path, default=None)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "CUDA not available"
    report: dict = {"gpu": torch.cuda.get_device_name(0), "text": TEXT}

    synth = XTTSSynthesizer(args.base_dir or default_xtts_dir())
    synth.synth(TEXT, args.ref, seed=0)  # warm-up
    torch.cuda.reset_peak_memory_stats()
    res = synth.synth(TEXT, args.ref, seed=0)
    out_wav = args.out / "xtts_base.wav"
    sf.write(str(out_wav), res.wav, res.sample_rate)
    audio_s = len(res.wav) / res.sample_rate
    report["xtts"] = {
        "sample_rate": res.sample_rate,
        "audio_seconds": audio_s,
        "conditioning_seconds": res.conditioning_seconds,
        "decode_seconds": res.inference_seconds,
        "rtf": (res.conditioning_seconds + res.inference_seconds) / audio_s,
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1024**3,
    }
    synth.close()

    asr = WhisperASR()
    torch.cuda.reset_peak_memory_stats()
    hyp = asr.transcribe([out_wav])[0]
    s = score_text(TEXT, hyp)
    report["whisper"] = {
        "hypothesis": hyp,
        "wer": s.wer,
        "cer": s.cer,
        "wer_sadanorm": s.wer_sadanorm,
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1024**3,
    }
    asr.close()

    enc = SpeakerEncoder()
    emb = enc.embed([args.ref, out_wav])
    report["speaker_sim_ref_vs_output"] = cosine_similarity(emb[0], emb[1])
    enc.close()

    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
